"""Synthetic multi-family Fit-to-Plant benchmark suite and honest baseline solver.

Generates an unlabeled multi-family panel covering distinct seeded families plus negative
controls (OS-random, smooth AR(1) and repetition), runs two solvers that see
ONLY ``PlantChallenge`` (never ``PlantKey``), freezes all withheld predictions before
reveal via ``seed42.score.freeze_prediction``, grades them via ``grade_holdout``, and
reports honest per-family metrics without hiding weak families behind a pooled average.
"""

from __future__ import annotations

import json
import math
import random
import time
from dataclasses import dataclass
from enum import Enum
from itertools import islice
from pathlib import Path
from typing import Any, Callable, Iterator, Sequence

from .attempts import AttemptLog
from .generators import STREAMS, draws
from .program import MAX_VECTOR_LEN, ProgramError, encode_program, parse_program, run_program
from .plant import (
    ControlKind,
    PlantChallenge,
    PlantKey,
    PlantSpec,
    SearchBudgetHint,
    make_control_plant,
    make_plant_from_fit,
    make_plant_from_program,
    make_target,
    round_series,
)
from .score import (
    EvaluationScore,
    FreezeIntegrityError,
    FrozenPrediction,
    HoldoutReport,
    compute_baseline_bits,
    freeze_prediction,
    grade_holdout,
    matches_target_value,
    score_predictions,
    score_program,
)
from .target import Precision, PrecisionKind, RoundingRule, Target, TargetSource
from .witness import SourceKind

BENCHMARK_SUMMARY_SCHEMA = "seed42-benchmark-summary/1"
ATTEMPT_HISTORY_SCHEMA = "seed42-synthetic-attempt-history/1"
FIT_TO_PLANT_SHOWCASE_SCHEMA = "seed42-fit-to-plant-showcase/1"
EMPIRICAL_SHOWCASE_SCHEMA = "seed42-empirical-showcase/1"
MAUNA_LOA_TARGET_RELPATH = Path("targets/empirical/mauna-loa-co2-1959-1997.v1.json")
DEFAULT_SEED_WINDOW = (1, 512)
PANEL_STREAMS = ("r_mt:rnorm", "numpy_legacy:standard_normal", "r_mt:runif")
# A deliberately small, fixed comparator. This is not rngdetect's seed list.
AFFINE_DICTIONARY = (
    *range(1, 11), 42, 100, 123, 321, 1000, 1234, 12345, *range(2020, 2027),
)


class SearchMethod(str, Enum):
    PROGRAM = "seed42-baseline/2"
    DICTIONARY_AFFINE = "dictionary-affine/1"

_STREAM_TO_DSL_FN: dict[str, str] = {
    "r_mt:rnorm": "r_rnorm",
    "r_mt:runif": "r_runif",
    "numpy_legacy:standard_normal": "np_normal",
    "numpy_legacy:random_sample": "np_uniform",
}

_STREAM_TO_STATEFUL_CTOR: dict[str, tuple[str, str]] = {
    "r_mt:rnorm": ("r_stream", "rnorm"),
    "r_mt:runif": ("r_stream", "runif"),
    "numpy_legacy:standard_normal": ("np_stream", "normal"),
    "numpy_legacy:random_sample": ("np_stream", "uniform"),
}


# --- Typed result dataclasses ------------------------------------------------------------


@dataclass(frozen=True)
class SolverSubmission:
    """Output of a solver given ONLY a ``PlantChallenge``."""

    plant_id: str
    claimed_seeded: bool
    program_source: str | None
    guessed_stream: str | None
    guessed_seed: int | None
    frozen_prediction: FrozenPrediction | None
    full_predictions: tuple[float, ...] | None
    elapsed_ms: float


@dataclass(frozen=True)
class InstanceResult:
    """Graded result for a single plant challenge."""

    plant_id: str
    family: str
    is_control: bool
    total_shape: tuple[int, ...]
    n_visible: int
    n_withheld: int
    claimed_seeded: bool
    recovered_exact: bool
    seed_recovered: bool
    false_positive: bool
    visible_exact: int
    withheld_exact: int
    withheld_total: int
    direct_exact: int
    direct_total: int
    derived_exact: int
    derived_total: int
    bits_saved: float
    normalized_mse: float | None
    elapsed_ms: float
    evaluation: EvaluationScore | None
    holdout: HoldoutReport | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "plant_id": self.plant_id,
            "family": self.family,
            "is_control": self.is_control,
            "total_shape": list(self.total_shape),
            "n_visible": self.n_visible,
            "n_withheld": self.n_withheld,
            "freeze_digest": self.holdout.freeze_digest if self.holdout is not None else None,
            "claimed_seeded": self.claimed_seeded,
            "recovered_exact": self.recovered_exact,
            "seed_recovered": self.seed_recovered,
            "false_positive": self.false_positive,
            "visible_exact": self.visible_exact,
            "withheld_exact": self.withheld_exact,
            "withheld_total": self.withheld_total,
            "direct_exact": self.direct_exact,
            "direct_total": self.direct_total,
            "derived_exact": self.derived_exact,
            "derived_total": self.derived_total,
            "bits_saved": round(self.bits_saved, 3),
            "normalized_mse": (
                round(self.normalized_mse, 6) if self.normalized_mse is not None else None
            ),
            "elapsed_ms": round(self.elapsed_ms, 3),
        }


@dataclass(frozen=True)
class FamilyMetrics:
    """Honest per-family recovery and control false-positive metrics (never pooled)."""

    family: str
    is_control: bool
    instances: int
    recovered_exact: int
    recovery_rate: float
    seed_recovered: int
    withheld_total_cells: int
    withheld_exact_cells: int
    withheld_exact_rate: float | None
    false_positives: int
    false_positive_rate: float | None
    mean_bits_saved: float
    mean_normalized_mse: float | None
    mean_elapsed_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "family": self.family,
            "is_control": self.is_control,
            "instances": self.instances,
            "recovered_exact": self.recovered_exact,
            "recovery_rate": round(self.recovery_rate, 6),
            "seed_recovered": self.seed_recovered,
            "withheld_total_cells": self.withheld_total_cells,
            "withheld_exact_cells": self.withheld_exact_cells,
            "withheld_exact_rate": (
                round(self.withheld_exact_rate, 6)
                if self.withheld_exact_rate is not None
                else None
            ),
            "false_positives": self.false_positives,
            "false_positive_rate": (
                round(self.false_positive_rate, 6)
                if self.false_positive_rate is not None
                else None
            ),
            "mean_bits_saved": round(self.mean_bits_saved, 3),
            "mean_normalized_mse": (
                round(self.mean_normalized_mse, 6)
                if self.mean_normalized_mse is not None
                else None
            ),
            "mean_elapsed_ms": round(self.mean_elapsed_ms, 3),
        }


@dataclass(frozen=True)
class AffineComparison:
    """Small seed dictionary and one-column affine fits on the same challenges."""

    seeds: tuple[int, ...]
    families: tuple[FamilyMetrics, ...]
    instances: tuple[InstanceResult, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "solver_id": SearchMethod.DICTIONARY_AFFINE.value,
            "note": (
                "Local rngdetect-inspired comparison. Only direct single-column affine "
                "fits on the listed seeds within the search window. No upstream software run."
            ),
            "seeds": list(self.seeds),
            "families": [f.to_dict() for f in self.families],
            "instances": [inst.to_dict() for inst in self.instances],
        }


@dataclass(frozen=True)
class BenchmarkReport:
    """Full per-family benchmark report (intentionally omits pooled recovery across families)."""

    seed_window: tuple[int, int]
    families: tuple[FamilyMetrics, ...]
    instances: tuple[InstanceResult, ...]
    elapsed_seconds: float
    comparison: AffineComparison
    attempt_progress: dict[str, Any] | None = None

    def by_family(self) -> dict[str, FamilyMetrics]:
        return {fm.family: fm for fm in self.families}

    def to_dict(self) -> dict[str, Any]:
        seeded_count = sum(f.instances for f in self.families if not f.is_control)
        control_count = sum(f.instances for f in self.families if f.is_control)
        out: dict[str, Any] = {
            "schema": BENCHMARK_SUMMARY_SCHEMA,
            "status": "synthetic_benchmark",
            "note": (
                "Synthetic multi-family fit-to-plant benchmark with unlabeled challenges, "
                "frozen holdout predictions, and negative controls (no real papers named). "
                "Metrics are reported per family without pooling across heterogeneous families."
            ),
            "seed_window": [self.seed_window[0], self.seed_window[1]],
            "allowed_streams": list(PANEL_STREAMS),
            "solver_id": SearchMethod.PROGRAM.value,
            "comparison": self.comparison.to_dict(),
            "total_instances": len(self.instances),
            "seeded_instances": seeded_count,
            "control_instances": control_count,
            "elapsed_seconds": round(self.elapsed_seconds, 4),
            "showcase_file": "fit_to_plant_showcase.json",
            "families": [f.to_dict() for f in self.families],
            "instances": [inst.to_dict() for inst in self.instances],
        }
        if self.attempt_progress is not None:
            out["attempt_progress"] = self.attempt_progress
        return out


# --- Small stdlib-only numerical helpers -------------------------------------------------


def _pearson_abs(xs: Sequence[float], ys: Sequence[float]) -> float:
    n = len(xs)
    if n < 2:
        return 0.0
    mx = math.fsum(xs) / n
    my = math.fsum(ys) / n
    sxx = math.fsum((x - mx) ** 2 for x in xs)
    syy = math.fsum((y - my) ** 2 for y in ys)
    if sxx <= 0.0 or syy <= 0.0:
        return 0.0
    sxy = math.fsum((x - mx) * (y - my) for x, y in zip(xs, ys))
    return abs(sxy) / math.sqrt(sxx * syy)


def _ols_simple(xs: Sequence[float], ys: Sequence[float]) -> tuple[float, float] | None:
    n = len(xs)
    mx = math.fsum(xs) / n
    my = math.fsum(ys) / n
    sxx = math.fsum((x - mx) ** 2 for x in xs)
    if sxx <= 1e-18:
        return None
    sxy = math.fsum((x - mx) * (y - my) for x, y in zip(xs, ys))
    b = sxy / sxx
    a = my - b * mx
    return a, b


def _solve_linear_system(a_mat: list[list[float]], b_vec: list[float]) -> list[float] | None:
    """Gaussian elimination with partial pivoting for small dense systems."""
    k = len(b_vec)
    aug = [row[:] + [b_vec[i]] for i, row in enumerate(a_mat)]
    for col in range(k):
        pivot = max(range(col, k), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot][col]) < 1e-14:
            return None
        if pivot != col:
            aug[col], aug[pivot] = aug[pivot], aug[col]
        piv_val = aug[col][col]
        for j in range(col, k + 1):
            aug[col][j] /= piv_val
        for r in range(k):
            if r != col:
                factor = aug[r][col]
                if factor != 0.0:
                    for j in range(col, k + 1):
                        aug[r][j] -= factor * aug[col][j]
    return [aug[i][k] for i in range(k)]


def _wls_multi(
    columns: Sequence[Sequence[float]],
    ys: Sequence[float],
    weights: Sequence[float],
) -> list[float] | None:
    k = len(columns)
    n = len(ys)
    xtx = [[0.0] * k for _ in range(k)]
    xty = [0.0] * k
    for i in range(k):
        ci = columns[i]
        xty[i] = math.fsum(weights[t] * ci[t] * ys[t] for t in range(n))
        for j in range(i, k):
            cj = columns[j]
            val = math.fsum(weights[t] * ci[t] * cj[t] for t in range(n))
            xtx[i][j] = val
            xtx[j][i] = val
    return _solve_linear_system(xtx, xty)


def _chebyshev_polish(
    columns: Sequence[Sequence[float]],
    y_target: Target,
    beta_init: Sequence[float],
    *,
    max_iters: int = 40,
) -> list[float] | None:
    """Lawson minimax IRLS polish to move an OLS estimate inside every rounding interval."""
    k = len(columns)
    ys = [v.number for v in y_target.values]
    n = len(ys)
    w = [1.0] * n
    b = list(beta_init)
    for _ in range(max_iters):
        preds = [sum(b[j] * columns[j][i] for j in range(k)) for i in range(n)]
        if _matches_all_visible(preds, y_target):
            return b
        errs = [abs(ys[i] - preds[i]) for i in range(n)]
        max_e = max(errs)
        if max_e <= 0.0:
            return b
        for i in range(n):
            w[i] *= max(1e-4, errs[i] / max_e) ** 1.5
        s = math.fsum(w)
        if s <= 0.0 or not math.isfinite(s):
            return None
        w = [x / s for x in w]
        nxt = _wls_multi(columns, ys, w)
        if nxt is None:
            return None
        b = nxt
    preds = [sum(b[j] * columns[j][i] for j in range(k)) for i in range(n)]
    return b if _matches_all_visible(preds, y_target) else None


def _ols_multi(columns: Sequence[Sequence[float]], ys: Sequence[float]) -> list[float] | None:
    k = len(columns)
    n = len(ys)
    xtx = [[0.0] * k for _ in range(k)]
    xty = [0.0] * k
    for i in range(k):
        ci = columns[i]
        xty[i] = math.fsum(ci[t] * ys[t] for t in range(n))
        for j in range(i, k):
            cj = columns[j]
            val = math.fsum(ci[t] * cj[t] for t in range(n))
            xtx[i][j] = val
            xtx[j][i] = val
    return _solve_linear_system(xtx, xty)


def _fmt_num(x: float) -> str:
    if abs(x) < 1e-12:
        x = 0.0
    return repr(round(float(x), 8))


def _matches_all_visible(preds: Sequence[float], target: Target) -> bool:
    return len(preds) == len(target.values) and all(
        matches_target_value(p, v, target.rounding)
        for p, v in zip(preds, target.values)
    )


def _seasonal_basis(n: int) -> tuple[list[float], list[float], list[float], list[float], list[float], list[float]]:
    ones = [1.0] * n
    trend = [(2.0 * i + 1.0 - n) / n for i in range(n)]
    omega1 = 2.0 * math.pi / 12.0
    omega2 = 4.0 * math.pi / 12.0
    s1 = [math.sin(omega1 * i) for i in range(n)]
    c1 = [math.cos(omega1 * i) for i in range(n)]
    s2 = [math.sin(omega2 * i) for i in range(n)]
    c2 = [math.cos(omega2 * i) for i in range(n)]
    return ones, trend, s1, c1, s2, c2


def _build_seasonal_dsl(
    n: int,
    *,
    c0: float,
    c1: float,
    s1: float,
    cos1: float,
    s2: float,
    cos2: float,
    c2_quad: float = 0.0,
    stream: str | None = None,
    seed: int | None = None,
    noise_scale: float = 0.0,
    centered: bool = True,
) -> str:
    """Build a compact ``seed42-program/1`` expression for trend (+ optional quadratic) + 2 harmonics (+ optional noise)."""
    lines = [
        f"idx = arange({n})",
        f"t = (2 * idx + 1 - {n}) / {n}",
    ]
    needs_u = any(abs(v) >= 1e-9 for v in (s1, cos1, s2, cos2))
    if needs_u:
        lines.append("u = 2 * pi * idx / 12")
    terms: list[str] = [_fmt_num(c0)]
    if abs(c1) >= 1e-9:
        terms.append(f"{_fmt_num(c1)} * t")
    if abs(c2_quad) >= 1e-9:
        terms.append(f"{_fmt_num(c2_quad)} * t * t")
    if abs(s1) >= 1e-9:
        terms.append(f"{_fmt_num(s1)} * sin(u)")
    if abs(cos1) >= 1e-9:
        terms.append(f"{_fmt_num(cos1)} * cos(u)")
    if abs(s2) >= 1e-9:
        terms.append(f"{_fmt_num(s2)} * sin(2 * u)")
    if abs(cos2) >= 1e-9:
        terms.append(f"{_fmt_num(cos2)} * cos(2 * u)")
    if stream is not None and seed is not None and abs(noise_scale) >= 1e-9:
        fn = _STREAM_TO_DSL_FN[stream]
        lines.append(f"z = {fn}({seed}, {n})")
        if centered:
            terms.append(f"{_fmt_num(noise_scale)} * (z - mean(z))")
        else:
            terms.append(f"{_fmt_num(noise_scale)} * z")
    lines.append(" + ".join(terms))
    return "\n".join(lines)


def _eval_program_values(program_source: str) -> tuple[float, ...]:
    prog = parse_program(program_source)
    out = run_program(prog)
    return tuple(float(x) for x in out.values)


# --- Honest Baseline Solver (sees ONLY PlantChallenge) -----------------------------------


@dataclass(frozen=True)
class _Candidate:
    source: str
    stream: str
    seed: int


def _compatible_order(xs: Sequence[float], anchors: Sequence[int]) -> bool:
    """A monotone fit must preserve or reverse every strict comparison, even after rounding."""
    if len(anchors) < 2:
        return False
    prev = xs[anchors[0]]
    increasing = prev < xs[anchors[-1]]
    for i in anchors[1:]:
        x = xs[i]
        if (x <= prev if increasing else x >= prev):
            return False
        prev = x
    return True


class BaselineSolver:
    """Unlabeled baseline solver that receives ONLY ``PlantChallenge`` and freezes holdout predictions."""

    def __init__(
        self,
        *,
        method: SearchMethod = SearchMethod.PROGRAM,
        solver_id: str | None = None,
        min_bits_saved: float = 16.0,
    ) -> None:
        self.method = method
        self.solver_id = solver_id or method.value
        self.min_bits_saved = min_bits_saved
        self._draw_cache: dict[tuple[str, int], list[float]] = {}

    def _candidates(self, hint: SearchBudgetHint) -> Iterator[tuple[str, int]]:
        """Cap the distinct (stream, seed) pairs considered across all model shapes."""
        lo, hi = hint.seed_range
        seeds: Sequence[int] = range(lo, hi + 1)
        if self.method is SearchMethod.DICTIONARY_AFFINE:
            seeds = tuple(seed for seed in AFFINE_DICTIONARY if lo <= seed <= hi)
        pairs = ((stream, seed) for stream in hint.allowed_streams for seed in seeds)
        if hint.max_evals is None or hint.max_evals >= len(seeds) * len(hint.allowed_streams):
            return pairs
        return islice(pairs, hint.max_evals)

    def _draws(self, stream: str, seed: int, n: int) -> list[float]:
        key = (stream, seed)
        cached = self._draw_cache.get(key)
        if cached is None or len(cached) < n:
            cached = draws(stream, seed, n)
            self._draw_cache[key] = cached
        return cached if len(cached) == n else cached[:n]

    def _check_repeating(self, challenge: PlantChallenge) -> tuple[str, list[float]] | None:
        vis_vals = challenge.visible_target.values
        n_vis = len(vis_vals)
        n_tot = challenge.total_length
        max_period = min(8, n_vis // 3)
        if max_period < 1:
            return None
        # Only try repetition when visible indices are a contiguous prefix or all indices
        if challenge.visible_indices != tuple(range(n_vis)):
            return None
        for period in range(1, max_period + 1):
            pat = [vis_vals[i].number for i in range(period)]
            if all(
                matches_target_value(
                    pat[i % period], vis_vals[i], challenge.visible_target.rounding
                )
                for i in range(n_vis)
            ):
                reps = (n_tot + period - 1) // period
                pat_lit = ", ".join(_fmt_num(x) for x in pat)
                if reps * period == n_tot:
                    src = f"repeat(literal([{pat_lit}]), {reps})"
                else:
                    src = f"repeat(literal([{pat_lit}]), {reps})[:{n_tot}]"
                full_preds = [pat[i % period] for i in range(n_tot)]
                return src, full_preds
        return None

    def _candidate_pairs(self, a: float, b: float) -> list[tuple[float, float]]:
        cands: list[tuple[float, float]] = []
        seen: set[tuple[float, float]] = set()
        for dec in (1, 2, 3, 4, 6):
            pair = (round(a, dec), round(b, dec))
            if pair not in seen:
                seen.add(pair)
                cands.append(pair)
        raw = (a, b)
        if raw not in seen:
            cands.append(raw)
        return cands

    def _try_affine_match(
        self,
        z_vis: Sequence[float],
        y_vals: Target,
        a_ols: float,
        b_ols: float,
    ) -> tuple[float, float] | None:
        for a, b in self._candidate_pairs(a_ols, b_ols):
            preds = [a + b * z for z in z_vis]
            if _matches_all_visible(preds, y_vals):
                return a, b
        # Intercept midpoint polish on raw OLS
        preds = [a_ols + b_ols * z for z in z_vis]
        res = [v.number - p for v, p in zip(y_vals.values, preds)]
        shift = 0.5 * (min(res) + max(res))
        for a, b in self._candidate_pairs(a_ols + shift, b_ols):
            preds2 = [a + b * z for z in z_vis]
            if _matches_all_visible(preds2, y_vals):
                return a, b
        return None

    def _try_lognormal_match(
        self,
        z_vis: Sequence[float],
        y_vals: Target,
        a_ols: float,
        b_ols: float,
    ) -> tuple[float, float] | None:
        for a, b in self._candidate_pairs(a_ols, b_ols):
            preds = [math.exp(a + b * z) for z in z_vis]
            if _matches_all_visible(preds, y_vals):
                return a, b
        return None

    def _solve_2col(
        self, challenge: PlantChallenge
    ) -> _Candidate | None:
        rows, cols = challenge.total_shape
        vis_set = set(challenge.visible_indices)
        vis_map = {
            idx: val for idx, val in zip(challenge.visible_indices, challenge.visible_target.values)
        }
        if rows == 2:
            n = cols
            layout = "row_major_2xN"
            vis_pairs = [i for i in range(n) if i in vis_set and (n + i) in vis_set]
            if len(vis_pairs) < 6:
                return None
            x_vis_vals = tuple(vis_map[i] for i in vis_pairs)
            y_vis_vals = tuple(vis_map[n + i] for i in vis_pairs)
        elif cols == 2:
            n = rows
            layout = "row_major_Nx2"
            vis_pairs = [i for i in range(n) if (2 * i) in vis_set and (2 * i + 1) in vis_set]
            if len(vis_pairs) < 6:
                return None
            x_vis_vals = tuple(vis_map[2 * i] for i in vis_pairs)
            y_vis_vals = tuple(vis_map[2 * i + 1] for i in vis_pairs)
        else:
            return None

        x_nums = [v.number for v in x_vis_vals]
        y_nums = [v.number for v in y_vis_vals]
        x_target = make_target(
            target_id=f"{challenge.plant_id}.x",
            shape=(len(x_vis_vals),),
            selection="x visible slice",
            precision=challenge.visible_target.precision,
            rounding=challenge.visible_target.rounding,
            values=x_vis_vals,
        )
        y_target = make_target(
            target_id=f"{challenge.plant_id}.y",
            shape=(len(y_vis_vals),),
            selection="y visible slice",
            precision=challenge.visible_target.precision,
            rounding=challenge.visible_target.rounding,
            values=y_vis_vals,
        )

        for stream, seed in self._candidates(challenge.budget_hint):
            ctor, method = _STREAM_TO_STATEFUL_CTOR[stream]
            z_all = self._draws(stream, seed, 2 * n)
            z1 = z_all[:n]
            z1_vis = [z1[i] for i in vis_pairs]
            if _pearson_abs(x_nums, z1_vis) < 0.98:
                continue
            fit_x = _ols_simple(z1_vis, x_nums)
            if fit_x is None:
                continue
            matched_x = self._try_affine_match(z1_vis, x_target, fit_x[0], fit_x[1])
            if matched_x is None:
                continue
            ax, bx = matched_x
            x_full = [ax + bx * z for z in z1]
            x_hat_vis = [x_full[i] for i in vis_pairs]
            z2 = z_all[n : 2 * n]
            z2_vis = [z2[i] for i in vis_pairs]
            beta_y = _ols_multi([[1.0] * len(vis_pairs), x_hat_vis, z2_vis], y_nums)
            if beta_y is None:
                continue

            matched_y: tuple[float, float, float] | None = None
            for dec in (1, 2, 3, 4, 6, None):
                c0, c1, sig = (
                    (beta_y[0], beta_y[1], beta_y[2])
                    if dec is None
                    else (round(beta_y[0], dec), round(beta_y[1], dec), round(beta_y[2], dec))
                )
                y_pred_vis = [c0 + c1 * xh + sig * zv for xh, zv in zip(x_hat_vis, z2_vis)]
                if _matches_all_visible(y_pred_vis, y_target):
                    matched_y = (c0, c1, sig)
                    break
            if matched_y is None:
                continue
            c0, c1, sig = matched_y
            combine = "rows" if layout == "row_major_2xN" else "columns"
            src = (
                f"s = {ctor}({seed})\n"
                f"x = {_fmt_num(ax)} + {_fmt_num(bx)} * s.{method}({n})\n"
                f"y = {_fmt_num(c0)} + {_fmt_num(c1)} * x + {_fmt_num(sig)} * s.{method}({n})\n"
                f"{combine}(x, y)"
            )
            return _Candidate(src, stream, seed)
        return None

    def _solve_clipped(
        self, xs: Sequence[float], ys: Sequence[float], expression: str
    ) -> str | None:
        """Fit on interior points and test both inferred saturation bounds on visible data."""
        lo, hi = min(ys), max(ys)
        interior = [(x, y) for x, y in zip(xs, ys) if lo < y < hi]
        if len(interior) < 3:
            return None
        fit = _ols_simple(*zip(*interior))
        if fit is None:
            return None
        # Prefer small integer coefficients when the data are coarse.
        for a, b in [(round(fit[0]), round(fit[1])), *self._candidate_pairs(*fit)]:
            if all(min(hi, max(lo, round(a + b * x))) == y for x, y in zip(xs, ys)):
                affine = f"{_fmt_num(a)} + {_fmt_num(b)} * {expression}"
                return f"clip(round({affine}), {int(lo)}, {int(hi)})"
        return None

    def _views(
        self, stream: str, seed: int, n: int, *, monotone: bool
    ) -> Iterator[tuple[list[float], str]]:
        """Candidate draw sequences. Sorting and filtering precede the holdout mask."""
        fn = _STREAM_TO_DSL_FN[stream]
        expr = f"{fn}({seed}, {n})"
        extended = self.method is SearchMethod.PROGRAM
        normal = STREAMS[stream].family == "normal"
        size = min(MAX_VECTOR_LEN, (6 if normal else 3) * n) if extended else n
        raw = self._draws(stream, seed, size)
        direct = raw[:n]
        yield direct, expr
        if not extended:
            return
        if monotone:
            yield sorted(direct), f"sort({expr})"
        if normal:
            yield [abs(x) for x in direct], f"abs({expr})"
            positive = list(islice((x for x in raw if x > 0), n))
            if len(positive) == n:
                yield positive, f"filter_gt({fn}({seed}, {size}), 0, {n})"
        for step in (2, 3):
            if step * n <= size:
                yield raw[:step * n:step], f"{fn}({seed}, {step * n})[::{step}]"

    def _solve_1d_direct(self, challenge: PlantChallenge) -> _Candidate | None:
        target = challenge.visible_target
        ys = [v.number for v in target.values]
        # One representative per distinct displayed value avoids ordering ties.
        positions = {y: i for i, y in enumerate(ys)}
        anchors = [positions[y] for y in sorted(positions)]
        monotone = ys == sorted(ys) or ys == sorted(ys, reverse=True)
        extended = self.method is SearchMethod.PROGRAM
        coarse = extended and all(y.is_integer() for y in ys)
        logs = [math.log(y) for y in ys] if extended and min(ys) > 0 else []
        for stream, seed in self._candidates(challenge.budget_hint):
            views = self._views(stream, seed, challenge.total_length, monotone=monotone)
            for i, (full, expr) in enumerate(views):
                xs = [full[j] for j in challenge.visible_indices]
                if not _compatible_order(xs, anchors):
                    continue
                # Only the direct view gets additional nonlinear families.
                if i == 0 and coarse:
                    clipped = self._solve_clipped(xs, ys, expr)
                    if clipped is not None:
                        return _Candidate(clipped, stream, seed)
                if _pearson_abs(ys, xs) > 0.98:
                    fit = _ols_simple(xs, ys)
                    matched = None if fit is None else self._try_affine_match(xs, target, *fit)
                    if matched is not None:
                        a, b = matched
                        return _Candidate(f"{_fmt_num(a)} + {_fmt_num(b)} * {expr}", stream, seed)
                if i == 0 and logs and _pearson_abs(logs, xs) > 0.98:
                    fit = _ols_simple(xs, logs)
                    matched = None if fit is None else self._try_lognormal_match(xs, target, *fit)
                    if matched is not None:
                        a, b = matched
                        src = f"exp({_fmt_num(a)} + {_fmt_num(b)} * {expr})"
                        return _Candidate(src, stream, seed)
        return None

    def _solve_1d_seasonal(
        self, challenge: PlantChallenge
    ) -> _Candidate | None:
        n = challenge.total_length
        vis_idx = challenge.visible_indices
        if len(vis_idx) < 24:
            return None
        y_target = challenge.visible_target
        y_vis = [v.number for v in y_target.values]

        ones, trend, s1, c1, s2, c2 = _seasonal_basis(n)
        quad = [x * x for x in trend]
        for use_quad in (False, True):
            basis_full = (
                (ones, trend, quad, s1, c1, s2, c2)
                if use_quad
                else (ones, trend, s1, c1, s2, c2)
            )
            k_det = len(basis_full)
            basis_vis = [[col[i] for i in vis_idx] for col in basis_full]
            beta_det = _ols_multi(basis_vis, y_vis)
            if beta_det is None:
                continue
            det_vis = [
                sum(beta_det[k] * basis_vis[k][t] for k in range(k_det))
                for t in range(len(vis_idx))
            ]
            res_vis = [y - d for y, d in zip(y_vis, det_vis)]
            if max(abs(r) for r in res_vis) < 1e-9:
                continue

            # Pearson correlation is invariant under centering.
            scored: list[tuple[float, str, int]] = []
            for stream, seed in self._candidates(challenge.budget_hint):
                z_full = self._draws(stream, seed, n)
                corr = _pearson_abs(res_vis, [z_full[i] for i in vis_idx])
                scored.append((corr, stream, seed))

            scored.sort(key=lambda item: item[0], reverse=True)
            for corr_val, stream, seed in scored[:12]:
                if corr_val < 0.75:
                    break
                z_full = self._draws(stream, seed, n)
                z_mean = math.fsum(z_full) / n
                noise_full = [z - z_mean for z in z_full]
                noise_vis = [noise_full[i] for i in vis_idx]

                full_cols = basis_vis + [noise_vis]
                beta_full = _ols_multi(full_cols, y_vis)
                if beta_full is None:
                    continue

                variants: list[list[float]] = []
                if not use_quad and abs(beta_full[3]) < 0.05 and abs(beta_full[5]) < 0.05:
                    red_cols = [basis_vis[0], basis_vis[1], basis_vis[2], basis_vis[4], noise_vis]
                    beta_red = _ols_multi(red_cols, y_vis)
                    if beta_red is not None:
                        variants.append(
                            [beta_red[0], beta_red[1], beta_red[2], 0.0, beta_red[3], 0.0, beta_red[4]]
                        )
                variants.append(beta_full)
                # If OLS lands just outside rounding intervals on long series, polish via Lawson IRLS.
                polished = _chebyshev_polish(full_cols, y_target, beta_full)
                if polished is not None:
                    variants.append(polished)

                for beta in variants:
                    for dec in (2, 3, 4, 6, None):
                        b = beta if dec is None else [round(v, dec) for v in beta]
                        pred_vis = [
                            sum(b[k] * basis_full[k][i] for k in range(k_det))
                            + b[k_det] * noise_full[i]
                            for i in vis_idx
                        ]
                        if not _matches_all_visible(pred_vis, y_target):
                            r_diff = [v.number - p for v, p in zip(y_target.values, pred_vis)]
                            shift = 0.5 * (min(r_diff) + max(r_diff))
                            b_shifted = list(b)
                            b_shifted[0] = (
                                round(b[0] + shift, dec) if dec is not None else b[0] + shift
                            )
                            pred_vis = [
                                sum(b_shifted[k] * basis_full[k][i] for k in range(k_det))
                                + b_shifted[k_det] * noise_full[i]
                                for i in vis_idx
                            ]
                            if not _matches_all_visible(pred_vis, y_target):
                                continue
                            b = b_shifted

                        if use_quad:
                            src = _build_seasonal_dsl(
                                n,
                                c0=b[0],
                                c1=b[1],
                                c2_quad=b[2],
                                s1=b[3],
                                cos1=b[4],
                                s2=b[5],
                                cos2=b[6],
                                stream=stream,
                                seed=seed,
                                noise_scale=b[7],
                                centered=True,
                            )
                        else:
                            src = _build_seasonal_dsl(
                                n,
                                c0=b[0],
                                c1=b[1],
                                s1=b[2],
                                cos1=b[3],
                                s2=b[4],
                                cos2=b[5],
                                stream=stream,
                                seed=seed,
                                noise_scale=b[6],
                                centered=True,
                            )
                        return _Candidate(src, stream, seed)
        return None

    def _fallback_predictions(self, challenge: PlantChallenge) -> list[float]:
        y_vis = [v.number for v in challenge.visible_target.values]
        mean_val = math.fsum(y_vis) / len(y_vis)
        return [mean_val] * challenge.total_length

    def solve(self, challenge: PlantChallenge) -> SolverSubmission:
        """Solve a single unlabeled ``PlantChallenge`` and freeze any withheld predictions."""
        t0 = time.perf_counter()

        claimed_seeded = False
        program_source: str | None = None
        guessed_stream: str | None = None
        guessed_seed: int | None = None
        full_preds: list[float] | None = None

        extended = self.method is SearchMethod.PROGRAM
        rep = self._check_repeating(challenge) if extended else None
        if rep is not None:
            program_source, full_preds = rep
        else:
            found: _Candidate | None = None
            if extended and len(challenge.total_shape) == 2:
                found = self._solve_2col(challenge)
            elif len(challenge.total_shape) == 1:
                found = self._solve_1d_direct(challenge)
                if found is None and extended:
                    found = self._solve_1d_seasonal(challenge)

            if found is not None:
                # Evaluate the serialized program afresh. Its output is the sole
                # source of predictions, including cells withheld from the fit.
                try:
                    prog = parse_program(found.source)
                    vals = run_program(prog).values
                    program_bits = len(encode_program(prog)) * 8
                except ProgramError:
                    vals = ()
                    program_bits = 0
                if len(vals) == challenge.total_length:
                    visible = [vals[i] for i in challenge.visible_indices]
                    target = challenge.visible_target
                    bits_saved = compute_baseline_bits(target) - program_bits
                    if bits_saved >= self.min_bits_saved and _matches_all_visible(visible, target):
                        claimed_seeded = True
                        program_source = found.source
                        guessed_stream = found.stream
                        guessed_seed = found.seed
                        full_preds = list(vals)

        if full_preds is None:
            full_preds = self._fallback_predictions(challenge)

        frozen: FrozenPrediction | None = None
        if challenge.withheld_indices:
            withheld_preds = [full_preds[i] for i in challenge.withheld_indices]
            frozen = freeze_prediction(
                target_id=challenge.plant_id,
                target_version=challenge.visible_target.version,
                withheld_indices=challenge.withheld_indices,
                predictions=withheld_preds,
                solver_id=self.solver_id,
                program_source=program_source,
            )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return SolverSubmission(
            plant_id=challenge.plant_id,
            claimed_seeded=claimed_seeded,
            program_source=program_source,
            guessed_stream=guessed_stream,
            guessed_seed=guessed_seed,
            frozen_prediction=frozen,
            full_predictions=tuple(full_preds),
            elapsed_ms=elapsed_ms,
        )


# --- Synthetic multi-family panel builder ------------------------------------------------


def build_synthetic_seasonal_source(
    *,
    target_id: str = "synthetic-seasonal-source",
    n: int = 96,
    c0: float = 340.0,
    c1: float = 4.8,
    s1: float = 2.85,
    s2: float = -0.70,
) -> tuple[Target, str]:
    """Create a purely synthetic seasonal target with non-seeded residuals + its partial fit DSL."""
    omega1 = 2.0 * math.pi / 12.0
    omega2 = 4.0 * math.pi / 12.0
    raw_vals: list[float] = []
    for i in range(n):
        t = (2.0 * i + 1.0 - n) / n
        base = c0 + c1 * t + s1 * math.sin(omega1 * i) + s2 * math.sin(omega2 * i)
        # Deterministic non-seeded residual (no PRNG stream; tests fit-to-plant isolation)
        obs_residual = (
            0.42 * math.cos(0.73 * i + 0.6)
            + 0.27 * math.sin(1.91 * i - 0.2)
            - 0.18 * math.cos(3.17 * i + 0.9)
        )
        raw_vals.append(base + obs_residual)

    precision = Precision(PrecisionKind.FIXED_DECIMALS, 2)
    rounding = RoundingRule.HALF_EVEN
    values = round_series(raw_vals, precision, rounding)
    target = make_target(
        target_id=target_id,
        version=1,
        source=TargetSource(
            kind=SourceKind.SYNTHETIC,
            citation="Synthetic seasonal test series (non-seeded residuals)",
            locator=f"indices 0..{n - 1}",
        ),
        shape=(n,),
        selection="all 96 synthetic monthly points",
        precision=precision,
        rounding=rounding,
        values=values,
    )
    fit_program = (
        f"idx = arange({n})\n"
        f"u = 2 * pi * idx / 12\n"
        f"{c0} + {c1} * ((2 * idx + 1 - {n}) / {n}) + {s1} * sin(u) + {s2} * sin(2 * u)"
    )
    return target, fit_program


class _VectorFamily(str, Enum):
    PLAIN = "plain_normal"
    FOLDED = "folded_normal"
    LOGNORMAL = "lognormal"
    NUMPY = "numpy_normal"
    UNIFORM = "r_uniform"
    FILTERED = "filtered_normal"
    SORTED = "sorted_normal"
    CLIPPED = "clipped_integer"
    STRIDED = "strided_normal"

    @property
    def stream(self) -> str:
        if self is _VectorFamily.NUMPY:
            return "numpy_legacy:standard_normal"
        if self is _VectorFamily.UNIFORM:
            return "r_mt:runif"
        return "r_mt:rnorm"

    def source(self, i: int, seed: int, n: int) -> str:
        fn = _STREAM_TO_DSL_FN[self.stream]
        draw = f"{fn}({seed}, {n})"
        if self is _VectorFamily.CLIPPED:
            a, b = ((5, 4), (4, 5), (6, 3), (5, 5))[i % 4]
            return f"clip(round({a} + {b} * {draw}), 0, 10)"
        if self is _VectorFamily.LOGNORMAL:
            a, b = ((1.2, 0.4), (2.0, 0.35), (0.8, 0.5), (1.5, 0.25))[i % 4]
            return f"exp({a} + {b} * {draw})"
        a, b = ((100.0, 15.0), (50.0, 8.5), (-12.5, 4.2), (200.0, 25.0))[i % 4]
        if self is _VectorFamily.FOLDED:
            draw = f"abs({draw})"
        elif self is _VectorFamily.FILTERED:
            draw = f"filter_gt({fn}({seed}, {6 * n}), 0, {n})"
        elif self is _VectorFamily.SORTED:
            draw = f"sort({draw})"
        elif self is _VectorFamily.STRIDED:
            stride = 2 + i % 2
            draw = f"{fn}({seed}, {n * stride})[::{stride}]"
        return f"{a} + {b} * {draw}"


def build_synthetic_panel(
    *,
    seed_window: tuple[int, int] = DEFAULT_SEED_WINDOW,
    instances_per_family: int = 4,
    os_entropy_fn: Callable[[], float] | None = None,
) -> list[tuple[PlantChallenge, PlantKey]]:
    """Build unlabeled challenges with common search hints and independently assigned IDs.

    The default window alternates familiar seeds with less common ones above 256.
    Smaller custom windows wrap the same offsets into the requested range.
    """
    if instances_per_family < 1:
        raise ValueError("instances_per_family must be >= 1")
    lo, hi = seed_window
    hint = SearchBudgetHint(allowed_streams=PANEL_STREAMS, seed_range=seed_window)
    precision = Precision(PrecisionKind.FIXED_DECIMALS, 2)
    rounding = RoundingRule.HALF_EVEN
    panel: list[tuple[PlantChallenge, PlantKey]] = []
    # Reproducible, opaque labels independent of the stream/seed draw schedule.
    labels = random.Random(7319)

    def next_id() -> str:
        return f"plant-{labels.getrandbits(64):016x}"

    def pick_seed(slot: int, i: int) -> int:
        common = (42, 123, 1, 7, 10, 100, 5, 3, 9, 2, 4)
        if i % 2 == 0:
            seed = common[(slot + i // 2) % len(common)]
        else:
            seed = 257 + (19 * slot + 13 * i) % 256
        return lo + (seed - 1) % (hi - lo + 1)

    for slot, family in enumerate(_VectorFamily):
        integers = family is _VectorFamily.CLIPPED
        # A coarse scale needs a longer visible sequence to pay for the program.
        n, visible = (96, 72) if integers else (24, 20)
        for i in range(instances_per_family):
            seed = pick_seed(slot, i)
            spec = PlantSpec(
                plant_id=next_id(),
                family=family.value,
                total_shape=(n,),
                precision=Precision(PrecisionKind.FIXED_DECIMALS, 0) if integers else precision,
                rounding=rounding,
                withheld_indices=tuple(range(visible, n)),
                budget_hint=hint,
            )
            panel.append(make_plant_from_program(
                spec, family.source(i, seed, n), stream=family.stream, hidden_seed=seed,
            ))

    # Plant fresh noise on a deterministic seasonal fit.
    seasonal_params = [
        (340.0, 4.8, 2.85, -0.70, 0.51),
        (210.0, 6.2, 3.40, -0.95, 0.65),
        (120.0, -3.5, 1.90, 0.55, 0.40),
        (500.0, 8.0, 4.10, -1.10, 0.75),
    ]
    for i in range(instances_per_family):
        c0, c1, s1, s2, sigma = seasonal_params[i % len(seasonal_params)]
        seed = pick_seed(len(_VectorFamily), i)
        pid = next_id()
        source_target, fit_prog = build_synthetic_seasonal_source(
            target_id=f"synthetic-seasonal-src-{i + 1}",
            n=96,
            c0=c0,
            c1=c1,
            s1=s1,
            s2=s2,
        )
        panel.append(
            make_plant_from_fit(
                source_target,
                fit_prog,
                stream="r_mt:rnorm",
                hidden_seed=seed,
                noise_scale=sigma,
                withheld_indices=tuple(range(72, 96)),
                plant_id=pid,
                centered=True,
                family="trend_plus_seeded_noise",
                budget_hint=hint,
            )
        )

    # correlated_joint_2col (y = f(x) + noise sharing one stream, with withheld suffix!)
    joint_params = [
        (10.0, 3.0, 5.0, 1.5, 2.0),
        (50.0, 8.0, -4.0, 0.8, 3.5),
        (0.0, 2.5, 12.0, -1.2, 1.8),
        (25.0, 5.0, 2.0, 2.0, 4.0),
    ]
    for i in range(instances_per_family):
        ax, bx, c0, c1, sigma = joint_params[i % len(joint_params)]
        seed = pick_seed(len(_VectorFamily) + 1, i)
        pid = next_id()
        n_rows = 24
        # Last 6 rows (12 cells) withheld in row-major (24, 2) layout
        withheld = tuple(range(36, 48))
        spec = PlantSpec(
            plant_id=pid,
            family="correlated_joint_2col",
            total_shape=(n_rows, 2),
            precision=precision,
            rounding=rounding,
            withheld_indices=withheld,
            budget_hint=hint,
        )
        src = (
            f"s = r_stream({seed})\n"
            f"x = {ax} + {bx} * s.rnorm({n_rows})\n"
            f"y = {c0} + {c1} * x + {sigma} * s.rnorm({n_rows})\n"
            f"columns(x, y)"
        )
        panel.append(
            make_plant_from_program(spec, src, stream="r_mt:rnorm", hidden_seed=seed)
        )

    # control_os_random (negative control: cryptographic OS entropy, no PRNG seed)
    for i in range(instances_per_family):
        pid = next_id()
        panel.append(
            make_control_plant(
                plant_id=pid,
                kind=ControlKind.OS_RANDOM_NORMAL,
                total_shape=(24,),
                precision=precision,
                rounding=rounding,
                withheld_indices=(20, 21, 22, 23),
                loc=100.0 + 10.0 * i,
                scale=15.0,
                budget_hint=hint,
                family="control_os_random",
                entropy_fn=os_entropy_fn,
            )
        )

    # Match the length and holdout of the seasonal plants with a smooth null.
    for i in range(instances_per_family):
        panel.append(
            make_control_plant(
                plant_id=next_id(),
                kind=ControlKind.AR1,
                total_shape=(96,),
                precision=precision,
                rounding=rounding,
                withheld_indices=tuple(range(72, 96)),
                loc=100.0 + 10.0 * i,
                scale=4.0,
                budget_hint=hint,
                entropy_fn=os_entropy_fn,
            )
        )

    # control_repeating (negative control: short repeating pattern, beats literal without PRNG)
    patterns = [
        (12.34, 56.78),
        (10.00, 20.50, 30.25),
        (5.50, 11.00, 16.50, 22.00),
        (99.10, 42.20),
    ]
    for i in range(instances_per_family):
        pid = next_id()
        panel.append(
            make_control_plant(
                plant_id=pid,
                kind=ControlKind.REPEATING,
                total_shape=(24,),
                precision=precision,
                rounding=rounding,
                withheld_indices=(20, 21, 22, 23),
                pattern=patterns[i % len(patterns)],
                budget_hint=hint,
                family="control_repeating",
            )
        )

    return panel


# --- Grading & per-family aggregation ----------------------------------------------------


def evaluate_submission(
    challenge: PlantChallenge,
    key: PlantKey,
    submission: SolverSubmission,
) -> InstanceResult:
    """Grade a frozen solver submission against the private ``PlantKey``."""
    if key.challenge_digest != challenge.challenge_digest:
        raise ValueError("PlantKey does not match PlantChallenge digest")
    if submission.plant_id != challenge.plant_id:
        raise FreezeIntegrityError("submission is for a different challenge")
    predictions = submission.full_predictions
    if predictions is not None and len(predictions) != challenge.total_length:
        raise FreezeIntegrityError("prediction count does not match the challenge")

    holdout: HoldoutReport | None = None
    if key.withheld_indices:
        if submission.frozen_prediction is None:
            raise ValueError(
                f"submission for {challenge.plant_id} missing frozen_prediction for withheld indices"
            )
        holdout = grade_holdout(
            submission.frozen_prediction,
            key.full_target,
            key.withheld_indices,
            key.derived_indices,
        )
        frozen = submission.frozen_prediction
        if frozen.program_source != submission.program_source:
            raise FreezeIntegrityError("submitted program differs from the frozen program")
        if predictions is not None and any(
            predictions[i] != value for i, value in zip(frozen.withheld_indices, frozen.predictions)
        ):
            raise FreezeIntegrityError("submitted predictions differ from the frozen holdout")

    evaluation: EvaluationScore | None = None
    if submission.program_source is not None:
        evaluation = score_program(
            submission.program_source,
            key.full_target,
            holdout=holdout,
        )
    elif submission.full_predictions is not None:
        baseline = compute_baseline_bits(key.full_target)
        evaluation = score_predictions(
            submission.full_predictions,
            key.full_target,
            program_bits=baseline,
            patch_bits=0.0,
            baseline_bits=baseline,
            holdout=holdout,
        )

    visible_exact = 0
    if submission.full_predictions is not None:
        visible_exact = sum(
            1
            for i in challenge.visible_indices
            if matches_target_value(
                submission.full_predictions[i],
                key.full_target.values[i],
                key.full_target.rounding,
            )
        )

    withheld_exact = holdout.overall.exact if holdout is not None else 0
    withheld_total = holdout.overall.total if holdout is not None else 0
    direct_exact = holdout.direct.exact if holdout is not None else 0
    direct_total = holdout.direct.total if holdout is not None else 0
    derived_exact = (
        holdout.derived.exact if (holdout is not None and holdout.derived is not None) else 0
    )
    derived_total = (
        holdout.derived.total if (holdout is not None and holdout.derived is not None) else 0
    )

    bits_saved = evaluation.mdl.bits_saved if evaluation is not None else 0.0
    nmse = evaluation.loss.normalized_mse if evaluation is not None else None

    false_positive = bool(key.is_control and submission.claimed_seeded)
    recovered_exact = bool(
        (not key.is_control)
        and submission.claimed_seeded
        and evaluation is not None
        and evaluation.replay.is_exact
        and withheld_exact == withheld_total
        and evaluation.mdl.bits_saved > 0.0
    )
    seed_recovered = bool(
        (not key.is_control)
        and submission.claimed_seeded
        and key.hidden_seed is not None
        and submission.guessed_seed == key.hidden_seed
        and submission.guessed_stream == key.stream
    )

    return InstanceResult(
        plant_id=challenge.plant_id,
        family=key.family,
        is_control=key.is_control,
        total_shape=challenge.total_shape,
        n_visible=challenge.n_visible,
        n_withheld=challenge.n_withheld,
        claimed_seeded=submission.claimed_seeded,
        recovered_exact=recovered_exact,
        seed_recovered=seed_recovered,
        false_positive=false_positive,
        visible_exact=visible_exact,
        withheld_exact=withheld_exact,
        withheld_total=withheld_total,
        direct_exact=direct_exact,
        direct_total=direct_total,
        derived_exact=derived_exact,
        derived_total=derived_total,
        bits_saved=bits_saved,
        normalized_mse=nmse,
        elapsed_ms=submission.elapsed_ms,
        evaluation=evaluation,
        holdout=holdout,
    )


def summarize_by_family(results: Sequence[InstanceResult]) -> tuple[FamilyMetrics, ...]:
    """Aggregate metrics strictly per family (preserving family order, never pooling)."""
    grouped: dict[str, list[InstanceResult]] = {}
    for res in results:
        grouped.setdefault(res.family, []).append(res)

    metrics: list[FamilyMetrics] = []
    for family, items in grouped.items():
        n = len(items)
        is_control = items[0].is_control
        recovered = sum(1 for r in items if r.recovered_exact)
        seed_rec = sum(1 for r in items if r.seed_recovered)
        w_tot = sum(r.withheld_total for r in items)
        w_exact = sum(r.withheld_exact for r in items)
        fps = sum(1 for r in items if r.false_positive)
        mean_bits = math.fsum(r.bits_saved for r in items) / n
        nmses = [r.normalized_mse for r in items if r.normalized_mse is not None]
        mean_nmse = (math.fsum(nmses) / len(nmses)) if nmses else None
        mean_ms = math.fsum(r.elapsed_ms for r in items) / n

        metrics.append(
            FamilyMetrics(
                family=family,
                is_control=is_control,
                instances=n,
                recovered_exact=recovered,
                recovery_rate=(0.0 if is_control else recovered / n),
                seed_recovered=seed_rec,
                withheld_total_cells=w_tot,
                withheld_exact_cells=w_exact,
                withheld_exact_rate=(w_exact / w_tot if w_tot > 0 else None),
                false_positives=fps,
                false_positive_rate=(fps / n if is_control else None),
                mean_bits_saved=mean_bits,
                mean_normalized_mse=mean_nmse,
                mean_elapsed_ms=mean_ms,
            )
        )
    return tuple(metrics)


# --- Synthetic seasonal attempt-progress artifact ----------------------------------------


def build_seasonal_attempt_progress(
    *,
    hidden_seed: int = 137,
    seed_window: tuple[int, int] = DEFAULT_SEED_WINDOW,
) -> dict[str, Any]:
    """Generate attempt-progress histories for a synthetic seasonal target vs its noisy plant."""
    return _seasonal_artifacts(hidden_seed, seed_window, 72).history


@dataclass(frozen=True)
class _SeasonalArtifacts:
    history: dict[str, Any]
    showcase: dict[str, Any]


def build_fit_to_plant_showcase(
    *,
    hidden_seed: int = 137,
    seed_window: tuple[int, int] = DEFAULT_SEED_WINDOW,
    withheld_start: int = 72,
) -> dict[str, Any]:
    """Build full plotted-series showcase data for unresolved seasonal series vs noisy plant.

    All deterministic fits are estimated strictly on ``0..withheld_start - 1`` (visible slice),
    and the noisy plant's seeded program is recovered honestly from ``PlantChallenge`` alone.
    Final-stage predictions on ``withheld_start..n - 1`` are frozen via SHA-256 and graded
    via ``seed42.score.grade_holdout``.
    """
    return _seasonal_artifacts(hidden_seed, seed_window, withheld_start).showcase


def _seasonal_artifacts(
    hidden_seed: int, seed_window: tuple[int, int], withheld_start: int
) -> _SeasonalArtifacts:
    """Both views come from the same fitted programs and the same holdout freeze."""
    n = 96
    if not 4 <= withheld_start < n:
        raise ValueError("seasonal fits require at least four visible points and one withheld")
    vis_indices = tuple(range(withheld_start))
    withheld_indices = tuple(range(withheld_start, n))
    source_target, fit_program = build_synthetic_seasonal_source(
        target_id="synthetic-seasonal-series",
        n=n,
        c0=340.0,
        c1=4.8,
        s1=2.85,
        s2=-0.70,
    )
    challenge, key = make_plant_from_fit(
        source_target,
        fit_program,
        stream="r_mt:rnorm",
        hidden_seed=hidden_seed,
        noise_scale=0.51,
        withheld_indices=withheld_indices,
        plant_id="synthetic-seasonal-plant",
        centered=True,
        family="trend_plus_seeded_noise",
        budget_hint=SearchBudgetHint(allowed_streams=("r_mt:rnorm",), seed_range=seed_window),
    )

    def _build_series_block(
        target: Target,
        *,
        title: str,
        subtitle: str,
        is_seeded_plant: bool,
        recovered_source: str | None,
        frozen_override: FrozenPrediction | None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        log = AttemptLog(target)
        ys_vis = [target.values[i].number for i in vis_indices]
        ones, trend, s1, _c1, s2, _c2 = _seasonal_basis(n)
        ones_v = [ones[i] for i in vis_indices]
        trend_v = [trend[i] for i in vis_indices]
        s1_v = [s1[i] for i in vis_indices]
        s2_v = [s2[i] for i in vis_indices]

        mean_y = round(math.fsum(ys_vis) / len(ys_vis), 2)
        src1 = f"repeat(literal([{mean_y}]), {n})"

        b_lin = _ols_multi([ones_v, trend_v], ys_vis)
        assert b_lin is not None
        src2 = _build_seasonal_dsl(
            n, c0=round(b_lin[0], 2), c1=round(b_lin[1], 2), s1=0.0, cos1=0.0, s2=0.0, cos2=0.0
        )

        b_h1 = _ols_multi([ones_v, trend_v, s1_v], ys_vis)
        assert b_h1 is not None
        src3 = _build_seasonal_dsl(
            n,
            c0=round(b_h1[0], 2),
            c1=round(b_h1[1], 2),
            s1=round(b_h1[2], 2),
            cos1=0.0,
            s2=0.0,
            cos2=0.0,
        )

        b_h2 = _ols_multi([ones_v, trend_v, s1_v, s2_v], ys_vis)
        assert b_h2 is not None
        src4 = _build_seasonal_dsl(
            n,
            c0=round(b_h2[0], 2),
            c1=round(b_h2[1], 2),
            s1=round(b_h2[2], 2),
            cos1=0.0,
            s2=round(b_h2[3], 2),
            cos2=0.0,
        )

        stage_defs: list[tuple[str, str, str]] = [
            ("constant_mean", "1. Constant mean", src1),
            ("linear_trend", "2. Linear trend", src2),
            ("trend_plus_1_harmonic", "3. Trend + 1st harmonic", src3),
            ("trend_plus_2_harmonics", "4. Trend + 2 harmonics", src4),
        ]
        if recovered_source is not None:
            stage_defs.append(
                ("recovered_seeded_noise", "5. Trend + 2 harmonics + seeded noise", recovered_source)
            )

        stages_out: list[dict[str, Any]] = []
        last_src = stage_defs[-1][2]
        last_preds = _eval_program_values(last_src)
        frozen = frozen_override or freeze_prediction(
            target_id=target.id,
            target_version=target.version,
            withheld_indices=withheld_indices,
            predictions=[last_preds[i] for i in withheld_indices],
            solver_id=SearchMethod.PROGRAM.value,
            program_source=last_src,
        )
        holdout = grade_holdout(frozen, target, withheld_indices)
        for idx_stage, (stage_key, label, src) in enumerate(stage_defs, start=1):
            preds = _eval_program_values(src)
            # Honest unpatched replay + true lossless two-part MDL from score_program
            sc = score_program(src, target)
            log.append(
                sc,
                stage=stage_key,
                solver_id=SearchMethod.PROGRAM.value,
                program_source=src,
                predictions=preds,
            )
            exact_vis = sum(
                1
                for i in vis_indices
                if matches_target_value(preds[i], target.values[i], target.rounding)
            )
            exact_wh = sum(
                1
                for i in withheld_indices
                if matches_target_value(preds[i], target.values[i], target.rounding)
            )
            res_code = sc.residual_code
            two_part_bits = sc.two_part_mdl_bits
            assert res_code is not None and two_part_bits is not None
            stages_out.append(
                {
                    "attempt_index": idx_stage,
                    "stage": stage_key,
                    "label": label,
                    "program_source": src,
                    "predicted_values": [round(p, 4) for p in preds],
                    "residuals": [round(r, 4) for r in sc.loss.residuals],
                    "exact_visible": exact_vis,
                    "exact_withheld": exact_wh,
                    "exact_total": exact_vis + exact_wh,
                    "rmse": round(sc.loss.rmse, 6),
                    "normalized_mse": (
                        round(sc.loss.normalized_mse, 6)
                        if sc.loss.normalized_mse is not None
                        else None
                    ),
                    "program_bits": sc.mdl.program_bits,
                    "patch_bits": sc.mdl.patch_bits,
                    "total_bits": sc.mdl.total_bits,
                    "baseline_bits": sc.mdl.baseline_bits,
                    "bits_saved": sc.mdl.bits_saved,
                    "residual_family": res_code.family.value,
                    "residual_bits": round(res_code.total_bits, 2),
                    "two_part_mdl_bits": round(two_part_bits, 2),
                    "two_part_bits_saved": round(sc.mdl.baseline_bits - two_part_bits, 2),
                    "replay_kind": sc.replay.replay_kind.value,
                }
            )

        dash = log.export_dashboard_json(include_residuals=True)
        block = {
            "title": title,
            "subtitle": subtitle,
            "is_seeded_plant": is_seeded_plant,
            "target": {
                "id": target.id,
                "version": target.version,
                "digest": target.digest,
                "shape": list(target.shape),
                "length": n,
                "rounding": target.rounding.value,
                "precision": target.precision.to_dict(),
            },
            "indices": list(range(n)),
            "target_values": [v.number for v in target.values],
            "withheld_start": withheld_start,
            "withheld_indices": list(withheld_indices),
            "baseline_bits": dash["baseline_bits"],
            "stages": stages_out,
            "loss_frontier": dash["loss_frontier"],
            "mdl_frontier": dash["mdl_frontier"],
            "two_part_mdl_frontier": dash["two_part_mdl_frontier"],
            "holdout": holdout.to_dict(),
        }
        return block, dash

    solver = BaselineSolver()
    sub = solver.solve(challenge)
    unresolved_block, unresolved_log = _build_series_block(
        source_target,
        title="Unresolved Seasonal Series",
        subtitle="Synthetic trend + 2 harmonics with non-seeded residuals (no PRNG stream).",
        is_seeded_plant=False,
        recovered_source=None,
        frozen_override=None,
    )
    noisy_block, noisy_log = _build_series_block(
        key.full_target,
        title="Noisy Seeded Plant",
        subtitle="Same deterministic backbone + fresh hidden-seed R normal noise (centered).",
        is_seeded_plant=True,
        recovered_source=sub.program_source if sub.claimed_seeded else None,
        frozen_override=sub.frozen_prediction if sub.claimed_seeded else None,
    )
    # Keep the original generator separate from the solver's fit in the public example.
    noisy_block["generating_program"] = key.program_source
    noisy_block["generating_seed"] = hidden_seed
    noisy_block["seed_window"] = list(seed_window)
    description = (
        f"Synthetic {n}-point seasonal series compared with a noisy seeded plant. "
        f"All fits use only the first {withheld_start} values. Predictions for the last "
        f"{len(withheld_indices)} values are frozen with SHA-256 before grading."
    )
    history = {
        "schema": ATTEMPT_HISTORY_SCHEMA,
        "description": description,
        "unresolved_source": unresolved_log,
        "noisy_plant": noisy_log,
        "noisy_plant_holdout": noisy_block["holdout"],
    }
    showcase = {
        "schema": FIT_TO_PLANT_SHOWCASE_SCHEMA,
        "description": description,
        "withheld_start": withheld_start,
        "withheld_indices": list(withheld_indices),
        "holdout_comparison": {
            "unresolved_source": unresolved_block["holdout"]["overall"],
            "noisy_plant": noisy_block["holdout"]["overall"],
        },
        "unresolved_source": unresolved_block,
        "noisy_plant": noisy_block,
    }
    return _SeasonalArtifacts(history=history, showcase=showcase)


def fit_monthly_curve(visible: Sequence[float], *, total_months: int) -> str:
    """Fit the Mauna Loa example's quadratic trend and two cycles to a prefix only."""
    if not 24 <= len(visible) <= total_months:
        raise ValueError("A seasonal fit needs at least two years of monthly readings")
    ones, trend, s1, c1, s2, c2 = _seasonal_basis(total_months)
    columns = (ones, trend, [x * x for x in trend], s1, c1, s2, c2)
    beta = _ols_multi([col[:len(visible)] for col in columns], visible)
    if beta is None:
        raise ValueError("Cannot fit the monthly trend and both seasonal cycles")
    return _build_seasonal_dsl(
        total_months,
        c0=round(beta[0], 4),
        c1=round(beta[1], 4),
        c2_quad=round(beta[2], 4),
        s1=round(beta[3], 4),
        cos1=round(beta[4], 4),
        s2=round(beta[5], 4),
        cos2=round(beta[6], 4),
    )


def build_empirical_mauna_loa_showcase(
    *,
    target_path: str | Path | None = None,
    hidden_seed: int = 271,
    seed_window: tuple[int, int] = DEFAULT_SEED_WINDOW,
    withheld_start: int = 396,
) -> dict[str, Any]:
    """Run the exact same blind DGP + seed-search procedure on real Mauna Loa CO2 vs. a seeded Fit-to-Plant twin.

    Neither series is labelled for the solver: both are wrapped as identical ``PlantChallenge``
    instances exposing only ``0..withheld_start - 1`` (1959-01 to 1991-12) while holding out
    ``withheld_start..467`` (1992-01 to 1997-12).
    """
    from .plant import compute_challenge_digest
    from .target import load_target

    root = Path(__file__).resolve().parent.parent
    resolved_path = Path(target_path) if target_path is not None else (root / MAUNA_LOA_TARGET_RELPATH)
    real_target = load_target(resolved_path)
    n = len(real_target.values)
    if not 24 <= withheld_start < n:
        raise ValueError("empirical showcase requires at least 24 visible points and one withheld")
    vis_indices = tuple(range(withheld_start))
    withheld_indices = tuple(range(withheld_start, n))

    # Fit the deterministic structural backbone strictly on the visible slice of real Mauna Loa CO2.
    ones, trend, s1, c1, _, _ = _seasonal_basis(n)
    quad = [x * x for x in trend]
    vis_y = [real_target.values[i].number for i in vis_indices]
    backbone_dsl = fit_monthly_curve(vis_y, total_months=n)
    backbone_preds = _eval_program_values(backbone_dsl)
    emp_res = [vis_y[i] - backbone_preds[i] for i in range(withheld_start)]
    emp_sd = round(math.sqrt(math.fsum(r * r for r in emp_res) / len(emp_res)), 2)

    # Wrap real Mauna Loa CO2 as an UNLABELED challenge (solver does not know it is real physical data).
    real_visible_target = make_target(
        target_id=f"{real_target.id}.visible",
        shape=(len(vis_indices),),
        selection=f"visible slice 0..{withheld_start - 1}",
        precision=real_target.precision,
        rounding=real_target.rounding,
        values=tuple(real_target.values[i] for i in vis_indices),
    )
    budget = SearchBudgetHint(allowed_streams=PANEL_STREAMS, seed_range=seed_window)
    real_challenge = PlantChallenge(
        plant_id=real_target.id,
        visible_target=real_visible_target,
        total_shape=real_target.shape,
        visible_indices=vis_indices,
        withheld_indices=withheld_indices,
        derived_indices=(),
        grammar_version="seed42-program/1",
        budget_hint=budget,
        challenge_digest=compute_challenge_digest(
            plant_id=real_target.id,
            visible_target=real_visible_target,
            total_shape=real_target.shape,
            visible_indices=vis_indices,
            withheld_indices=withheld_indices,
            derived_indices=(),
            grammar_version="seed42-program/1",
            budget_hint=budget,
        ),
    )

    # Build a Fit-to-Plant seeded twin from the exact same real backbone + fresh hidden-seed noise.
    plant_challenge, plant_key = make_plant_from_fit(
        real_target,
        backbone_dsl,
        stream="r_mt:rnorm",
        hidden_seed=hidden_seed,
        noise_scale=emp_sd,
        withheld_indices=withheld_indices,
        plant_id="mauna-loa-fit-to-plant-twin",
        centered=True,
        family="trend_plus_seeded_noise",
        budget_hint=budget,
    )

    # Run the EXACT SAME blind solver on both unlabeled challenges.
    solver = BaselineSolver()
    real_sub = solver.solve(real_challenge)
    plant_sub = solver.solve(plant_challenge)

    def _build_empirical_block(
        target: Target,
        sub: SolverSubmission,
        *,
        title: str,
        subtitle: str,
        is_seeded_plant: bool,
    ) -> dict[str, Any]:
        log = AttemptLog(target)
        ys_vis = [target.values[i].number for i in vis_indices]
        ones_v = [ones[i] for i in vis_indices]
        trend_v = [trend[i] for i in vis_indices]
        quad_v = [quad[i] for i in vis_indices]
        s1_v = [s1[i] for i in vis_indices]
        c1_v = [c1[i] for i in vis_indices]
        mean_y = round(math.fsum(ys_vis) / len(ys_vis), 2)
        src1 = f"repeat(literal([{mean_y}]), {n})"

        bl = _ols_multi([ones_v, trend_v], ys_vis)
        assert bl is not None
        src2 = _build_seasonal_dsl(
            n, c0=round(bl[0], 4), c1=round(bl[1], 4), s1=0.0, cos1=0.0, s2=0.0, cos2=0.0
        )

        bq = _ols_multi([ones_v, trend_v, quad_v], ys_vis)
        assert bq is not None
        src3 = _build_seasonal_dsl(
            n,
            c0=round(bq[0], 4),
            c1=round(bq[1], 4),
            c2_quad=round(bq[2], 4),
            s1=0.0,
            cos1=0.0,
            s2=0.0,
            cos2=0.0,
        )

        bq1 = _ols_multi([ones_v, trend_v, quad_v, s1_v, c1_v], ys_vis)
        assert bq1 is not None
        src4 = _build_seasonal_dsl(
            n,
            c0=round(bq1[0], 4),
            c1=round(bq1[1], 4),
            c2_quad=round(bq1[2], 4),
            s1=round(bq1[3], 4),
            cos1=round(bq1[4], 4),
            s2=0.0,
            cos2=0.0,
        )

        src5 = fit_monthly_curve(ys_vis, total_months=n)

        stage_defs: list[tuple[str, str, str]] = [
            ("constant_mean", "1. Constant mean", src1),
            ("linear_trend", "2. Linear trend", src2),
            ("quadratic_trend", "3. Quadratic trend", src3),
            ("quad_plus_1_harmonic", "4. Quad + 1st harmonic", src4),
            ("quad_plus_2_harmonics", "5. Quad + 2 harmonics", src5),
        ]
        if sub.claimed_seeded and sub.program_source is not None:
            stage_defs.append(
                ("recovered_seeded_noise", "6. Quad + 2 harmonics + seeded noise", sub.program_source)
            )

        last_src = stage_defs[-1][2]
        last_preds = _eval_program_values(last_src)
        frozen = (
            sub.frozen_prediction
            if sub.claimed_seeded and sub.frozen_prediction is not None
            else freeze_prediction(
                target_id=target.id,
                target_version=target.version,
                withheld_indices=withheld_indices,
                predictions=[last_preds[i] for i in withheld_indices],
                solver_id=SearchMethod.PROGRAM.value,
                program_source=last_src,
            )
        )
        holdout = grade_holdout(frozen, target, withheld_indices)

        stages_out: list[dict[str, Any]] = []
        for idx_stage, (stage_key, label, src) in enumerate(stage_defs, start=1):
            preds = _eval_program_values(src)
            sc = score_program(src, target)
            log.append(
                sc,
                stage=stage_key,
                solver_id=SearchMethod.PROGRAM.value,
                program_source=src,
                predictions=preds,
            )
            exact_vis = sum(
                1
                for i in vis_indices
                if matches_target_value(preds[i], target.values[i], target.rounding)
            )
            exact_wh = sum(
                1
                for i in withheld_indices
                if matches_target_value(preds[i], target.values[i], target.rounding)
            )
            res_code = sc.residual_code
            two_part_bits = sc.two_part_mdl_bits
            assert res_code is not None and two_part_bits is not None
            stages_out.append(
                {
                    "attempt_index": idx_stage,
                    "stage": stage_key,
                    "label": label,
                    "program_source": src,
                    "predicted_values": [round(p, 4) for p in preds],
                    "residuals": [round(r, 4) for r in sc.loss.residuals],
                    "exact_visible": exact_vis,
                    "exact_withheld": exact_wh,
                    "exact_total": exact_vis + exact_wh,
                    "rmse": round(sc.loss.rmse, 6),
                    "normalized_mse": (
                        round(sc.loss.normalized_mse, 6)
                        if sc.loss.normalized_mse is not None
                        else None
                    ),
                    "program_bits": sc.mdl.program_bits,
                    "patch_bits": sc.mdl.patch_bits,
                    "total_bits": sc.mdl.total_bits,
                    "baseline_bits": sc.mdl.baseline_bits,
                    "bits_saved": sc.mdl.bits_saved,
                    "residual_family": res_code.family.value,
                    "residual_bits": round(res_code.total_bits, 2),
                    "two_part_mdl_bits": round(two_part_bits, 2),
                    "two_part_bits_saved": round(sc.mdl.baseline_bits - two_part_bits, 2),
                    "replay_kind": sc.replay.replay_kind.value,
                }
            )

        dash = log.export_dashboard_json(include_residuals=True)
        return {
            "title": title,
            "subtitle": subtitle,
            "is_seeded_plant": is_seeded_plant,
            "blind_solver_claimed_seeded": sub.claimed_seeded,
            "blind_solver_stream": sub.guessed_stream,
            "blind_solver_seed": sub.guessed_seed,
            "target": {
                "id": target.id,
                "version": target.version,
                "digest": target.digest,
                "shape": list(target.shape),
                "length": n,
                "rounding": target.rounding.value,
                "precision": target.precision.to_dict(),
                "citation": target.source.citation,
                "locator": target.source.locator,
            },
            "indices": list(range(n)),
            "target_values": [v.number for v in target.values],
            "withheld_start": withheld_start,
            "withheld_indices": list(withheld_indices),
            "baseline_bits": dash["baseline_bits"],
            "stages": stages_out,
            "loss_frontier": dash["loss_frontier"],
            "mdl_frontier": dash["mdl_frontier"],
            "two_part_mdl_frontier": dash["two_part_mdl_frontier"],
            "holdout": holdout.to_dict(),
        }

    real_block = _build_empirical_block(
        real_target,
        real_sub,
        title="Real Mauna Loa CO2 (1959-1997)",
        subtitle="Keeling & Whorf / NOAA monthly measurements (R datasets::co2). Blind solver given no label.",
        is_seeded_plant=False,
    )
    plant_block = _build_empirical_block(
        plant_key.full_target,
        plant_sub,
        title="Mauna Loa Fit-to-Plant Seeded Twin",
        subtitle=f"Same blind quad+2-harmonic backbone + fresh hidden-seed R normal noise (sd={emp_sd:.2f} ppm).",
        is_seeded_plant=True,
    )
    # Only the completed demonstration includes the answer. The solver sees the visible data.
    plant_block["generating_program"] = plant_key.program_source
    plant_block["generating_seed"] = hidden_seed
    plant_block["seed_window"] = list(seed_window)

    return {
        "schema": EMPIRICAL_SHOWCASE_SCHEMA,
        "description": (
            "Blind DGP and seed-search comparison on 468 real monthly Mauna Loa CO2 observations "
            "(1959-1997, R datasets::co2) versus a Fit-to-Plant seeded twin built from its own blind "
            "quadratic + 2-harmonic fit. Both series expose only 1959-1991 (months 0-395) to the "
            "unlabeled solver; 1992-1997 (months 396-467, spanning the post-Pinatubo CO2 growth dip) "
            "are frozen via SHA-256 before grading."
        ),
        "withheld_start": withheld_start,
        "withheld_indices": list(withheld_indices),
        "empirical_residual_sd": emp_sd,
        "exhaustive_r_sweep": {
            "tool": "tools/rseed_scan",
            "seeds_tested": 4294967296,
            "prefix_length": 30,
            "rnorm_hits": 0,
            "runif_hits": 0,
            "rnorm_max_consistent_prefix": 13,
            "runif_max_consistent_prefix": 13,
            "rnorm_survival": [
                {"m": 3, "observed": 1431712713, "expected": 1431655765.3},
                {"m": 6, "observed": 11931878, "expected": 11930464.7},
                {"m": 9, "observed": 23787, "expected": 23671.6},
                {"m": 12, "observed": 13, "expected": 17.93},
                {"m": 13, "observed": 1, "expected": 1.38},
                {"m": 14, "observed": 0, "expected": 0.099},
            ],
        },
        "holdout_comparison": {
            "real_empirical": real_block["holdout"]["overall"],
            "seeded_twin": plant_block["holdout"]["overall"],
        },
        "real_empirical": real_block,
        "seeded_twin": plant_block,
    }


# --- Benchmark runner & artifact writer --------------------------------------------------


def run_benchmark(
    *,
    seed_window: tuple[int, int] = DEFAULT_SEED_WINDOW,
    instances_per_family: int = 4,
    include_attempt_progress: bool = True,
    os_entropy_fn: Callable[[], float] | None = None,
) -> BenchmarkReport:
    """Run the full multi-family synthetic Fit-to-Plant benchmark end-to-end."""
    t0 = time.perf_counter()
    panel = build_synthetic_panel(
        seed_window=seed_window,
        instances_per_family=instances_per_family,
        os_entropy_fn=os_entropy_fn,
    )
    solver = BaselineSolver()
    affine = BaselineSolver(method=SearchMethod.DICTIONARY_AFFINE)
    # Freeze both submissions for every challenge before consulting any answer key.
    paired = [(solver.solve(c), affine.solve(c)) for c, _ in panel]
    results = tuple(
        evaluate_submission(c, k, trial) for (c, k), (trial, _) in zip(panel, paired)
    )
    comparisons = tuple(
        evaluate_submission(c, k, trial) for (c, k), (_, trial) in zip(panel, paired)
    )
    lo, hi = seed_window
    comparison = AffineComparison(
        seeds=tuple(seed for seed in AFFINE_DICTIONARY if lo <= seed <= hi),
        families=summarize_by_family(comparisons),
        instances=comparisons,
    )
    families = summarize_by_family(results)
    attempt_progress = (
        build_seasonal_attempt_progress(seed_window=seed_window)
        if include_attempt_progress
        else None
    )
    elapsed = time.perf_counter() - t0
    return BenchmarkReport(
        seed_window=seed_window,
        families=families,
        instances=results,
        comparison=comparison,
        elapsed_seconds=elapsed,
        attempt_progress=attempt_progress,
    )


def write_synthetic_artifacts(
    output_dir: str | Path = Path("benchmarks/synthetic"),
    *,
    seed_window: tuple[int, int] = DEFAULT_SEED_WINDOW,
    instances_per_family: int = 4,
) -> tuple[BenchmarkReport, Path, Path, Path]:
    """Run the synthetic benchmark and emit ``summary.json``, ``attempt_history.json``, and ``fit_to_plant_showcase.json``."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    report = run_benchmark(
        seed_window=seed_window,
        instances_per_family=instances_per_family,
        include_attempt_progress=True,
    )
    summary_path = out / "summary.json"
    summary_path.write_text(
        json.dumps(report.to_dict(), indent=2, sort_keys=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    history_path = out / "attempt_history.json"
    if report.attempt_progress is not None:
        history_path.write_text(
            json.dumps(report.attempt_progress, indent=2, sort_keys=False, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    showcase = build_fit_to_plant_showcase(seed_window=seed_window)
    showcase_path = out / "fit_to_plant_showcase.json"
    showcase_path.write_text(
        json.dumps(showcase, indent=2, sort_keys=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return report, summary_path, history_path, showcase_path


def main() -> int:
    report, summary_path, history_path, showcase_path = write_synthetic_artifacts()
    print(
        f"Benchmark completed in {report.elapsed_seconds:.2f}s -> "
        f"{summary_path}, {history_path}, {showcase_path}"
    )
    for fm, baseline in zip(report.families, report.comparison.families):
        if fm.is_control:
            print(
                f"  {fm.family:<26} control  fp={fm.false_positives}/{fm.instances}  "
                f"dictionary_fp={baseline.false_positives}/{baseline.instances}"
            )
        else:
            w_str = (
                f"{fm.withheld_exact_cells}/{fm.withheld_total_cells}"
                if fm.withheld_total_cells > 0
                else "n/a"
            )
            print(
                f"  {fm.family:<26} rec={fm.recovered_exact}/{fm.instances}  "
                f"withheld={w_str}  dictionary_rec={baseline.recovered_exact}/{baseline.instances}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
