"""Continuous multi-metric evaluation: Replay, Loss, exact MDL, and Frozen Holdout.

Separates four distinct questions for any candidate prediction or program on a pinned Target:

1. Replay (`ReplayReport`): how many printed values match before and after patches,
   distinguishing exact numerical replay, patched lossless reconstruction, partial fits,
   order-only agreement, and non-matches.
2. Loss (`LossReport`): continuous error on the target's printed grid, including RMSE,
   max absolute error, residuals, and normalized MSE (`sum((y - y_hat)^2) / sum((y - rounded_mean)^2)`),
   returning `None` cleanly for constant (zero-variance) targets.
3. MDL (`MdlReport`): description length accounting (`total_bits = program_bits + patch_bits`)
   relative to a pinned baseline encoding (`bits_saved`, `compression_ratio`).
4. Frozen holdout (`FrozenPrediction`, `HoldoutReport`, `grade_holdout`): cryptographically
   commits a prediction vector for withheld indices via canonical SHA-256 before reveal,
   rejects tampered or target-mismatched freezes, and scores direct observations separately
   from derived/calculated cells.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
from collections import Counter
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, ROUND_HALF_EVEN, ROUND_HALF_UP, localcontext
from enum import Enum
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from .program import (
    MAX_PATCHES,
    MAX_VECTOR_LEN,
    Program,
    ProgramError,
    baseline_bits as program_baseline_bits,
    encode_patches,
    mdl_breakdown as program_mdl_breakdown,
    normalize_patches,
    parse_program,
    run_program,
)
from .target import PrecisionKind, RoundingRule, Target
from .witness import Value

FROZEN_PREDICTION_SCHEMA = "seed42-frozen-prediction/1"
_RELATIVE_SLACK = 1e-9  # matches seed42.verify._RELATIVE_SLACK for RoundingRule.INTERVAL
_SQRT2 = math.sqrt(2.0)
_RESIDUAL_TAIL_WEIGHT = 1.0 / 1024.0  # small universal heavy-tail mix so no outlier gives inf bits
_RESIDUAL_SCALE_COUNT = 256  # 8-bit uniform log2 scale grid: 2^((j - 16) / 4) for j in 0..255
_RESIDUAL_SCALE_GRID = tuple(2.0 ** ((j - 16) / 4.0) for j in range(_RESIDUAL_SCALE_COUNT))
_RESIDUAL_EXACT_HEADER_BITS = 1.0  # mode bit = 0 (exact zero residuals)
_RESIDUAL_NOISY_HEADER_BITS = 10.0  # mode bit (1) + family bit (1) + scale grid index (8)


class ScoreError(ValueError):
    """Raised when scoring inputs, indices, or serialized score records are invalid."""


class FreezeIntegrityError(ScoreError):
    """Raised when a frozen prediction fails digest verification or target/index binding."""


class ReplayKind(str, Enum):
    """Classification of how a candidate reproduces a pinned target."""

    EXACT = "exact"  # every printed value matched numerically before any patches
    PATCHED = "patched"  # lossless after patches (exact_before_patches < total == exact_after_patches)
    PARTIAL = "partial"  # some printed values matched numerically, not lossless
    ORDER_ONLY = "order_only"  # relative ordering matched (ties/reversal allowed); values not replayed
    NONE = "none"  # neither numerical nor rank-order agreement


@dataclass(frozen=True)
class ReplayReport:
    exact_before_patches: int
    exact_after_patches: int
    total: int
    patch_indices: tuple[int, ...]
    replay_kind: ReplayKind

    @property
    def exact_rate_before_patches(self) -> float:
        return self.exact_before_patches / self.total if self.total > 0 else 0.0

    @property
    def exact_rate_after_patches(self) -> float:
        return self.exact_after_patches / self.total if self.total > 0 else 0.0

    @property
    def is_exact(self) -> bool:
        return self.replay_kind is ReplayKind.EXACT

    @property
    def is_lossless(self) -> bool:
        return self.total > 0 and self.exact_after_patches == self.total

    def to_dict(self) -> dict[str, Any]:
        return {
            "exact_before_patches": self.exact_before_patches,
            "exact_after_patches": self.exact_after_patches,
            "total": self.total,
            "patch_indices": list(self.patch_indices),
            "replay_kind": self.replay_kind.value,
        }


@dataclass(frozen=True)
class LossReport:
    rmse: float
    normalized_mse: float | None  # None when target variance around rounded_mean is 0
    max_abs_error: float
    residuals: tuple[float, ...]  # y_i - y_hat_i on the target's printed grid

    def to_dict(self) -> dict[str, Any]:
        return {
            "rmse": self.rmse,
            "normalized_mse": self.normalized_mse,
            "max_abs_error": self.max_abs_error,
            "residuals": list(self.residuals),
        }


class ResidualFamily(str, Enum):
    """Kraft-valid discrete residual coding family on a target's printed decimal grid."""

    EXACT = "exact"  # all quantized residuals are zero (1-bit mode flag, 0 data bits)
    GAUSSIAN = "gaussian"  # discrete Gaussian bin PMF mixed with a universal heavy tail
    LAPLACE = "laplace"  # discrete Laplace bin PMF mixed with a universal heavy tail


@dataclass(frozen=True)
class ResidualCodeReport:
    """Two-part Kraft-valid code length for quantized residuals on the target grid.

    Every `(family, scale_steps)` header maps to an exact probability mass function over
    the integer residual grid Z^n summing to 1, so `sum_{k in Z^n} 2^(-total_bits(k)) <= 1`.
    """

    family: ResidualFamily
    scale_steps: float | None  # quantized scale in target rounding steps, None for EXACT
    header_bits: float
    data_bits: float
    total_bits: float
    bits_per_value: float
    n: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "family": self.family.value,
            "scale_steps": self.scale_steps,
            "header_bits": self.header_bits,
            "data_bits": self.data_bits,
            "total_bits": self.total_bits,
            "bits_per_value": self.bits_per_value,
            "n": self.n,
        }


@dataclass(frozen=True)
class MdlReport:
    program_bits: float
    patch_bits: float
    total_bits: float
    baseline_bits: float
    bits_saved: float
    compression_ratio: float  # total_bits / baseline_bits (< 1.0 means compressed)

    def to_dict(self) -> dict[str, Any]:
        return {
            "program_bits": self.program_bits,
            "patch_bits": self.patch_bits,
            "total_bits": self.total_bits,
            "baseline_bits": self.baseline_bits,
            "bits_saved": self.bits_saved,
            "compression_ratio": self.compression_ratio,
        }


@dataclass(frozen=True)
class FrozenPrediction:
    """Immutable, SHA-256-committed prediction vector for withheld target indices."""

    target_id: str
    target_version: int
    withheld_indices: tuple[int, ...]
    predictions: tuple[float, ...]
    freeze_digest: str
    solver_id: str = ""
    created_at: str = ""
    program_source: str | None = None
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": FROZEN_PREDICTION_SCHEMA,
            "target_id": self.target_id,
            "target_version": self.target_version,
            "withheld_indices": list(self.withheld_indices),
            "predictions": list(self.predictions),
            "freeze_digest": self.freeze_digest,
            "solver_id": self.solver_id,
            "created_at": self.created_at,
            "program_source": self.program_source,
            "notes": self.notes,
        }


@dataclass(frozen=True)
class HoldoutSliceMetrics:
    """Holdout accuracy and loss metrics for a slice of withheld indices."""

    indices: tuple[int, ...]
    exact: int
    total: int
    exact_rate: float
    rmse: float
    normalized_mse: float | None
    max_abs_error: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "indices": list(self.indices),
            "exact": self.exact,
            "total": self.total,
            "exact_rate": self.exact_rate,
            "rmse": self.rmse,
            "normalized_mse": self.normalized_mse,
            "max_abs_error": self.max_abs_error,
        }


@dataclass(frozen=True)
class HoldoutReport:
    """Frozen holdout grading report splitting direct observations from derived cells."""

    freeze_digest: str
    target_id: str
    target_version: int
    target_digest: str
    direct: HoldoutSliceMetrics
    derived: HoldoutSliceMetrics | None
    overall: HoldoutSliceMetrics

    def to_dict(self) -> dict[str, Any]:
        return {
            "freeze_digest": self.freeze_digest,
            "target_id": self.target_id,
            "target_version": self.target_version,
            "target_digest": self.target_digest,
            "direct": self.direct.to_dict(),
            "derived": self.derived.to_dict() if self.derived is not None else None,
            "overall": self.overall.to_dict(),
        }


@dataclass(frozen=True)
class EvaluationScore:
    """Combined multi-metric evaluation record for one candidate on a pinned target."""

    target_id: str
    target_version: int
    target_digest: str
    replay: ReplayReport
    loss: LossReport
    mdl: MdlReport
    holdout: HoldoutReport | None = None
    residual_code: ResidualCodeReport | None = None

    @property
    def two_part_mdl_bits(self) -> float | None:
        """Program bits plus Kraft-valid quantized residual code bits, when available."""
        if self.residual_code is None:
            return None
        return self.mdl.program_bits + self.residual_code.total_bits

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "target_id": self.target_id,
            "target_version": self.target_version,
            "target_digest": self.target_digest,
            "replay": self.replay.to_dict(),
            "loss": self.loss.to_dict(),
            "mdl": self.mdl.to_dict(),
            "holdout": self.holdout.to_dict() if self.holdout is not None else None,
        }
        if self.residual_code is not None:
            out["residual_code"] = self.residual_code.to_dict()
        return out


def _normalize_float(x: Any, where: str) -> float:
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        raise ScoreError(f"{where}: expected a finite number")
    val = float(x)
    if not math.isfinite(val):
        raise ScoreError(f"{where}: value must be finite")
    return 0.0 if val == 0.0 else val


def _quantize_decimal(value: float, exponent: int, mode: str) -> Decimal:
    quantum = Decimal(1).scaleb(exponent)
    dec = Decimal.from_float(value)
    try:
        return dec.quantize(quantum, rounding=mode)
    except InvalidOperation:
        with localcontext() as ctx:
            ctx.prec = max(64, abs(exponent) + 340)
            return dec.quantize(quantum, rounding=mode)


def matches_target_value(predicted: float, value: Value, rounding: RoundingRule) -> bool:
    """Return True if `predicted` matches `value` under `rounding` (matching `seed42.verify`)."""
    if not math.isfinite(predicted):
        return False
    if rounding is RoundingRule.INTERVAL:
        slack = value.half_width * (1.0 + _RELATIVE_SLACK) + abs(value.number) * 1e-12
        return abs(predicted - value.number) <= slack
    if abs(predicted - value.number) > max(value.half_width * 2.0, 1.0):
        return False
    mode = ROUND_HALF_EVEN if rounding is RoundingRule.HALF_EVEN else ROUND_HALF_UP
    rounded = _quantize_decimal(predicted, value.exponent, mode)
    return rounded == value.decimal


def quantize_on_grid(predicted: float, exponent: int, rounding: RoundingRule) -> Decimal:
    """Round from just a prediction and the grid. Decoders never receive a target value."""
    if rounding is RoundingRule.INTERVAL:
        raise ScoreError("an interval does not specify a unique rounding rule")
    mode = ROUND_HALF_EVEN if rounding is RoundingRule.HALF_EVEN else ROUND_HALF_UP
    return _quantize_decimal(_normalize_float(predicted, "predicted"), exponent, mode)


def quantize_for_target(predicted: float, value: Value, rounding: RoundingRule) -> Decimal:
    """Quantize a finite prediction onto the printed grid of `value` under `rounding`."""
    if rounding is RoundingRule.INTERVAL:
        pred = _normalize_float(predicted, "predicted")
        if matches_target_value(pred, value, RoundingRule.INTERVAL):
            return value.decimal
        return _quantize_decimal(pred, value.exponent, ROUND_HALF_EVEN)
    return quantize_on_grid(predicted, value.exponent, rounding)


def _rounded_mean_decimal(
    values: Sequence[Value],
    rounding: RoundingRule,
    fixed_decimals: int | None = None,
) -> Decimal:
    mean_val = math.fsum(v.number for v in values) / len(values)
    exp = -fixed_decimals if fixed_decimals is not None else min(v.exponent for v in values)
    mode = ROUND_HALF_UP if rounding is RoundingRule.HALF_UP else ROUND_HALF_EVEN
    return _quantize_decimal(mean_val, exp, mode)


def _matches_order(values: Sequence[Value], predicted: Sequence[float]) -> bool:
    """True if `predicted` preserves the strict relative ordering of distinct target values."""
    groups: dict[float, list[int]] = {}
    for i, value in enumerate(values):
        groups.setdefault(value.number, []).append(i)
    if len(groups) < 2:
        return False
    ordered = [groups[key] for key in sorted(groups)]
    for direction in (+1, -1):
        ok = True
        for lower, upper in zip(ordered, ordered[1:]):
            top = max(direction * predicted[i] for i in lower)
            bottom = min(direction * predicted[i] for i in upper)
            if not (top < bottom):
                ok = False
                break
        if ok:
            return True
    return False


def compute_replay(
    predictions: Sequence[float],
    target: Target,
    *,
    patches: Mapping[int, float] | None = None,
    check_order: bool = True,
    order_only: bool = False,
) -> ReplayReport:
    """Compute replay counts before/after patches and classify `ReplayKind`."""
    total = len(target.values)
    if len(predictions) != total:
        raise ScoreError(f"predictions length ({len(predictions)}) must match target length ({total})")
    norm_preds = [_normalize_float(p, f"predictions[{i}]") for i, p in enumerate(predictions)]

    patch_map: dict[int, float] = {}
    if patches is not None:
        for raw_idx, raw_val in patches.items():
            if isinstance(raw_idx, bool) or not isinstance(raw_idx, int):
                raise ScoreError(f"patch index must be an integer, got {type(raw_idx).__name__}")
            if not 0 <= raw_idx < total:
                raise ScoreError(f"patch index {raw_idx} out of range [0, {total})")
            patch_map[raw_idx] = _normalize_float(raw_val, f"patches[{raw_idx}]")
    patch_indices = tuple(sorted(patch_map))

    if order_only:
        kind = ReplayKind.ORDER_ONLY if _matches_order(target.values, norm_preds) else ReplayKind.NONE
        return ReplayReport(
            exact_before_patches=0,
            exact_after_patches=0,
            total=total,
            patch_indices=patch_indices,
            replay_kind=kind,
        )

    exact_before = sum(
        1
        for pred, val in zip(norm_preds, target.values)
        if matches_target_value(pred, val, target.rounding)
    )

    if patch_map:
        after_preds = list(norm_preds)
        for idx, pval in patch_map.items():
            after_preds[idx] = pval
        exact_after = sum(
            1
            for pred, val in zip(after_preds, target.values)
            if matches_target_value(pred, val, target.rounding)
        )
    else:
        exact_after = exact_before

    if exact_before == total:
        kind = ReplayKind.EXACT
    elif exact_after == total:
        kind = ReplayKind.PATCHED
    elif exact_before > 0 or exact_after > 0:
        kind = ReplayKind.PARTIAL
    elif check_order and _matches_order(target.values, norm_preds):
        kind = ReplayKind.ORDER_ONLY
    else:
        kind = ReplayKind.NONE

    return ReplayReport(
        exact_before_patches=exact_before,
        exact_after_patches=exact_after,
        total=total,
        patch_indices=patch_indices,
        replay_kind=kind,
    )


def compute_loss(
    predictions: Sequence[float],
    target: Target,
    *,
    quantize: bool = True,
) -> LossReport:
    """Compute RMSE, normalized MSE, max absolute error, and residuals on `target`."""
    total = len(target.values)
    if len(predictions) != total:
        raise ScoreError(f"predictions length ({len(predictions)}) must match target length ({total})")
    norm_preds = [_normalize_float(p, f"predictions[{i}]") for i, p in enumerate(predictions)]
    fixed_decimals = (
        target.precision.decimals
        if target.precision.kind is PrecisionKind.FIXED_DECIMALS
        else None
    )
    return _compute_loss_for_values(
        norm_preds,
        target.values,
        rounding=target.rounding,
        fixed_decimals=fixed_decimals,
        quantize=quantize,
    )


def _compute_loss_for_values(
    predictions: Sequence[float],
    values: Sequence[Value],
    *,
    rounding: RoundingRule,
    fixed_decimals: int | None,
    quantize: bool = True,
) -> LossReport:
    n = len(values)
    if n == 0:
        raise ScoreError("cannot compute loss on an empty sequence")
    residuals: list[float] = []
    for pred, val in zip(predictions, values):
        if quantize:
            y_hat = quantize_for_target(pred, val, rounding)
            res = float(val.decimal - y_hat)
        else:
            res = val.number - pred
        residuals.append(0.0 if res == 0.0 else res)

    sse = math.fsum(r * r for r in residuals)
    rmse = math.sqrt(sse / n)
    max_abs = max(abs(r) for r in residuals)

    rounded_mean = _rounded_mean_decimal(values, rounding, fixed_decimals=fixed_decimals)
    denom = math.fsum(float(v.decimal - rounded_mean) ** 2 for v in values)
    normalized_mse: float | None = None if denom == 0.0 else sse / denom

    return LossReport(
        rmse=rmse,
        normalized_mse=normalized_mse,
        max_abs_error=max_abs,
        residuals=tuple(residuals),
    )


def grid_residual_step(pred: float, val: Value, rounding: RoundingRule) -> int:
    """Exact signed integer residual `(y - y_hat) / 10^exponent` on `val`'s printed grid."""
    if matches_target_value(pred, val, rounding):
        return 0
    y_hat = quantize_for_target(pred, val, rounding)
    with localcontext() as ctx:
        ctx.prec = max(64, abs(val.exponent) + 340)
        scaled = (val.decimal - y_hat).scaleb(-val.exponent)
        return int(scaled.to_integral_value())


def residual_pmf(k: int, family: ResidualFamily, scale_steps: float) -> float:
    """Exact Kraft-valid discrete probability mass P(K = k) over Z for a noisy residual family."""
    if isinstance(k, bool) or not isinstance(k, int):
        raise ScoreError("residual grid step k must be an integer")
    if family is ResidualFamily.EXACT:
        return 1.0 if k == 0 else 0.0
    scale = _normalize_float(scale_steps, "scale_steps")
    if scale <= 0.0:
        raise ScoreError("scale_steps must be positive")

    m = abs(k)
    if m == 0:
        p_tail = 0.5
    elif m > 10**150:
        p_tail = 0.0
    else:
        mf = float(m)
        p_tail = 0.5 / ((1.0 + mf) * (2.0 + mf))

    if family is ResidualFamily.GAUSSIAN:
        if m == 0:
            p_core = math.erf(0.5 / (scale * _SQRT2))
        else:
            inv = 1.0 / (scale * _SQRT2)
            u_lo = (m - 0.5) * inv
            u_hi = (m + 0.5) * inv
            if u_hi <= 1.0:
                p_core = 0.5 * (math.erf(u_hi) - math.erf(u_lo))
            else:
                p_core = 0.5 * (math.erfc(u_lo) - math.erfc(u_hi))
    elif family is ResidualFamily.LAPLACE:
        if m == 0:
            p_core = -math.expm1(-0.5 / scale)
        else:
            z = (m - 0.5) / scale
            p_core = 0.0 if z > 745.0 else -0.5 * math.exp(-z) * math.expm1(-1.0 / scale)
    else:
        raise ScoreError(f"unsupported residual family: {family!r}")

    p_core = max(0.0, p_core)
    return (1.0 - _RESIDUAL_TAIL_WEIGHT) * p_core + _RESIDUAL_TAIL_WEIGHT * p_tail


def _residual_step_bits(abs_k: int, family: ResidualFamily, scale_steps: float) -> float:
    p = residual_pmf(abs_k, family, scale_steps)
    if p > 0.0:
        return -math.log2(p)
    # Only reached when abs_k > 10^150 so float64 underflows p_tail; exact upper bound keeps Kraft <= 1.
    return -math.log2(_RESIDUAL_TAIL_WEIGHT) + 1.0 + 2.0 * math.log2(abs_k)


def _best_scale_for_family(abs_counts: Counter[int], family: ResidualFamily) -> tuple[float, float]:
    """Return `(scale_steps, data_bits)` minimizing exact grid code length over `_RESIDUAL_SCALE_GRID`."""
    items = tuple(abs_counts.items())

    def eval_idx(idx: int) -> float:
        s = _RESIDUAL_SCALE_GRID[idx]
        return math.fsum(cnt * _residual_step_bits(ak, family, s) for ak, cnt in items)

    if len(items) <= 128:
        best_idx = 0
        best_bits = math.inf
        for idx in range(_RESIDUAL_SCALE_COUNT):
            bits = eval_idx(idx)
            if bits < best_bits:
                best_bits = bits
                best_idx = idx
        return _RESIDUAL_SCALE_GRID[best_idx], best_bits

    # Coarse scan every 4 grid points (1 bit in log2 scale) then refine around top 2 basins.
    coarse = [(eval_idx(idx), idx) for idx in range(0, _RESIDUAL_SCALE_COUNT, 4)]
    coarse.sort()
    candidates: set[int] = set()
    for _, center in coarse[:2]:
        for idx in range(max(0, center - 4), min(_RESIDUAL_SCALE_COUNT, center + 5)):
            candidates.add(idx)
    best_idx = coarse[0][1]
    best_bits = coarse[0][0]
    for idx in sorted(candidates):
        bits = eval_idx(idx)
        if bits < best_bits:
            best_bits = bits
            best_idx = idx
    return _RESIDUAL_SCALE_GRID[best_idx], best_bits


def compute_residual_code(
    predictions: Sequence[float],
    target: Target,
    *,
    family: ResidualFamily | None = None,
) -> ResidualCodeReport:
    """Compute a Kraft-valid two-part quantized residual code length on `target`'s printed grid.

    When `family is None`, selects the shortest valid code among `EXACT` (if all quantized
    residuals are zero), `GAUSSIAN`, and `LAPLACE` over the fixed 8-bit log-scale grid.
    """
    n = len(target.values)
    if len(predictions) != n:
        raise ScoreError(f"predictions length ({len(predictions)}) must match target length ({n})")
    norm_preds = [_normalize_float(p, f"predictions[{i}]") for i, p in enumerate(predictions)]
    abs_steps = [abs(grid_residual_step(p, v, target.rounding)) for p, v in zip(norm_preds, target.values)]
    all_zero = all(ak == 0 for ak in abs_steps)

    if family is ResidualFamily.EXACT:
        if not all_zero:
            raise ScoreError("ResidualFamily.EXACT requires every prediction to match the target")
        return ResidualCodeReport(
            family=ResidualFamily.EXACT,
            scale_steps=None,
            header_bits=_RESIDUAL_EXACT_HEADER_BITS,
            data_bits=0.0,
            total_bits=_RESIDUAL_EXACT_HEADER_BITS,
            bits_per_value=_RESIDUAL_EXACT_HEADER_BITS / n,
            n=n,
        )

    if family is None and all_zero:
        return ResidualCodeReport(
            family=ResidualFamily.EXACT,
            scale_steps=None,
            header_bits=_RESIDUAL_EXACT_HEADER_BITS,
            data_bits=0.0,
            total_bits=_RESIDUAL_EXACT_HEADER_BITS,
            bits_per_value=_RESIDUAL_EXACT_HEADER_BITS / n,
            n=n,
        )

    abs_counts = Counter(abs_steps)
    families = (family,) if family is not None else (ResidualFamily.GAUSSIAN, ResidualFamily.LAPLACE)
    best: ResidualCodeReport | None = None
    for fam in families:
        scale, data_bits = _best_scale_for_family(abs_counts, fam)
        total_bits = _RESIDUAL_NOISY_HEADER_BITS + data_bits
        report = ResidualCodeReport(
            family=fam,
            scale_steps=scale,
            header_bits=_RESIDUAL_NOISY_HEADER_BITS,
            data_bits=data_bits,
            total_bits=total_bits,
            bits_per_value=total_bits / n,
            n=n,
        )
        if best is None or report.total_bits < best.total_bits:
            best = report
    assert best is not None
    return best


def make_mdl_report(
    *,
    program_bits: float,
    patch_bits: float,
    baseline_bits: float,
) -> MdlReport:
    """Construct a validated `MdlReport` with exact total_bits, bits_saved, compression_ratio."""
    p_bits = _normalize_float(program_bits, "program_bits")
    r_bits = _normalize_float(patch_bits, "patch_bits")
    b_bits = _normalize_float(baseline_bits, "baseline_bits")
    if p_bits < 0.0 or r_bits < 0.0:
        raise ScoreError("program_bits and patch_bits must be non-negative")
    if b_bits <= 0.0:
        raise ScoreError("baseline_bits must be positive")
    total_bits = p_bits + r_bits
    bits_saved = b_bits - total_bits
    compression_ratio = total_bits / b_bits
    return MdlReport(
        program_bits=p_bits,
        patch_bits=r_bits,
        total_bits=total_bits,
        baseline_bits=b_bits,
        bits_saved=bits_saved,
        compression_ratio=compression_ratio,
    )


def compute_baseline_bits(target: Target) -> float:
    """Return the canonical baseline description length in bits for `target`."""
    return float(program_baseline_bits(target))


def compute_freeze_digest(
    *,
    target_id: str,
    target_version: int,
    withheld_indices: Sequence[int],
    predictions: Sequence[float],
    solver_id: str = "",
    program_source: str | None = None,
) -> str:
    """Canonical SHA-256 digest committing a holdout prediction vector before reveal."""
    payload = {
        "schema": FROZEN_PREDICTION_SCHEMA,
        "target_id": target_id,
        "target_version": target_version,
        "withheld_indices": list(withheld_indices),
        "predictions": [0.0 if float(p) == 0.0 else float(p) for p in predictions],
        "solver_id": solver_id,
        "program_source": program_source,
    }
    canonical = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _validate_unique_indices(indices: Iterable[int], where: str, upper: int | None = None) -> tuple[int, ...]:
    result: list[int] = []
    seen: set[int] = set()
    for idx in indices:
        if isinstance(idx, bool) or not isinstance(idx, int):
            raise ScoreError(f"{where}: index must be an int, got {type(idx).__name__}")
        if idx < 0:
            raise ScoreError(f"{where}: index {idx} must be non-negative")
        if upper is not None and idx >= upper:
            raise ScoreError(f"{where}: index {idx} out of range [0, {upper})")
        if idx in seen:
            raise ScoreError(f"{where}: duplicate index {idx}")
        seen.add(idx)
        result.append(idx)
    return tuple(result)


def freeze_prediction(
    *,
    target_id: str,
    target_version: int,
    withheld_indices: Sequence[int],
    predictions: Sequence[float],
    solver_id: str = "",
    created_at: str = "",
    program_source: str | None = None,
    notes: str = "",
) -> FrozenPrediction:
    """Freeze a prediction vector for withheld indices with a canonical SHA-256 digest."""
    if not isinstance(target_id, str) or not target_id:
        raise ScoreError("target_id must be a non-empty string")
    if isinstance(target_version, bool) or not isinstance(target_version, int) or target_version < 1:
        raise ScoreError("target_version must be an integer >= 1")
    if not isinstance(solver_id, str):
        raise ScoreError("solver_id must be a string")
    if not isinstance(created_at, str):
        raise ScoreError("created_at must be a string")
    if program_source is not None and not isinstance(program_source, str):
        raise ScoreError("program_source must be a string or None")
    if not isinstance(notes, str):
        raise ScoreError("notes must be a string")

    idx_tuple = _validate_unique_indices(withheld_indices, "withheld_indices")
    if not idx_tuple:
        raise ScoreError("withheld_indices must be non-empty")
    if len(predictions) != len(idx_tuple):
        raise ScoreError(
            f"predictions length ({len(predictions)}) must match withheld_indices length ({len(idx_tuple)})"
        )
    pred_tuple = tuple(_normalize_float(p, f"predictions[{i}]") for i, p in enumerate(predictions))
    digest = compute_freeze_digest(
        target_id=target_id,
        target_version=target_version,
        withheld_indices=idx_tuple,
        predictions=pred_tuple,
        solver_id=solver_id,
        program_source=program_source,
    )
    return FrozenPrediction(
        target_id=target_id,
        target_version=target_version,
        withheld_indices=idx_tuple,
        predictions=pred_tuple,
        freeze_digest=digest,
        solver_id=solver_id,
        created_at=created_at,
        program_source=program_source,
        notes=notes,
    )


def verify_freeze_digest(frozen: FrozenPrediction) -> None:
    """Verify that `frozen.freeze_digest` matches its committed contents."""
    if not isinstance(frozen, FrozenPrediction):
        raise FreezeIntegrityError("expected a FrozenPrediction instance")
    if (
        not isinstance(frozen.freeze_digest, str)
        or len(frozen.freeze_digest) != 64
        or any(c not in "0123456789abcdef" for c in frozen.freeze_digest)
    ):
        raise FreezeIntegrityError("freeze_digest must be 64 lowercase hex digits")
    if len(frozen.withheld_indices) != len(frozen.predictions) or not frozen.withheld_indices:
        raise FreezeIntegrityError("frozen prediction has malformed withheld_indices/predictions")
    try:
        idx_tuple = _validate_unique_indices(frozen.withheld_indices, "withheld_indices")
        pred_tuple = tuple(
            _normalize_float(p, f"predictions[{i}]") for i, p in enumerate(frozen.predictions)
        )
    except ScoreError as exc:
        raise FreezeIntegrityError(f"frozen prediction contains invalid values: {exc}") from exc

    expected = compute_freeze_digest(
        target_id=frozen.target_id,
        target_version=frozen.target_version,
        withheld_indices=idx_tuple,
        predictions=pred_tuple,
        solver_id=frozen.solver_id,
        program_source=frozen.program_source,
    )
    if not hmac.compare_digest(frozen.freeze_digest, expected):
        raise FreezeIntegrityError(
            "frozen prediction digest mismatch; predictions or metadata were altered after freeze"
        )


def parse_frozen_prediction(raw: Mapping[str, Any]) -> FrozenPrediction:
    """Parse and cryptographically verify a serialized `FrozenPrediction`."""
    if raw.get("schema") != FROZEN_PREDICTION_SCHEMA:
        raise FreezeIntegrityError(f"schema must be {FROZEN_PREDICTION_SCHEMA!r}")
    target_id = raw.get("target_id")
    target_version = raw.get("target_version")
    withheld = raw.get("withheld_indices")
    preds = raw.get("predictions")
    digest = raw.get("freeze_digest")
    solver_id = raw.get("solver_id", "")
    created_at = raw.get("created_at", "")
    program_source = raw.get("program_source")
    notes = raw.get("notes", "")

    if not isinstance(target_id, str) or not target_id:
        raise FreezeIntegrityError("frozen prediction: missing or invalid 'target_id'")
    if isinstance(target_version, bool) or not isinstance(target_version, int) or target_version < 1:
        raise FreezeIntegrityError("frozen prediction: missing or invalid 'target_version'")
    if not isinstance(withheld, list) or not isinstance(preds, list):
        raise FreezeIntegrityError("frozen prediction: 'withheld_indices' and 'predictions' must be lists")
    if not isinstance(digest, str):
        raise FreezeIntegrityError("frozen prediction: missing or invalid 'freeze_digest'")
    if not isinstance(solver_id, str) or not isinstance(created_at, str) or not isinstance(notes, str):
        raise FreezeIntegrityError("frozen prediction: metadata fields must be strings")
    if program_source is not None and not isinstance(program_source, str):
        raise FreezeIntegrityError("frozen prediction: 'program_source' must be a string or null")

    try:
        idx_tuple = _validate_unique_indices(withheld, "withheld_indices")
        pred_tuple = tuple(_normalize_float(p, f"predictions[{i}]") for i, p in enumerate(preds))
    except ScoreError as exc:
        raise FreezeIntegrityError(str(exc)) from exc

    frozen = FrozenPrediction(
        target_id=target_id,
        target_version=target_version,
        withheld_indices=idx_tuple,
        predictions=pred_tuple,
        freeze_digest=digest,
        solver_id=solver_id,
        created_at=created_at,
        program_source=program_source,
        notes=notes,
    )
    verify_freeze_digest(frozen)
    return frozen


def save_frozen_prediction(frozen: FrozenPrediction, path: str | Path) -> Path:
    """Verify and write a `FrozenPrediction` to JSON."""
    verify_freeze_digest(frozen)
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(frozen.to_dict(), indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return out_path


def load_frozen_prediction(path: str | Path) -> FrozenPrediction:
    """Load and cryptographically verify a `FrozenPrediction` JSON file."""
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise FreezeIntegrityError(f"{path}: invalid JSON ({exc})") from exc
    if not isinstance(raw, dict):
        raise FreezeIntegrityError(f"{path}: top level must be an object")
    return parse_frozen_prediction(raw)


def _grade_slice(
    indices: tuple[int, ...],
    pred_by_index: Mapping[int, float],
    target: Target,
) -> HoldoutSliceMetrics:
    total = len(indices)
    if total == 0:
        return HoldoutSliceMetrics(
            indices=(),
            exact=0,
            total=0,
            exact_rate=0.0,
            rmse=0.0,
            normalized_mse=None,
            max_abs_error=0.0,
        )
    slice_preds = [pred_by_index[idx] for idx in indices]
    slice_values = [target.values[idx] for idx in indices]
    exact = sum(
        1
        for pred, val in zip(slice_preds, slice_values)
        if matches_target_value(pred, val, target.rounding)
    )
    fixed_decimals = (
        target.precision.decimals
        if target.precision.kind is PrecisionKind.FIXED_DECIMALS
        else None
    )
    loss = _compute_loss_for_values(
        slice_preds,
        slice_values,
        rounding=target.rounding,
        fixed_decimals=fixed_decimals,
        quantize=True,
    )
    return HoldoutSliceMetrics(
        indices=indices,
        exact=exact,
        total=total,
        exact_rate=exact / total,
        rmse=loss.rmse,
        normalized_mse=loss.normalized_mse,
        max_abs_error=loss.max_abs_error,
    )


def grade_holdout(
    frozen: FrozenPrediction,
    target: Target,
    withheld_indices: Sequence[int],
    derived_indices: Sequence[int] = (),
) -> HoldoutReport:
    """Verify `frozen`'s SHA-256 digest and grade direct vs derived withheld cells."""
    verify_freeze_digest(frozen)
    if frozen.target_id != target.id or frozen.target_version != target.version:
        raise FreezeIntegrityError(
            f"frozen prediction targets {frozen.target_id}@v{frozen.target_version}, "
            f"not {target.id}@v{target.version}"
        )

    n = len(target.values)
    expected_withheld = _validate_unique_indices(withheld_indices, "withheld_indices", upper=n)
    if not expected_withheld:
        raise ScoreError("withheld_indices must be non-empty")
    if set(frozen.withheld_indices) != set(expected_withheld):
        raise FreezeIntegrityError(
            "frozen prediction withheld_indices do not match the graded withheld_indices"
        )

    derived_tuple = _validate_unique_indices(derived_indices, "derived_indices", upper=n)
    withheld_set = set(expected_withheld)
    outside = [idx for idx in derived_tuple if idx not in withheld_set]
    if outside:
        raise ScoreError(f"derived_indices must be a subset of withheld_indices; unexpected: {outside}")

    derived_set = set(derived_tuple)
    direct_tuple = tuple(idx for idx in expected_withheld if idx not in derived_set)
    pred_by_index = dict(zip(frozen.withheld_indices, frozen.predictions))

    direct_metrics = _grade_slice(direct_tuple, pred_by_index, target)
    derived_metrics = _grade_slice(derived_tuple, pred_by_index, target) if derived_tuple else None
    overall_metrics = _grade_slice(expected_withheld, pred_by_index, target)

    return HoldoutReport(
        freeze_digest=frozen.freeze_digest,
        target_id=target.id,
        target_version=target.version,
        target_digest=target.digest,
        direct=direct_metrics,
        derived=derived_metrics,
        overall=overall_metrics,
    )


def score_predictions(
    predictions: Sequence[float],
    target: Target,
    *,
    program_bits: float,
    patch_bits: float = 0.0,
    baseline_bits: float | None = None,
    patches: Mapping[int, float] | None = None,
    check_order: bool = True,
    order_only: bool = False,
    holdout: HoldoutReport | None = None,
) -> EvaluationScore:
    """Evaluate raw predictions on `target` across replay, loss, MDL, and optional holdout."""
    replay = compute_replay(
        predictions,
        target,
        patches=patches,
        check_order=check_order,
        order_only=order_only,
    )
    loss = compute_loss(predictions, target, quantize=True)
    residual_code = compute_residual_code(predictions, target)
    b_bits = compute_baseline_bits(target) if baseline_bits is None else baseline_bits
    mdl = make_mdl_report(
        program_bits=program_bits,
        patch_bits=patch_bits,
        baseline_bits=b_bits,
    )
    return EvaluationScore(
        target_id=target.id,
        target_version=target.version,
        target_digest=target.digest,
        replay=replay,
        loss=loss,
        mdl=mdl,
        holdout=holdout,
        residual_code=residual_code,
    )


def score_program(
    program_or_source: Program | str,
    target: Target,
    *,
    patches: Mapping[int, float] | Iterable[tuple[int, float]] | None = None,
    holdout: HoldoutReport | None = None,
    check_order: bool = True,
) -> EvaluationScore:
    """Parse/run a `seed42-program/1` program on `target` and return `EvaluationScore`."""
    try:
        parsed = (
            parse_program(program_or_source)
            if isinstance(program_or_source, str)
            else program_or_source
        )
        if not isinstance(parsed, Program):
            raise ScoreError("expected a Program or DSL source string")
        pre_output = run_program(parsed, apply_patches=False)
        post_output = run_program(parsed, apply_patches=True)
        ext_pairs = normalize_patches(patches)
    except ProgramError as exc:
        raise ScoreError(str(exc)) from exc

    total = len(target.values)
    if len(pre_output.values) != total or len(post_output.values) != total:
        raise ScoreError(
            f"program output length ({len(post_output.values)}) must match target length ({total})"
        )

    pre_vals = list(pre_output.values)
    after_vals = list(post_output.values)

    # Track both inline DSL patch positions and external patch positions on the flat output.
    if len(post_output.shape) == 1:
        inline_patch_indices = set(post_output.patch_indices)
    else:
        inline_patch_indices = {
            i for i, (before, after) in enumerate(zip(pre_vals, after_vals)) if before != after
        }

    ext_patch_map: dict[int, float] = {}
    for idx, val in ext_pairs:
        if not 0 <= idx < total:
            raise ScoreError(f"patch index {idx} out of range [0, {total})")
        ext_patch_map[idx] = val
        after_vals[idx] = val

    all_patch_indices = tuple(sorted(inline_patch_indices | set(ext_patch_map)))
    exact_before = sum(
        1
        for pred, val in zip(pre_vals, target.values)
        if matches_target_value(pred, val, target.rounding)
    )
    exact_after = sum(
        1
        for pred, val in zip(after_vals, target.values)
        if matches_target_value(pred, val, target.rounding)
    )

    if exact_before == total:
        replay_kind = ReplayKind.EXACT
    elif exact_after == total:
        replay_kind = ReplayKind.PATCHED
    elif exact_before > 0 or exact_after > 0:
        replay_kind = ReplayKind.PARTIAL
    elif check_order and _matches_order(target.values, pre_vals):
        replay_kind = ReplayKind.ORDER_ONLY
    else:
        replay_kind = ReplayKind.NONE

    replay = ReplayReport(
        exact_before_patches=exact_before,
        exact_after_patches=exact_after,
        total=total,
        patch_indices=all_patch_indices,
        replay_kind=replay_kind,
    )
    loss = compute_loss(pre_vals, target, quantize=True)

    # True two-part lossless MDL: charge explicit external patches plus exact
    # residual-correction patches for every remaining unpatched mismatch so a
    # non-lossless program can never claim free compression with patch_bits=0.
    mdl_patch_map: dict[int, float] = dict(ext_patch_map)
    for i, (pred, observation) in enumerate(zip(after_vals, target.values)):
        if not matches_target_value(pred, observation, target.rounding):
            mdl_patch_map[i] = observation.number

    try:
        if len(mdl_patch_map) <= MAX_PATCHES and all(idx < MAX_VECTOR_LEN for idx in mdl_patch_map):
            breakdown = program_mdl_breakdown(parsed, target, patches=mdl_patch_map or None)
            p_bits = breakdown.program_bits
            r_bits = breakdown.patch_bits
            b_bits = breakdown.baseline_bits
        else:
            p_bits = parsed.program_bits
            b_bits = float(program_baseline_bits(target))
            ordered = sorted(mdl_patch_map.items())
            if all(idx < MAX_VECTOR_LEN for idx, _ in ordered):
                ext_bits = 0.0
                for start in range(0, len(ordered), MAX_PATCHES):
                    ext_bits += float(len(encode_patches(ordered[start : start + MAX_PATCHES])) * 8)
            else:
                ext_bits = b_bits + 8.0
            r_bits = parsed.inline_patch_bits + ext_bits
    except ProgramError as exc:
        raise ScoreError(str(exc)) from exc

    mdl = make_mdl_report(
        program_bits=p_bits,
        patch_bits=r_bits,
        baseline_bits=b_bits,
    )
    residual_code = compute_residual_code(pre_vals, target)
    return EvaluationScore(
        target_id=target.id,
        target_version=target.version,
        target_digest=target.digest,
        replay=replay,
        loss=loss,
        mdl=mdl,
        holdout=holdout,
        residual_code=residual_code,
    )


def _require_mapping_key(obj: Mapping[str, Any], key: str, kind: type | tuple[type, ...], where: str) -> Any:
    if key not in obj:
        raise ScoreError(f"{where}: missing '{key}'")
    value = obj[key]
    if isinstance(value, bool) or not isinstance(value, kind):
        raise ScoreError(f"{where}: '{key}' has wrong type")
    return value


def parse_holdout_slice(raw: Mapping[str, Any], where: str) -> HoldoutSliceMetrics:
    raw_indices = _require_mapping_key(raw, "indices", list, where)
    indices = _validate_unique_indices(raw_indices, f"{where}.indices")
    exact = _require_mapping_key(raw, "exact", int, where)
    total = _require_mapping_key(raw, "total", int, where)
    if total != len(indices) or exact < 0 or exact > total:
        raise ScoreError(f"{where}: inconsistent exact ({exact}), total ({total}), and indices ({len(indices)})")
    exact_rate = _normalize_float(_require_mapping_key(raw, "exact_rate", (int, float), where), f"{where}.exact_rate")
    rmse = _normalize_float(_require_mapping_key(raw, "rmse", (int, float), where), f"{where}.rmse")
    raw_nmse = raw.get("normalized_mse")
    nmse = None if raw_nmse is None else _normalize_float(raw_nmse, f"{where}.normalized_mse")
    max_abs = _normalize_float(
        _require_mapping_key(raw, "max_abs_error", (int, float), where),
        f"{where}.max_abs_error",
    )
    if rmse < 0.0 or max_abs < 0.0:
        raise ScoreError(f"{where}: rmse and max_abs_error must be non-negative")
    return HoldoutSliceMetrics(
        indices=indices,
        exact=exact,
        total=total,
        exact_rate=exact_rate,
        rmse=rmse,
        normalized_mse=nmse,
        max_abs_error=max_abs,
    )


def parse_holdout_report(raw: Mapping[str, Any]) -> HoldoutReport:
    freeze_digest = _require_mapping_key(raw, "freeze_digest", str, "holdout")
    target_id = _require_mapping_key(raw, "target_id", str, "holdout")
    target_version = _require_mapping_key(raw, "target_version", int, "holdout")
    target_digest = _require_mapping_key(raw, "target_digest", str, "holdout")
    direct_raw = _require_mapping_key(raw, "direct", dict, "holdout")
    overall_raw = _require_mapping_key(raw, "overall", dict, "holdout")
    derived_raw = raw.get("derived")
    if derived_raw is not None and not isinstance(derived_raw, dict):
        raise ScoreError("holdout: 'derived' must be an object or null")
    return HoldoutReport(
        freeze_digest=freeze_digest,
        target_id=target_id,
        target_version=target_version,
        target_digest=target_digest,
        direct=parse_holdout_slice(direct_raw, "holdout.direct"),
        derived=parse_holdout_slice(derived_raw, "holdout.derived") if derived_raw is not None else None,
        overall=parse_holdout_slice(overall_raw, "holdout.overall"),
    )


def parse_residual_code_report(raw: Mapping[str, Any]) -> ResidualCodeReport:
    try:
        family = ResidualFamily(_require_mapping_key(raw, "family", str, "residual_code"))
    except ValueError as exc:
        raise ScoreError(f"residual_code: unknown family ({exc})") from exc
    raw_scale = raw.get("scale_steps")
    if family is ResidualFamily.EXACT:
        if raw_scale is not None:
            raise ScoreError("residual_code: scale_steps must be null for exact family")
        scale_steps = None
    else:
        scale_steps = _normalize_float(raw_scale, "residual_code.scale_steps")
        if scale_steps <= 0.0:
            raise ScoreError("residual_code: scale_steps must be positive")
    header_bits = _normalize_float(
        _require_mapping_key(raw, "header_bits", (int, float), "residual_code"),
        "residual_code.header_bits",
    )
    data_bits = _normalize_float(
        _require_mapping_key(raw, "data_bits", (int, float), "residual_code"),
        "residual_code.data_bits",
    )
    total_bits = _normalize_float(
        _require_mapping_key(raw, "total_bits", (int, float), "residual_code"),
        "residual_code.total_bits",
    )
    bits_per_value = _normalize_float(
        _require_mapping_key(raw, "bits_per_value", (int, float), "residual_code"),
        "residual_code.bits_per_value",
    )
    n = _require_mapping_key(raw, "n", int, "residual_code")
    if n < 1 or header_bits < 0.0 or data_bits < 0.0 or total_bits < 0.0 or bits_per_value < 0.0:
        raise ScoreError("residual_code: invalid counts or bit lengths")
    return ResidualCodeReport(
        family=family,
        scale_steps=scale_steps,
        header_bits=header_bits,
        data_bits=data_bits,
        total_bits=total_bits,
        bits_per_value=bits_per_value,
        n=n,
    )


def parse_evaluation_score(raw: Mapping[str, Any]) -> EvaluationScore:
    """Parse a serialized `EvaluationScore` dictionary back into typed dataclasses."""
    target_id = _require_mapping_key(raw, "target_id", str, "score")
    target_version = _require_mapping_key(raw, "target_version", int, "score")
    target_digest = _require_mapping_key(raw, "target_digest", str, "score")

    replay_raw = _require_mapping_key(raw, "replay", dict, "score")
    try:
        replay_kind = ReplayKind(_require_mapping_key(replay_raw, "replay_kind", str, "score.replay"))
    except ValueError as exc:
        raise ScoreError(f"score.replay: unknown replay_kind ({exc})") from exc
    patch_indices = _validate_unique_indices(
        _require_mapping_key(replay_raw, "patch_indices", list, "score.replay"),
        "score.replay.patch_indices",
    )
    exact_before = _require_mapping_key(replay_raw, "exact_before_patches", int, "score.replay")
    exact_after = _require_mapping_key(replay_raw, "exact_after_patches", int, "score.replay")
    total = _require_mapping_key(replay_raw, "total", int, "score.replay")
    if total < 1 or not (0 <= exact_before <= total) or not (0 <= exact_after <= total):
        raise ScoreError("score.replay: invalid exact/total counts")
    replay = ReplayReport(
        exact_before_patches=exact_before,
        exact_after_patches=exact_after,
        total=total,
        patch_indices=patch_indices,
        replay_kind=replay_kind,
    )

    loss_raw = _require_mapping_key(raw, "loss", dict, "score")
    raw_nmse = loss_raw.get("normalized_mse")
    nmse = None if raw_nmse is None else _normalize_float(raw_nmse, "score.loss.normalized_mse")
    raw_residuals = _require_mapping_key(loss_raw, "residuals", list, "score.loss")
    loss = LossReport(
        rmse=_normalize_float(_require_mapping_key(loss_raw, "rmse", (int, float), "score.loss"), "score.loss.rmse"),
        normalized_mse=nmse,
        max_abs_error=_normalize_float(
            _require_mapping_key(loss_raw, "max_abs_error", (int, float), "score.loss"),
            "score.loss.max_abs_error",
        ),
        residuals=tuple(_normalize_float(r, f"score.loss.residuals[{i}]") for i, r in enumerate(raw_residuals)),
    )

    mdl_raw = _require_mapping_key(raw, "mdl", dict, "score")
    mdl = make_mdl_report(
        program_bits=_require_mapping_key(mdl_raw, "program_bits", (int, float), "score.mdl"),
        patch_bits=_require_mapping_key(mdl_raw, "patch_bits", (int, float), "score.mdl"),
        baseline_bits=_require_mapping_key(mdl_raw, "baseline_bits", (int, float), "score.mdl"),
    )

    holdout_raw = raw.get("holdout")
    if holdout_raw is not None and not isinstance(holdout_raw, dict):
        raise ScoreError("score: 'holdout' must be an object or null")
    holdout = parse_holdout_report(holdout_raw) if holdout_raw is not None else None

    res_raw = raw.get("residual_code")
    if res_raw is not None and not isinstance(res_raw, dict):
        raise ScoreError("score: 'residual_code' must be an object or null")
    residual_code = parse_residual_code_report(res_raw) if res_raw is not None else None

    return EvaluationScore(
        target_id=target_id,
        target_version=target_version,
        target_digest=target_digest,
        replay=replay,
        loss=loss,
        mdl=mdl,
        holdout=holdout,
        residual_code=residual_code,
    )
