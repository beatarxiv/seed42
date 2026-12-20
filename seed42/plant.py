"""Fit-to-Plant challenge generator and strict public/private key separation.

A *plant* turns a deterministic model (such as a partial fit to an unresolved target) or a
synthetic DGP into an unlabeled benchmark challenge:

- ``PlantChallenge`` is the public record given to a solver: visible target values, total
  shape, withheld indices, allowed grammar version, and search budget hint. It contains
  ZERO answer-key information (no hidden seed, no generating program, no withheld values,
  no family label, no source citation).
- ``PlantKey`` is the private answer key retained by the evaluator: generating program,
  hidden seed, stream, full ground-truth ``Target``, withheld values, family tag, and
  control flag.

``make_plant_from_fit`` takes an unresolved ``source_target`` and a deterministic partial
fit program, ignores the observed residuals completely, adds fresh seeded noise under
``hidden_seed``, rounds strictly under ``source_target.precision`` and
``source_target.rounding``, and returns ``(PlantChallenge, PlantKey)``.
"""

from __future__ import annotations

import hashlib
import json
import math
import secrets
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, ROUND_HALF_EVEN, ROUND_HALF_UP
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from .generators import STREAMS
from .program import Program, ProgramError, parse_program, run_program
from .target import (
    TARGET_SCHEMA,
    Precision,
    PrecisionKind,
    RoundingRule,
    Target,
    TargetError,
    TargetSource,
    parse_target,
    target_digest,
)
from .witness import SourceKind, Value, WitnessError, parse_value

PLANT_CHALLENGE_SCHEMA = "seed42-plant-challenge/1"
PLANT_KEY_SCHEMA = "seed42-plant-key/1"
DEFAULT_GRAMMAR_VERSION = "seed42-program/1"

_FORBIDDEN_CHALLENGE_KEYS = frozenset(
    {
        "hidden_seed",
        "seed",
        "stream",
        "skip_words",
        "program",
        "program_source",
        "withheld_values",
        "full_target",
        "family",
        "is_control",
        "control_kind",
        "source_target_id",
        "source_target_digest",
    }
)

_STREAM_TO_DSL_FN: dict[str, str] = {
    "r_mt:rnorm": "r_rnorm",
    "r_mt:runif": "r_runif",
    "numpy_legacy:standard_normal": "np_normal",
    "numpy_legacy:random_sample": "np_uniform",
}


class PlantError(ValueError):
    """A plant specification, challenge, or key is malformed or violates separation."""


class ControlKind(str, Enum):
    """Negative-control generator families with no seeded PRNG."""

    OS_RANDOM_NORMAL = "os_random_normal"
    OS_RANDOM_UNIFORM = "os_random_uniform"
    AR1 = "ar1"
    REPEATING = "repeating"


@dataclass(frozen=True)
class SearchBudgetHint:
    """Public search-space hint handed to a solver with a challenge."""

    allowed_streams: tuple[str, ...] = ("r_mt:rnorm",)
    seed_range: tuple[int, int] = (1, 512)
    max_skip_words: int = 0
    max_evals: int | None = None

    def __post_init__(self) -> None:
        if not self.allowed_streams:
            raise PlantError("budget_hint: allowed_streams must be non-empty")
        for stream in self.allowed_streams:
            if stream not in STREAMS:
                raise PlantError(f"budget_hint: unknown stream {stream!r}")
        lo, hi = self.seed_range
        if isinstance(lo, bool) or isinstance(hi, bool) or not isinstance(lo, int) or not isinstance(hi, int):
            raise PlantError("budget_hint: seed_range bounds must be integers")
        if lo > hi:
            raise PlantError(f"budget_hint: seed_range lo ({lo}) > hi ({hi})")
        if lo < -(2**31) or hi >= 2**32:
            raise PlantError("budget_hint: seed_range must fit in 32 bits")
        if type(self.max_skip_words) is not int or self.max_skip_words < 0:
            raise PlantError("budget_hint: max_skip_words must be a nonnegative integer")
        if self.max_evals is not None and (type(self.max_evals) is not int or self.max_evals < 1):
            raise PlantError("budget_hint: max_evals must be a positive integer or None")

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "allowed_streams": list(self.allowed_streams),
            "seed_range": [self.seed_range[0], self.seed_range[1]],
            "max_skip_words": self.max_skip_words,
        }
        if self.max_evals is not None:
            out["max_evals"] = self.max_evals
        return out


@dataclass(frozen=True)
class PlantSpec:
    """Configuration describing a single plant instance before generation."""

    plant_id: str
    family: str
    total_shape: tuple[int, ...]
    precision: Precision
    rounding: RoundingRule = RoundingRule.HALF_EVEN
    withheld_indices: tuple[int, ...] = ()
    derived_indices: tuple[int, ...] = ()
    grammar_version: str = DEFAULT_GRAMMAR_VERSION
    budget_hint: SearchBudgetHint = SearchBudgetHint()
    is_control: bool = False
    control_kind: ControlKind | None = None

    def __post_init__(self) -> None:
        if not self.plant_id:
            raise PlantError("PlantSpec: plant_id must be non-empty")
        if not self.family:
            raise PlantError("PlantSpec: family must be non-empty")
        if not self.total_shape or any(isinstance(d, bool) or not isinstance(d, int) or d < 1 for d in self.total_shape):
            raise PlantError("PlantSpec: total_shape must be positive integers")
        total_len = math.prod(self.total_shape)
        if total_len < 3:
            raise PlantError("PlantSpec: total length must be >= 3")
        _validate_indices(self.withheld_indices, total_len, "withheld_indices")
        _validate_indices(self.derived_indices, total_len, "derived_indices")
        withheld_set = set(self.withheld_indices)
        if not set(self.derived_indices).issubset(withheld_set):
            raise PlantError("PlantSpec: derived_indices must be a subset of withheld_indices")
        if total_len - len(withheld_set) < 3:
            raise PlantError("PlantSpec: at least 3 visible values are required")
        if self.is_control and self.control_kind is None:
            raise PlantError("PlantSpec: control plants require a control_kind")
        if not self.is_control and self.control_kind is not None:
            raise PlantError("PlantSpec: non-control plants must not set control_kind")


@dataclass(frozen=True)
class PlantChallenge:
    """Public, unlabeled challenge delivered to a solver.

    Contains ZERO answer-key fields (no hidden seed, program, withheld values, family, or
    source provenance).
    """

    plant_id: str
    visible_target: Target
    total_shape: tuple[int, ...]
    visible_indices: tuple[int, ...]
    withheld_indices: tuple[int, ...]
    derived_indices: tuple[int, ...]
    grammar_version: str
    budget_hint: SearchBudgetHint
    challenge_digest: str

    @property
    def total_length(self) -> int:
        return math.prod(self.total_shape)

    @property
    def n_visible(self) -> int:
        return len(self.visible_indices)

    @property
    def n_withheld(self) -> int:
        return len(self.withheld_indices)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": PLANT_CHALLENGE_SCHEMA,
            "plant_id": self.plant_id,
            "visible_target": target_to_dict(self.visible_target),
            "total_shape": list(self.total_shape),
            "visible_indices": list(self.visible_indices),
            "withheld_indices": list(self.withheld_indices),
            "derived_indices": list(self.derived_indices),
            "grammar_version": self.grammar_version,
            "budget_hint": self.budget_hint.to_dict(),
            "challenge_digest": self.challenge_digest,
        }

    def to_json(self, *, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=False) + "\n"


@dataclass(frozen=True)
class PlantKey:
    """Private answer key kept strictly separate from ``PlantChallenge``."""

    plant_id: str
    challenge_digest: str
    family: str
    is_control: bool
    control_kind: ControlKind | None
    program_source: str | None
    stream: str | None
    hidden_seed: int | None
    skip_words: int
    full_target: Target
    withheld_indices: tuple[int, ...]
    withheld_values: tuple[Value, ...]
    derived_indices: tuple[int, ...] = ()
    source_target_id: str | None = None
    source_target_digest: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "schema": PLANT_KEY_SCHEMA,
            "plant_id": self.plant_id,
            "challenge_digest": self.challenge_digest,
            "family": self.family,
            "is_control": self.is_control,
            "control_kind": self.control_kind.value if self.control_kind is not None else None,
            "program_source": self.program_source,
            "stream": self.stream,
            "hidden_seed": self.hidden_seed,
            "skip_words": self.skip_words,
            "full_target": target_to_dict(self.full_target),
            "withheld_indices": list(self.withheld_indices),
            "withheld_values": [v.text for v in self.withheld_values],
            "derived_indices": list(self.derived_indices),
        }
        if self.source_target_id is not None:
            out["source_target_id"] = self.source_target_id
        if self.source_target_digest is not None:
            out["source_target_digest"] = self.source_target_digest
        return out

    def to_json(self, *, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=False) + "\n"


# --- Helpers -----------------------------------------------------------------------------


def _validate_indices(indices: tuple[int, ...], total_len: int, name: str) -> None:
    seen: set[int] = set()
    for idx in indices:
        if isinstance(idx, bool) or not isinstance(idx, int):
            raise PlantError(f"{name}: indices must be integers")
        if idx < 0 or idx >= total_len:
            raise PlantError(f"{name}: index {idx} out of bounds for length {total_len}")
        if idx in seen:
            raise PlantError(f"{name}: duplicate index {idx}")
        seen.add(idx)


def _require(obj: Mapping[str, Any], key: str, kind: type | tuple[type, ...], where: str) -> Any:
    if key not in obj:
        raise PlantError(f"{where}: missing '{key}'")
    value = obj[key]
    if isinstance(value, bool) and kind is not bool:
        raise PlantError(f"{where}: '{key}' has the wrong type")
    if not isinstance(value, kind):
        raise PlantError(f"{where}: '{key}' has the wrong type")
    return value


def target_to_dict(target: Target) -> dict[str, Any]:
    """Serialize a ``Target`` into canonical ``seed42-target/1`` JSON dict."""
    return {
        "schema": TARGET_SCHEMA,
        "id": target.id,
        "version": target.version,
        "source": {
            "kind": target.source.kind.value,
            "citation": target.source.citation,
            "locator": target.source.locator,
        },
        "shape": list(target.shape),
        "selection": target.selection,
        "precision": target.precision.to_dict(),
        "rounding": target.rounding.value,
        "values": [v.text for v in target.values],
        "digest": target.digest,
    }


def make_target(
    *,
    target_id: str,
    version: int = 1,
    source: TargetSource | None = None,
    shape: tuple[int, ...],
    selection: str,
    precision: Precision,
    rounding: RoundingRule,
    values: Sequence[Value],
) -> Target:
    """Construct a validated ``Target`` with canonical digest."""
    vals = tuple(values)
    src = source or TargetSource(
        kind=SourceKind.SYNTHETIC,
        citation="Unlabeled synthetic plant challenge",
        locator="visible slice",
    )
    digest = target_digest(
        target_id=target_id,
        version=version,
        shape=shape,
        selection=selection,
        precision=precision,
        rounding=rounding,
        values=vals,
    )
    return Target(
        id=target_id,
        version=version,
        source=src,
        shape=shape,
        selection=selection,
        precision=precision,
        rounding=rounding,
        values=vals,
        digest=digest,
    )


def round_value(
    raw_float: float,
    exponent: int,
    rounding: RoundingRule,
    *,
    fixed_decimals: int | None = None,
) -> Value:
    """Round a finite float strictly under ``exponent`` and ``rounding`` to a ``Value``."""
    if not math.isfinite(raw_float):
        raise PlantError(f"cannot round non-finite float: {raw_float!r}")
    mode = ROUND_HALF_UP if rounding is RoundingRule.HALF_UP else ROUND_HALF_EVEN
    quantum = Decimal(1).scaleb(exponent)
    try:
        rounded = Decimal.from_float(raw_float).quantize(quantum, rounding=mode)
    except InvalidOperation as exc:
        raise PlantError(f"rounding failed for {raw_float!r} at exponent {exponent}") from exc
    if rounded == 0:
        rounded = Decimal(0).quantize(quantum)
    text = format(rounded, "f") if exponent <= 0 else str(rounded)
    return parse_value(text, fixed_decimals=fixed_decimals)


def round_series(
    raw_values: Sequence[float],
    precision: Precision,
    rounding: RoundingRule,
    *,
    exponents: Sequence[int] | None = None,
) -> tuple[Value, ...]:
    """Round a sequence of floats under a pinned ``Precision`` and ``RoundingRule``."""
    if precision.kind is PrecisionKind.FIXED_DECIMALS:
        assert precision.decimals is not None
        exp = -precision.decimals
        return tuple(
            round_value(x, exp, rounding, fixed_decimals=precision.decimals)
            for x in raw_values
        )
    if exponents is None:
        raise PlantError("PRINTED precision requires per-index exponents")
    if len(exponents) != len(raw_values):
        raise PlantError(
            f"exponents length ({len(exponents)}) does not match raw_values ({len(raw_values)})"
        )
    return tuple(
        round_value(x, exp, rounding, fixed_decimals=None)
        for x, exp in zip(raw_values, exponents)
    )


def _visible_shape(total_shape: tuple[int, ...], visible_indices: tuple[int, ...]) -> tuple[int, ...]:
    total_len = math.prod(total_shape)
    n_vis = len(visible_indices)
    if n_vis == total_len:
        return total_shape
    if len(total_shape) == 1:
        return (n_vis,)
    if len(total_shape) == 2:
        rows, cols = total_shape
        if n_vis % cols == 0 and visible_indices == tuple(range(n_vis)):
            return (n_vis // cols, cols)
        if n_vis % rows == 0:
            k = n_vis // rows
            expected = tuple(r * cols + c for r in range(rows) for c in range(k))
            if visible_indices == expected:
                return (rows, k)
    return (n_vis,)


def compute_challenge_digest(
    *,
    plant_id: str,
    visible_target: Target,
    total_shape: tuple[int, ...],
    visible_indices: tuple[int, ...],
    withheld_indices: tuple[int, ...],
    derived_indices: tuple[int, ...],
    grammar_version: str,
    budget_hint: SearchBudgetHint,
) -> str:
    """Canonical SHA-256 digest of a public ``PlantChallenge``."""
    payload = {
        "schema": PLANT_CHALLENGE_SCHEMA,
        "plant_id": plant_id,
        "visible_target_digest": visible_target.digest,
        "total_shape": list(total_shape),
        "visible_indices": list(visible_indices),
        "withheld_indices": list(withheld_indices),
        "derived_indices": list(derived_indices),
        "grammar_version": grammar_version,
        "budget_hint": budget_hint.to_dict(),
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _build_pair(
    *,
    spec: PlantSpec,
    full_values: tuple[Value, ...],
    program_source: str | None,
    stream: str | None,
    hidden_seed: int | None,
    skip_words: int = 0,
    source_target_id: str | None = None,
    source_target_digest: str | None = None,
) -> tuple[PlantChallenge, PlantKey]:
    total_len = math.prod(spec.total_shape)
    if len(full_values) != total_len:
        raise PlantError(
            f"generated {len(full_values)} values, expected {total_len} for shape {spec.total_shape}"
        )
    withheld_sorted = tuple(sorted(spec.withheld_indices))
    withheld_set = set(withheld_sorted)
    visible_indices = tuple(i for i in range(total_len) if i not in withheld_set)
    derived_sorted = tuple(sorted(spec.derived_indices))

    visible_values = tuple(full_values[i] for i in visible_indices)
    withheld_values = tuple(full_values[i] for i in withheld_sorted)
    vis_shape = _visible_shape(spec.total_shape, visible_indices)

    visible_target = make_target(
        target_id=spec.plant_id,
        version=1,
        source=TargetSource(
            kind=SourceKind.SYNTHETIC,
            citation="Unlabeled synthetic plant challenge",
            locator=f"visible indices ({len(visible_indices)} of {total_len})",
        ),
        shape=vis_shape,
        selection="visible slice of unlabeled plant challenge",
        precision=spec.precision,
        rounding=spec.rounding,
        values=visible_values,
    )
    full_target = make_target(
        target_id=spec.plant_id,
        version=1,
        source=TargetSource(
            kind=SourceKind.SYNTHETIC,
            citation=f"Synthetic plant ground truth ({spec.family})",
            locator=f"full series ({total_len} values)",
        ),
        shape=spec.total_shape,
        selection=f"full ground-truth plant ({spec.family})",
        precision=spec.precision,
        rounding=spec.rounding,
        values=full_values,
    )
    digest = compute_challenge_digest(
        plant_id=spec.plant_id,
        visible_target=visible_target,
        total_shape=spec.total_shape,
        visible_indices=visible_indices,
        withheld_indices=withheld_sorted,
        derived_indices=derived_sorted,
        grammar_version=spec.grammar_version,
        budget_hint=spec.budget_hint,
    )
    challenge = PlantChallenge(
        plant_id=spec.plant_id,
        visible_target=visible_target,
        total_shape=spec.total_shape,
        visible_indices=visible_indices,
        withheld_indices=withheld_sorted,
        derived_indices=derived_sorted,
        grammar_version=spec.grammar_version,
        budget_hint=spec.budget_hint,
        challenge_digest=digest,
    )
    key = PlantKey(
        plant_id=spec.plant_id,
        challenge_digest=digest,
        family=spec.family,
        is_control=spec.is_control,
        control_kind=spec.control_kind,
        program_source=program_source,
        stream=stream,
        hidden_seed=hidden_seed,
        skip_words=skip_words,
        full_target=full_target,
        withheld_indices=withheld_sorted,
        withheld_values=withheld_values,
        derived_indices=derived_sorted,
        source_target_id=source_target_id,
        source_target_digest=source_target_digest,
    )
    return challenge, key


def _eval_dsl_program(program_or_source: Any) -> tuple[str, tuple[float, ...]]:
    """Evaluate a ``seed42.program.Program`` or DSL source string."""
    if isinstance(program_or_source, str):
        try:
            prog = parse_program(program_or_source)
        except ProgramError as exc:
            raise PlantError(f"invalid DSL program: {exc}") from exc
        source = program_or_source
    elif isinstance(program_or_source, Program):
        prog = program_or_source
        source = prog.source
    else:
        raise PlantError(
            f"expected DSL source string or Program, got {type(program_or_source).__name__}"
        )
    try:
        out = run_program(prog)
    except ProgramError as exc:
        raise PlantError(f"DSL program execution failed: {exc}") from exc
    return source, tuple(float(x) for x in out.values)


def _compose_fit_with_noise(
    fit_source: str,
    *,
    noise_call: str,
    noise_scale: float,
    centered: bool,
) -> str:
    """Compose a (possibly multi-statement) deterministic fit DSL with fresh seeded noise."""
    if noise_scale == 0.0:
        return fit_source
    scale_lit = _format_float_literal(noise_scale)
    lines = [
        ln.strip()
        for ln in fit_source.strip().splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]
    if not lines:
        raise PlantError("fit_program source is empty")
    prefix = lines[:-1]
    final_expr = lines[-1]
    fit_var = "plantfit"
    noise_var = "plantz"
    while fit_var in fit_source:
        fit_var += "x"
    while noise_var in fit_source:
        noise_var += "x"
    body = list(prefix)
    body.append(f"{fit_var} = {final_expr}")
    body.append(f"{noise_var} = {noise_call}")
    if centered:
        body.append(f"{fit_var} + {scale_lit} * ({noise_var} - mean({noise_var}))")
    else:
        body.append(f"{fit_var} + {scale_lit} * {noise_var}")
    return "\n".join(body)


def _dsl_noise_expr(stream: str, seed: int, n: int, skip_words: int = 0) -> str:
    fn = _STREAM_TO_DSL_FN.get(stream)
    if fn is None:
        raise PlantError(f"unknown stream {stream!r} (known: {sorted(_STREAM_TO_DSL_FN)})")
    if skip_words:
        return f"{fn}({seed}, {n}, {skip_words})"
    return f"{fn}({seed}, {n})"


def _format_float_literal(x: float) -> str:
    if not math.isfinite(x):
        raise PlantError(f"non-finite scalar parameter: {x!r}")
    return repr(float(x))


# --- Public generators -------------------------------------------------------------------


def make_plant_from_program(
    spec: PlantSpec,
    program_source: str,
    *,
    stream: str | None = None,
    hidden_seed: int | None = None,
    skip_words: int = 0,
    exponents: Sequence[int] | None = None,
    source_target_id: str | None = None,
    source_target_digest: str | None = None,
) -> tuple[PlantChallenge, PlantKey]:
    """Generate a ``(PlantChallenge, PlantKey)`` pair by executing a DSL program."""
    source, raw_values = _eval_dsl_program(program_source)
    full_values = round_series(raw_values, spec.precision, spec.rounding, exponents=exponents)
    return _build_pair(
        spec=spec,
        full_values=full_values,
        program_source=source,
        stream=stream,
        hidden_seed=hidden_seed,
        skip_words=skip_words,
        source_target_id=source_target_id,
        source_target_digest=source_target_digest,
    )


def make_plant_from_fit(
    source_target: Target,
    fit_program: Any,
    *,
    stream: str,
    hidden_seed: int,
    noise_scale: float,
    withheld_indices: Sequence[int],
    plant_id: str,
    centered: bool = True,
    skip_words: int = 0,
    family: str = "fit_plus_seeded_noise",
    budget_hint: SearchBudgetHint | None = None,
    grammar_version: str = DEFAULT_GRAMMAR_VERSION,
    derived_indices: Sequence[int] = (),
) -> tuple[PlantChallenge, PlantKey]:
    """Turn a deterministic partial fit to ``source_target`` into a fresh seeded plant.

    Observed residuals of ``source_target`` are completely ignored: only ``source_target``'s
    shape, precision/exponents, and rounding rule are inherited. Fresh seeded noise from
    ``stream`` at ``hidden_seed`` is added to the deterministic fit and rounded strictly
    under ``source_target.precision`` and ``source_target.rounding``.
    """
    if stream not in STREAMS:
        raise PlantError(f"unknown stream {stream!r} (known: {sorted(STREAMS)})")
    if isinstance(hidden_seed, bool) or not isinstance(hidden_seed, int):
        raise PlantError("hidden_seed must be an integer")
    if not -(2**31) <= hidden_seed < 2**32:
        raise PlantError("hidden_seed must fit in 32 bits")
    if not math.isfinite(noise_scale) or noise_scale < 0.0:
        raise PlantError("noise_scale must be a finite non-negative float")
    if isinstance(skip_words, bool) or skip_words < 0:
        raise PlantError("skip_words must be a non-negative integer")

    total_len = math.prod(source_target.shape)
    fit_source, fit_values = _eval_dsl_program(fit_program)
    if len(fit_values) != total_len:
        raise PlantError(
            f"fit_program produced {len(fit_values)} values, expected {total_len}"
        )

    noise_call = _dsl_noise_expr(stream, hidden_seed, total_len, skip_words)
    full_source = _compose_fit_with_noise(
        fit_source,
        noise_call=noise_call,
        noise_scale=noise_scale,
        centered=centered,
    )

    # Re-evaluate the assembled full DSL program directly so ground truth is 100%
    # guaranteed to match exact DSL replay (not floating-point drift from a separate path).
    _, raw_values = _eval_dsl_program(full_source)

    exponents = (
        tuple(v.exponent for v in source_target.values)
        if source_target.precision.kind is PrecisionKind.PRINTED
        else None
    )
    full_values = round_series(
        raw_values,
        source_target.precision,
        source_target.rounding,
        exponents=exponents,
    )

    hint = budget_hint or SearchBudgetHint(
        allowed_streams=(stream,),
        seed_range=(min(1, hidden_seed), max(512, hidden_seed)),
        max_skip_words=max(0, skip_words),
    )
    spec = PlantSpec(
        plant_id=plant_id,
        family=family,
        total_shape=source_target.shape,
        precision=source_target.precision,
        rounding=source_target.rounding,
        withheld_indices=tuple(withheld_indices),
        derived_indices=tuple(derived_indices),
        grammar_version=grammar_version,
        budget_hint=hint,
        is_control=False,
        control_kind=None,
    )
    return _build_pair(
        spec=spec,
        full_values=full_values,
        program_source=full_source,
        stream=stream,
        hidden_seed=hidden_seed,
        skip_words=skip_words,
        source_target_id=source_target.id,
        source_target_digest=source_target.digest,
    )


def _os_random_uniform() -> float:
    return (secrets.randbits(53) + 0.5) / float(1 << 53)


def _os_random_normal() -> float:
    u1 = _os_random_uniform()
    u2 = _os_random_uniform()
    return math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)


def make_control_plant(
    *,
    plant_id: str,
    kind: ControlKind,
    total_shape: tuple[int, ...] = (20,),
    precision: Precision = Precision(PrecisionKind.FIXED_DECIMALS, 2),
    rounding: RoundingRule = RoundingRule.HALF_EVEN,
    withheld_indices: Sequence[int] = (),
    derived_indices: Sequence[int] = (),
    loc: float = 100.0,
    scale: float = 15.0,
    rho: float = 0.95,
    pattern: Sequence[float] = (12.34, 56.78),
    budget_hint: SearchBudgetHint | None = None,
    grammar_version: str = DEFAULT_GRAMMAR_VERSION,
    family: str | None = None,
    entropy_fn: Callable[[], float] | None = None,
) -> tuple[PlantChallenge, PlantKey]:
    """Generate a negative-control plant with NO seeded PRNG.

    - ``ControlKind.OS_RANDOM_NORMAL`` / ``OS_RANDOM_UNIFORM``: draws cryptographic OS
      entropy via ``secrets`` (no PRNG seed exists).
    - ``ControlKind.AR1``: stationary Gaussian AR(1) with lag-one correlation
      ``rho``, marginal standard deviation ``scale``, and fresh OS innovations.
      Tests may inject standard normal variates using ``entropy_fn``.
    - ``ControlKind.REPEATING``: pure deterministic repetition of ``pattern`` (compresses
      well via ``repeat(literal(...), k)`` without any PRNG).
    """
    total_len = math.prod(total_shape)
    if kind is ControlKind.OS_RANDOM_NORMAL:
        draw_fn = entropy_fn or _os_random_normal
        raw_values = [loc + scale * draw_fn() for _ in range(total_len)]
        program_source: str | None = None
        default_family = "control_os_random"
    elif kind is ControlKind.OS_RANDOM_UNIFORM:
        draw_fn = entropy_fn or _os_random_uniform
        raw_values = [loc + scale * draw_fn() for _ in range(total_len)]
        program_source = None
        default_family = "control_os_random"
    elif kind is ControlKind.AR1:
        if isinstance(rho, bool) or not -1.0 < rho < 1.0:
            raise PlantError("AR(1) requires a stationary lag-one correlation")
        draw_fn = entropy_fn or _os_random_normal
        innovation_sd = math.sqrt(1.0 - rho * rho)
        state = draw_fn()
        raw_values = [loc + scale * state]
        for _ in range(1, total_len):
            state = rho * state + innovation_sd * draw_fn()
            raw_values.append(loc + scale * state)
        program_source = None
        default_family = "control_ar1"
    elif kind is ControlKind.REPEATING:
        if not pattern:
            raise PlantError("REPEATING control requires a non-empty pattern")
        pat = [float(x) for x in pattern]
        reps = (total_len + len(pat) - 1) // len(pat)
        raw_values = [pat[i % len(pat)] for i in range(total_len)]
        pat_lit = ", ".join(_format_float_literal(x) for x in pat)
        if reps * len(pat) == total_len:
            program_source = f"repeat(literal([{pat_lit}]), {reps})"
        else:
            program_source = f"repeat(literal([{pat_lit}]), {reps})[:{total_len}]"
        default_family = "control_repeating"
    else:
        raise PlantError(f"unsupported control kind: {kind!r}")

    if precision.kind is PrecisionKind.PRINTED:
        exponents: Sequence[int] | None = (-2,) * total_len
    else:
        exponents = None
    full_values = round_series(raw_values, precision, rounding, exponents=exponents)
    hint = budget_hint or SearchBudgetHint()
    spec = PlantSpec(
        plant_id=plant_id,
        family=family or default_family,
        total_shape=total_shape,
        precision=precision,
        rounding=rounding,
        withheld_indices=tuple(withheld_indices),
        derived_indices=tuple(derived_indices),
        grammar_version=grammar_version,
        budget_hint=hint,
        is_control=True,
        control_kind=kind,
    )
    return _build_pair(
        spec=spec,
        full_values=full_values,
        program_source=program_source,
        stream=None,
        hidden_seed=None,
        skip_words=0,
    )


# --- Parsing & strict serialization ------------------------------------------------------


def parse_budget_hint(raw: Mapping[str, Any]) -> SearchBudgetHint:
    streams = _require(raw, "allowed_streams", list, "budget_hint")
    if any(not isinstance(s, str) for s in streams):
        raise PlantError("budget_hint: allowed_streams entries must be strings")
    seed_range = _require(raw, "seed_range", list, "budget_hint")
    if len(seed_range) != 2:
        raise PlantError("budget_hint: seed_range must have length 2")
    lo, hi = seed_range
    max_skip_words = raw.get("max_skip_words", 0)
    max_evals = raw.get("max_evals")
    return SearchBudgetHint(
        allowed_streams=tuple(streams),
        seed_range=(lo, hi),
        max_skip_words=max_skip_words,
        max_evals=max_evals,
    )


def parse_plant_challenge(raw: Mapping[str, Any]) -> PlantChallenge:
    """Parse and validate a public ``PlantChallenge``, rejecting any answer-key fields."""
    if raw.get("schema") != PLANT_CHALLENGE_SCHEMA:
        raise PlantError(f"schema must be {PLANT_CHALLENGE_SCHEMA!r}")
    leaked = sorted(_FORBIDDEN_CHALLENGE_KEYS.intersection(raw.keys()))
    if leaked:
        raise PlantError(f"PlantChallenge must not contain answer-key fields: {leaked}")
    plant_id = _require(raw, "plant_id", str, "challenge")
    if not plant_id:
        raise PlantError("challenge: plant_id must be non-empty")
    raw_target = _require(raw, "visible_target", dict, "challenge")
    try:
        visible_target = parse_target(raw_target)
    except TargetError as exc:
        raise PlantError(f"challenge.visible_target: {exc}") from exc

    raw_shape = _require(raw, "total_shape", list, "challenge")
    if not raw_shape or any(isinstance(d, bool) or not isinstance(d, int) or d < 1 for d in raw_shape):
        raise PlantError("challenge: total_shape must be positive integers")
    total_shape = tuple(raw_shape)
    total_len = math.prod(total_shape)

    vis_idx = tuple(_require(raw, "visible_indices", list, "challenge"))
    withheld_idx = tuple(_require(raw, "withheld_indices", list, "challenge"))
    derived_idx = tuple(raw.get("derived_indices", []))
    _validate_indices(vis_idx, total_len, "visible_indices")
    _validate_indices(withheld_idx, total_len, "withheld_indices")
    _validate_indices(derived_idx, total_len, "derived_indices")
    if set(vis_idx) & set(withheld_idx):
        raise PlantError("challenge: visible_indices and withheld_indices overlap")
    if len(vis_idx) + len(withheld_idx) != total_len:
        raise PlantError("challenge: visible_indices + withheld_indices must cover total_shape")
    if len(vis_idx) != len(visible_target.values):
        raise PlantError("challenge: visible_indices length does not match visible_target")
    if not set(derived_idx).issubset(set(withheld_idx)):
        raise PlantError("challenge: derived_indices must be a subset of withheld_indices")

    grammar_version = _require(raw, "grammar_version", str, "challenge")
    budget_hint = parse_budget_hint(_require(raw, "budget_hint", dict, "challenge"))

    expected_digest = compute_challenge_digest(
        plant_id=plant_id,
        visible_target=visible_target,
        total_shape=total_shape,
        visible_indices=vis_idx,
        withheld_indices=withheld_idx,
        derived_indices=derived_idx,
        grammar_version=grammar_version,
        budget_hint=budget_hint,
    )
    if "challenge_digest" in raw:
        declared = _require(raw, "challenge_digest", str, "challenge")
        if declared != expected_digest:
            raise PlantError("challenge: challenge_digest does not match contents")

    return PlantChallenge(
        plant_id=plant_id,
        visible_target=visible_target,
        total_shape=total_shape,
        visible_indices=vis_idx,
        withheld_indices=withheld_idx,
        derived_indices=derived_idx,
        grammar_version=grammar_version,
        budget_hint=budget_hint,
        challenge_digest=expected_digest,
    )


def parse_plant_key(raw: Mapping[str, Any]) -> PlantKey:
    """Parse and validate a private ``PlantKey``."""
    if raw.get("schema") != PLANT_KEY_SCHEMA:
        raise PlantError(f"schema must be {PLANT_KEY_SCHEMA!r}")
    plant_id = _require(raw, "plant_id", str, "key")
    challenge_digest = _require(raw, "challenge_digest", str, "key")
    family = _require(raw, "family", str, "key")
    is_control = _require(raw, "is_control", bool, "key")
    raw_ck = raw.get("control_kind")
    if raw_ck is None:
        control_kind = None
    elif not isinstance(raw_ck, str):
        raise PlantError("key: control_kind must be string or null")
    else:
        try:
            control_kind = ControlKind(raw_ck)
        except ValueError as exc:
            raise PlantError(f"key: unknown control_kind {raw_ck!r}") from exc
    program_source = raw.get("program_source")
    if program_source is not None and not isinstance(program_source, str):
        raise PlantError("key: program_source must be string or null")
    stream = raw.get("stream")
    if stream is not None and (not isinstance(stream, str) or stream not in STREAMS):
        raise PlantError(f"key: invalid stream {stream!r}")
    hidden_seed = raw.get("hidden_seed")
    if hidden_seed is not None and (isinstance(hidden_seed, bool) or not isinstance(hidden_seed, int)):
        raise PlantError("key: hidden_seed must be int or null")
    skip_words = raw.get("skip_words", 0)
    if isinstance(skip_words, bool) or not isinstance(skip_words, int) or skip_words < 0:
        raise PlantError("key: skip_words must be a non-negative integer")

    try:
        full_target = parse_target(_require(raw, "full_target", dict, "key"))
    except TargetError as exc:
        raise PlantError(f"key.full_target: {exc}") from exc

    total_len = len(full_target.values)
    withheld_idx = tuple(_require(raw, "withheld_indices", list, "key"))
    derived_idx = tuple(raw.get("derived_indices", []))
    _validate_indices(withheld_idx, total_len, "withheld_indices")
    _validate_indices(derived_idx, total_len, "derived_indices")

    raw_withheld = _require(raw, "withheld_values", list, "key")
    try:
        withheld_vals = tuple(
            parse_value(v, fixed_decimals=full_target.precision.decimals)
            for v in raw_withheld
        )
    except WitnessError as exc:
        raise PlantError(f"key.withheld_values: {exc}") from exc
    if len(withheld_vals) != len(withheld_idx):
        raise PlantError("key: withheld_values length must match withheld_indices")
    for idx, val in zip(withheld_idx, withheld_vals):
        if full_target.values[idx].text != val.text:
            raise PlantError(
                f"key: withheld_values disagrees with full_target at index {idx}"
            )

    source_target_id = raw.get("source_target_id")
    source_target_digest = raw.get("source_target_digest")
    if source_target_id is not None and not isinstance(source_target_id, str):
        raise PlantError("key: source_target_id must be string or null")
    if source_target_digest is not None and not isinstance(source_target_digest, str):
        raise PlantError("key: source_target_digest must be string or null")

    return PlantKey(
        plant_id=plant_id,
        challenge_digest=challenge_digest,
        family=family,
        is_control=is_control,
        control_kind=control_kind,
        program_source=program_source,
        stream=stream,
        hidden_seed=hidden_seed,
        skip_words=skip_words,
        full_target=full_target,
        withheld_indices=withheld_idx,
        withheld_values=withheld_vals,
        derived_indices=derived_idx,
        source_target_id=source_target_id,
        source_target_digest=source_target_digest,
    )


def save_plant_challenge(challenge: PlantChallenge, path: str | Path) -> Path:
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(challenge.to_json(), encoding="utf-8")
    return dest


def load_plant_challenge(path: str | Path) -> PlantChallenge:
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise PlantError(f"{path}: invalid JSON ({exc})") from exc
    if not isinstance(raw, dict):
        raise PlantError(f"{path}: top level must be an object")
    return parse_plant_challenge(raw)


def save_plant_key(key: PlantKey, path: str | Path) -> Path:
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(key.to_json(), encoding="utf-8")
    return dest


def load_plant_key(path: str | Path) -> PlantKey:
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise PlantError(f"{path}: invalid JSON ({exc})") from exc
    if not isinstance(raw, dict):
        raise PlantError(f"{path}: top level must be an object")
    return parse_plant_key(raw)


def save_plant_pair(
    challenge: PlantChallenge,
    key: PlantKey,
    *,
    challenge_path: str | Path,
    key_path: str | Path,
) -> tuple[Path, Path]:
    """Write public challenge and private key strictly to separate files."""
    cp = Path(challenge_path).resolve()
    kp = Path(key_path).resolve()
    if cp == kp:
        raise PlantError("challenge_path and key_path must be distinct files")
    if key.challenge_digest != challenge.challenge_digest:
        raise PlantError("challenge and key digests do not match")
    return save_plant_challenge(challenge, cp), save_plant_key(key, kp)
