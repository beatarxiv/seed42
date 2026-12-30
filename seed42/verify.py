"""Replay a witness or target-bound certificate and report replay kind and bit score.

Usage:  python3 -m seed42.verify witnesses/synthetic/*.json
        python3 -m seed42.verify --targets targets/synthetic certificates/synthetic/*.json

Two checks, both deterministic:

1. Replay. Regenerate the claimed draws (or run a safe `seed42-program/1` program) and
   compare them with the target values: a recipe or program claim must reproduce every
   value under the rounding rule (`exact_values`); a rank claim checks only relative
   ordering, allowing ties and reversal (`order_only`). Target-bound certificates resolve
   their values independently from a target store and must match the target's pinned
   `(id, version, digest)`.
2. Evidence / MDL score. For recipe and rank claims, count bits of surprise beyond the
   discrete search charged by the verifier. For program claims, compare exact canonical
   bytecode + patch bits against the frozen baseline encoding (`bits_saved`). Neither
   deterministic benchmark statistic is a calibrated probability of misconduct across
   multiple targets or adaptive searches.
"""

from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass
from decimal import Decimal
from enum import Enum
from pathlib import Path

from .certificate import (
    CERTIFICATE_SCHEMA,
    Certificate,
    CertificateClaim,
    CertificateError,
    ProgramClaim,
    parse_certificate,
)
from .generators import STREAMS, draws
from .program import (
    MdlBreakdown,
    ProgramError,
    apply_patches,
    encode_patches,
    encode_program,
    mdl_breakdown,
    parse_program,
    run_program,
)
from .score import matches_target_value
from .target import RoundingRule, Target, TargetError, TargetStore
from .transforms import TRANSFORMS
from .witness import SCHEMA as WITNESS_SCHEMA
from .witness import Claim, ClaimKind, Value, Witness, WitnessError, parse_witness, unique_fields

MATCH_EXCESS_BITS = 10.0
STRONG_EXCESS_BITS = 30.0
FITTED_PARAMETERS = 2  # a and b were chosen to fit, so two points carry no evidence
_RELATIVE_SLACK = 1e-9  # floating-point slack on the interval rounding half-width


class Outcome(str, Enum):
    STRONG = "strong"
    MATCH = "match"
    WEAK = "weak"  # replays, but too short or too coarse to clear the bit threshold
    MISMATCH = "mismatch"  # does not replay or fails target binding


class ReplayKind(str, Enum):
    EXACT_VALUES = "exact_values"  # every value matched numerically without patches
    PATCHED = "patched"  # every value matched numerically using explicit patches
    ORDER_ONLY = "order_only"  # relative order matched (ties and reversal allowed); values not replayed
    NONE = "none"  # replay failed or target binding failed


class FailureReason(str, Enum):
    VALUE_MISMATCH = "value_mismatch"
    ORDER_MISMATCH = "order_mismatch"
    TARGET_NOT_FOUND = "target_not_found"
    TARGET_DIGEST_MISMATCH = "target_digest_mismatch"
    PROGRAM_ERROR = "program_error"
    SHAPE_MISMATCH = "shape_mismatch"
    INTERVAL_ROUNDING = "interval_rounding"


@dataclass(frozen=True)
class Verdict:
    outcome: Outcome
    evidence_bits: float
    search_bits: float
    mismatches: tuple[int, ...]  # positions that fail to replay
    detail: str
    replay_kind: ReplayKind = ReplayKind.NONE
    failure_reason: FailureReason | None = None
    mdl: MdlBreakdown | None = None

    @property
    def excess_bits(self) -> float:
        return self.evidence_bits - self.search_bits

    @property
    def ok(self) -> bool:
        return self.outcome in (Outcome.STRONG, Outcome.MATCH)


def search_bits(claim: CertificateClaim) -> float:
    """Bits charged to the claim (search space for recipe/rank; bytecode + patches for program)."""
    if isinstance(claim, ProgramClaim):
        prog_bytes = len(encode_program(claim.source))
        patch_bytes = len(encode_patches(claim.patches))
        return float((prog_bytes + patch_bytes) * 8)
    spec = STREAMS[claim.stream]
    return spec.seed_bits + math.log2(len(STREAMS)) + math.log2(claim.skip_words + 1)


def _matches_value(predicted: float, value: Value, rounding: RoundingRule) -> bool:
    return matches_target_value(predicted, value, rounding)


def _interval_width(transform_name: str, value: Value) -> float:
    """Linear-scale width of `value`'s rounding bin without float64 `y + h` cancellation."""
    if transform_name == "affine":
        return 2.0 * value.half_width
    if transform_name == "exp_affine":
        if value.decimal <= Decimal("0.5").scaleb(value.exponent):
            raise ValueError("log of a non-positive value")
        r = value.half_width / value.number
        if r >= 1.0:
            raise ValueError("log of a non-positive value")
        return math.log1p(r) - math.log1p(-r)
    transform = TRANSFORMS[transform_name]
    return transform.inverse(value.number + value.half_width) - transform.inverse(
        value.number - value.half_width
    )


def _recipe(
    values: tuple[Value, ...],
    claim: Claim,
    z: list[float],
    rounding: RoundingRule = RoundingRule.INTERVAL,
) -> tuple[float, tuple[int, ...]]:
    assert claim.transform is not None and claim.a is not None and claim.b is not None
    transform = TRANSFORMS[claim.transform]
    peak = STREAMS[claim.stream].peak_density
    mismatches: list[int] = []
    bits: list[float] = []
    for i, (value, zi) in enumerate(zip(values, z)):
        predicted = transform.forward(claim.a + claim.b * zi)
        if not _matches_value(predicted, value, rounding):
            mismatches.append(i)
            continue
        # Chance that an unrelated draw falls in this value's rounding interval, seen on the
        # linear scale a + b*z: interval width times the largest density of b*z.
        try:
            width = _interval_width(claim.transform, value)
        except ValueError:
            bits.append(0.0)  # interval leaves the transform's range: count no evidence
            continue
        if not math.isfinite(width) or width <= 0.0:
            bits.append(0.0)
            continue
        chance = min(1.0, abs(width) * peak / abs(claim.b))
        if not math.isfinite(chance) or chance <= 0.0:
            bits.append(0.0)
            continue
        bits.append(-math.log2(chance))
    # The fitted parameters could always be made to hit two points: drop the two best.
    kept = sorted(bits)[: max(0, len(bits) - FITTED_PARAMETERS)]
    return sum(kept), tuple(mismatches)


def _rank(values: tuple[Value, ...], z: list[float]) -> tuple[float, tuple[int, ...]]:
    """Ordering only. Ties between published values (rounding) constrain nothing."""
    n = len(values)
    groups: dict[float, list[int]] = {}
    for i, value in enumerate(values):
        groups.setdefault(value.number, []).append(i)
    ordered = [groups[key] for key in sorted(groups)]
    if len(ordered) < 2:
        return 0.0, tuple(range(n))
    violations: dict[int, set[int]] = {+1: set(), -1: set()}
    for direction in (+1, -1):
        # Every draw of a lower group must sit below every draw of the next group up.
        for lower, upper in zip(ordered, ordered[1:]):
            top = max(lower, key=lambda i: direction * z[i])
            bottom = min(upper, key=lambda i: direction * z[i])
            if not direction * z[top] < direction * z[bottom]:
                violations[direction].add(max(top, bottom))
    best = min(violations.values(), key=len)
    # P(a random ordering agrees) = prod(tie group sizes!) / n!, times 2 for the direction.
    log2_orderings = math.lgamma(n + 1) / math.log(2)
    log2_ties = sum(math.lgamma(len(g) + 1) for g in ordered) / math.log(2)
    return log2_orderings - log2_ties - 1.0, tuple(sorted(best))


def _verify_claim(
    values: tuple[Value, ...],
    claim: Claim,
    rounding: RoundingRule,
    target_label: str | None = None,
) -> Verdict:
    z = draws(claim.stream, claim.seed, len(values), claim.skip_words)
    if claim.kind is ClaimKind.RECIPE:
        evidence, mismatches = _recipe(values, claim, z, rounding=rounding)
        replay_kind = ReplayKind.EXACT_VALUES
        failure_reason = FailureReason.VALUE_MISMATCH
    else:
        evidence, mismatches = _rank(values, z)
        replay_kind = ReplayKind.ORDER_ONLY
        failure_reason = FailureReason.ORDER_MISMATCH
    charged = search_bits(claim)
    replay = STREAMS[claim.stream].replay_hint.format(seed=claim.seed)
    target_note = f" on {target_label}" if target_label else ""
    if mismatches:
        what = "values do not replay numerically" if claim.kind is ClaimKind.RECIPE else "order constraints fail"
        return Verdict(
            outcome=Outcome.MISMATCH,
            evidence_bits=0.0,
            search_bits=charged,
            mismatches=mismatches,
            detail=f"{len(mismatches)} of {len(z)} {what}{target_note} ({replay})",
            replay_kind=ReplayKind.NONE,
            failure_reason=failure_reason,
        )
    excess = evidence - charged
    outcome = (
        Outcome.STRONG if excess >= STRONG_EXCESS_BITS
        else Outcome.MATCH if excess >= MATCH_EXCESS_BITS
        else Outcome.WEAK
    )
    if replay_kind is ReplayKind.EXACT_VALUES:
        detail = (
            f"exact numerical replay ({rounding.value}): {len(z)}/{len(z)} values{target_note} "
            f"({replay}); excess {excess:.1f} bits"
        )
    else:
        detail = (
            f"order-only agreement (values not replayed): {len(z)}/{len(z)} ranks{target_note} "
            f"({replay}); excess {excess:.1f} bits"
        )
    return Verdict(
        outcome=outcome,
        evidence_bits=evidence,
        search_bits=charged,
        mismatches=(),
        detail=detail,
        replay_kind=replay_kind,
        failure_reason=None,
    )


def _verify_program_claim(target: Target, claim: ProgramClaim, target_label: str) -> Verdict:
    if target.rounding is RoundingRule.INTERVAL:
        # 0.5 lies within half a unit of both 0 and 1, so a constant could "replay" coin flips.
        return Verdict(
            outcome=Outcome.MISMATCH,
            evidence_bits=0.0,
            search_bits=search_bits(claim),
            mismatches=(),
            detail=f"{target_label} uses interval rounding; a program claim needs half_even or half_up",
            replay_kind=ReplayKind.NONE,
            failure_reason=FailureReason.INTERVAL_ROUNDING,
        )
    try:
        prog = parse_program(claim.source)
        mdl = mdl_breakdown(prog, target, patches=claim.patches)
        output = run_program(prog)
    except ProgramError as exc:
        return Verdict(
            outcome=Outcome.MISMATCH,
            evidence_bits=0.0,
            search_bits=search_bits(claim),
            mismatches=(),
            detail=f"program execution failed on {target_label}: {exc}",
            replay_kind=ReplayKind.NONE,
            failure_reason=FailureReason.PROGRAM_ERROR,
        )

    n = len(target.values)
    if output.shape not in (target.shape, (n,)):
        return Verdict(
            outcome=Outcome.MISMATCH,
            evidence_bits=0.0,
            search_bits=mdl.total_bits,
            mismatches=(),
            detail=(
                f"program output shape {output.shape} ({len(output.values)} values) "
                f"does not match target {target_label} shape {target.shape} ({n} values)"
            ),
            replay_kind=ReplayKind.NONE,
            failure_reason=FailureReason.SHAPE_MISMATCH,
            mdl=mdl,
        )

    try:
        predicted = apply_patches(output.values, claim.patches)
    except ProgramError as exc:
        return Verdict(
            outcome=Outcome.MISMATCH,
            evidence_bits=0.0,
            search_bits=mdl.total_bits,
            mismatches=(),
            detail=f"patch application failed on {target_label}: {exc}",
            replay_kind=ReplayKind.NONE,
            failure_reason=FailureReason.PROGRAM_ERROR,
            mdl=mdl,
        )

    mismatches = tuple(
        i
        for i, (pred, val) in enumerate(zip(predicted, target.values))
        if not _matches_value(pred, val, target.rounding)
    )
    if mismatches:
        return Verdict(
            outcome=Outcome.MISMATCH,
            evidence_bits=0.0,
            search_bits=mdl.total_bits,
            mismatches=mismatches,
            detail=(
                f"{len(mismatches)} of {n} values do not replay numerically on {target_label} "
                f"({claim.grammar})"
            ),
            replay_kind=ReplayKind.NONE,
            failure_reason=FailureReason.VALUE_MISMATCH,
            mdl=mdl,
        )

    bits_saved = mdl.bits_saved
    outcome = (
        Outcome.STRONG if bits_saved >= STRONG_EXCESS_BITS
        else Outcome.MATCH if bits_saved >= MATCH_EXCESS_BITS
        else Outcome.WEAK
    )
    patch_indices = set(output.patch_indices) | {idx for idx, _ in claim.patches}
    has_patches = bool(patch_indices)
    replay_kind = ReplayKind.PATCHED if has_patches else ReplayKind.EXACT_VALUES
    patch_note = (
        f", {len(patch_indices)} patch{'es' if len(patch_indices) != 1 else ''}"
        if patch_indices
        else ""
    )
    replay_label = (
        "patched lossless reconstruction" if has_patches else "exact numerical replay"
    )
    detail = (
        f"{replay_label} ({target.rounding.value}): {n}/{n} values on {target_label} "
        f"(program {mdl.program_bits:.0f}b + patches {mdl.patch_bits:.0f}b vs baseline "
        f"{mdl.baseline_bits:.0f}b; saved {bits_saved:.1f} bits{patch_note})"
    )
    return Verdict(
        outcome=outcome,
        evidence_bits=mdl.baseline_bits,
        search_bits=mdl.total_bits,
        mismatches=(),
        detail=detail,
        replay_kind=replay_kind,
        failure_reason=None,
        mdl=mdl,
    )


def verify(witness: Witness) -> Verdict:
    return _verify_claim(witness.values, witness.claim, rounding=RoundingRule.INTERVAL)


def verify_certificate(certificate: Certificate, targets: TargetStore) -> Verdict:
    """Resolve the referenced target independently and replay the certificate against it."""
    charged = search_bits(certificate.claim)
    ref = certificate.target
    target_label = f"{ref.id}@v{ref.version}"
    target = targets.resolve(ref.id, ref.version)
    if target is None:
        return Verdict(
            outcome=Outcome.MISMATCH,
            evidence_bits=0.0,
            search_bits=charged,
            mismatches=(),
            detail=f"target {target_label} not found in target store",
            replay_kind=ReplayKind.NONE,
            failure_reason=FailureReason.TARGET_NOT_FOUND,
        )
    if target.digest != ref.digest:
        return Verdict(
            outcome=Outcome.MISMATCH,
            evidence_bits=0.0,
            search_bits=charged,
            mismatches=(),
            detail=(
                f"target digest mismatch for {target_label}: "
                f"certificate pins {ref.digest[:12]}, store has {target.digest[:12]}"
            ),
            replay_kind=ReplayKind.NONE,
            failure_reason=FailureReason.TARGET_DIGEST_MISMATCH,
        )
    if isinstance(certificate.claim, ProgramClaim):
        return _verify_program_claim(target, certificate.claim, target_label=target_label)
    return _verify_claim(
        target.values,
        certificate.claim,
        rounding=target.rounding,
        target_label=target_label,
    )


def _parse_cli_args(argv: list[str]) -> tuple[list[str], list[str]] | None:
    target_paths: list[str] = []
    record_paths: list[str] = []
    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg == "--targets":
            if i + 1 >= len(argv):
                return None
            target_paths.append(argv[i + 1])
            i += 2
        elif arg.startswith("--targets="):
            target_paths.append(arg.split("=", 1)[1])
            i += 1
        elif arg.startswith("-"):
            return None
        else:
            record_paths.append(arg)
            i += 1
    if not record_paths:
        return None
    return target_paths, record_paths


def main(argv: list[str] | None = None) -> int:
    if argv is None:
        argv = sys.argv[1:]
    parsed = _parse_cli_args(argv)
    if parsed is None:
        print(__doc__.strip().splitlines()[2], file=sys.stderr)
        return 2
    target_paths, record_paths = parsed
    try:
        store = TargetStore.from_paths(target_paths) if target_paths else TargetStore()
    except TargetError as exc:
        print(f"INVALID TARGETS: {exc}", file=sys.stderr)
        return 2

    failed = 0
    for path in record_paths:
        try:
            raw = json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=unique_fields)
            if not isinstance(raw, dict):
                raise WitnessError(f"{path}: the top level must be an object")
            schema = raw.get("schema")
            if schema == CERTIFICATE_SCHEMA:
                cert = parse_certificate(raw)
                record_id = cert.id
                verdict = verify_certificate(cert, store)
            elif schema == WITNESS_SCHEMA:
                witness = parse_witness(raw)
                record_id = witness.id
                verdict = verify(witness)
            else:
                raise WitnessError(f"schema must be {WITNESS_SCHEMA!r} or {CERTIFICATE_SCHEMA!r}")
        except (WitnessError, CertificateError, json.JSONDecodeError) as exc:
            print(f"INVALID   {path}: {exc}")
            failed += 1
            continue
        if verdict.mdl is not None:
            score_tag = (
                f"[mdl {verdict.mdl.total_bits:.1f}/{verdict.mdl.baseline_bits:.1f} bits, "
                f"saved {verdict.mdl.bits_saved:.1f}]"
            )
        else:
            score_tag = f"[evidence {verdict.evidence_bits:.1f} bits, search {verdict.search_bits:.1f}]"
        print(
            f"{verdict.outcome.value.upper():<9} {verdict.replay_kind.value:<12} {record_id}: "
            f"{verdict.detail} {score_tag}"
        )
        failed += not verdict.ok
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
