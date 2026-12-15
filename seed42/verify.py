"""Replay a witness and decide whether the match could be chance.

Usage:  python3 -m seed42.verify witnesses/synthetic/*.json

Two checks, both deterministic:

1. Replay. Regenerate the claimed draws and compare them with the published values:
   a recipe claim must reproduce every value to the published precision; a rank claim
   must reproduce the ordering.
2. Evidence. Count the bits of surprise in the match and subtract the size of the search
   that could have found it. The verifier charges the generator's whole seed space, every
   stream it knows and every earlier stream position, whatever the witness says was
   searched, so a claim cannot look stronger by under-reporting its search.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from enum import Enum

from .generators import STREAMS, draws
from .transforms import TRANSFORMS
from .witness import Claim, ClaimKind, Value, Witness, WitnessError, load_witness

MATCH_EXCESS_BITS = 10.0  # fewer than 1 in 1,000 such searches match by chance
STRONG_EXCESS_BITS = 30.0  # fewer than 1 in 10^9; the bar for listing a published source
FITTED_PARAMETERS = 2  # a and b were chosen to fit, so two points carry no evidence
_RELATIVE_SLACK = 1e-9  # floating-point slack on the rounding half-width


class Outcome(str, Enum):
    STRONG = "strong"
    MATCH = "match"
    WEAK = "weak"  # replays, but too short or too coarse to rule out chance
    MISMATCH = "mismatch"  # does not replay


@dataclass(frozen=True)
class Verdict:
    outcome: Outcome
    evidence_bits: float
    search_bits: float
    mismatches: tuple[int, ...]  # positions that fail to replay
    detail: str

    @property
    def excess_bits(self) -> float:
        return self.evidence_bits - self.search_bits

    @property
    def ok(self) -> bool:
        return self.outcome in (Outcome.STRONG, Outcome.MATCH)


def search_bits(claim: Claim) -> float:
    """log2 of the number of (stream, seed, position) candidates the claim is one of."""
    spec = STREAMS[claim.stream]
    return spec.seed_bits + math.log2(len(STREAMS)) + math.log2(claim.skip_words + 1)


def _recipe(values: tuple[Value, ...], claim: Claim, z: list[float]) -> tuple[float, tuple[int, ...]]:
    assert claim.transform is not None and claim.a is not None and claim.b is not None
    transform = TRANSFORMS[claim.transform]
    peak = STREAMS[claim.stream].peak_density
    mismatches: list[int] = []
    bits: list[float] = []
    for i, (value, zi) in enumerate(zip(values, z)):
        predicted = transform.forward(claim.a + claim.b * zi)
        slack = value.half_width * (1.0 + _RELATIVE_SLACK) + abs(value.number) * 1e-12
        if not abs(predicted - value.number) <= slack:
            mismatches.append(i)
            continue
        # Chance that an unrelated draw falls in this value's rounding interval, seen on the
        # linear scale a + b*z: interval width times the largest density of b*z.
        try:
            width = transform.inverse(value.number + value.half_width) - transform.inverse(
                value.number - value.half_width
            )
        except ValueError:
            bits.append(0.0)  # interval leaves the transform's range: count no evidence
            continue
        chance = min(1.0, abs(width) * peak / abs(claim.b))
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


def verify(witness: Witness) -> Verdict:
    claim = witness.claim
    z = draws(claim.stream, claim.seed, len(witness.values), claim.skip_words)
    if claim.kind is ClaimKind.RECIPE:
        evidence, mismatches = _recipe(witness.values, claim, z)
    else:
        evidence, mismatches = _rank(witness.values, z)
    charged = search_bits(claim)
    replay = STREAMS[claim.stream].replay_hint.format(seed=claim.seed)
    if mismatches:
        return Verdict(Outcome.MISMATCH, 0.0, charged, mismatches,
                       f"{len(mismatches)} of {len(z)} values do not replay ({replay})")
    excess = evidence - charged
    outcome = (
        Outcome.STRONG if excess >= STRONG_EXCESS_BITS
        else Outcome.MATCH if excess >= MATCH_EXCESS_BITS
        else Outcome.WEAK
    )
    return Verdict(outcome, evidence, charged, (),
                   f"all {len(z)} values replay ({replay}); "
                   f"chance of a false match about 2^{-excess:.0f}")


def main(argv: list[str]) -> int:
    if not argv:
        print(__doc__.strip().splitlines()[2], file=sys.stderr)
        return 2
    failed = 0
    for path in argv:
        try:
            witness = load_witness(path)
            verdict = verify(witness)
        except WitnessError as exc:
            print(f"INVALID   {path}: {exc}")
            failed += 1
            continue
        print(f"{verdict.outcome.value.upper():<9} {witness.id}: {verdict.detail} "
              f"[evidence {verdict.evidence_bits:.1f} bits, search {verdict.search_bits:.1f}]")
        failed += not verdict.ok
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
