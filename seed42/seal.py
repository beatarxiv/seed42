"""Seal a witness so it can be checked in public without naming its source.

Usage:  python3 -m seed42.seal <full witness.json>     prints the salt and the sealed witness

A full witness names a paper and holds its numbers. Publishing it before the authors have
been told is an accusation. A sealed witness keeps the part that can be verified and drops
the part that identifies:

  kept     the generator stream, seed and stream position; the ORDER of the values (ranks)
  dropped  the citation and locator, the values themselves, and the transform's a and b
           (a recipe's a and b would regenerate the values, which can then be searched for)
  added    a commitment: SHA-256 over a random salt and the full witness

Anyone can replay a sealed witness: the claimed seed either reproduces that ordering or it
does not. Nobody can tell which paper it is. When the source is later named, `check_reveal`
confirms the full witness is the one committed to, so the public record cannot be swapped.

The salt matters. Papers are a finite, guessable set; without a secret salt, someone could
hash candidate tables until one matched the commitment.
"""

from __future__ import annotations

import hashlib
import json
import secrets
import sys
from pathlib import Path
from typing import Any, Mapping

from .witness import SCHEMA, WitnessError, parse_witness


def dense_ranks(numbers: list[float]) -> list[int]:
    """1 for the smallest value, equal ranks for ties, no gaps."""
    position = {value: rank for rank, value in enumerate(sorted(set(numbers)), start=1)}
    return [position[value] for value in numbers]


def commitment(full: Mapping[str, Any], salt: str) -> str:
    canonical = json.dumps(full, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(f"{salt}\n{canonical}".encode("utf-8")).hexdigest()


def seal(full: Mapping[str, Any], salt: str) -> dict[str, Any]:
    """The public form of a full witness. Raises WitnessError if the full witness is invalid."""
    witness = parse_witness(full)
    digest = commitment(full, salt)
    return {
        "schema": SCHEMA,
        "id": f"sealed-{digest[:12]}",
        "source": {"kind": "sealed", "commitment": digest},
        "disclosure": "sealed",
        "ranks": dense_ranks([v.number for v in witness.values]),
        "claim": {
            "kind": "rank",
            "stream": witness.claim.stream,
            "seed": witness.claim.seed,
            "skip_words": witness.claim.skip_words,
        },
    }


def check_reveal(sealed: Mapping[str, Any], full: Mapping[str, Any], salt: str) -> None:
    """Raise WitnessError unless `full` with `salt` is exactly what `sealed` committed to."""
    if seal(full, salt) != dict(sealed):
        raise WitnessError("the revealed witness is not the one this sealed witness committed to")


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        print(__doc__.strip().splitlines()[2], file=sys.stderr)
        return 2
    try:
        full = json.loads(Path(argv[0]).read_text(encoding="utf-8"))
        salt = secrets.token_hex(16)
        sealed = seal(full, salt)
    except (WitnessError, json.JSONDecodeError) as exc:
        print(f"cannot seal {argv[0]}: {exc}", file=sys.stderr)
        return 1
    print(f"salt (keep private, needed for the reveal): {salt}", file=sys.stderr)
    print(json.dumps(sealed, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
