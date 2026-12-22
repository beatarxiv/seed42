"""Commit to a full Seed42 record or check its reveal.

Use --commitment-only with --salt-file for pre-notification secrecy. Its
public JSON contains only a format tag and a salted hash. Keep the full
record and salt private until disclosure is permitted. Verification binds
the record, but does not replay it or establish when it was committed.

The original one-argument command prints a rank witness and sends the salt
to stderr. That format reveals the seed, position and ranks. An indexed
corpus can identify the source from those ranks.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import secrets
import sys
from pathlib import Path
from typing import Any, Mapping, TypedDict

from .certificate import CERTIFICATE_SCHEMA, parse_certificate
from .plant import PLANT_KEY_SCHEMA, parse_plant_key
from .target import TARGET_SCHEMA, parse_target
from .witness import SCHEMA, SourceKind, WitnessError, parse_witness

COMMITMENT_SCHEMA = "seed42-commitment/1"


class Commitment(TypedDict):
    schema: str
    commitment: str


class CommitmentError(WitnessError):
    """Invalid commitment, full record or reveal."""


def dense_ranks(numbers: list[float]) -> list[int]:
    """1 for the smallest value, equal ranks for ties, no gaps."""
    position = {value: rank for rank, value in enumerate(sorted(set(numbers)), start=1)}
    return [position[value] for value in numbers]


def commitment(full: Mapping[str, Any], salt: str) -> str:
    """Legacy-compatible hash of the entire JSON object, including metadata."""
    canonical = json.dumps(full, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    return hashlib.sha256(f"{salt}\n{canonical}".encode("utf-8")).hexdigest()


def seal_commitment(full: Mapping[str, Any], salt: str) -> Commitment:
    """Validate a full record and emit no identifying data. Use a fresh secret salt."""
    if not isinstance(salt, str) or not salt.strip() or "\n" in salt or "\r" in salt:
        raise CommitmentError("a nonempty single-line secret salt is required")
    if not isinstance(full, Mapping):
        raise CommitmentError("expected a JSON object")
    schema = full.get("schema")
    try:
        if schema == TARGET_SCHEMA:
            parse_target(full)
        elif schema == CERTIFICATE_SCHEMA:
            parse_certificate(full)
        elif schema == PLANT_KEY_SCHEMA:
            parse_plant_key(full)
        elif schema == SCHEMA:
            if parse_witness(full).source_kind is SourceKind.SEALED:
                raise CommitmentError("expected a full witness")
        else:
            raise CommitmentError("unsupported record schema")
        digest = commitment(full, salt)
    except (ValueError, TypeError, OverflowError, RecursionError) as exc:
        raise CommitmentError("invalid full record") from exc
    return {"schema": COMMITMENT_SCHEMA, "commitment": digest}


def seal(full: Mapping[str, Any], salt: str) -> dict[str, Any]:
    """Legacy rank seal. Its rank pattern may be linkable to a source."""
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
    """Validate a commitment-only or legacy rank reveal, raising WitnessError on mismatch."""
    if sealed.get("schema") == COMMITMENT_SCHEMA:
        claimed = sealed.get("commitment")
        if (
            set(sealed) != {"schema", "commitment"}
            or not isinstance(claimed, str)
            or not claimed.isascii()
            or not secrets.compare_digest(claimed, seal_commitment(full, salt)["commitment"])
        ):
            raise CommitmentError("the revealed record differs from the commitment")
        return
    if sealed.get("schema") != SCHEMA or seal(full, salt) != dict(sealed):
        raise WitnessError("the revealed witness is not the one this sealed witness committed to")


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, value in pairs:
        if key in obj:
            raise CommitmentError("duplicate JSON key")
        obj[key] = value
    return obj


def _load(path: Path) -> dict[str, Any]:
    obj = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_object)
    if not isinstance(obj, dict):
        raise CommitmentError("expected a JSON object")
    return obj


def _write_salt(path: Path, salt: str) -> None:
    # Set restrictive permissions at creation and never overwrite an earlier secret.
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="ascii") as handle:
        handle.write(salt + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--commitment-only", action="store_true", help="emit a salted hash only")
    mode.add_argument("--check-reveal", type=Path, metavar="PUBLIC_JSON", help="verify a reveal")
    parser.add_argument("--salt-file", type=Path, help="secret salt file to create or read")
    parser.add_argument("record", type=Path, help="full private JSON record")
    try:
        args = parser.parse_args(argv)
        if (args.commitment_only or args.check_reveal is not None) != (args.salt_file is not None):
            parser.error("use --salt-file with --commitment-only or --check-reveal")
    except SystemExit as exc:
        return int(exc.code or 0)

    try:
        full = _load(args.record)
        if args.check_reveal is not None:
            public = _load(args.check_reveal)
            salt = args.salt_file.read_text(encoding="ascii").removesuffix("\n")
            check_reveal(public, full, salt)
            return 0
        if args.commitment_only:
            salt = secrets.token_hex(32)
            public = seal_commitment(full, salt)
            _write_salt(args.salt_file, salt)
        else:
            salt = secrets.token_hex(16)
            public = seal(full, salt)
            print(f"salt (keep private, needed for the reveal): {salt}", file=sys.stderr)
    except FileExistsError:
        print("Refusing to overwrite an existing salt file.", file=sys.stderr)
        return 1
    except (ValueError, OSError, RecursionError, OverflowError):
        # Validation exceptions can contain private fields or paths.
        print("Cannot read, seal or verify the supplied record and salt.", file=sys.stderr)
        return 1
    print(json.dumps(public, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
