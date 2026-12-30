"""Target-bound certificate records.

Unlike legacy `seed42/1` witnesses, a `seed42-certificate/1` record carries no values or
ranks of its own. It references an independently stored versioned target by
`(id, version, digest)` and attaches a claim (`recipe`, `rank`, or `program`) to be
replayed against that target.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from enum import Enum
from pathlib import Path
from typing import Any, Mapping

from .program import PROGRAM_SCHEMA, ProgramError, normalize_patches, parse_program
from .witness import Claim, WitnessError, parse_claim, unique_fields

CERTIFICATE_SCHEMA = "seed42-certificate/1"


class CertificateError(ValueError):
    """The certificate record is malformed."""


class ProgramClaimKind(str, Enum):
    """Claim kind for a target-bound `seed42-program/1` vector program."""

    PROGRAM = "program"


@dataclass(frozen=True)
class ProgramClaim:
    """A target-bound claim expressed in the safe `seed42-program/1` DSL."""

    kind: ProgramClaimKind
    source: str
    grammar: str = PROGRAM_SCHEMA
    patches: tuple[tuple[int, float], ...] = ()


CertificateClaim = Claim | ProgramClaim


@dataclass(frozen=True)
class TargetRef:
    """Reference pinning a certificate to one versioned target."""

    id: str
    version: int
    digest: str


@dataclass(frozen=True)
class Certificate:
    id: str
    program: str
    target: TargetRef
    claim: CertificateClaim


def _require(obj: Mapping[str, Any], key: str, kind: type | tuple[type, ...], where: str) -> Any:
    if key not in obj:
        raise CertificateError(f"{where}: missing '{key}'")
    value = obj[key]
    if isinstance(value, bool) or not isinstance(value, kind):
        raise CertificateError(f"{where}: '{key}' has the wrong type")
    return value


def _parse_target_ref(raw: Mapping[str, Any]) -> TargetRef:
    target_id = _require(raw, "id", str, "target")
    if not target_id:
        raise CertificateError("target: 'id' must be non-empty")
    version = _require(raw, "version", int, "target")
    if version < 1:
        raise CertificateError("target: 'version' must be >= 1")
    digest = _require(raw, "digest", str, "target")
    if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise CertificateError("target: 'digest' must be 64 lowercase hex digits")
    return TargetRef(id=target_id, version=version, digest=digest)


def _parse_patch_value(raw_val: Any, key: str) -> float:
    if isinstance(raw_val, bool):
        raise CertificateError(f"claim.patches[{key!r}]: boolean is not a valid patch value")
    if isinstance(raw_val, (int, float)):
        val = float(raw_val)
    elif isinstance(raw_val, str):
        try:
            dec = Decimal(raw_val)
        except InvalidOperation as exc:
            raise CertificateError(f"claim.patches[{key!r}]: not a valid number ({raw_val!r})") from exc
        if not dec.is_finite():
            raise CertificateError(f"claim.patches[{key!r}]: must be finite")
        val = float(dec)
    else:
        raise CertificateError(f"claim.patches[{key!r}]: expected a number or decimal string")
    if not math.isfinite(val):
        raise CertificateError(f"claim.patches[{key!r}]: must be finite")
    return val


def _parse_program_claim(raw: Mapping[str, Any]) -> ProgramClaim:
    forbidden = [k for k in ("values", "ranks") if k in raw]
    if forbidden:
        raise CertificateError(f"claim: a program claim must not contain {forbidden}")
    grammar = raw.get("grammar", PROGRAM_SCHEMA)
    if not isinstance(grammar, str) or grammar != PROGRAM_SCHEMA:
        raise CertificateError(f"claim: 'grammar' must be {PROGRAM_SCHEMA!r}")
    source = _require(raw, "source", str, "claim")
    try:
        parsed = parse_program(source)
    except ProgramError as exc:
        raise CertificateError(f"claim.source: {exc}") from exc

    patches: tuple[tuple[int, float], ...] = ()
    if "patches" in raw and raw["patches"] is not None:
        raw_patches = _require(raw, "patches", dict, "claim")
        pairs: list[tuple[int, float]] = []
        for raw_key, raw_val in raw_patches.items():
            if not isinstance(raw_key, str) or not raw_key.isdigit() or (
                len(raw_key) > 1 and raw_key.startswith("0")
            ):
                raise CertificateError(
                    f"claim.patches: key {raw_key!r} must be a canonical non-negative integer string"
                )
            idx = int(raw_key)
            pairs.append((idx, _parse_patch_value(raw_val, raw_key)))
        try:
            patches = normalize_patches(pairs)
        except ProgramError as exc:
            raise CertificateError(f"claim.patches: {exc}") from exc

    return ProgramClaim(
        kind=ProgramClaimKind.PROGRAM,
        source=parsed.source,
        grammar=grammar,
        patches=patches,
    )


def parse_certificate(raw: Mapping[str, Any]) -> Certificate:
    if raw.get("schema") != CERTIFICATE_SCHEMA:
        raise CertificateError(f"schema must be {CERTIFICATE_SCHEMA!r}")
    forbidden = [k for k in ("values", "ranks") if k in raw]
    if forbidden:
        raise CertificateError(
            f"a target-bound certificate must not supply {forbidden}; values are resolved from the target"
        )
    cert_id = _require(raw, "id", str, "certificate")
    if not cert_id or not cert_id.isprintable():
        raise CertificateError("certificate: 'id' must be one nonempty line")
    program = raw.get("program", cert_id)
    if not isinstance(program, str) or not program:
        raise CertificateError("certificate: 'program' must be a non-empty string")
    target = _parse_target_ref(_require(raw, "target", dict, "certificate"))
    raw_claim = _require(raw, "claim", dict, "certificate")
    if raw_claim.get("kind") == ProgramClaimKind.PROGRAM.value:
        claim: CertificateClaim = _parse_program_claim(raw_claim)
    else:
        try:
            claim = parse_claim(raw_claim)
        except WitnessError as exc:
            raise CertificateError(str(exc)) from exc
    return Certificate(id=cert_id, program=program, target=target, claim=claim)


def load_certificate(path: str | Path) -> Certificate:
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=unique_fields)
    except json.JSONDecodeError as exc:
        raise CertificateError(f"{path}: not valid JSON ({exc})") from exc
    except WitnessError as exc:
        raise CertificateError(f"{path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise CertificateError(f"{path}: the top level must be an object")
    return parse_certificate(raw)
