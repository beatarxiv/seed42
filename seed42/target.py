"""Versioned targets: pinned, independently resolved samples for certificates.

A target freezes the exact ordered values, shape, selection, precision and rounding rule
extracted from a source. Certificates bind to a target by (id, version, digest) rather
than supplying their own values, so a solver cannot substitute a different sample.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Iterable, Mapping

from .witness import MAX_VALUE_EXPONENT, SourceKind, Value, WitnessError, parse_value

TARGET_SCHEMA = "seed42-target/1"
MAX_TARGET_VALUES = 65_536  # the longest output of a seed42-program/1 program


class TargetError(ValueError):
    """The target record or target store is malformed."""


class RoundingRule(str, Enum):
    """How predicted numeric values are compared with pinned target values."""

    HALF_EVEN = "half_even"  # IEEE 754 / R round(): ties to even at the pinned quantum
    HALF_UP = "half_up"  # ties away from zero at the pinned quantum
    INTERVAL = "interval"  # within +/- half a unit in the last digit (plus float slack)


class PrecisionKind(str, Enum):
    """How each value's rounding quantum is determined."""

    PRINTED = "printed"  # use each stored decimal string's own printed exponent
    FIXED_DECIMALS = "fixed_decimals"  # every value was rounded to a fixed number of decimals


@dataclass(frozen=True)
class Precision:
    kind: PrecisionKind
    decimals: int | None = None

    def to_dict(self) -> dict[str, Any]:
        if self.kind is PrecisionKind.FIXED_DECIMALS:
            return {"kind": self.kind.value, "decimals": self.decimals}
        return {"kind": self.kind.value}


@dataclass(frozen=True)
class TargetSource:
    kind: SourceKind
    citation: str
    locator: str
    public: bool = False
    found_by: str | None = None
    curated_by: str | None = None
    hypothesis: str | None = None

    def to_dict(self) -> dict[str, str | bool]:
        """Keep attribution outside the digest and old unannotated targets unchanged."""
        record: dict[str, str | bool] = {
            "kind": self.kind.value, "citation": self.citation, "locator": self.locator,
        }
        if self.public:
            record["public"] = True
        if self.found_by:
            record["found_by"] = self.found_by
        if self.curated_by:
            record["curated_by"] = self.curated_by
        if self.hypothesis:
            record["hypothesis"] = self.hypothesis
        return record


@dataclass(frozen=True)
class Target:
    id: str
    version: int
    source: TargetSource
    shape: tuple[int, ...]
    selection: str
    precision: Precision
    rounding: RoundingRule
    values: tuple[Value, ...]
    digest: str

    @property
    def key(self) -> tuple[str, int]:
        return (self.id, self.version)


def _require(obj: Mapping[str, Any], key: str, kind: type | tuple[type, ...], where: str) -> Any:
    if key not in obj:
        raise TargetError(f"{where}: missing '{key}'")
    value = obj[key]
    if isinstance(value, bool) or not isinstance(value, kind):
        raise TargetError(f"{where}: '{key}' has the wrong type")
    return value


def target_digest(
    *,
    target_id: str,
    version: int,
    shape: tuple[int, ...],
    selection: str,
    precision: Precision,
    rounding: RoundingRule,
    values: tuple[Value, ...],
) -> str:
    """SHA-256 digest of the canonical pinned target specification."""
    payload = {
        "schema": TARGET_SCHEMA,
        "id": target_id,
        "version": version,
        "shape": list(shape),
        "selection": selection,
        "precision": precision.to_dict(),
        "rounding": rounding.value,
        "values": [v.text for v in values],
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _parse_precision(raw: Mapping[str, Any]) -> Precision:
    try:
        kind = PrecisionKind(_require(raw, "kind", str, "precision"))
    except ValueError as exc:
        raise TargetError(
            f"precision: unknown kind (use one of {[k.value for k in PrecisionKind]})"
        ) from exc
    if kind is PrecisionKind.PRINTED:
        if "decimals" in raw and raw["decimals"] is not None:
            raise TargetError("precision: 'printed' takes no 'decimals'")
        return Precision(kind, None)
    decimals = _require(raw, "decimals", int, "precision")
    if not 0 <= decimals <= MAX_VALUE_EXPONENT:
        raise TargetError(f"precision: 'decimals' must be in 0..{MAX_VALUE_EXPONENT}")
    return Precision(kind, decimals)


def _annotation(source: Mapping[str, Any], key: str, limit: int) -> str | None:
    if key not in source:
        return None
    value = _require(source, key, str, "source")
    if not value.strip() or not value.isprintable() or len(value) > limit:
        raise TargetError(f"source.{key}: expected one nonempty line of at most {limit} characters")
    return value


def parse_target(raw: Mapping[str, Any]) -> Target:
    if raw.get("schema") != TARGET_SCHEMA:
        raise TargetError(f"schema must be {TARGET_SCHEMA!r}")
    target_id = _require(raw, "id", str, "target")
    if not target_id or not target_id.isprintable():
        raise TargetError("target: 'id' must be one nonempty line")
    version = _require(raw, "version", int, "target")
    if version < 1:
        raise TargetError("target: 'version' must be >= 1")

    src = _require(raw, "source", dict, "target")
    try:
        source_kind = SourceKind(_require(src, "kind", str, "source"))
    except ValueError as exc:
        raise TargetError(f"source: unknown kind ({exc})") from exc
    if source_kind is SourceKind.SEALED:
        raise TargetError("source: a target cannot have kind 'sealed'")
    public = src.get("public", False)
    if not isinstance(public, bool):
        raise TargetError("source.public: expected a boolean")
    source = TargetSource(
        kind=source_kind,
        citation=_require(src, "citation", str, "source"),
        locator=_require(src, "locator", str, "source"),
        public=public,
        found_by=_annotation(src, "found_by", 100),
        curated_by=_annotation(src, "curated_by", 100),
        hypothesis=_annotation(src, "hypothesis", 1200),
    )

    raw_shape = _require(raw, "shape", list, "target")
    if not raw_shape or any(isinstance(d, bool) or not isinstance(d, int) or d < 1 for d in raw_shape):
        raise TargetError("target: 'shape' must be a non-empty list of positive integers")
    shape = tuple(raw_shape)

    selection = _require(raw, "selection", str, "target")
    if not selection:
        raise TargetError("target: 'selection' must be non-empty")

    precision = _parse_precision(_require(raw, "precision", dict, "target"))
    try:
        rounding = RoundingRule(_require(raw, "rounding", str, "target"))
    except ValueError as exc:
        raise TargetError(
            f"target: unknown rounding (use one of {[r.value for r in RoundingRule]})"
        ) from exc

    raw_values = _require(raw, "values", list, "target")
    if len(raw_values) > MAX_TARGET_VALUES:
        raise TargetError(f"target: at most {MAX_TARGET_VALUES} values")
    try:
        values = tuple(parse_value(v, fixed_decimals=precision.decimals) for v in raw_values)
    except WitnessError as exc:
        raise TargetError(str(exc)) from exc
    if len(values) < 3:
        raise TargetError("target: need at least 3 values")
    if math.prod(shape) != len(values):
        raise TargetError(f"target: shape {shape} expects {math.prod(shape)} values, got {len(values)}")

    digest = target_digest(
        target_id=target_id,
        version=version,
        shape=shape,
        selection=selection,
        precision=precision,
        rounding=rounding,
        values=values,
    )
    if "digest" in raw:
        declared = _require(raw, "digest", str, "target")
        if declared != digest:
            raise TargetError("target: declared 'digest' does not match pinned target contents")

    return Target(
        id=target_id,
        version=version,
        source=source,
        shape=shape,
        selection=selection,
        precision=precision,
        rounding=rounding,
        values=values,
        digest=digest,
    )


def _unique_fields(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    # Conflicting release flags must never resolve to the last value by accident.
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise TargetError("duplicate target field")
    return fields


def load_target(path: str | Path) -> Target:
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=_unique_fields)
    except json.JSONDecodeError as exc:
        raise TargetError(f"{path}: not valid JSON ({exc})") from exc
    if not isinstance(raw, dict):
        raise TargetError(f"{path}: the top level must be an object")
    return parse_target(raw)


class TargetStore:
    """Independent registry of versioned targets, resolved outside any submission."""

    def __init__(self, targets: Iterable[Target] = ()) -> None:
        self._by_key: dict[tuple[str, int], Target] = {}
        for target in targets:
            self.add(target)

    def add(self, target: Target) -> None:
        existing = self._by_key.get(target.key)
        if existing is not None and existing.digest != target.digest:
            raise TargetError(
                f"conflicting definitions for target {target.id!r} version {target.version}"
            )
        self._by_key[target.key] = target

    def resolve(self, target_id: str, version: int) -> Target | None:
        return self._by_key.get((target_id, version))

    def __len__(self) -> int:
        return len(self._by_key)

    @classmethod
    def from_paths(cls, paths: Iterable[str | Path]) -> TargetStore:
        store = cls()
        for raw_path in paths:
            path = Path(raw_path)
            if path.is_dir():
                files = sorted(path.rglob("*.json"))
            elif path.is_file():
                files = [path]
            else:
                raise TargetError(f"target path does not exist: {path}")
            for file in files:
                store.add(load_target(file))
        return store
