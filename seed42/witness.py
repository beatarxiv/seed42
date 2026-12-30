"""The witness record: a typed, validated description of one claimed match.

A witness says: these published values, in this order, are this stream at this seed,
passed through this transform. Nothing in it is trusted; `verify.py` replays it.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from enum import Enum
from pathlib import Path
from typing import Any, Mapping

from .generators import MAX_SKIP_WORDS, STREAMS
from .transforms import TRANSFORMS

SCHEMA = "seed42/1"
MAX_VALUE_CHARS = 64
MAX_VALUE_EXPONENT = 400  # beyond the range of a float64 in either direction
_NUMBER = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]{1,3})?")


class WitnessError(ValueError):
    """The record is malformed. Raised before any replay is attempted."""


class SourceKind(str, Enum):
    SYNTHETIC = "synthetic"  # made for tests and benchmarks; names no paper
    PUBLISHED = "published"  # values taken from a paper, figure or data deposit
    SEALED = "sealed"  # a published source that is not named yet: ranks and a commitment only


class Disclosure(str, Enum):
    """What the source says about the values. A match shows only that a program can print them."""

    SYNTHETIC = "synthetic"
    SEALED = "sealed"  # source withheld until the people concerned have been told
    UNREVIEWED = "unreviewed"  # matched; nobody has read the paper's methods yet
    DISCLOSED = "disclosed"  # the paper says the values are simulated
    BENIGN = "benign"  # plot jitter, bootstrap draws, illustrative figure
    UNDISCLOSED = "undisclosed"  # presented as measured, no disclosure found


class ClaimKind(str, Enum):
    RECIPE = "recipe"  # transform and its parameters are given; replay must reproduce every value
    RANK = "rank"  # only the ordering is claimed: values are some monotone function of the draws


@dataclass(frozen=True)
class Value:
    """A published number, kept with the precision it was published at."""

    text: str
    number: float
    half_width: float  # half a unit in the last printed (or pinned) digit
    decimal: Decimal
    exponent: int  # decimal exponent of the rounding quantum (e.g. -2 for 0.01)

    def __float__(self) -> float:
        return self.number


@dataclass(frozen=True)
class Claim:
    kind: ClaimKind
    stream: str
    seed: int
    skip_words: int
    transform: str | None
    a: float | None
    b: float | None


@dataclass(frozen=True)
class Notification:
    """Record that the people concerned were told before the finding was listed."""

    channel: str
    date: str
    link: str | None


@dataclass(frozen=True)
class Witness:
    id: str
    program: str  # witnesses from one source with the same program are blocks of one run
    source_kind: SourceKind
    citation: str
    locator: str
    disclosure: Disclosure
    commitment: str | None  # sealed sources: SHA-256 of the salted full witness (seal.py)
    values: tuple[Value, ...]
    claim: Claim
    notification: Notification | None


def unique_fields(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Refuse a repeated JSON key. Readers disagree about which value counts."""
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise WitnessError("duplicate JSON field")
    return fields


def _require(obj: Mapping[str, Any], key: str, kind: type | tuple[type, ...], where: str) -> Any:
    if key not in obj:
        raise WitnessError(f"{where}: missing '{key}'")
    value = obj[key]
    if isinstance(value, bool) or not isinstance(value, kind):
        raise WitnessError(f"{where}: '{key}' has the wrong type")
    return value


def parse_value(text: Any, fixed_decimals: int | None = None) -> Value:
    if not isinstance(text, str):
        raise WitnessError("values must be strings, so the published precision is kept")
    # Decimal also reads underscores, surrounding whitespace and very large exponents.
    if len(text) > MAX_VALUE_CHARS or not _NUMBER.fullmatch(text):
        raise WitnessError(f"not a plain decimal number: {text[:MAX_VALUE_CHARS]!r}")
    try:
        dec = Decimal(text)
    except InvalidOperation as exc:
        raise WitnessError(f"not a number: {text!r}") from exc
    raw_exponent = int(dec.as_tuple().exponent)
    if abs(raw_exponent) > MAX_VALUE_EXPONENT:
        raise WitnessError(f"exponent out of range: {text!r}")
    if fixed_decimals is not None:
        if raw_exponent < -fixed_decimals:
            raise WitnessError(
                f"value {text!r} has more decimal places than pinned fixed_decimals={fixed_decimals}"
            )
        exponent = -fixed_decimals
    else:
        exponent = raw_exponent
    try:
        number = float(dec)
        half_width = 0.5 * (10.0**exponent)
    except OverflowError as exc:
        raise WitnessError(f"number out of float64 range: {text!r}") from exc
    if not math.isfinite(number) or not math.isfinite(half_width):
        raise WitnessError(f"number out of float64 range: {text!r}")
    return Value(text, number, half_width, dec, exponent)


def parse_claim(raw: Mapping[str, Any]) -> Claim:
    try:
        kind = ClaimKind(_require(raw, "kind", str, "claim"))
    except ValueError as exc:
        raise WitnessError(f"claim: unknown kind (use one of {[k.value for k in ClaimKind]})") from exc
    stream = _require(raw, "stream", str, "claim")
    if stream not in STREAMS:
        raise WitnessError(f"claim: unknown stream {stream!r} (known: {sorted(STREAMS)})")
    seed = _require(raw, "seed", int, "claim")
    if not -(2**31) <= seed < 2**32:
        raise WitnessError("claim: seed must fit in 32 bits")
    skip_words = raw.get("skip_words", 0)
    if (
        isinstance(skip_words, bool)
        or not isinstance(skip_words, int)
        or not 0 <= skip_words <= MAX_SKIP_WORDS
    ):
        raise WitnessError(f"claim: skip_words must be an integer in 0..{MAX_SKIP_WORDS}")
    if kind is ClaimKind.RANK:
        if "transform" in raw:
            raise WitnessError("claim: a rank claim names no transform")
        return Claim(kind, stream, seed, skip_words, None, None, None)
    tr = _require(raw, "transform", dict, "claim")
    name = _require(tr, "kind", str, "claim.transform")
    if name not in TRANSFORMS:
        raise WitnessError(f"claim.transform: unknown kind {name!r} (known: {sorted(TRANSFORMS)})")
    try:
        a = float(_require(tr, "a", (int, float), "claim.transform"))
        b = float(_require(tr, "b", (int, float), "claim.transform"))
    except OverflowError as exc:
        raise WitnessError("claim.transform: a and b must be finite numbers") from exc
    if not math.isfinite(a) or not math.isfinite(b):
        raise WitnessError("claim.transform: a and b must be finite numbers")
    if b == 0.0:
        raise WitnessError("claim.transform: b must be non-zero")
    return Claim(kind, stream, seed, skip_words, name, a, b)


def _parse_sealed(raw: Mapping[str, Any], source: Mapping[str, Any], claim: Claim) -> tuple[str, tuple[Value, ...]]:
    """A sealed witness may carry nothing that identifies or reconstructs its source."""
    leaks = [key for key in ("citation", "locator") if key in source] + [key for key in ("values",) if key in raw]
    if leaks:
        raise WitnessError(f"a sealed witness must not contain {leaks}")
    if claim.kind is not ClaimKind.RANK:
        raise WitnessError("a sealed witness makes a rank claim: a recipe's a and b would rebuild the values")
    commitment = _require(source, "commitment", str, "source")
    if len(commitment) != 64 or any(c not in "0123456789abcdef" for c in commitment):
        raise WitnessError("source.commitment must be 64 lowercase hex digits")
    ranks = _require(raw, "ranks", list, "witness")
    if any(isinstance(r, bool) or not isinstance(r, int) or r < 1 for r in ranks):
        raise WitnessError("ranks must be positive integers (equal ranks mark tied values)")
    return commitment, tuple(Value(str(r), float(r), 0.0, Decimal(r), 0) for r in ranks)


def parse_witness(raw: Mapping[str, Any]) -> Witness:
    if raw.get("schema") != SCHEMA:
        raise WitnessError(f"schema must be {SCHEMA!r}")
    source = _require(raw, "source", dict, "witness")
    try:
        source_kind = SourceKind(_require(source, "kind", str, "source"))
        disclosure = Disclosure(_require(raw, "disclosure", str, "witness"))
    except ValueError as exc:
        raise WitnessError(f"unknown source kind or disclosure: {exc}") from exc
    for paired in ("synthetic", "sealed"):
        if (source_kind.value == paired) != (disclosure.value == paired):
            raise WitnessError(f"disclosure '{paired}' goes with source kind '{paired}', and only with it")

    notification = None
    if "notification" in raw:
        note = _require(raw, "notification", dict, "witness")
        link = note.get("link")
        if link is not None and not isinstance(link, str):
            raise WitnessError("notification: 'link' must be a string")
        notification = Notification(
            _require(note, "channel", str, "notification"),
            _require(note, "date", str, "notification"),
            link,
        )
    if disclosure is Disclosure.UNDISCLOSED and notification is None:
        raise WitnessError(
            "an 'undisclosed' finding about a published source needs a 'notification' "
            "(who was told, and when) before it can be recorded"
        )

    claim = parse_claim(_require(raw, "claim", dict, "witness"))
    if source_kind is SourceKind.SEALED:
        commitment, values = _parse_sealed(raw, source, claim)
        citation = locator = ""
    else:
        if "ranks" in raw:
            raise WitnessError("'ranks' belong to a sealed witness; give 'values'")
        commitment = None
        values = tuple(parse_value(v) for v in _require(raw, "values", list, "witness"))
        citation = _require(source, "citation", str, "source")
        locator = _require(source, "locator", str, "source")
    if len(values) < 3:
        raise WitnessError("need at least 3 values")
    witness_id = _require(raw, "id", str, "witness")
    program = raw.get("program", witness_id)
    if not isinstance(program, str) or not program:
        raise WitnessError("'program' must be a non-empty string")
    return Witness(
        id=witness_id,
        program=program,
        source_kind=source_kind,
        citation=citation,
        locator=locator,
        disclosure=disclosure,
        commitment=commitment,
        values=values,
        claim=claim,
        notification=notification,
    )


def load_witness(path: str | Path) -> Witness:
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=unique_fields)
    except json.JSONDecodeError as exc:
        raise WitnessError(f"{path}: not valid JSON ({exc})") from exc
    if not isinstance(raw, dict):
        raise WitnessError(f"{path}: the top level must be an object")
    return parse_witness(raw)
