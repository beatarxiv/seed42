"""Compare reversible descriptions of the visible numbers, before anyone submits a model.

The decoder knows how many cells are visible. Their positions and reporting
precision belong to the dataset. Each stream includes its own method byte.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from enum import Enum
from itertools import pairwise

from .program import (
    _BASE_REPEAT, _decode_sleb128, _decode_uleb128, _encode_sleb128, _encode_uleb128,
    ProgramError, decode_baseline, encode_baseline,
)
from .target import Target

# Tags 0..2 are the original packed, repeated and binary64 literals.
_CHANGES = 3
_DECIMALS = 4
_PRINTING = 7
_TRIM_FRACTION = 8


@dataclass(frozen=True)
class Printing:
    """Only when a reported spelling differs from the number's usual printed form."""

    exceptions: tuple[tuple[int, str], ...] = ()
    trim_fraction: bool = False

    @staticmethod
    def _trim(text: str) -> str:
        """Keep a decimal place for whole readings, as in 346.0."""
        if "." not in text or "E" in text:
            return text
        shorter = text.rstrip("0")
        return shorter + "0" if shorter.endswith(".") else shorter

    @classmethod
    def describe(cls, numbers: Sequence[Decimal | None], printed: Sequence[str | None]) -> Printing:
        differences: list[tuple[int, str]] = []
        for i, (number, text) in enumerate(zip(numbers, printed, strict=True)):
            if (number is None) != (text is None):
                raise ProgramError("printed positions differ from the numerical series")
            if text is not None and str(number) != text:
                differences.append((i, text))
        if differences and all(cls._trim(str(v)) == text for v, text in zip(numbers, printed, strict=True)
                               if v is not None):
            return cls(trim_fraction=True)
        return cls(tuple(differences))

    def prefix(self) -> bytes:
        if self.trim_fraction:
            return bytes([_TRIM_FRACTION])
        if not self.exceptions:
            return b""
        buf = bytearray([_PRINTING])
        buf.extend(_encode_uleb128(len(self.exceptions)))
        for i, text in self.exceptions:
            value = text.encode("utf-8")
            buf.extend(_encode_uleb128(i) + _encode_uleb128(len(value)) + value)
        return bytes(buf)

    @classmethod
    def read(cls, data: bytes) -> tuple[Printing, bytes]:
        if data.startswith(bytes([_TRIM_FRACTION])):
            return cls(trim_fraction=True), data[1:]
        if not data.startswith(bytes([_PRINTING])):
            return cls(), data
        count, pos = _decode_uleb128(data, 1, max_value=len(data))
        exceptions: list[tuple[int, str]] = []
        for _ in range(count):
            i, pos = _decode_uleb128(data, pos)
            size, pos = _decode_uleb128(data, pos, max_value=len(data) - pos)
            if not size or pos + size >= len(data) or (exceptions and i <= exceptions[-1][0]):
                raise ProgramError("invalid printed form")
            try:
                exceptions.append((i, data[pos:pos + size].decode("utf-8")))
            except UnicodeDecodeError as exc:
                raise ProgramError("invalid printed form") from exc
            pos += size
        if not count:
            raise ProgramError("empty printed forms")
        return cls(tuple(exceptions)), data[pos:]

    def apply(self, numbers: Sequence[Decimal | None]) -> tuple[str | None, ...]:
        result = [str(v) if v is not None else None for v in numbers]
        if self.trim_fraction:
            return tuple(self._trim(text) if text is not None else None for text in result)
        for i, text in self.exceptions:
            try:
                if i >= len(numbers) or numbers[i] is None or Decimal(text) != numbers[i]:
                    raise ProgramError("printed form changes a value")
            except InvalidOperation as exc:
                raise ProgramError("invalid printed number") from exc
            result[i] = text
        return tuple(result)


class Method(str, Enum):
    DIRECT = "direct"
    REPEAT = "repeat"
    CHANGES = "changes"


@dataclass(frozen=True)
class Storage:
    direct: bytes
    default: bytes

    @property
    def direct_bits(self) -> int:
        return 8 * len(self.direct)

    @property
    def default_bits(self) -> int:
        return 8 * len(self.default)

    @property
    def method(self) -> Method:
        _, numeric = Printing.read(self.default)
        return {_BASE_REPEAT: Method.REPEAT, _CHANGES: Method.CHANGES}.get(numeric[0], Method.DIRECT)

    def report(self) -> dict[str, int | str]:
        return {"method": self.method.value, "direct_bits": self.direct_bits, "default_bits": self.default_bits}


@dataclass(frozen=True)
class Rice:
    """A signed integer stream. The receiver knows how many integers to read."""

    k: int
    payload: bytes
    padding_bits: int = 0

    @classmethod
    def encode(cls, values: Sequence[int]) -> Rice:
        folded = [2 * x if x >= 0 else -2 * x - 1 for x in values]
        # Raising k costs one remainder bit per value and shortens each unary
        # prefix by ceil(quotient / 2). That saving decreases as k increases.
        lo, hi = 0, max(folded, default=0).bit_length()
        while lo < hi:
            k = (lo + hi) // 2
            saved = sum(((x >> k) + 1) // 2 for x in folded)
            if saved > len(folded):
                lo = k + 1
            else:
                hi = k
        k = lo
        mask = (1 << k) - 1
        codes = "".join("0" * (x >> k) + "1" + (f"{x & mask:0{k}b}" if k else "") for x in folded)
        padding = -len(codes) % 8
        padded = codes + "0" * padding
        return cls(k, int(padded or "0", 2).to_bytes(len(padded) // 8, "big"), padding)

    def decode(self, count: int) -> tuple[int, ...]:
        k = self.k
        if k < 0 or count < 0 or (k + 1) * count > len(self.payload) * 8:
            raise ProgramError("invalid Rice stream length")
        bits = "".join(f"{b:08b}" for b in self.payload)
        out: list[int] = []
        start = 0
        for _ in range(count):
            stop = bits.find("1", start)
            if stop < 0 or stop + k >= len(bits):
                raise ProgramError("truncated Rice code")
            remainder = int(bits[stop + 1:stop + k + 1] or "0", 2)
            folded = ((stop - start) << k) | remainder
            out.append((folded >> 1) ^ -(folded & 1))
            start = stop + k + 1
        if len(bits) - start >= 8 or "1" in bits[start:]:
            raise ProgramError("invalid padding")
        return tuple(out)


def _changes(values: tuple[Decimal, ...], exponent: int, limit: int) -> bytes | None:
    """First value, then signed differences. Use one Rice parameter for the series."""
    if len(values) < 2 or not -30 <= exponent <= 30:
        return None
    ints = [int(v.scaleb(-exponent)) for v in values]
    if any(not -(1 << 63) <= x < (1 << 63) for x in ints):
        return None
    if any(Decimal(x).scaleb(exponent) != v for x, v in zip(ints, values, strict=True)):
        return None
    header = bytes([_CHANGES]) + _encode_sleb128(exponent) + _encode_sleb128(ints[0])
    rice = Rice.encode([b - a for a, b in pairwise(ints)])
    data = header + bytes([rice.k]) + rice.payload
    return data if len(data) < limit else None


def _numbers(data: bytes, count: int) -> tuple[Decimal, ...]:
    """Decode using only the stream and visible count. All methods include the selector."""
    if not data or count < 1:
        raise ProgramError("missing stream or invalid visible count")
    if data[0] == _DECIMALS:
        try:
            values = tuple(Decimal(v.decode("ascii")) for v in data[1:-1].split(b"\0"))
        except (InvalidOperation, UnicodeError) as exc:
            raise ProgramError("invalid decimal literal") from exc
        if data[-1] or len(values) != count or not all(v.is_finite() for v in values):
            raise ProgramError("invalid decimal stream")
        return values
    if data[0] != _CHANGES:
        return decode_baseline(data, count)
    exponent, pos = _decode_sleb128(data, 1, min_value=-30, max_value=30)
    value, pos = _decode_sleb128(data, pos)
    if pos >= len(data) or data[pos] > 65:
        raise ProgramError("invalid Rice parameter")
    out = [Decimal(value).scaleb(exponent)]
    for change in Rice(data[pos], data[pos + 1:]).decode(count - 1):
        value += change
        out.append(Decimal(value).scaleb(exponent))
    return tuple(out)


def recover(data: bytes, count: int) -> tuple[str, ...]:
    """Recover each original decimal string, including its trailing zeros."""
    printing, message = Printing.read(data)
    return tuple(s for s in printing.apply(_numbers(message, count)) if s is not None)


def store(target: Target) -> Storage:
    """Keep direct storage on ties. Verify the exact numbers, including float fallbacks."""
    values = tuple(v.decimal for v in target.values)
    count = len(values)
    texts = tuple(v.text for v in target.values)

    def printed(data: bytes) -> bytes | None:
        try:
            decoded = _numbers(data, count)
        except ProgramError:
            return None
        if decoded != values:
            return None
        printing = Printing.describe(decoded, texts)
        return printing.prefix() + data

    direct = printed(encode_baseline(target, allow_repeat=False))
    if direct is None:
        # The legacy binary64 fallback can drop digits from long decimals.
        direct = printed(bytes([_DECIMALS]) + b"".join(str(v).encode("ascii") + b"\0" for v in values))
        if direct is None:
            raise ProgramError("decimal storage failed")
    repeat = printed(encode_baseline(target))
    candidates = [direct]
    if repeat is not None:
        candidates.append(repeat)
    changes = _changes(values, min(v.exponent for v in target.values), min(map(len, candidates)))
    if changes is not None:
        encoded = printed(changes)
        if encoded is not None:
            candidates.append(encoded)
    result = Storage(direct, min(candidates, key=len))
    if recover(result.default, count) != texts:
        raise ProgramError("lossless storage check failed")
    return result
