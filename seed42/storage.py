"""Compare reversible descriptions of the visible numbers, before anyone submits a model.

The decoder knows how many cells are visible. Their positions and reporting
precision belong to the dataset. Each stream includes its own method byte.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, localcontext
from enum import Enum, IntEnum, IntFlag
from itertools import pairwise
from typing import ClassVar

from .program import (
    _BASE_REPEAT, _decode_sleb128, _decode_uleb128, _encode_sleb128, _encode_uleb128,
    _pack_unsigned_bits, _shortest_period, _unpack_unsigned_bits,
    ProgramError, decode_baseline, encode_baseline,
)
from .target import RoundingRule, Target

# Tags 0..2 are the original packed, repeated and binary64 literals.
_CHANGES = 3
_DECIMALS = 4
_PRINTING = 7
_TRIM_FRACTION = 8

# v2 self-contained storage tags (low nibble; high nibble carries flags).
_V2_DIRECT = 10
_V2_REPEAT = 11
_V2_CHANGES = 12
_V2_DECIMALS = 13

# Extended sub-header selector for `_V2_CHANGES` (bits 6..7 == 3 in byte 0).
_V2_CHANGES_EXT_MODE = 3
_V2_CHANGES_SUB_MIXED = 0
_V2_CHANGES_SUB_COLUMN = 1

_MAX_RICE_K = 63
_MAX_QUANTUM = 1 << 63
_MAX_EXPONENT_ABS = 400
_MAX_EXP_OFFSET_WIDTH = (2 * _MAX_EXPONENT_ABS).bit_length()
_MAX_STORAGE_V2_LEN = 1 << 24
_BLOCK_SIZES: tuple[int, ...] = (16, 32, 64)
_DECIMAL_TEXT = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")


class PrintingStyle(IntEnum):
    """Compact whole-series formatting rule applied to reconstructed `Decimal` values."""

    NONE = 0
    TRIM_FRACTION = 1
    TRIM_BARE = 2
    OMIT_LEADING_ZERO = 3
    TRIM_FRACTION_OMIT_ZERO = 4
    TRIM_BARE_OMIT_ZERO = 5
    FIXED_POINT = 6
    FIXED_POINT_TRIM_FRACTION = 7
    FIXED_POINT_TRIM_BARE = 8
    FIXED_POINT_OMIT_ZERO = 9
    FIXED_POINT_TRIM_FRACTION_OMIT_ZERO = 10
    FIXED_POINT_TRIM_BARE_OMIT_ZERO = 11


@dataclass(frozen=True)
class Printing:
    """Only when a reported spelling differs from the number's usual printed form."""

    exceptions: tuple[tuple[int, str], ...] = ()
    trim_fraction: bool = False
    style: PrintingStyle = PrintingStyle.NONE

    def __post_init__(self) -> None:
        if not isinstance(self.style, PrintingStyle):
            raise ProgramError(f"invalid printing style: {self.style!r}")
        if self.trim_fraction and self.style is PrintingStyle.NONE:
            object.__setattr__(self, "style", PrintingStyle.TRIM_FRACTION)
        elif self.style is PrintingStyle.TRIM_FRACTION and not self.trim_fraction:
            object.__setattr__(self, "trim_fraction", True)
        elif self.trim_fraction and self.style is not PrintingStyle.TRIM_FRACTION:
            raise ProgramError("conflicting trim_fraction and PrintingStyle")

    @property
    def is_identity(self) -> bool:
        return self.style is PrintingStyle.NONE and not self.exceptions

    @staticmethod
    def _trim(text: str) -> str:
        """Keep a decimal place for whole readings, as in 346.0."""
        if "." not in text or "E" in text or "e" in text:
            return text
        shorter = text.rstrip("0")
        return shorter + "0" if shorter.endswith(".") else shorter

    @staticmethod
    def _trim_bare(text: str) -> str:
        """Strip trailing fractional zeros and drop '.' for whole readings, as in 4000."""
        if "." not in text or "E" in text or "e" in text:
            return text
        shorter = text.rstrip("0")
        return shorter[:-1] if shorter.endswith(".") else shorter

    @staticmethod
    def _omit_leading_zero(text: str) -> str:
        """Drop the leading '0' before '.' for |x| < 1 (e.g. '0.03' -> '.03', '-0.19' -> '-.19')."""
        if text.startswith("0."):
            return text[1:]
        if text.startswith("-0."):
            return "-." + text[3:]
        return text

    @classmethod
    def _format(cls, number: Decimal, style: PrintingStyle) -> str:
        if style >= PrintingStyle.FIXED_POINT:
            exp = number.as_tuple().exponent
            if (
                isinstance(exp, int)
                and -_MAX_EXPONENT_ABS <= exp <= _MAX_EXPONENT_ABS
                and abs(number.adjusted()) <= _MAX_EXPONENT_ABS
            ):
                text = format(number, "f")
            else:
                text = str(number)
            sub = int(style) - int(PrintingStyle.FIXED_POINT)
        else:
            text = str(number)
            sub = int(style)
        if sub in (1, 4):
            text = cls._trim(text)
        elif sub in (2, 5):
            text = cls._trim_bare(text)
        if sub in (3, 4, 5):
            text = cls._omit_leading_zero(text)
        return text

    @classmethod
    def describe(cls, numbers: Sequence[Decimal | None], printed: Sequence[str | None]) -> Printing:
        visible: list[tuple[int, Decimal, str, str]] = []
        base_diffs: list[tuple[int, str]] = []
        for i, (number, text) in enumerate(zip(numbers, printed, strict=True)):
            if (number is None) != (text is None):
                raise ProgramError("printed positions differ from the numerical series")
            if number is not None and text is not None:
                default_str = str(number)
                visible.append((i, number, default_str, text))
                if default_str != text:
                    base_diffs.append((i, text))
        if not base_diffs:
            return cls()

        has_sci = any("E" in default_str or "e" in default_str for _, _, default_str, _ in visible)
        has_omit_zero = any(text.startswith((".", "-.")) for _, _, _, text in visible)
        has_trim = has_sci or any(
            cls._trim(default_str) != default_str or cls._trim_bare(default_str) != default_str
            for _, _, default_str, _ in visible
        )

        bases = (0, int(PrintingStyle.FIXED_POINT)) if has_sci else (0,)
        subs = [0]
        if has_trim:
            subs.extend((1, 2))
        if has_omit_zero:
            subs.append(3)
            if has_trim:
                subs.extend((4, 5))

        best = cls(tuple(base_diffs), style=PrintingStyle.NONE)
        best_len = len(best.prefix())
        for base in bases:
            for sub in subs:
                style = PrintingStyle(base + sub)
                if style is PrintingStyle.NONE:
                    continue
                diffs = [
                    (i, text)
                    for i, num, _, text in visible
                    if cls._format(num, style) != text
                ]
                cand = cls(tuple(diffs), style=style)
                cand_len = len(cand.prefix())
                if cand_len < best_len:
                    best = cand
                    best_len = cand_len
                    if best_len == 1:
                        return best
        return best

    def prefix(self) -> bytes:
        if not self.exceptions:
            if self.style is PrintingStyle.NONE:
                return b""
            if self.style is PrintingStyle.TRIM_FRACTION:
                return bytes([_TRIM_FRACTION])
            return bytes([(int(self.style) << 4) | _TRIM_FRACTION])
        buf = bytearray([(int(self.style) << 4) | _PRINTING])
        buf.extend(_encode_uleb128(len(self.exceptions)))
        for i, text in self.exceptions:
            value = text.encode("utf-8")
            buf.extend(_encode_uleb128(i) + _encode_uleb128(len(value)) + value)
        return bytes(buf)

    @classmethod
    def read(cls, data: bytes) -> tuple[Printing, bytes]:
        if not data:
            return cls(), data
        first = data[0]
        tag = first & 0x0F
        style_bits = (first >> 4) & 0x0F
        if tag == _TRIM_FRACTION:
            if style_bits == 0:
                return cls(style=PrintingStyle.TRIM_FRACTION), data[1:]
            if style_bits == int(PrintingStyle.TRIM_FRACTION):
                raise ProgramError("non-canonical printing style byte")
            try:
                style = PrintingStyle(style_bits)
            except ValueError as exc:
                raise ProgramError("unknown printing style") from exc
            return cls(style=style), data[1:]
        if tag != _PRINTING:
            return cls(), data
        try:
            style = PrintingStyle(style_bits)
        except ValueError as exc:
            raise ProgramError("unknown printing style") from exc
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
        return cls(tuple(exceptions), style=style), data[pos:]

    def apply(self, numbers: Sequence[Decimal | None]) -> tuple[str | None, ...]:
        result = [
            self._format(v, self.style) if v is not None else None
            for v in numbers
        ]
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
    COLUMN_CHANGES = "column_changes"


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


# --- v2 Coarse-quantum symmetry -------------------------------------------------------------


def _require_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ProgramError(f"{name} must be an integer")
    return value


def _decimal_from_scaled_int(value: int, exponent: int) -> Decimal:
    """Construct `value * 10**exponent` preserving exact display exponent `exponent`."""
    if abs(value).bit_length() < 14_000:
        return Decimal(f"{value}e{exponent}" if exponent else str(value))
    with localcontext() as ctx:
        ctx.prec = max(64, int(abs(value).bit_length() * 0.302) + 16)
        return Decimal(value).scaleb(exponent)


@dataclass(frozen=True)
class Quantum:
    """Coarse integer grid `(q, r)` decoupled from the printed display exponent `e`.

    Integer-scaled values `v_i = int(y_i * 10^-e)` satisfy `v_i = step_i * q + r` with
    `q >= 1` and `0 <= r < q`.
    """

    q: int = 1
    r: int = 0

    def __post_init__(self) -> None:
        q = _require_int(self.q, "quantum.q")
        r = _require_int(self.r, "quantum.r")
        if q < 1:
            raise ProgramError(f"quantum step q must be >= 1, got {q}")
        if not 0 <= r < q:
            raise ProgramError(f"quantum residue r must satisfy 0 <= r < q, got r={r}, q={q}")


def detect_quantum(values: Sequence[Decimal], exponent: int) -> Quantum:
    """Detect coarse integer grid `(q, r)` on `v_i = int(y_i * 10^-exponent)`.

    Returns `Quantum(1, 0)` if fewer than two values are given, all values are equal,
    any value does not lie exactly on `10**exponent`, or the GCD is `<= 1` (or exceeds
    64-bit wire range).
    """
    exp = _require_int(exponent, "exponent")
    if abs(exp) > 4096:
        raise ProgramError(f"exponent out of supported range: {exp}")
    if len(values) < 2:
        for val in values:
            if not isinstance(val, Decimal) or not val.is_finite():
                raise ProgramError("detect_quantum requires finite Decimal values")
        return Quantum(1, 0)

    max_digits = 0
    for val in values:
        if not isinstance(val, Decimal) or not val.is_finite():
            raise ProgramError("detect_quantum requires finite Decimal values")
        max_digits = max(max_digits, len(val.as_tuple().digits))

    ints: list[int] = []
    with localcontext() as ctx:
        ctx.prec = max(64, abs(exp) + max_digits + 340)
        for val in values:
            try:
                scaled = val.scaleb(-exp)
                integral = scaled.to_integral_value()
            except InvalidOperation:
                return Quantum(1, 0)
            if scaled != integral:
                return Quantum(1, 0)
            v_int = int(integral)
            if _decimal_from_scaled_int(v_int, exp) != val:
                return Quantum(1, 0)
            ints.append(v_int)

    v0 = ints[0]
    q = 0
    for v in ints[1:]:
        q = math.gcd(q, v - v0)
        if q == 1:
            return Quantum(1, 0)
    if q <= 1 or q > _MAX_QUANTUM:
        return Quantum(1, 0)
    return Quantum(q=q, r=v0 % q)


def encode_quantum(quantum: Quantum) -> bytes:
    """Encode `Quantum(q, r)` canonically: 0 bytes when `q == 1`, else 1+ bytes.

    When `q > 1`, packs `((q - 2) << 1) | (1 if r != 0 else 0)` as ULEB128 followed by
    `uleb128(r)` only when `r != 0`.
    """
    if not isinstance(quantum, Quantum):
        raise ProgramError("expected a Quantum instance")
    if quantum.q == 1:
        return b""
    if quantum.q > _MAX_QUANTUM:
        raise ProgramError(f"quantum step exceeds wire limit: {quantum.q}")
    has_r = 1 if quantum.r != 0 else 0
    header = _encode_uleb128(((quantum.q - 2) << 1) | has_r)
    if not has_r:
        return header
    return header + _encode_uleb128(quantum.r)


def decode_quantum(buf: bytes, offset: int = 0) -> tuple[Quantum, int]:
    """Decode a canonical `Quantum` starting at `offset`, returning `(quantum, next_offset)`.

    When `offset == len(buf)`, returns `(Quantum(1, 0), offset)` to match the 0-byte
    encoding of `Quantum(1, 0)`. Callers guarded by an explicit `QUANTUM` flag should
    verify `offset < len(buf)` (or `quantum.q > 1`).
    """
    pos = _require_int(offset, "offset")
    if not isinstance(buf, (bytes, bytearray)) or pos < 0 or pos > len(buf):
        raise ProgramError("invalid quantum buffer or offset")
    if pos == len(buf):
        return Quantum(1, 0), pos
    tag, pos = _decode_uleb128(buf, pos)
    has_r = tag & 1
    q = (tag >> 1) + 2
    if q > _MAX_QUANTUM:
        raise ProgramError(f"decoded quantum step exceeds limit: {q}")
    if not has_r:
        return Quantum(q=q, r=0), pos
    r, pos = _decode_uleb128(buf, pos, max_value=q - 1)
    if r == 0:
        raise ProgramError("non-canonical zero residue in quantum encoding")
    return Quantum(q=q, r=r), pos


def quantize_with_quantum(
    pred: float,
    exponent: int,
    rounding: RoundingRule,
    quantum: Quantum,
) -> tuple[int, Decimal]:
    """Quantize `pred` onto the `(exponent, quantum)` grid without float-division drift.

    Returns `(pred_step, quantized_decimal)` where `quantized_decimal` preserves the exact
    display exponent `exponent` (so e.g. `850` with `e=0, q=10` stays `Decimal('850')`).
    """
    if isinstance(pred, bool) or not isinstance(pred, (int, float)):
        raise ProgramError("prediction must be a finite number")
    val = float(pred)
    if not math.isfinite(val):
        raise ProgramError("prediction must be finite")
    if val == 0.0:
        val = 0.0
    exp = _require_int(exponent, "exponent")
    if not isinstance(rounding, RoundingRule) or rounding is RoundingRule.INTERVAL:
        raise ProgramError("quantization requires RoundingRule.HALF_EVEN or RoundingRule.HALF_UP")
    if not isinstance(quantum, Quantum):
        raise ProgramError("expected a Quantum instance")
    if abs(exp) > 4096:
        raise ProgramError(f"exponent out of supported range: {exp}")

    num, den = val.as_integer_ratio()
    if exp <= 0:
        scale = 10 ** (-exp)
        exact_num = num * scale - quantum.r * den
        exact_den = den * quantum.q
    else:
        scale = 10**exp
        exact_num = num - quantum.r * den * scale
        exact_den = den * scale * quantum.q

    sign = -1 if exact_num < 0 else 1
    quo, rem = divmod(abs(exact_num), exact_den)
    twice_rem = rem << 1
    if twice_rem > exact_den:
        quo += 1
    elif twice_rem == exact_den:
        if rounding is RoundingRule.HALF_UP:
            quo += 1
        elif quo & 1:
            quo += 1
    pred_step = sign * quo
    return pred_step, reconstruct_with_quantum(pred_step, 0, exp, quantum)


def reconstruct_with_quantum(
    pred_step: int,
    residual_step: int,
    exponent: int,
    quantum: Quantum,
) -> Decimal:
    """Reconstruct exact `Decimal(((pred_step + residual_step) * q + r) * 10**exponent)`."""
    p_step = _require_int(pred_step, "pred_step")
    r_step = _require_int(residual_step, "residual_step")
    exp = _require_int(exponent, "exponent")
    if not isinstance(quantum, Quantum):
        raise ProgramError("expected a Quantum instance")
    scaled_int = (p_step + r_step) * quantum.q + quantum.r
    return _decimal_from_scaled_int(scaled_int, exp)


# --- v2 Escape-Rice & multi-mode residual coding --------------------------------------------


class ResidualMode(IntEnum):
    """Residual coding layout for `seed42-lossless/2` and v2 storage baselines."""

    GLOBAL_RICE = 0
    COLUMN_RICE = 1
    BLOCK_RICE = 2


class _BitWriter:
    """MSB-first bit accumulator padded once with 0..7 trailing zero bits."""

    __slots__ = ("_buf", "_acc", "_nbits", "bit_count")

    def __init__(self) -> None:
        self._buf = bytearray()
        self._acc = 0
        self._nbits = 0
        self.bit_count = 0

    def write(self, value: int, width: int) -> None:
        if width <= 0:
            return
        self._acc = (self._acc << width) | value
        self._nbits += width
        self.bit_count += width
        while self._nbits >= 8:
            self._nbits -= 8
            self._buf.append((self._acc >> self._nbits) & 0xFF)
        self._acc &= (1 << self._nbits) - 1

    def write_elias_delta(self, m: int) -> None:
        length = m.bit_length()
        k_len = length.bit_length()
        self.write(length, 2 * k_len - 1)
        if length > 1:
            self.write(m & ((1 << (length - 1)) - 1), length - 1)

    def write_escape_rice(self, folded: int, k: int, q_max: int) -> None:
        q_val = folded >> k
        if q_val < q_max:
            self.write(1, q_val + 1)
        else:
            self.write(1, q_max + 1)
            self.write_elias_delta(q_val - q_max + 1)
        if k:
            self.write(folded & ((1 << k) - 1), k)

    def finish(self) -> tuple[bytes, int]:
        if self._nbits:
            padding = 8 - self._nbits
            self._buf.append((self._acc << padding) & 0xFF)
            self._acc = 0
            self._nbits = 0
            return bytes(self._buf), padding
        return bytes(self._buf), 0


class _BitReader:
    """Strict MSB-first bit reader enforcing exact padding and bounds."""

    __slots__ = ("_data", "_byte_pos", "_bit_pos", "_total_bits")

    def __init__(self, data: bytes) -> None:
        self._data = data
        self._byte_pos = 0
        self._bit_pos = 0
        self._total_bits = len(data) * 8

    @property
    def pos(self) -> int:
        return self._byte_pos * 8 + self._bit_pos

    def read_bits(self, width: int) -> int:
        if width == 0:
            return 0
        if self.pos + width > self._total_bits:
            raise ProgramError("truncated bitstream")
        out = 0
        remaining = width
        while remaining > 0:
            avail = 8 - self._bit_pos
            take = avail if avail < remaining else remaining
            shift = avail - take
            chunk = (self._data[self._byte_pos] >> shift) & ((1 << take) - 1)
            out = (out << take) | chunk
            self._bit_pos += take
            if self._bit_pos == 8:
                self._bit_pos = 0
                self._byte_pos += 1
            remaining -= take
        return out

    def read_unary_zeros(self, *, max_zeros: int) -> int:
        zeros = 0
        while True:
            if self._byte_pos >= len(self._data):
                raise ProgramError("truncated unary code")
            bit = (self._data[self._byte_pos] >> (7 - self._bit_pos)) & 1
            self._bit_pos += 1
            if self._bit_pos == 8:
                self._bit_pos = 0
                self._byte_pos += 1
            if bit:
                return zeros
            zeros += 1
            if zeros > max_zeros:
                raise ProgramError("unary prefix exceeds escape limit")

    def read_elias_delta(self) -> int:
        max_bits = self._total_bits - self.pos + 1
        k_minus_1 = self.read_unary_zeros(max_zeros=max(1, max_bits.bit_length()))
        length = (1 << k_minus_1) | self.read_bits(k_minus_1)
        if length < 1 or length > max_bits:
            raise ProgramError("Elias-delta length out of range")
        if length == 1:
            return 1
        return (1 << (length - 1)) | self.read_bits(length - 1)

    def read_escape_rice(self, k: int, q_max: int) -> int:
        q_val = self.read_unary_zeros(max_zeros=q_max)
        if q_val == q_max:
            q_val = q_max + self.read_elias_delta() - 1
        rem = self.read_bits(k)
        folded = (q_val << k) | rem
        return (folded >> 1) ^ -(folded & 1)

    def finish(self) -> None:
        remaining = self._total_bits - self.pos
        if remaining >= 8:
            raise ProgramError("unexpected trailing bytes in bitstream")
        if remaining > 0 and self.read_bits(remaining) != 0:
            raise ProgramError("invalid non-zero padding bits")


def _zigzag_fold(values: Sequence[int]) -> list[int]:
    folded: list[int] = []
    for x in values:
        v = _require_int(x, "residual step")
        folded.append(2 * v if v >= 0 else -2 * v - 1)
    return folded


def _optimal_escape_rice_k(folded: Sequence[int], q_max: int) -> int:
    if not folded:
        return 0
    max_k = min(max(folded).bit_length(), _MAX_RICE_K)
    if max_k == 0:
        return 0
    items = tuple(Counter(folded).items())
    best_k = 0
    best_bits = -1
    for k in range(max_k + 1):
        bits = 0
        for x, cnt in items:
            q_val = x >> k
            if q_val < q_max:
                sym = q_val + 1 + k
            else:
                m = q_val - q_max + 1
                length = m.bit_length()
                sym = q_max + 1 + (2 * length.bit_length() - 1) + (length - 1) + k
            bits += cnt * sym
        if best_bits < 0 or bits < best_bits:
            best_bits = bits
            best_k = k
    return best_k


@dataclass(frozen=True)
class EscapeRice:
    """Golomb-Rice signed integer stream with Elias-delta escape for quotients >= `Q_MAX`.

    For `q_val < Q_MAX`, emits standard Golomb-Rice (`0*q_val + 1 + k`-bit remainder),
    identical to v1 `Rice`. For `q_val >= Q_MAX`, emits
    `0*Q_MAX + 1 + Elias-delta(q_val - Q_MAX + 1) + k`-bit remainder.
    """

    Q_MAX: ClassVar[int] = 16

    k: int
    payload: bytes
    padding_bits: int = 0

    @property
    def data_bits(self) -> int:
        return len(self.payload) * 8 - self.padding_bits

    @classmethod
    def encode(cls, values: Sequence[int], *, k: int | None = None) -> EscapeRice:
        folded = _zigzag_fold(values)
        if k is None:
            chosen_k = _optimal_escape_rice_k(folded, cls.Q_MAX)
        else:
            chosen_k = _require_int(k, "k")
            if not 0 <= chosen_k <= _MAX_RICE_K:
                raise ProgramError(f"Rice parameter k must be in 0..{_MAX_RICE_K}, got {chosen_k}")
        if not folded:
            return cls(chosen_k, b"", 0)
        writer = _BitWriter()
        for x in folded:
            writer.write_escape_rice(x, chosen_k, cls.Q_MAX)
        payload, padding = writer.finish()
        return cls(chosen_k, payload, padding)

    def decode(self, count: int) -> tuple[int, ...]:
        n = _require_int(count, "count")
        k = _require_int(self.k, "k")
        if n < 0 or not 0 <= k <= _MAX_RICE_K:
            raise ProgramError("invalid EscapeRice parameters")
        if not isinstance(self.payload, (bytes, bytearray)):
            raise ProgramError("invalid EscapeRice payload")
        if n == 0:
            if self.payload:
                raise ProgramError("unexpected payload for empty EscapeRice stream")
            return ()
        if (k + 1) * n > len(self.payload) * 8:
            raise ProgramError("invalid EscapeRice stream length")
        reader = _BitReader(bytes(self.payload))
        out = tuple(reader.read_escape_rice(k, self.Q_MAX) for _ in range(n))
        reader.finish()
        return out


def _validate_shape_and_mask(
    count: int,
    shape: tuple[int, ...],
    visible_mask: Sequence[bool] | None,
) -> tuple[tuple[int, ...], tuple[int, ...] | None]:
    if not isinstance(shape, tuple):
        shape = tuple(shape)
    for dim in shape:
        d = _require_int(dim, "shape dimension")
        if d < 1:
            raise ProgramError(f"shape dimensions must be >= 1, got {d}")
    if visible_mask is None:
        return shape, None
    vis_indices: list[int] = []
    for idx, flag in enumerate(visible_mask):
        if type(flag) is not bool:
            raise ProgramError("visible_mask entries must be booleans")
        if flag:
            vis_indices.append(idx)
    if len(vis_indices) != count:
        raise ProgramError(
            f"visible_mask has {len(vis_indices)} visible cells, expected {count}"
        )
    if shape and math.prod(shape) != len(visible_mask):
        raise ProgramError(
            f"visible_mask length ({len(visible_mask)}) does not match shape {shape}"
        )
    return shape, tuple(vis_indices)


def _column_indices_for_2d(
    count: int,
    shape: tuple[int, ...],
    vis_indices: tuple[int, ...] | None,
) -> tuple[int, tuple[int, ...]] | None:
    if len(shape) != 2:
        return None
    rows, cols = shape
    if vis_indices is not None:
        return cols, tuple(idx % cols for idx in vis_indices)
    if rows * cols != count:
        return None
    return cols, tuple(i % cols for i in range(count))


def _encode_global_rice(folded: Sequence[int]) -> bytes:
    if not folded:
        return b""
    k = _optimal_escape_rice_k(folded, EscapeRice.Q_MAX)
    writer = _BitWriter()
    for x in folded:
        writer.write_escape_rice(x, k, EscapeRice.Q_MAX)
    payload, _ = writer.finish()
    return bytes([k]) + payload


def _encode_column_rice(folded: Sequence[int], cols: int, col_of: Sequence[int]) -> bytes:
    if not folded:
        return b""
    by_col: list[list[int]] = [[] for _ in range(cols)]
    for x, c in zip(folded, col_of, strict=True):
        by_col[c].append(x)
    ks = [_optimal_escape_rice_k(bucket, EscapeRice.Q_MAX) for bucket in by_col]
    writer = _BitWriter()
    for x, c in zip(folded, col_of, strict=True):
        writer.write_escape_rice(x, ks[c], EscapeRice.Q_MAX)
    payload, _ = writer.finish()
    return bytes(ks) + payload


def _encode_block_rice(folded: Sequence[int]) -> bytes | None:
    if len(folded) <= _BLOCK_SIZES[0]:
        return None
    best: bytes | None = None
    for sel, block_size in enumerate(_BLOCK_SIZES):
        writer = _BitWriter()
        writer.write(sel, 2)
        for start in range(0, len(folded), block_size):
            block = folded[start:start + block_size]
            k_b = _optimal_escape_rice_k(block, EscapeRice.Q_MAX)
            writer.write(k_b, 6)
            for x in block:
                writer.write_escape_rice(x, k_b, EscapeRice.Q_MAX)
        candidate, _ = writer.finish()
        if best is None or len(candidate) < len(best):
            best = candidate
    return best


def _residual_v2_candidates(
    steps: Sequence[int],
    *,
    shape: tuple[int, ...] = (),
    visible_mask: Sequence[bool] | None = None,
) -> list[tuple[ResidualMode, bytes]]:
    folded = _zigzag_fold(steps)
    norm_shape, vis_indices = _validate_shape_and_mask(len(folded), shape, visible_mask)
    candidates: list[tuple[ResidualMode, bytes]] = [
        (ResidualMode.GLOBAL_RICE, _encode_global_rice(folded)),
    ]
    if folded:
        col_info = _column_indices_for_2d(len(folded), norm_shape, vis_indices)
        if col_info is not None and col_info[0] >= 2:
            cols, col_of = col_info
            candidates.append((ResidualMode.COLUMN_RICE, _encode_column_rice(folded, cols, col_of)))
        block_payload = _encode_block_rice(folded)
        if block_payload is not None:
            candidates.append((ResidualMode.BLOCK_RICE, block_payload))
    return candidates


def encode_residuals_v2(
    steps: Sequence[int],
    *,
    shape: tuple[int, ...] = (),
    visible_mask: Sequence[bool] | None = None,
) -> tuple[ResidualMode, bytes]:
    """Encode signed residual steps using the shortest Escape-Rice mode.

    Compares `GLOBAL_RICE`, `COLUMN_RICE` (when `shape` is 2D with `cols >= 2`), and
    `BLOCK_RICE` (`B in (16, 32, 64)`), preferring simpler modes on ties.
    """
    candidates = _residual_v2_candidates(steps, shape=shape, visible_mask=visible_mask)
    return min(candidates, key=lambda item: len(item[1]))


def decode_residuals_v2(
    mode: ResidualMode,
    payload: bytes,
    *,
    count: int,
    shape: tuple[int, ...] = (),
    visible_mask: Sequence[bool] | None = None,
) -> tuple[int, ...]:
    """Decode signed residual steps encoded by `encode_residuals_v2`."""
    if not isinstance(mode, ResidualMode):
        try:
            mode = ResidualMode(_require_int(mode, "mode"))
        except ValueError as exc:
            raise ProgramError(f"unknown residual mode: {mode!r}") from exc
    n = _require_int(count, "count")
    if n < 0:
        raise ProgramError(f"count must be non-negative, got {n}")
    if not isinstance(payload, (bytes, bytearray)):
        raise ProgramError("residual payload must be bytes")
    raw = bytes(payload)
    norm_shape, vis_indices = _validate_shape_and_mask(n, shape, visible_mask)

    if mode is ResidualMode.GLOBAL_RICE:
        if n == 0:
            if raw:
                raise ProgramError("unexpected payload for empty GLOBAL_RICE stream")
            return ()
        if not raw or raw[0] > _MAX_RICE_K:
            raise ProgramError("invalid GLOBAL_RICE parameter")
        return EscapeRice(raw[0], raw[1:]).decode(n)

    if mode is ResidualMode.COLUMN_RICE:
        col_info = _column_indices_for_2d(n, norm_shape, vis_indices)
        if col_info is None:
            raise ProgramError("COLUMN_RICE requires a matching 2D shape")
        cols, col_of = col_info
        if n == 0:
            if raw:
                raise ProgramError("unexpected payload for empty COLUMN_RICE stream")
            return ()
        if len(raw) < cols:
            raise ProgramError("truncated COLUMN_RICE header")
        ks = list(raw[:cols])
        used_cols = set(col_of)
        for c, k_c in enumerate(ks):
            if k_c > _MAX_RICE_K:
                raise ProgramError(f"invalid COLUMN_RICE parameter k[{c}]={k_c}")
            if c not in used_cols and k_c != 0:
                raise ProgramError(f"non-canonical k[{c}]={k_c} for empty column")
        reader = _BitReader(raw[cols:])
        out = tuple(reader.read_escape_rice(ks[c], EscapeRice.Q_MAX) for c in col_of)
        reader.finish()
        return out

    if mode is ResidualMode.BLOCK_RICE:
        if n == 0:
            if raw:
                raise ProgramError("unexpected payload for empty BLOCK_RICE stream")
            return ()
        if not raw:
            raise ProgramError("truncated BLOCK_RICE payload")
        reader = _BitReader(raw)
        sel = reader.read_bits(2)
        if sel >= len(_BLOCK_SIZES):
            raise ProgramError(f"reserved BLOCK_RICE block size selector: {sel}")
        block_size = _BLOCK_SIZES[sel]
        out_list: list[int] = []
        remaining = n
        while remaining > 0:
            k_b = reader.read_bits(6)
            take = block_size if remaining >= block_size else remaining
            for _ in range(take):
                out_list.append(reader.read_escape_rice(k_b, EscapeRice.Q_MAX))
            remaining -= take
        reader.finish()
        return tuple(out_list)

    raise ProgramError(f"unsupported residual mode: {mode!r}")


# --- v2 First-class automatic baseline DGPs -------------------------------------------------


class _V2Flag(IntFlag):
    QUANTUM = 0x10
    GAPS = 0x20
    MIXED_GRID = 0x40


class _V2ColFlag(IntFlag):
    """Flags in byte 1 (bits 4..6) for extended `_V2_CHANGES` `COLUMN_CHANGES` streams."""

    UNIFORM_EXP = 0x10
    MIXED_GRID = 0x20
    HAS_QUANTUMS = 0x40


_BASELINE_LABELS: dict[str, str] = {
    "baseline/direct": "Store the values directly",
    "baseline/changes": "Store the first value and the changes",
    "baseline/column_changes": "Store the first row and column changes",
    "baseline/repeat": "Store the repeating pattern once",
}
_BASELINE_TIE_ORDER: dict[str, int] = {
    "baseline/direct": 0,
    "baseline/changes": 1,
    "baseline/column_changes": 2,
    "baseline/repeat": 3,
}


@dataclass(frozen=True)
class BaselineDGP:
    """One self-contained automatic baseline DGP competing directly on the leaderboard.

    `bits` excludes `mask_bytes` (the public gap bitmap supplied equally to all models
    and baselines, matching `Archive.bits`). On complete datasets `mask_bytes == 0` so
    `bits == 8 * len(archive)`.
    """

    id: str
    label: str
    bits: int
    archive: bytes
    quantum: Quantum
    residual_mode: ResidualMode | None
    mask_bytes: int = 0
    column_quantums: tuple[Quantum, ...] | None = None


@dataclass(frozen=True)
class StorageV2Summary:
    """Ranked summary of all applicable v2 automatic baseline DGPs for one series."""

    baselines: tuple[BaselineDGP, ...]
    best: BaselineDGP
    direct: BaselineDGP
    changes: BaselineDGP | None
    repeat: BaselineDGP | None
    column_changes: BaselineDGP | None = None


def _parse_storage_v2_values(
    values: Sequence[str | None],
) -> tuple[tuple[str | None, ...], tuple[int, ...], tuple[Decimal, ...]]:
    texts = tuple(values)
    if not texts:
        raise ProgramError("describe_storage_v2 requires at least one cell")
    if len(texts) > _MAX_STORAGE_V2_LEN:
        raise ProgramError(f"series length exceeds limit ({_MAX_STORAGE_V2_LEN})")
    visible_indices: list[int] = []
    decimals: list[Decimal] = []
    for i, item in enumerate(texts):
        if item is None:
            continue
        if not isinstance(item, str) or not _DECIMAL_TEXT.fullmatch(item):
            raise ProgramError(f"values[{i}] must be a plain decimal string or None")
        try:
            dec = Decimal(item)
        except InvalidOperation as exc:
            raise ProgramError(f"values[{i}] is not a valid decimal") from exc
        if not dec.is_finite():
            raise ProgramError(f"values[{i}] must be finite")
        visible_indices.append(i)
        decimals.append(dec)
    if not visible_indices:
        raise ProgramError("describe_storage_v2 requires at least one visible value")
    return texts, tuple(visible_indices), tuple(decimals)


def _encode_gap_mask(n: int, visible_indices: Sequence[int]) -> bytes:
    if len(visible_indices) == n:
        return b""
    mask = 0
    for idx in visible_indices:
        mask |= 1 << idx
    return mask.to_bytes((n + 7) // 8, "little")


def _decode_gap_mask(data: bytes, pos: int, n: int, *, min_visible: int = 1) -> tuple[tuple[int, ...], int]:
    size = (n + 7) // 8
    if pos + size > len(data):
        raise ProgramError("truncated visibility bitmap")
    mask = int.from_bytes(data[pos:pos + size], "little")
    pos += size
    vis_count = mask.bit_count()
    if mask >> n or vis_count < min_visible or vis_count >= n:
        raise ProgramError("invalid visibility bitmap")
    return tuple(i for i in range(n) if (mask >> i) & 1), pos


def _unpack_unsigned_bits_strict(payload: bytes, count: int, width: int) -> tuple[int, ...]:
    if width == 0:
        if payload:
            raise ProgramError("unexpected payload for zero-width packed values")
        return (0,) * count
    total_bits = count * width
    expected = (total_bits + 7) // 8
    if len(payload) != expected:
        raise ProgramError("bit-packed payload length mismatch")
    bits = int.from_bytes(payload, "little")
    if bits >> total_bits:
        raise ProgramError("invalid non-zero padding in bit-packed payload")
    return _unpack_unsigned_bits(payload, count, width)


def _try_scale_to_ints(decimals: Sequence[Decimal]) -> tuple[int, tuple[int, ...]] | None:
    exponents = [d.as_tuple().exponent for d in decimals]
    if not all(isinstance(e, int) for e in exponents):
        return None
    min_exp = min(e for e in exponents if isinstance(e, int))
    if not -_MAX_EXPONENT_ABS <= min_exp <= _MAX_EXPONENT_ABS:
        return None
    max_digits = max(len(d.as_tuple().digits) for d in decimals)
    ints: list[int] = []
    with localcontext() as ctx:
        ctx.prec = max(64, abs(min_exp) + max_digits + 340)
        for d in decimals:
            try:
                scaled = d.scaleb(-min_exp)
                integral = scaled.to_integral_value()
            except InvalidOperation:
                return None
            if scaled != integral:
                return None
            v_int = int(integral)
            if _decimal_from_scaled_int(v_int, min_exp) != d:
                return None
            ints.append(v_int)
    return min_exp, tuple(ints)


def _encode_exp_offsets(offsets: Sequence[int]) -> bytes:
    """Pack per-cell non-negative exponent offsets (`min == 0`, `max >= 1`) canonically."""
    max_off = max(offsets)
    exp_width = max_off.bit_length()
    return bytes([exp_width]) + _pack_unsigned_bits(offsets, exp_width)


def _decode_exp_offsets(
    stream: bytes,
    pos: int,
    count: int,
    *,
    require_zero_min: bool = True,
) -> tuple[tuple[int, ...], int]:
    if pos >= len(stream):
        raise ProgramError("truncated mixed-grid exponent width")
    exp_width = stream[pos]
    pos += 1
    if not 1 <= exp_width <= _MAX_EXP_OFFSET_WIDTH:
        raise ProgramError(f"invalid mixed-grid exponent width: {exp_width}")
    byte_len = (count * exp_width + 7) // 8
    if pos + byte_len > len(stream):
        raise ProgramError("truncated mixed-grid exponent offsets")
    offsets = _unpack_unsigned_bits_strict(stream[pos:pos + byte_len], count, exp_width)
    pos += byte_len
    max_off = max(offsets)
    if max_off.bit_length() != exp_width or max_off > 2 * _MAX_EXPONENT_ABS:
        raise ProgramError("non-canonical mixed-grid exponent width")
    if require_zero_min and min(offsets) != 0:
        raise ProgramError("non-canonical mixed-grid minimum exponent")
    return offsets, pos


def _decimal_from_mixed_step(
    step: int,
    base_exp: int,
    quantum: Quantum,
    exp_offset: int,
    pow10_cache: dict[int, int],
) -> Decimal:
    cell_exp = base_exp + exp_offset
    if cell_exp > _MAX_EXPONENT_ABS:
        raise ProgramError(f"mixed-grid exponent out of range: {cell_exp}")
    scaled_int = step * quantum.q + quantum.r
    if exp_offset == 0:
        return _decimal_from_scaled_int(scaled_int, base_exp)
    scale = pow10_cache.get(exp_offset)
    if scale is None:
        scale = 10**exp_offset
        pow10_cache[exp_offset] = scale
    quot, rem = divmod(scaled_int, scale)
    if rem != 0:
        raise ProgramError("mixed-grid value does not lie on cell exponent")
    return _decimal_from_scaled_int(quot, cell_exp)


def _reconstructed_series_mixed(
    n: int,
    visible_indices: Sequence[int],
    base_exp: int,
    quantum: Quantum,
    steps: Sequence[int],
    exp_offsets: Sequence[int],
) -> tuple[Decimal | None, ...]:
    out: list[Decimal | None] = [None] * n
    pow10_cache: dict[int, int] = {}
    for idx, step, off in zip(visible_indices, steps, exp_offsets, strict=True):
        out[idx] = _decimal_from_mixed_step(step, base_exp, quantum, off, pow10_cache)
    return tuple(out)


def _encode_v2_decimals(texts: Sequence[str | None], n: int, mask: bytes) -> bytes:
    flags = _V2Flag.GAPS if mask else _V2Flag(0)
    buf = bytearray([_V2_DECIMALS | flags])
    buf.extend(_encode_uleb128(n))
    buf.extend(mask)
    for item in texts:
        if item is not None:
            buf.extend(item.encode("ascii"))
            buf.append(0)
    return bytes(buf)


def _encode_v2_direct_packed(
    n: int,
    mask: bytes,
    exponent: int,
    quantum: Quantum,
    steps: Sequence[int],
    *,
    exp_offsets: Sequence[int] | None = None,
) -> bytes | None:
    lo = min(steps)
    if not -(1 << 63) <= lo < (1 << 63):
        return None
    width = (max(steps) - lo).bit_length()
    if width > 64:
        return None
    flags = _V2Flag(0)
    if quantum.q > 1:
        flags |= _V2Flag.QUANTUM
    if mask:
        flags |= _V2Flag.GAPS
    if exp_offsets is not None:
        flags |= _V2Flag.MIXED_GRID
    buf = bytearray([_V2_DIRECT | flags])
    buf.extend(_encode_uleb128(n))
    buf.extend(mask)
    buf.extend(_encode_sleb128(exponent))
    buf.extend(encode_quantum(quantum))
    if exp_offsets is not None:
        buf.extend(_encode_exp_offsets(exp_offsets))
    buf.extend(_encode_sleb128(lo))
    buf.append(width)
    buf.extend(_pack_unsigned_bits([s - lo for s in steps], width))
    return bytes(buf)


def _encode_v2_repeat_packed(
    n: int,
    mask: bytes,
    period: int,
    exponent: int,
    quantum: Quantum,
    unit_steps: Sequence[int],
    *,
    unit_exp_offsets: Sequence[int] | None = None,
) -> bytes | None:
    lo = min(unit_steps)
    if not -(1 << 63) <= lo < (1 << 63):
        return None
    width = (max(unit_steps) - lo).bit_length()
    if width > 64:
        return None
    flags = _V2Flag(0)
    if quantum.q > 1:
        flags |= _V2Flag.QUANTUM
    if mask:
        flags |= _V2Flag.GAPS
    if unit_exp_offsets is not None:
        flags |= _V2Flag.MIXED_GRID
    buf = bytearray([_V2_REPEAT | flags])
    buf.extend(_encode_uleb128(n))
    buf.extend(mask)
    buf.extend(_encode_uleb128(period))
    buf.extend(_encode_sleb128(exponent))
    buf.extend(encode_quantum(quantum))
    if unit_exp_offsets is not None:
        buf.extend(_encode_exp_offsets(unit_exp_offsets))
    buf.extend(_encode_sleb128(lo))
    buf.append(width)
    buf.extend(_pack_unsigned_bits([s - lo for s in unit_steps], width))
    return bytes(buf)


def _encode_v2_changes_stream(
    n: int,
    mask: bytes,
    exponent: int,
    quantum: Quantum,
    steps: Sequence[int],
    effective_shape: tuple[int, ...],
    visible_indices: Sequence[int],
    *,
    exp_offsets: Sequence[int] | None = None,
) -> tuple[bytes, ResidualMode] | None:
    if len(steps) < 2:
        return None
    if any(not -(1 << 63) <= s < (1 << 63) for s in steps):
        return None
    diffs = [b - a for a, b in pairwise(steps)]
    diff_mask = [False] * n
    for idx in visible_indices[1:]:
        diff_mask[idx] = True
    candidates = _residual_v2_candidates(diffs, shape=effective_shape, visible_mask=diff_mask)

    base_flags = _V2Flag(0)
    if quantum.q > 1:
        base_flags |= _V2Flag.QUANTUM
    if mask:
        base_flags |= _V2Flag.GAPS
    common = bytearray()
    common.extend(_encode_uleb128(n))
    common.extend(mask)
    common.extend(_encode_sleb128(exponent))
    common.extend(encode_quantum(quantum))
    if exp_offsets is not None:
        common.extend(_encode_exp_offsets(exp_offsets))
    common.extend(_encode_sleb128(steps[0]))

    best: tuple[bytes, ResidualMode] | None = None
    for mode, payload in candidates:
        extra = _encode_uleb128(effective_shape[1]) if mode is ResidualMode.COLUMN_RICE else b""
        if exp_offsets is None:
            header = bytes([_V2_CHANGES | int(base_flags) | (int(mode) << 6)])
        else:
            tag0 = _V2_CHANGES | int(base_flags) | (_V2_CHANGES_EXT_MODE << 6)
            ext_flags = _V2_CHANGES_SUB_MIXED | (int(mode) << 2)
            header = bytes([tag0, ext_flags])
        stream = header + bytes(common) + extra + payload
        if best is None or len(stream) < len(best[0]):
            best = (stream, mode)
    return best


def _encode_v2_column_changes_stream(
    rows: int,
    cols: int,
    mask: bytes,
    visible_indices: Sequence[int],
    active_cols: Sequence[int],
    col_min_exp: dict[int, int],
    col_quantums: dict[int, Quantum],
    col_steps: dict[int, tuple[int, ...]],
    *,
    exp_offsets: Sequence[int] | None = None,
) -> tuple[bytes, ResidualMode] | None:
    n = rows * cols
    for c in active_cols:
        if any(not -(1 << 63) <= s < (1 << 63) for s in col_steps[c]):
            return None

    # Column-major vertical diffs for GLOBAL_RICE and BLOCK_RICE (keeps blocks inside columns).
    cm_diffs: list[int] = []
    for c in active_cols:
        cm_diffs.extend(b - a for a, b in pairwise(col_steps[c]))
    if not cm_diffs:
        return None

    # Row-major vertical diffs for COLUMN_RICE (aligns with decode_residuals_v2's idx % cols).
    rm_diffs: list[int] = []
    rm_col_of: list[int] = []
    col_seen = [0] * cols
    for flat_idx in visible_indices:
        c = flat_idx % cols
        j = col_seen[c]
        col_seen[c] = j + 1
        if j > 0:
            rm_diffs.append(col_steps[c][j] - col_steps[c][j - 1])
            rm_col_of.append(c)

    cm_folded = _zigzag_fold(cm_diffs)
    candidates: list[tuple[ResidualMode, bytes]] = [
        (ResidualMode.GLOBAL_RICE, _encode_global_rice(cm_folded)),
        (ResidualMode.COLUMN_RICE, _encode_column_rice(_zigzag_fold(rm_diffs), cols, rm_col_of)),
    ]
    block_payload = _encode_block_rice(cm_folded)
    if block_payload is not None:
        candidates.append((ResidualMode.BLOCK_RICE, block_payload))

    uniform_exp = len({col_min_exp[c] for c in active_cols}) == 1
    has_quantums = any(col_quantums[c].q > 1 for c in active_cols)

    col_flags = _V2ColFlag(0)
    if uniform_exp:
        col_flags |= _V2ColFlag.UNIFORM_EXP
    if exp_offsets is not None:
        col_flags |= _V2ColFlag.MIXED_GRID
    if has_quantums:
        col_flags |= _V2ColFlag.HAS_QUANTUMS

    tag0 = _V2_CHANGES | (_V2_CHANGES_EXT_MODE << 6) | (int(_V2Flag.GAPS) if mask else 0)
    common = bytearray()
    common.extend(_encode_uleb128(rows))
    common.extend(_encode_uleb128(cols))
    common.extend(mask)
    if uniform_exp:
        common.extend(_encode_sleb128(col_min_exp[active_cols[0]]))
    else:
        for c in active_cols:
            common.extend(_encode_sleb128(col_min_exp[c]))
    if has_quantums:
        q_bmp = 0
        for j, c in enumerate(active_cols):
            if col_quantums[c].q > 1:
                q_bmp |= 1 << j
        common.extend(q_bmp.to_bytes((len(active_cols) + 7) // 8, "little"))
        for c in active_cols:
            if col_quantums[c].q > 1:
                common.extend(encode_quantum(col_quantums[c]))
    if exp_offsets is not None:
        common.extend(_encode_exp_offsets(exp_offsets))
    for c in active_cols:
        common.extend(_encode_sleb128(col_steps[c][0]))

    best: tuple[bytes, ResidualMode] | None = None
    for mode, payload in candidates:
        ext_flags = _V2_CHANGES_SUB_COLUMN | (int(mode) << 2) | int(col_flags)
        stream = bytes([tag0, ext_flags]) + bytes(common) + payload
        if best is None or len(stream) < len(best[0]):
            best = (stream, mode)
    return best


def _reconstructed_series(
    n: int,
    visible_indices: Sequence[int],
    exponent: int,
    quantum: Quantum,
    steps: Sequence[int],
) -> tuple[Decimal | None, ...]:
    out: list[Decimal | None] = [None] * n
    for idx, step in zip(visible_indices, steps, strict=True):
        out[idx] = reconstruct_with_quantum(step, 0, exponent, quantum)
    return tuple(out)


def _decode_storage_v2_changes_ext(
    stream: bytes,
    raw_flags: int,
    printing: Printing,
) -> tuple[str | None, ...]:
    if len(stream) < 2:
        raise ProgramError("truncated extended storage v2 changes header")
    ext_flags = stream[1]
    sub_kind = ext_flags & 0x03
    ext_mode_bits = (ext_flags >> 2) & 0x03
    try:
        mode = ResidualMode(ext_mode_bits)
    except ValueError as exc:
        raise ProgramError(
            f"reserved residual mode in extended storage v2 changes: {ext_mode_bits}"
        ) from exc

    if sub_kind == _V2_CHANGES_SUB_MIXED:
        if ext_flags & 0xF0:
            raise ProgramError("invalid flags for mixed-grid storage v2 changes")
        n, pos = _decode_uleb128(stream, 2, max_value=_MAX_STORAGE_V2_LEN)
        if n < 2:
            raise ProgramError("storage v2 changes requires length >= 2")
        if raw_flags & _V2Flag.GAPS:
            visible_indices, pos = _decode_gap_mask(stream, pos, n, min_visible=2)
        else:
            visible_indices = tuple(range(n))
        exponent, pos = _decode_sleb128(
            stream, pos, min_value=-_MAX_EXPONENT_ABS, max_value=_MAX_EXPONENT_ABS,
        )
        if raw_flags & _V2Flag.QUANTUM:
            if pos >= len(stream):
                raise ProgramError("truncated quantum in mixed-grid storage v2 changes")
            quantum, pos = decode_quantum(stream, pos)
            if quantum.q < 2:
                raise ProgramError("non-canonical quantum flag")
        else:
            quantum = Quantum(1, 0)
        exp_offsets, pos = _decode_exp_offsets(stream, pos, len(visible_indices))
        first_step, pos = _decode_sleb128(stream, pos)
        dec_shape: tuple[int, ...] = ()
        diff_mask: list[bool] | None = None
        if mode is ResidualMode.COLUMN_RICE:
            cols, pos = _decode_uleb128(stream, pos, max_value=n)
            if cols < 2 or n % cols != 0:
                raise ProgramError("invalid column count in storage v2 changes")
            dec_shape = (n // cols, cols)
            diff_mask = [False] * n
            for idx in visible_indices[1:]:
                diff_mask[idx] = True
        diffs = decode_residuals_v2(
            mode,
            stream[pos:],
            count=len(visible_indices) - 1,
            shape=dec_shape,
            visible_mask=diff_mask,
        )
        steps = [first_step]
        cur = first_step
        for delta in diffs:
            cur += delta
            steps.append(cur)
        numbers = _reconstructed_series_mixed(
            n, visible_indices, exponent, quantum, steps, exp_offsets,
        )
        return printing.apply(numbers)

    if sub_kind == _V2_CHANGES_SUB_COLUMN:
        if raw_flags & _V2Flag.QUANTUM:
            raise ProgramError("global QUANTUM flag is invalid on column-changes stream")
        if ext_flags & 0x80:
            raise ProgramError("reserved flag bit set in column-changes header")
        col_flags = _V2ColFlag(ext_flags & 0x70)
        rows, pos = _decode_uleb128(stream, 2, max_value=_MAX_STORAGE_V2_LEN)
        cols, pos = _decode_uleb128(stream, pos, max_value=_MAX_STORAGE_V2_LEN)
        if rows < 2 or cols < 2 or rows * cols > _MAX_STORAGE_V2_LEN:
            raise ProgramError("invalid 2D shape in column-changes stream")
        n = rows * cols
        if raw_flags & _V2Flag.GAPS:
            visible_indices, pos = _decode_gap_mask(stream, pos, n, min_visible=2)
        else:
            visible_indices = tuple(range(n))

        col_vis_indices: list[list[int]] = [[] for _ in range(cols)]
        for flat_idx in visible_indices:
            col_vis_indices[flat_idx % cols].append(flat_idx)
        active_cols = tuple(c for c in range(cols) if col_vis_indices[c])
        total_diffs = sum(max(0, len(col_vis_indices[c]) - 1) for c in active_cols)
        if total_diffs < 1:
            raise ProgramError("column-changes stream requires at least one vertical difference")

        col_min_exp: dict[int, int] = {}
        if col_flags & _V2ColFlag.UNIFORM_EXP:
            common_exp, pos = _decode_sleb128(
                stream, pos, min_value=-_MAX_EXPONENT_ABS, max_value=_MAX_EXPONENT_ABS,
            )
            for c in active_cols:
                col_min_exp[c] = common_exp
        else:
            for c in active_cols:
                col_min_exp[c], pos = _decode_sleb128(
                    stream, pos, min_value=-_MAX_EXPONENT_ABS, max_value=_MAX_EXPONENT_ABS,
                )
            if len(set(col_min_exp.values())) < 2:
                raise ProgramError("non-canonical per-column exponents on uniform table")

        col_quantums: dict[int, Quantum] = {c: Quantum(1, 0) for c in active_cols}
        if col_flags & _V2ColFlag.HAS_QUANTUMS:
            q_bmp_len = (len(active_cols) + 7) // 8
            if pos + q_bmp_len > len(stream):
                raise ProgramError("truncated column quantum bitmap")
            q_bmp = int.from_bytes(stream[pos:pos + q_bmp_len], "little")
            pos += q_bmp_len
            if q_bmp == 0 or (q_bmp >> len(active_cols)):
                raise ProgramError("invalid column quantum bitmap")
            for j, c in enumerate(active_cols):
                if (q_bmp >> j) & 1:
                    if len(col_vis_indices[c]) < 2:
                        raise ProgramError("non-canonical quantum on single-value column")
                    if pos >= len(stream):
                        raise ProgramError("truncated column quantum")
                    q_c, pos = decode_quantum(stream, pos)
                    if q_c.q < 2:
                        raise ProgramError("non-canonical column quantum")
                    col_quantums[c] = q_c

        col_exp_offsets: tuple[int, ...] | None = None
        if col_flags & _V2ColFlag.MIXED_GRID:
            col_exp_offsets, pos = _decode_exp_offsets(stream, pos, len(visible_indices))
            col_has_zero = {c: False for c in active_cols}
            for flat_idx, off in zip(visible_indices, col_exp_offsets, strict=True):
                if off == 0:
                    col_has_zero[flat_idx % cols] = True
            if not all(col_has_zero.values()):
                raise ProgramError("non-canonical column minimum exponent in mixed-grid table")

        first_steps: dict[int, int] = {}
        for c in active_cols:
            first_steps[c], pos = _decode_sleb128(stream, pos)

        step_by_idx: dict[int, int] = {}
        if mode is ResidualMode.COLUMN_RICE:
            rm_mask = [False] * n
            col_seen = [0] * cols
            for flat_idx in visible_indices:
                c = flat_idx % cols
                if col_seen[c] > 0:
                    rm_mask[flat_idx] = True
                col_seen[c] += 1
            diffs = decode_residuals_v2(
                mode,
                stream[pos:],
                count=total_diffs,
                shape=(rows, cols),
                visible_mask=rm_mask,
            )
            diff_iter = iter(diffs)
            col_cur: dict[int, int] = {}
            for flat_idx in visible_indices:
                c = flat_idx % cols
                if c not in col_cur:
                    col_cur[c] = first_steps[c]
                else:
                    col_cur[c] += next(diff_iter)
                step_by_idx[flat_idx] = col_cur[c]
        else:
            diffs = decode_residuals_v2(mode, stream[pos:], count=total_diffs)
            diff_iter = iter(diffs)
            for c in active_cols:
                cur_c = first_steps[c]
                for j, flat_idx in enumerate(col_vis_indices[c]):
                    if j > 0:
                        cur_c += next(diff_iter)
                    step_by_idx[flat_idx] = cur_c

        out: list[Decimal | None] = [None] * n
        pow10_cache: dict[int, int] = {}
        if col_exp_offsets is None:
            for flat_idx in visible_indices:
                c = flat_idx % cols
                out[flat_idx] = reconstruct_with_quantum(
                    step_by_idx[flat_idx], 0, col_min_exp[c], col_quantums[c],
                )
        else:
            for flat_idx, off in zip(visible_indices, col_exp_offsets, strict=True):
                c = flat_idx % cols
                out[flat_idx] = _decimal_from_mixed_step(
                    step_by_idx[flat_idx], col_min_exp[c], col_quantums[c], off, pow10_cache,
                )
        return printing.apply(out)

    raise ProgramError(f"reserved extended storage v2 changes subtype: {sub_kind}")


def _decode_storage_v2_body(stream: bytes, printing: Printing) -> tuple[str | None, ...]:
    if not stream:
        raise ProgramError("missing storage v2 stream")
    tag = stream[0] & 0x0F
    raw_flags = stream[0] & 0xF0

    if tag == _V2_DECIMALS:
        if raw_flags & ~int(_V2Flag.GAPS):
            raise ProgramError("invalid flags for storage v2 decimals")
        if not printing.is_identity:
            raise ProgramError("non-canonical printing prefix on decimal-string stream")
        n, pos = _decode_uleb128(stream, 1, max_value=_MAX_STORAGE_V2_LEN)
        if n < 1:
            raise ProgramError("storage v2 length must be >= 1")
        if raw_flags & _V2Flag.GAPS:
            visible_indices, pos = _decode_gap_mask(stream, pos, n)
        else:
            visible_indices = tuple(range(n))
        body = stream[pos:]
        if not body or body[-1] != 0:
            raise ProgramError("invalid storage v2 decimal stream")
        parts = body[:-1].split(b"\0")
        if len(parts) != len(visible_indices):
            raise ProgramError("storage v2 decimal count mismatch")
        out_str: list[str | None] = [None] * n
        for idx, raw_part in zip(visible_indices, parts, strict=True):
            try:
                text = raw_part.decode("ascii")
            except UnicodeDecodeError as exc:
                raise ProgramError("invalid ASCII decimal string") from exc
            if not _DECIMAL_TEXT.fullmatch(text):
                raise ProgramError("invalid decimal literal in storage v2 stream")
            try:
                dec = Decimal(text)
            except InvalidOperation as exc:
                raise ProgramError("invalid decimal literal in storage v2 stream") from exc
            if not dec.is_finite():
                raise ProgramError("non-finite decimal literal in storage v2 stream")
            out_str[idx] = text
        return tuple(out_str)

    if tag == _V2_DIRECT:
        if raw_flags & ~int(_V2Flag.QUANTUM | _V2Flag.GAPS | _V2Flag.MIXED_GRID):
            raise ProgramError("invalid flags for storage v2 direct")
        n, pos = _decode_uleb128(stream, 1, max_value=_MAX_STORAGE_V2_LEN)
        if n < 1:
            raise ProgramError("storage v2 length must be >= 1")
        if raw_flags & _V2Flag.GAPS:
            visible_indices, pos = _decode_gap_mask(stream, pos, n)
        else:
            visible_indices = tuple(range(n))
        exponent, pos = _decode_sleb128(stream, pos, min_value=-_MAX_EXPONENT_ABS, max_value=_MAX_EXPONENT_ABS)
        if raw_flags & _V2Flag.QUANTUM:
            if pos >= len(stream):
                raise ProgramError("truncated quantum in storage v2 direct")
            quantum, pos = decode_quantum(stream, pos)
            if quantum.q < 2:
                raise ProgramError("non-canonical quantum flag")
        else:
            quantum = Quantum(1, 0)
        exp_offsets: tuple[int, ...] | None = None
        if raw_flags & _V2Flag.MIXED_GRID:
            exp_offsets, pos = _decode_exp_offsets(stream, pos, len(visible_indices))
        lo, pos = _decode_sleb128(stream, pos)
        if pos >= len(stream):
            raise ProgramError("truncated bit width in storage v2 direct")
        width = stream[pos]
        pos += 1
        if width > 64:
            raise ProgramError(f"invalid bit width: {width}")
        deltas = _unpack_unsigned_bits_strict(stream[pos:], len(visible_indices), width)
        steps = [lo + d for d in deltas]
        if exp_offsets is not None:
            numbers = _reconstructed_series_mixed(
                n, visible_indices, exponent, quantum, steps, exp_offsets,
            )
        else:
            numbers = _reconstructed_series(n, visible_indices, exponent, quantum, steps)
        return printing.apply(numbers)

    if tag == _V2_REPEAT:
        if raw_flags & ~int(_V2Flag.QUANTUM | _V2Flag.GAPS | _V2Flag.MIXED_GRID):
            raise ProgramError("invalid flags for storage v2 repeat")
        n, pos = _decode_uleb128(stream, 1, max_value=_MAX_STORAGE_V2_LEN)
        if n < 2:
            raise ProgramError("storage v2 repeat requires length >= 2")
        if raw_flags & _V2Flag.GAPS:
            visible_indices, pos = _decode_gap_mask(stream, pos, n, min_visible=2)
        else:
            visible_indices = tuple(range(n))
        vis_count = len(visible_indices)
        period, pos = _decode_uleb128(stream, pos, max_value=vis_count // 2)
        if period < 1:
            raise ProgramError("repeat period must be >= 1")
        exponent, pos = _decode_sleb128(stream, pos, min_value=-_MAX_EXPONENT_ABS, max_value=_MAX_EXPONENT_ABS)
        if raw_flags & _V2Flag.QUANTUM:
            if pos >= len(stream):
                raise ProgramError("truncated quantum in storage v2 repeat")
            quantum, pos = decode_quantum(stream, pos)
            if quantum.q < 2:
                raise ProgramError("non-canonical quantum flag")
        else:
            quantum = Quantum(1, 0)
        unit_exp_offsets: tuple[int, ...] | None = None
        if raw_flags & _V2Flag.MIXED_GRID:
            unit_exp_offsets, pos = _decode_exp_offsets(stream, pos, period)
        lo, pos = _decode_sleb128(stream, pos)
        if pos >= len(stream):
            raise ProgramError("truncated bit width in storage v2 repeat")
        width = stream[pos]
        pos += 1
        if width > 64:
            raise ProgramError(f"invalid bit width: {width}")
        deltas = _unpack_unsigned_bits_strict(stream[pos:], period, width)
        unit = [lo + d for d in deltas]
        steps = [unit[j % period] for j in range(vis_count)]
        if unit_exp_offsets is not None:
            full_offsets = [unit_exp_offsets[j % period] for j in range(vis_count)]
            numbers = _reconstructed_series_mixed(
                n, visible_indices, exponent, quantum, steps, full_offsets,
            )
        else:
            numbers = _reconstructed_series(n, visible_indices, exponent, quantum, steps)
        return printing.apply(numbers)

    if tag == _V2_CHANGES:
        mode_bits = (raw_flags >> 6) & 0x03
        if mode_bits == _V2_CHANGES_EXT_MODE:
            return _decode_storage_v2_changes_ext(stream, raw_flags, printing)
        try:
            mode = ResidualMode(mode_bits)
        except ValueError as exc:
            raise ProgramError(f"reserved residual mode in storage v2 changes: {mode_bits}") from exc
        n, pos = _decode_uleb128(stream, 1, max_value=_MAX_STORAGE_V2_LEN)
        if n < 2:
            raise ProgramError("storage v2 changes requires length >= 2")
        if raw_flags & _V2Flag.GAPS:
            visible_indices, pos = _decode_gap_mask(stream, pos, n, min_visible=2)
        else:
            visible_indices = tuple(range(n))
        exponent, pos = _decode_sleb128(stream, pos, min_value=-_MAX_EXPONENT_ABS, max_value=_MAX_EXPONENT_ABS)
        if raw_flags & _V2Flag.QUANTUM:
            if pos >= len(stream):
                raise ProgramError("truncated quantum in storage v2 changes")
            quantum, pos = decode_quantum(stream, pos)
            if quantum.q < 2:
                raise ProgramError("non-canonical quantum flag")
        else:
            quantum = Quantum(1, 0)
        first_step, pos = _decode_sleb128(stream, pos)
        dec_shape: tuple[int, ...] = ()
        diff_mask: list[bool] | None = None
        if mode is ResidualMode.COLUMN_RICE:
            cols, pos = _decode_uleb128(stream, pos, max_value=n)
            if cols < 2 or n % cols != 0:
                raise ProgramError("invalid column count in storage v2 changes")
            dec_shape = (n // cols, cols)
            diff_mask = [False] * n
            for idx in visible_indices[1:]:
                diff_mask[idx] = True
        diffs = decode_residuals_v2(
            mode,
            stream[pos:],
            count=len(visible_indices) - 1,
            shape=dec_shape,
            visible_mask=diff_mask,
        )
        steps = [first_step]
        cur = first_step
        for delta in diffs:
            cur += delta
            steps.append(cur)
        numbers = _reconstructed_series(n, visible_indices, exponent, quantum, steps)
        return printing.apply(numbers)

    raise ProgramError(f"unknown storage v2 tag: 0x{tag:02x}")


def _build_column_changes(
    texts: tuple[str | None, ...],
    visible_indices: tuple[int, ...],
    decimals: tuple[Decimal, ...],
    rows: int,
    cols: int,
    mask: bytes,
) -> tuple[bytes, Quantum, ResidualMode, tuple[Quantum, ...]] | None:
    """Build the shortest lossless 2D column-wise vertical changes baseline."""
    n = rows * cols
    col_vis_indices: list[list[int]] = [[] for _ in range(cols)]
    col_decimals: list[list[Decimal]] = [[] for _ in range(cols)]
    for flat_idx, dec in zip(visible_indices, decimals, strict=True):
        c = flat_idx % cols
        col_vis_indices[c].append(flat_idx)
        col_decimals[c].append(dec)
    active_cols = tuple(c for c in range(cols) if col_vis_indices[c])
    total_diffs = sum(max(0, len(col_vis_indices[c]) - 1) for c in active_cols)
    if total_diffs < 1:
        return None

    col_min_exp: dict[int, int] = {}
    col_ints: dict[int, tuple[int, ...]] = {}
    col_detected_q: dict[int, Quantum] = {}
    col_greedy_q: dict[int, Quantum] = {}
    for c in active_cols:
        scaled_c = _try_scale_to_ints(col_decimals[c])
        if scaled_c is None:
            return None
        exp_c, ints_c = scaled_c
        col_min_exp[c] = exp_c
        col_ints[c] = ints_c
        det_q = detect_quantum(col_decimals[c], exp_c)
        col_detected_q[c] = det_q
        if det_q.q == 1:
            col_greedy_q[c] = det_q
        else:
            steps_q = tuple((v - det_q.r) // det_q.q for v in ints_c)
            cost_q = (
                len(encode_quantum(det_q))
                + len(_encode_sleb128(steps_q[0]))
                + len(_encode_global_rice(_zigzag_fold([b - a for a, b in pairwise(steps_q)])))
            )
            cost_1 = (
                len(_encode_sleb128(ints_c[0]))
                + len(_encode_global_rice(_zigzag_fold([b - a for a, b in pairwise(ints_c)])))
            )
            col_greedy_q[c] = det_q if cost_q < cost_1 else Quantum(1, 0)

    reconstructed_uniform: list[Decimal | None] = [None] * n
    for c in active_cols:
        exp_c = col_min_exp[c]
        for flat_idx, v_int in zip(col_vis_indices[c], col_ints[c], strict=True):
            reconstructed_uniform[flat_idx] = _decimal_from_scaled_int(v_int, exp_c)
    printing_uniform = Printing.describe(reconstructed_uniform, texts).prefix()

    grid_options: list[tuple[tuple[int, ...] | None, bytes]] = [(None, printing_uniform)]
    if len(printing_uniform) >= 2:
        vis_exps = [d.as_tuple().exponent for d in decimals]
        if all(isinstance(e, int) and e <= _MAX_EXPONENT_ABS for e in vis_exps):
            offsets = tuple(
                int(e) - col_min_exp[flat_idx % cols]
                for flat_idx, e in zip(visible_indices, vis_exps, strict=True)
            )
            if max(offsets) >= 1:
                reconstructed_mixed: list[Decimal | None] = [None] * n
                pow10_cache: dict[int, int] = {}
                col_pos = [0] * cols
                for flat_idx, off in zip(visible_indices, offsets, strict=True):
                    c = flat_idx % cols
                    v_int = col_ints[c][col_pos[c]]
                    col_pos[c] += 1
                    reconstructed_mixed[flat_idx] = _decimal_from_mixed_step(
                        v_int, col_min_exp[c], Quantum(1, 0), off, pow10_cache,
                    )
                printing_mixed = Printing.describe(reconstructed_mixed, texts).prefix()
                grid_options.append((offsets, printing_mixed))

    q_sets: list[dict[int, Quantum]] = [{c: Quantum(1, 0) for c in active_cols}]
    if any(col_greedy_q[c].q > 1 for c in active_cols):
        q_sets.insert(0, col_greedy_q)
    if any(col_detected_q[c] != col_greedy_q[c] for c in active_cols):
        q_sets.append(col_detected_q)

    best: tuple[bytes, Quantum, ResidualMode, tuple[Quantum, ...]] | None = None
    for q_map in q_sets:
        col_steps = {
            c: tuple((v - q_map[c].r) // q_map[c].q for v in col_ints[c])
            for c in active_cols
        }
        col_q_tuple = tuple(q_map.get(c, Quantum(1, 0)) for c in range(cols))
        active_qs = {q_map[c] for c in active_cols}
        summary_q = next(iter(active_qs)) if len(active_qs) == 1 else Quantum(1, 0)
        for offsets_opt, print_prefix in grid_options:
            encoded = _encode_v2_column_changes_stream(
                rows,
                cols,
                mask,
                visible_indices,
                active_cols,
                col_min_exp,
                q_map,
                col_steps,
                exp_offsets=offsets_opt,
            )
            if encoded is None:
                continue
            stream, mode = encoded
            archive = print_prefix + stream
            if best is None or len(archive) < len(best[0]):
                best = (archive, summary_q, mode, col_q_tuple)
    return best


def unpack_storage_v2(data: bytes) -> tuple[str | None, ...]:
    """Decode any v2 automatic baseline archive back to exact printed strings (and `None` gaps)."""
    if not isinstance(data, (bytes, bytearray)) or not data:
        raise ProgramError("storage v2 archive must be non-empty bytes")
    raw = bytes(data)
    printing, stream = Printing.read(raw)
    return _decode_storage_v2_body(stream, printing)


def describe_storage_v2(
    values: Sequence[str | None],
    *,
    shape: tuple[int, ...] = (),
) -> StorageV2Summary:
    """Build first-class lossless v2 automatic baseline DGPs for `values`."""
    texts, visible_indices, decimals = _parse_storage_v2_values(values)
    n = len(texts)
    if shape:
        norm_shape = tuple(_require_int(d, "shape dimension") for d in shape)
        if any(d < 1 for d in norm_shape) or math.prod(norm_shape) != n:
            raise ProgramError(f"shape {norm_shape} does not match values length {n}")
    else:
        norm_shape = (n,)

    mask = _encode_gap_mask(n, visible_indices)
    mask_bytes = len(mask)
    scaled = _try_scale_to_ints(decimals)

    def make_dgp(
        baseline_id: str,
        archive: bytes,
        quantum: Quantum,
        residual_mode: ResidualMode | None,
        *,
        column_quantums: tuple[Quantum, ...] | None = None,
    ) -> BaselineDGP:
        if unpack_storage_v2(archive) != texts:
            raise ProgramError(f"lossless check failed for {baseline_id}")
        return BaselineDGP(
            id=baseline_id,
            label=_BASELINE_LABELS[baseline_id],
            bits=(len(archive) - mask_bytes) * 8,
            archive=archive,
            quantum=quantum,
            residual_mode=residual_mode,
            mask_bytes=mask_bytes,
            column_quantums=column_quantums,
        )

    # 1. baseline/direct: shortest of decimal-string fallback and quantum-aware bit-packed.
    direct_best_archive = _encode_v2_decimals(texts, n, mask)
    direct_best_quantum = Quantum(1, 0)

    changes_dgp: BaselineDGP | None = None
    column_changes_dgp: BaselineDGP | None = None
    repeat_dgp: BaselineDGP | None = None

    if scaled is not None:
        min_exp, ints = scaled
        detected_q = detect_quantum(decimals, min_exp)
        quantums = (detected_q, Quantum(1, 0)) if detected_q.q > 1 else (Quantum(1, 0),)

        # Printing prefix depends only on (min_exp, ints) since reconstructed decimals equal
        # `Decimal(v_i).scaleb(min_exp)` regardless of `(q, r)`.
        reconstructed = _reconstructed_series(n, visible_indices, min_exp, Quantum(1, 0), ints)
        printing_prefix = Printing.describe(reconstructed, texts).prefix()

        grid_options: list[tuple[tuple[int, ...] | None, bytes]] = [(None, printing_prefix)]
        mixed_offsets: tuple[int, ...] | None = None
        mixed_printing_prefix = b""
        if len(printing_prefix) >= 2:
            raw_exps = [d.as_tuple().exponent for d in decimals]
            if all(isinstance(e, int) and e <= _MAX_EXPONENT_ABS for e in raw_exps):
                offsets = tuple(int(e) - min_exp for e in raw_exps)
                if max(offsets) >= 1:
                    reconstructed_mixed = _reconstructed_series_mixed(
                        n, visible_indices, min_exp, Quantum(1, 0), ints, offsets,
                    )
                    mixed_offsets = offsets
                    mixed_printing_prefix = Printing.describe(reconstructed_mixed, texts).prefix()
                    grid_options.append((mixed_offsets, mixed_printing_prefix))

        for quantum in quantums:
            steps = tuple((v - quantum.r) // quantum.q for v in ints)
            for offsets_opt, print_prefix in grid_options:
                packed = _encode_v2_direct_packed(
                    n, mask, min_exp, quantum, steps, exp_offsets=offsets_opt,
                )
                if packed is not None:
                    candidate = print_prefix + packed
                    if len(candidate) < len(direct_best_archive):
                        direct_best_archive = candidate
                        direct_best_quantum = quantum

        # 2. baseline/changes (when >= 2 visible values fit on the integer grid).
        if len(ints) >= 2:
            best_changes: tuple[bytes, Quantum, ResidualMode] | None = None
            for quantum in quantums:
                steps = tuple((v - quantum.r) // quantum.q for v in ints)
                for offsets_opt, print_prefix in grid_options:
                    encoded = _encode_v2_changes_stream(
                        n,
                        mask,
                        min_exp,
                        quantum,
                        steps,
                        norm_shape,
                        visible_indices,
                        exp_offsets=offsets_opt,
                    )
                    if encoded is not None:
                        stream, mode = encoded
                        archive = print_prefix + stream
                        if best_changes is None or len(archive) < len(best_changes[0]):
                            best_changes = (archive, quantum, mode)
            if best_changes is not None:
                changes_dgp = make_dgp(
                    "baseline/changes", best_changes[0], best_changes[1], best_changes[2],
                )

        # 3. baseline/repeat (when visible sequence repeats with period <= vis_count // 2).
        if len(ints) >= 2:
            best_repeat: tuple[bytes, Quantum] | None = None
            period = _shortest_period(ints)
            if period <= len(ints) // 2:
                for quantum in quantums:
                    unit_steps = tuple((v - quantum.r) // quantum.q for v in ints[:period])
                    packed_rep = _encode_v2_repeat_packed(
                        n, mask, period, min_exp, quantum, unit_steps,
                    )
                    if packed_rep is not None:
                        archive = printing_prefix + packed_rep
                        if best_repeat is None or len(archive) < len(best_repeat[0]):
                            best_repeat = (archive, quantum)
            if mixed_offsets is not None:
                paired = [(v << 12) | off for v, off in zip(ints, mixed_offsets, strict=True)]
                mixed_period = _shortest_period(paired)
                if mixed_period <= len(ints) // 2:
                    unit_offsets = mixed_offsets[:mixed_period]
                    if min(unit_offsets) == 0 and max(unit_offsets) >= 1:
                        for quantum in quantums:
                            unit_steps = tuple(
                                (v - quantum.r) // quantum.q for v in ints[:mixed_period]
                            )
                            packed_rep = _encode_v2_repeat_packed(
                                n,
                                mask,
                                mixed_period,
                                min_exp,
                                quantum,
                                unit_steps,
                                unit_exp_offsets=unit_offsets,
                            )
                            if packed_rep is not None:
                                archive = mixed_printing_prefix + packed_rep
                                if best_repeat is None or len(archive) < len(best_repeat[0]):
                                    best_repeat = (archive, quantum)
            if best_repeat is not None:
                repeat_dgp = make_dgp("baseline/repeat", best_repeat[0], best_repeat[1], None)

    # 4. baseline/column_changes (2D tables with >= 2 rows and >= 2 columns; independent of global scale).
    if len(norm_shape) == 2 and norm_shape[0] >= 2 and norm_shape[1] >= 2:
        col_best = _build_column_changes(
            texts, visible_indices, decimals, norm_shape[0], norm_shape[1], mask,
        )
        if col_best is not None:
            column_changes_dgp = make_dgp(
                "baseline/column_changes",
                col_best[0],
                col_best[1],
                col_best[2],
                column_quantums=col_best[3],
            )

    direct_dgp = make_dgp("baseline/direct", direct_best_archive, direct_best_quantum, None)
    all_baselines = [direct_dgp]
    if changes_dgp is not None:
        all_baselines.append(changes_dgp)
    if column_changes_dgp is not None:
        all_baselines.append(column_changes_dgp)
    if repeat_dgp is not None:
        all_baselines.append(repeat_dgp)
    all_baselines.sort(key=lambda b: (b.bits, _BASELINE_TIE_ORDER[b.id]))
    ranked = tuple(all_baselines)
    return StorageV2Summary(
        baselines=ranked,
        best=ranked[0],
        direct=direct_dgp,
        changes=changes_dgp,
        repeat=repeat_dgp,
        column_changes=column_changes_dgp,
    )
