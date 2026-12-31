"""Self-contained reconstruction of a program's visible output, to the reported grid.

The interpreter receives bytes only. They include the program, rounding convention,
precision and signed corrections. The public visibility bitmap travels with a
challenge for convenience. No corrections or observations travel for its gaps.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal, localcontext
from enum import Enum, IntFlag

from .program import (
    Program, ProgramError, _decode_sleb128, _decode_uleb128, _encode_sleb128, _encode_uleb128,
    decode_program_prefix, run_program,
)
from .score import quantize_on_grid
from .storage import Printing, Rice
from .target import RoundingRule
from .witness import Value

ARCHIVE_SCHEMA = "seed42-lossless/1"
_PROGRAM = 6
_MAX_GRID = 4096


class Coding(str, Enum):
    EXACT = "exact"
    RICE = "rice"


class _Flag(IntFlag):
    HALF_UP = 16
    MIXED = 32
    GAPS = 64
    EXACT = 128


@dataclass(frozen=True)
class Archive:
    data: bytes
    mask_bytes: int
    settings_bits: int
    spelling_bits: int
    correction_bits: int
    padding_bits: int
    k: int | None

    @property
    def bits(self) -> int:
        """Every bit except the public positions supplied to all descriptions."""
        return (len(self.data) - self.mask_bytes) * 8

    @property
    def coding(self) -> Coding:
        return Coding.EXACT if self.k is None else Coding.RICE

    def report(self) -> dict[str, int | None]:
        return {
            "bits": self.bits, "file_bytes": len(self.data), "mask_bytes": self.mask_bytes,
            "settings_bits": self.settings_bits, "spelling_bits": self.spelling_bits,
            "correction_bits": self.correction_bits, "padding_bits": self.padding_bits, "k": self.k,
        }


def pack(
    program: Program, rounding: RoundingRule, cells: tuple[Value | None, ...], steps: tuple[int | None, ...],
) -> Archive:
    """Build and verify the actual file, retaining the difference between a fit and its corrections."""
    if rounding is RoundingRule.INTERVAL:
        raise ProgramError("a file needs a single rounding rule")
    exponents = [v.exponent for v in cells if v is not None]
    errors = [s for s in steps if s is not None]
    if not exponents or len(cells) != len(steps) or any(
        (v is None) != (s is None) for v, s in zip(cells, steps, strict=True)
    ):
        raise ProgramError("corrections must cover precisely the visible positions")
    flags = _Flag.HALF_UP if rounding is RoundingRule.HALF_UP else _Flag(0)
    mask = b""
    if len(errors) < len(cells):
        flags |= _Flag.GAPS
        mask = bytes(sum((v is not None) << j for j, v in enumerate(cells[i:i + 8]))
                     for i in range(0, len(cells), 8))
    grids = _encode_sleb128(exponents[0])
    if len(set(exponents)) > 1:
        flags |= _Flag.MIXED
        grids = b"".join(map(_encode_sleb128, exponents))
    if any(errors):
        rice = Rice.encode(errors)
        parameter, payload = _encode_uleb128(rice.k), rice.payload
        k, padding = rice.k, rice.padding_bits
    else:
        k, padding = None, 0
        flags |= _Flag.EXACT
        parameter = payload = b""
    # The program is self-delimiting. A mixed grid follows it so its count is known.
    header = bytes([_PROGRAM | flags]) + (b"" if flags & _Flag.MIXED else grids)
    body = program.bytecode + mask + (grids if flags & _Flag.MIXED else b"")
    stream = header + parameter + body + payload
    numbers = _numbers(stream)
    if len(numbers) != len(cells):
        raise ProgramError("reconstructed length differs from target")
    texts = tuple(v.text if v is not None else None for v in cells)
    for actual, cell in zip(numbers, cells, strict=True):
        if cell is None:
            if actual is not None:
                raise ProgramError("reconstruction disclosed a withheld position")
        elif actual is None or actual != cell.decimal or actual.as_tuple().exponent != cell.exponent:
            raise ProgramError("reconstruction differs from target or its precision")
    prefix = Printing.describe(numbers, texts).prefix()
    archive = Archive(
        data=prefix + stream, mask_bytes=len(mask), settings_bits=8 * (1 + len(grids) + len(parameter)),
        spelling_bits=8 * len(prefix), correction_bits=8 * len(payload) - padding, padding_bits=padding, k=k,
    )
    if prefix and unpack(archive.data) != texts:
        raise ProgramError("reconstruction differs from the printed spelling")
    return archive


def _grid(data: bytes, pos: int) -> tuple[int, int]:
    return _decode_sleb128(data, pos, min_value=-_MAX_GRID, max_value=308)


def unpack(data: bytes) -> tuple[str | None, ...]:
    """Decode the original printed strings without consulting a dataset, draft or author."""
    printing, message = Printing.read(data)
    return printing.apply(_numbers(message))


def _numbers(data: bytes) -> tuple[Decimal | None, ...]:
    if not data or data[0] & 15 != _PROGRAM:
        raise ProgramError("unknown reconstruction format")
    flags = _Flag(data[0] & 0xF0)
    rounding = RoundingRule.HALF_UP if flags & _Flag.HALF_UP else RoundingRule.HALF_EVEN
    pos = 1
    grid = 0
    if not flags & _Flag.MIXED:
        grid, pos = _grid(data, pos)
    k = 0
    if not flags & _Flag.EXACT:
        k, pos = _decode_uleb128(data, pos)
    program = decode_program_prefix(data[pos:])
    pos += len(program.bytecode)
    predictions = run_program(program).values
    n = len(predictions)
    visible: Sequence[int] = range(n)
    if flags & _Flag.GAPS:
        size = (n + 7) // 8
        mask = int.from_bytes(data[pos:pos + size], "little")
        pos += size
        if pos > len(data) or mask >> n or not 0 < mask.bit_count() < n:
            raise ProgramError("invalid visibility bitmap")
        visible = tuple(i for i in range(n) if (mask >> i) & 1)
    grids = [grid] * len(visible)
    if flags & _Flag.MIXED:
        for j in range(len(grids)):
            grids[j], pos = _grid(data, pos)
    if flags & _Flag.EXACT:
        if pos != len(data):
            raise ProgramError("unexpected corrections after exact program")
        errors = (0,) * len(visible)
    else:
        errors = Rice(k, data[pos:]).decode(len(visible))
    out: list[Decimal | None] = [None] * n
    with localcontext() as ctx:
        for i, exponent, correction in zip(visible, grids, errors, strict=True):
            ctx.prec = max(abs(exponent) + 340, abs(correction).bit_length() + 2)
            pred = quantize_on_grid(predictions[i], exponent, rounding)
            out[i] = pred + Decimal(correction).scaleb(exponent)
    return tuple(out)
