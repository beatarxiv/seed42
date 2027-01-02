"""Self-contained reconstruction of a program's visible output, to the reported grid.

The interpreter receives bytes only. They include the program, rounding convention,
precision and signed corrections. The public visibility bitmap travels with a
challenge for convenience. No corrections or observations travel for its gaps.

Supports:
- `seed42-lossless/1` (`_PROGRAM = 6`): legacy `seed42-program/1` DSL archives.
- `seed42-lossless/2` (`_PROGRAM_V2 = 9`): self-contained Python 3.13 (`seed42-program/2`)
  archives with coarse-quantum symmetry, Escape-Rice multi-mode residuals, and Levin
  work-metered replay.
- v2 self-contained automatic baselines (`10..13`), dispatched via `storage.unpack_storage_v2`.
"""

from __future__ import annotations

import ast
import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from decimal import Decimal, InvalidOperation, localcontext
from enum import Enum, IntFlag
from typing import TYPE_CHECKING

from .program import (
    Program,
    ProgramError,
    _decode_sleb128,
    _decode_uleb128,
    _encode_sleb128,
    _encode_uleb128,
    decode_program_prefix,
    run_program,
)
from .score import quantize_on_grid
from .storage import (
    _V2_CHANGES,
    _V2_DECIMALS,
    _V2_DIRECT,
    _V2_REPEAT,
    Printing,
    Quantum,
    ResidualMode,
    Rice,
    decode_quantum,
    decode_residuals_v2,
    detect_quantum,
    encode_quantum,
    encode_residuals_v2,
    quantize_with_quantum,
    reconstruct_with_quantum,
    unpack_storage_v2,
)
from .target import RoundingRule
from .witness import Value

if TYPE_CHECKING:
    from .py_runner import RunConfig
    from .py_scorer import ProgramMode

ARCHIVE_SCHEMA = "seed42-lossless/1"
ARCHIVE_V2_SCHEMA = "seed42-lossless/2"
_PROGRAM = 6
_PROGRAM_V2 = 9
_STORAGE_V2_TAGS = frozenset({_V2_DIRECT, _V2_REPEAT, _V2_CHANGES, _V2_DECIMALS})
_MAX_GRID = 4096
_MAX_GRID_POS = 308
_MAX_NDIM = 16
_MAX_V2_VALUES = 1 << 24
_MAX_ENTRYPOINT_BYTES = 128


class Coding(str, Enum):
    EXACT = "exact"
    RICE = "rice"


class _Flag(IntFlag):
    HALF_UP = 16
    MIXED = 32
    GAPS = 64
    EXACT = 128


class _V2Flag0(IntFlag):
    """High-nibble flags packed alongside low-nibble tag `_PROGRAM_V2 = 9`."""

    HALF_UP = 0x10
    MIXED_GRID = 0x20
    GAPS = 0x40
    EXACT = 0x80


class _V2Flag1(IntFlag):
    """Second flag byte for `_PROGRAM_V2`: execution mode, arity, quantum, residual mode."""

    SEQUENTIAL = 0x01
    ARITY_2 = 0x02
    QUANTUM = 0x04
    # Bits 3..4 (0x18) store the 2-bit ResidualMode; bits 5..7 (0xE0) are reserved (0).


_V2_FLAG1_MODE_SHIFT = 3
_V2_FLAG1_MODE_MASK = 0x03
_V2_FLAG1_RESERVED_MASK = 0xE0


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
            "bits": self.bits,
            "file_bytes": len(self.data),
            "mask_bytes": self.mask_bytes,
            "settings_bits": self.settings_bits,
            "spelling_bits": self.spelling_bits,
            "correction_bits": self.correction_bits,
            "padding_bits": self.padding_bits,
            "k": self.k,
        }


@dataclass(frozen=True)
class PythonArchive:
    """Self-contained `seed42-lossless/2` archive and bit accounting for a Python 3.13 DGP.

    Bit-accounting invariants:
    - `correction_bits == 8 * len(residual_payload)` and `padding_bits == 0` (the residual
      payload returned by `storage.encode_residuals_v2` is already byte-aligned).
    - `residual_bits == settings_bits + spelling_bits + correction_bits + padding_bits`
      (excludes both the erased source/entrypoint section, which is priced by `program_bits`,
      and the public gap bitmap `mask_bytes`).
    - `mdl_bits == program_bits + residual_bits`.
    - `score_bits == mdl_bits + speed_bits`.
    """

    data: bytes
    program_bits: int
    settings_bits: int
    spelling_bits: int
    correction_bits: int
    padding_bits: int
    residual_bits: int
    mdl_bits: int
    work_units: int
    speed_bits: int
    score_bits: int
    mode: ProgramMode
    entrypoint_arity: int
    quantum: Quantum
    residual_mode: ResidualMode | None
    exact: int
    visible: int
    predictions: tuple[float, ...]
    quantized_predictions: tuple[str, ...]
    erased_source: str
    entrypoint_name: str
    source_sha256: str
    mask_bytes: int

    def report(self) -> dict[str, object]:
        return {
            "schema": ARCHIVE_V2_SCHEMA,
            "file_bytes": len(self.data),
            "mask_bytes": self.mask_bytes,
            "program_bits": self.program_bits,
            "settings_bits": self.settings_bits,
            "spelling_bits": self.spelling_bits,
            "correction_bits": self.correction_bits,
            "padding_bits": self.padding_bits,
            "residual_bits": self.residual_bits,
            "mdl_bits": self.mdl_bits,
            "work_units": self.work_units,
            "speed_bits": self.speed_bits,
            "score_bits": self.score_bits,
            "mode": self.mode.name.lower(),
            "entrypoint_arity": self.entrypoint_arity,
            "quantum": {"q": self.quantum.q, "r": self.quantum.r},
            "residual_mode": self.residual_mode.name.lower() if self.residual_mode is not None else None,
            "exact": self.exact,
            "visible": self.visible,
            "entrypoint_name": self.entrypoint_name,
            "source_sha256": self.source_sha256,
        }


# ----------------------------------------- Legacy v1 (`seed42-lossless/1`)
def pack(
    program: Program,
    rounding: RoundingRule,
    cells: tuple[Value | None, ...],
    steps: tuple[int | None, ...],
) -> Archive:
    """Build and verify the actual file, retaining the difference between a fit and its corrections."""
    if rounding is RoundingRule.INTERVAL:
        raise ProgramError("a file needs a single rounding rule")
    exponents = [v.exponent for v in cells if v is not None]
    errors = [s for s in steps if s is not None]
    if (
        not exponents
        or len(cells) != len(steps)
        or any((v is None) != (s is None) for v, s in zip(cells, steps, strict=True))
    ):
        raise ProgramError("corrections must cover precisely the visible positions")
    flags = _Flag.HALF_UP if rounding is RoundingRule.HALF_UP else _Flag(0)
    mask = b""
    if len(errors) < len(cells):
        flags |= _Flag.GAPS
        mask = bytes(
            sum((v is not None) << j for j, v in enumerate(cells[i : i + 8]))
            for i in range(0, len(cells), 8)
        )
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
        data=prefix + stream,
        mask_bytes=len(mask),
        settings_bits=8 * (1 + len(grids) + len(parameter)),
        spelling_bits=8 * len(prefix),
        correction_bits=8 * len(payload) - padding,
        padding_bits=padding,
        k=k,
    )
    if prefix and unpack(archive.data) != texts:
        raise ProgramError("reconstruction differs from the printed spelling")
    return archive


def _grid(data: bytes, pos: int) -> tuple[int, int]:
    return _decode_sleb128(data, pos, min_value=-_MAX_GRID, max_value=_MAX_GRID_POS)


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
        mask = int.from_bytes(data[pos : pos + size], "little")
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


# ----------------------------------------- Python v2 (`seed42-lossless/2`)
@dataclass(frozen=True)
class _ParsedPythonArchive:
    rounding: RoundingRule
    mode: ProgramMode
    arity: int
    shape: tuple[int, ...]
    n: int
    quantum: Quantum
    visible_indices: tuple[int, ...]
    exponents_full: tuple[int, ...]
    erased_source: str
    entrypoint_name: str
    residual_mode: ResidualMode | None
    errors: tuple[int, ...]
    mask_bytes: int


def _validate_v2_shape(shape: tuple[int, ...], n: int) -> tuple[int, ...]:
    if not shape:
        return (n,)
    if len(shape) > _MAX_NDIM:
        raise ProgramError(f"shape rank {len(shape)} exceeds limit {_MAX_NDIM}")
    prod = 1
    dims: list[int] = []
    for dim in shape:
        if isinstance(dim, bool) or not isinstance(dim, int) or dim < 1:
            raise ProgramError(f"shape dimensions must be positive integers, got {dim!r}")
        prod *= dim
        if prod > _MAX_V2_VALUES:
            raise ProgramError(f"shape product exceeds limit {_MAX_V2_VALUES}")
        dims.append(dim)
    if prod != n:
        raise ProgramError(f"shape {tuple(dims)} expects {prod} values, got {n}")
    return tuple(dims)


def _scaled_grid_int(value: Value) -> int:
    with localcontext() as ctx:
        ctx.prec = max(64, abs(value.exponent) + len(value.decimal.as_tuple().digits) + 340)
        try:
            scaled = value.decimal.scaleb(-value.exponent)
            integral = scaled.to_integral_value()
        except InvalidOperation as exc:
            raise ProgramError(f"value {value.text!r} cannot be scaled onto grid 10^{value.exponent}") from exc
        if scaled != integral:
            raise ProgramError(f"value {value.text!r} does not lie on grid 10^{value.exponent}")
        return int(integral)


def _validate_erased_entrypoint(erased_source: str, entrypoint_name: str, arity: int) -> None:
    from .py313 import parse_source

    if not entrypoint_name or not entrypoint_name.isidentifier():
        raise ProgramError(f"invalid entrypoint name in archive: {entrypoint_name!r}")
    try:
        tree = parse_source(erased_source, "<archive>")
    except SyntaxError as exc:
        raise ProgramError(f"archive contains invalid Python 3.13 source: {exc}") from exc
    matches = [
        stmt
        for stmt in tree.body
        if isinstance(stmt, ast.FunctionDef) and stmt.name == entrypoint_name
    ]
    if len(matches) != 1:
        raise ProgramError(f"archive source must define top-level entrypoint {entrypoint_name!r} exactly once")
    fn = matches[0]
    if fn.decorator_list:
        raise ProgramError("archive entrypoint must not use decorators")
    args = fn.args
    if args.vararg is not None or args.kwarg is not None or args.kwonlyargs:
        raise ProgramError("archive entrypoint must take positional arguments only")
    found_arity = len(args.posonlyargs) + len(args.args)
    if found_arity != arity:
        raise ProgramError(f"archive entrypoint arity {found_arity} does not match header ({arity})")


def _parse_python_body(body: bytes) -> _ParsedPythonArchive:
    from .py_scorer import DEFAULT_MAX_SOURCE_BYTES, ProgramMode

    if len(body) < 2 or (body[0] & 0x0F) != _PROGRAM_V2:
        raise ProgramError("unknown reconstruction format")
    flags0 = _V2Flag0(body[0] & 0xF0)
    raw_flags1 = body[1]
    if raw_flags1 & _V2_FLAG1_RESERVED_MASK:
        raise ProgramError("reserved flag bits set in seed42-lossless/2 header")
    flags1 = _V2Flag1(raw_flags1 & 0x07)
    mode_bits = (raw_flags1 >> _V2_FLAG1_MODE_SHIFT) & _V2_FLAG1_MODE_MASK
    try:
        parsed_res_mode = ResidualMode(mode_bits)
    except ValueError as exc:
        raise ProgramError(f"reserved residual mode {mode_bits} in seed42-lossless/2 header") from exc

    is_exact = bool(flags0 & _V2Flag0.EXACT)
    is_mixed = bool(flags0 & _V2Flag0.MIXED_GRID)
    has_gaps = bool(flags0 & _V2Flag0.GAPS)
    has_quantum = bool(flags1 & _V2Flag1.QUANTUM)

    if is_exact and parsed_res_mode is not ResidualMode.GLOBAL_RICE:
        raise ProgramError("non-zero residual mode with EXACT flag")
    if is_mixed and has_quantum:
        raise ProgramError("QUANTUM flag is invalid with MIXED_GRID")

    rounding = RoundingRule.HALF_UP if flags0 & _V2Flag0.HALF_UP else RoundingRule.HALF_EVEN
    prog_mode = ProgramMode.SEQUENTIAL if flags1 & _V2Flag1.SEQUENTIAL else ProgramMode.BATCH
    arity = 2 if flags1 & _V2Flag1.ARITY_2 else 1

    pos = 2
    ndim_m1, pos = _decode_uleb128(body, pos, max_value=_MAX_NDIM - 1)
    ndim = ndim_m1 + 1
    dims: list[int] = []
    n = 1
    for _ in range(ndim):
        dim, pos = _decode_uleb128(body, pos, max_value=_MAX_V2_VALUES)
        if dim < 1:
            raise ProgramError("shape dimension must be >= 1")
        n *= dim
        if n > _MAX_V2_VALUES:
            raise ProgramError(f"shape product exceeds limit {_MAX_V2_VALUES}")
        dims.append(dim)
    shape = tuple(dims)

    if has_quantum:
        if pos >= len(body):
            raise ProgramError("truncated quantum in seed42-lossless/2 header")
        quantum, pos = decode_quantum(body, pos)
        if quantum.q < 2:
            raise ProgramError("non-canonical QUANTUM flag for q < 2")
    else:
        quantum = Quantum(1, 0)

    uniform_exp = 0
    if not is_mixed:
        uniform_exp, pos = _grid(body, pos)

    src_len, pos = _decode_uleb128(body, pos, max_value=DEFAULT_MAX_SOURCE_BYTES)
    if src_len < 1 or pos + src_len > len(body):
        raise ProgramError("truncated or empty erased source in seed42-lossless/2 archive")
    try:
        erased_source = body[pos : pos + src_len].decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ProgramError("invalid UTF-8 erased source in seed42-lossless/2 archive") from exc
    pos += src_len

    ep_len, pos = _decode_uleb128(body, pos, max_value=_MAX_ENTRYPOINT_BYTES)
    if ep_len < 1 or pos + ep_len > len(body):
        raise ProgramError("truncated or empty entrypoint name in seed42-lossless/2 archive")
    try:
        entrypoint_name = body[pos : pos + ep_len].decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ProgramError("invalid UTF-8 entrypoint name in seed42-lossless/2 archive") from exc
    pos += ep_len

    _validate_erased_entrypoint(erased_source, entrypoint_name, arity)

    visible_indices: tuple[int, ...]
    visible_mask: tuple[bool, ...] | None
    mask_bytes = 0
    if has_gaps:
        mask_bytes = (n + 7) // 8
        if pos + mask_bytes > len(body):
            raise ProgramError("truncated visibility bitmap")
        mask_int = int.from_bytes(body[pos : pos + mask_bytes], "little")
        pos += mask_bytes
        vis_count = mask_int.bit_count()
        if mask_int >> n or not 0 < vis_count < n:
            raise ProgramError("invalid visibility bitmap")
        visible_indices = tuple(i for i in range(n) if (mask_int >> i) & 1)
        visible_mask = tuple(bool((mask_int >> i) & 1) for i in range(n))
    else:
        visible_indices = tuple(range(n))
        visible_mask = None

    if is_mixed:
        vis_exps: list[int] = []
        for _ in range(len(visible_indices)):
            exp_val, pos = _grid(body, pos)
            vis_exps.append(exp_val)
        if len(set(vis_exps)) <= 1:
            raise ProgramError("non-canonical MIXED_GRID flag on uniform exponents")
        gap_exp = min(vis_exps)
        exp_full = [gap_exp] * n
        for vis_idx, exp_val in zip(visible_indices, vis_exps, strict=True):
            exp_full[vis_idx] = exp_val
        exponents_full = tuple(exp_full)
    else:
        exponents_full = (uniform_exp,) * n

    if is_exact:
        if pos != len(body):
            raise ProgramError("unexpected trailing bytes after exact seed42-lossless/2 archive")
        residual_mode: ResidualMode | None = None
        errors = (0,) * len(visible_indices)
    else:
        if pos >= len(body):
            raise ProgramError("missing residual payload in seed42-lossless/2 archive")
        residual_mode = parsed_res_mode
        errors = decode_residuals_v2(
            residual_mode,
            body[pos:],
            count=len(visible_indices),
            shape=shape,
            visible_mask=visible_mask,
        )

    return _ParsedPythonArchive(
        rounding=rounding,
        mode=prog_mode,
        arity=arity,
        shape=shape,
        n=n,
        quantum=quantum,
        visible_indices=visible_indices,
        exponents_full=exponents_full,
        erased_source=erased_source,
        entrypoint_name=entrypoint_name,
        residual_mode=residual_mode,
        errors=errors,
        mask_bytes=mask_bytes,
    )


def pack_python(
    values: Sequence[Value | None],
    source: str,
    *,
    shape: tuple[int, ...] = (),
    rounding: RoundingRule = RoundingRule.HALF_EVEN,
    config: RunConfig | None = None,
) -> PythonArchive:
    """Score, execute, and pack a `seed42-program/2` Python DGP into a `seed42-lossless/2` archive."""
    from .py_runner import run_python_program
    from .py_scorer import ProgramMode, score_python_program

    if not isinstance(rounding, RoundingRule) or rounding is RoundingRule.INTERVAL:
        raise ProgramError("a file needs a single rounding rule (half_even or half_up)")
    cells = tuple(values)
    n = len(cells)
    if n < 1 or n > _MAX_V2_VALUES:
        raise ProgramError(f"values length must be in 1..{_MAX_V2_VALUES}, got {n}")
    for i, cell in enumerate(cells):
        if cell is not None and not isinstance(cell, Value):
            raise ProgramError(f"values[{i}] must be a Value or None")

    resolved_shape = _validate_v2_shape(shape, n)

    vis_indices = tuple(i for i, v in enumerate(cells) if v is not None)
    if not vis_indices:
        raise ProgramError("pack_python requires at least one visible observation")
    vis_values: tuple[Value, ...] = tuple(v for v in cells if v is not None)
    vis_exps = tuple(v.exponent for v in vis_values)
    for exp in vis_exps:
        if not (-_MAX_GRID <= exp <= _MAX_GRID_POS):
            raise ProgramError(f"exponent {exp} out of supported grid range")

    has_gaps = len(vis_indices) < n
    is_mixed = len(set(vis_exps)) > 1
    gap_exp = min(vis_exps)
    exponents_full = tuple(
        v.exponent if v is not None else gap_exp for v in cells
    )
    quantum = (
        Quantum(1, 0)
        if is_mixed
        else detect_quantum([v.decimal for v in vis_values], vis_exps[0])
    )

    scored = score_python_program(source)
    if (
        config is not None
        and config.open_loop
        and scored.mode is ProgramMode.SEQUENTIAL
    ):
        raise ProgramError("pack_python requires closed-loop execution for sequential programs")

    run_mode = "sequential" if scored.mode is ProgramMode.SEQUENTIAL else "batch"
    observed_values: tuple[float | None, ...] | None = None
    if scored.mode is ProgramMode.SEQUENTIAL:
        observed_values = tuple(
            float(v.decimal) if v is not None else None for v in cells
        )

    run_res = run_python_program(
        scored.erased_source,
        mode=run_mode,
        entrypoint_name=scored.entrypoint_name,
        arity=scored.entrypoint_arity,
        n=n,
        shape=resolved_shape,
        observed_values=observed_values,
        exponents=exponents_full,
        rounding=rounding.value,
        quantum=(quantum.q, quantum.r),
        config=config,
    )

    pred_steps: list[int] = []
    quantized_preds: list[str] = []
    for i in range(n):
        p_step, qdec = quantize_with_quantum(
            run_res.predictions[i], exponents_full[i], rounding, quantum
        )
        qstr = str(qdec)
        if run_res.quantized_predictions is not None and run_res.quantized_predictions[i] != qstr:
            raise ProgramError("runner quantization diverged from archive quantization")
        pred_steps.append(p_step)
        quantized_preds.append(qstr)

    errors: list[int] = []
    reconstructed: list[Decimal | None] = [None] * n
    for vis_idx, cell in zip(vis_indices, vis_values, strict=True):
        v_int = _scaled_grid_int(cell)
        if (v_int - quantum.r) % quantum.q != 0:
            raise ProgramError(f"value {cell.text!r} does not lie on quantum {quantum}")
        target_step = (v_int - quantum.r) // quantum.q
        err_step = target_step - pred_steps[vis_idx]
        rec = reconstruct_with_quantum(pred_steps[vis_idx], err_step, cell.exponent, quantum)
        if rec != cell.decimal or rec.as_tuple().exponent != cell.exponent:
            raise ProgramError("reconstruction differs from target or its precision")
        errors.append(err_step)
        reconstructed[vis_idx] = rec

    exact = sum(1 for e in errors if e == 0)
    visible = len(vis_indices)
    is_exact = exact == visible
    if is_exact:
        residual_mode: ResidualMode | None = None
        residual_payload = b""
        mode_bits = 0
    else:
        visible_mask = tuple(v is not None for v in cells) if has_gaps else None
        residual_mode, residual_payload = encode_residuals_v2(
            errors, shape=resolved_shape, visible_mask=visible_mask
        )
        mode_bits = int(residual_mode)

    flags0 = _V2Flag0(0)
    if rounding is RoundingRule.HALF_UP:
        flags0 |= _V2Flag0.HALF_UP
    if is_mixed:
        flags0 |= _V2Flag0.MIXED_GRID
    if has_gaps:
        flags0 |= _V2Flag0.GAPS
    if is_exact:
        flags0 |= _V2Flag0.EXACT

    flags1 = _V2Flag1(0)
    if scored.mode is ProgramMode.SEQUENTIAL:
        flags1 |= _V2Flag1.SEQUENTIAL
    if scored.entrypoint_arity == 2:
        flags1 |= _V2Flag1.ARITY_2
    if quantum.q > 1:
        flags1 |= _V2Flag1.QUANTUM
    flags1_byte = int(flags1) | (mode_bits << _V2_FLAG1_MODE_SHIFT)

    tag_flags = bytes([_PROGRAM_V2 | int(flags0), flags1_byte])
    shape_bytes = _encode_uleb128(len(resolved_shape) - 1) + b"".join(
        _encode_uleb128(d) for d in resolved_shape
    )
    quantum_bytes = encode_quantum(quantum)
    uniform_grid_bytes = b"" if is_mixed else _encode_sleb128(vis_exps[0])
    mixed_grid_bytes = b"".join(_encode_sleb128(e) for e in vis_exps) if is_mixed else b""

    src_utf8 = scored.erased_source.encode("utf-8")
    ep_utf8 = scored.entrypoint_name.encode("utf-8")
    if len(ep_utf8) > _MAX_ENTRYPOINT_BYTES:
        raise ProgramError("erased entrypoint name exceeds wire limit")
    source_section = (
        _encode_uleb128(len(src_utf8))
        + src_utf8
        + _encode_uleb128(len(ep_utf8))
        + ep_utf8
    )

    mask = (
        bytes(
            sum((cells[j] is not None) << bit for bit, j in enumerate(range(i, min(i + 8, n))))
            for i in range(0, n, 8)
        )
        if has_gaps
        else b""
    )

    stream = (
        tag_flags
        + shape_bytes
        + quantum_bytes
        + uniform_grid_bytes
        + source_section
        + mask
        + mixed_grid_bytes
        + residual_payload
    )

    texts = tuple(v.text if v is not None else None for v in cells)
    printing = Printing.describe(reconstructed, texts)
    if printing.apply(reconstructed) != texts:
        raise ProgramError("reconstruction differs from the printed spelling")
    printing_prefix = printing.prefix()
    data = printing_prefix + stream

    # Structural wire verification without duplicating subprocess execution on pack.
    parsed = _parse_python_body(stream)
    if (
        parsed.shape != resolved_shape
        or parsed.quantum != quantum
        or parsed.visible_indices != vis_indices
        or parsed.exponents_full != exponents_full
        or parsed.erased_source != scored.erased_source
        or parsed.entrypoint_name != scored.entrypoint_name
        or parsed.errors != tuple(errors)
    ):
        raise ProgramError("internal wire verification failed for seed42-lossless/2 archive")

    header_bytes = (
        len(tag_flags)
        + len(shape_bytes)
        + len(quantum_bytes)
        + len(uniform_grid_bytes)
        + len(mixed_grid_bytes)
    )
    settings_bits = 8 * header_bytes
    spelling_bits = 8 * len(printing_prefix)
    correction_bits = 8 * len(residual_payload)
    padding_bits = 0
    residual_bits = settings_bits + spelling_bits + correction_bits + padding_bits
    mdl_bits = scored.program_bits + residual_bits
    score_bits = mdl_bits + run_res.speed_bits

    return PythonArchive(
        data=data,
        program_bits=scored.program_bits,
        settings_bits=settings_bits,
        spelling_bits=spelling_bits,
        correction_bits=correction_bits,
        padding_bits=padding_bits,
        residual_bits=residual_bits,
        mdl_bits=mdl_bits,
        work_units=run_res.work_units,
        speed_bits=run_res.speed_bits,
        score_bits=score_bits,
        mode=scored.mode,
        entrypoint_arity=scored.entrypoint_arity,
        quantum=quantum,
        residual_mode=residual_mode,
        exact=exact,
        visible=visible,
        predictions=run_res.predictions,
        quantized_predictions=tuple(quantized_preds),
        erased_source=scored.erased_source,
        entrypoint_name=scored.entrypoint_name,
        source_sha256=scored.source_sha256,
        mask_bytes=len(mask),
    )


def _unpack_python_body(
    body: bytes,
    printing: Printing,
    *,
    config: RunConfig | None = None,
) -> tuple[str | None, ...]:
    from .py_runner import ProgramRunError, run_python_program
    from .py_scorer import ProgramMode, PythonProgramError

    parsed = _parse_python_body(body)
    eff_config = (
        replace(config, open_loop=False)
        if config is not None and config.open_loop
        else config
    )

    if parsed.mode is ProgramMode.BATCH:
        try:
            run_res = run_python_program(
                parsed.erased_source,
                mode="batch",
                entrypoint_name=parsed.entrypoint_name,
                arity=parsed.arity,
                n=parsed.n,
                shape=parsed.shape,
                exponents=parsed.exponents_full,
                rounding=parsed.rounding.value,
                quantum=(parsed.quantum.q, parsed.quantum.r),
                config=eff_config,
            )
        except (ProgramRunError, PythonProgramError, ValueError) as exc:
            raise ProgramError(f"failed to replay seed42-lossless/2 batch program: {exc}") from exc
    else:
        residual_by_pos: list[int | None] = [None] * parsed.n
        for vis_idx, err_step in zip(parsed.visible_indices, parsed.errors, strict=True):
            residual_by_pos[vis_idx] = err_step

        def _on_step(t: int, pred: float, _qstr: str | None) -> tuple[float, bool]:
            pred_step, qdec = quantize_with_quantum(
                pred, parsed.exponents_full[t], parsed.rounding, parsed.quantum
            )
            err_step = residual_by_pos[t]
            if err_step is None:
                val = float(qdec)
                if not math.isfinite(val):
                    raise ProgramError(f"quantized prediction at index {t} exceeds float64 range")
                return val, False
            rec = reconstruct_with_quantum(
                pred_step, err_step, parsed.exponents_full[t], parsed.quantum
            )
            val = float(rec)
            if not math.isfinite(val):
                raise ProgramError(f"reconstructed value at index {t} exceeds float64 range")
            return val, True

        try:
            run_res = run_python_program(
                parsed.erased_source,
                mode="sequential",
                entrypoint_name=parsed.entrypoint_name,
                arity=parsed.arity,
                n=parsed.n,
                shape=parsed.shape,
                step_feedback=_on_step,
                exponents=parsed.exponents_full,
                rounding=parsed.rounding.value,
                quantum=(parsed.quantum.q, parsed.quantum.r),
                config=eff_config,
            )
        except (ProgramRunError, PythonProgramError, ValueError) as exc:
            if isinstance(exc, ProgramError):
                raise
            raise ProgramError(
                f"failed to replay seed42-lossless/2 sequential program: {exc}"
            ) from exc

    out: list[Decimal | None] = [None] * parsed.n
    for vis_idx, err_step in zip(parsed.visible_indices, parsed.errors, strict=True):
        pred_step, _ = quantize_with_quantum(
            run_res.predictions[vis_idx],
            parsed.exponents_full[vis_idx],
            parsed.rounding,
            parsed.quantum,
        )
        out[vis_idx] = reconstruct_with_quantum(
            pred_step, err_step, parsed.exponents_full[vis_idx], parsed.quantum
        )
    return printing.apply(out)


def unpack_python(
    data: bytes,
    *,
    config: RunConfig | None = None,
) -> tuple[str | None, ...]:
    """Decode a `seed42-lossless/2` archive back to exact printed strings (and `None` gaps)."""
    if not isinstance(data, (bytes, bytearray)) or not data:
        raise ProgramError("seed42-lossless/2 archive must be non-empty bytes")
    printing, message = Printing.read(bytes(data))
    if not message or (message[0] & 0x0F) != _PROGRAM_V2:
        raise ProgramError("expected seed42-lossless/2 archive")
    return _unpack_python_body(message, printing, config=config)


def unpack(
    data: bytes,
    *,
    config: RunConfig | None = None,
) -> tuple[str | None, ...]:
    """Decode the original printed strings without consulting a dataset, draft or author.

    Dispatches across `seed42-lossless/1` (`_PROGRAM = 6`), `seed42-lossless/2`
    (`_PROGRAM_V2 = 9`), and v2 automatic baseline archives (`10..13`).
    """
    if not isinstance(data, (bytes, bytearray)) or not data:
        raise ProgramError("unknown reconstruction format")
    raw = bytes(data)
    printing, message = Printing.read(raw)
    if not message:
        raise ProgramError("unknown reconstruction format")
    tag = message[0] & 0x0F
    if tag == _PROGRAM_V2:
        return _unpack_python_body(message, printing, config=config)
    if tag in _STORAGE_V2_TAGS:
        return unpack_storage_v2(raw)
    return printing.apply(_numbers(message))
