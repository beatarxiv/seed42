"""Safe, stdlib-only interpreted vector program DSL and canonical binary MDL codec.

Grammar schema: `seed42-program/1`.

Programs are parsed via Python's `ast` module against a strict whitelist (no `eval`, no
`exec`, no loops, no recursion, no imports, no arbitrary attribute access, and strict
bounds on AST size, vector length, stream skip, and operation count). Every valid program
compiles to canonical binary bytecode whose exact bit length is well-defined and whose
round-trip decoding executes identically.
"""

from __future__ import annotations

import ast
import math
import statistics
import struct
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any, Iterable, Mapping, Sequence

from .generators import (
    MAX_SKIP_WORDS,
    _STD_NORMAL,
    _engine,
    _np_double,
    _r_unif,
    draws,
    numpy_legacy_initial_state,
    r_initial_state,
)
from .target import PrecisionKind, Target

PROGRAM_SCHEMA = "seed42-program/1"
BYTECODE_MAGIC = b"S42P\x01"

# Strict sandbox and resource limits.
MAX_SOURCE_BYTES = 16_384
MAX_AST_NODES = 512
MAX_STATEMENTS = 128
MAX_VARIABLES = 64
MAX_VECTOR_LEN = 65_536
MAX_LITERAL_LEN = 65_536
MAX_PATCHES = 4_096
MAX_OPS = 2_000
MAX_STACK_DEPTH = 128
MAX_BYTECODE_BYTES = 65_536
MAX_EXPR_DEPTH = 64
MAX_EXPONENT_ABS = 1_000.0
MAX_ROUND_DIGITS = 12
MAX_MULTI_ARGS = 256

_R_BIG = 134_217_728  # 2**27 for R's inversion normal

# Bytecode opcodes.
# 0x80..0xBF encode small non-negative integers 0..63 in one byte.
# 0xC0..0xFF encode LOAD_VAR for slots 0..63 in one byte.
_SMALL_INT_BASE = 0x80
_SMALL_INT_MAX = 63
_LOAD_VAR_BASE = 0xC0

_OP_END = 0x00
_OP_INT = 0x01
_OP_DECIMAL = 0x02
_OP_FLOAT64 = 0x03
_OP_PI = 0x04
_OP_NONE = 0x05
_OP_BOOL = 0x06

_OP_STORE_VAR = 0x10
_OP_POP = 0x11

_OP_ADD = 0x20
_OP_SUB = 0x21
_OP_MUL = 0x22
_OP_DIV = 0x23
_OP_POW = 0x24
_OP_NEG = 0x25

_OP_ABS = 0x30
_OP_EXP = 0x31
_OP_LOG = 0x32
_OP_SIN = 0x33
_OP_COS = 0x34
_OP_SQRT = 0x35
_OP_ROUND = 0x36
_OP_FLOOR = 0x37
_OP_CEIL = 0x38
_OP_CLIP = 0x39
_OP_SORT = 0x3A
_OP_ARANGE = 0x3B
_OP_CONCAT = 0x3C
_OP_REPEAT = 0x3D
_OP_SLICE = 0x3E
_OP_INDEX = 0x3F
_OP_FILTER_GT = 0x40
_OP_FILTER_LT = 0x41
_OP_FILTER_BETWEEN = 0x42
_OP_MEAN = 0x43
_OP_STD = 0x44
_OP_STANDARDIZE = 0x45
_OP_ORTHOGONALIZE = 0x46
_OP_QNORM = 0x47

_OP_R_RNORM = 0x50
_OP_R_RUNIF = 0x51
_OP_NP_NORMAL = 0x52
_OP_NP_UNIFORM = 0x53
_OP_R_STREAM = 0x54
_OP_NP_STREAM = 0x55
_OP_STREAM_RNORM = 0x56
_OP_STREAM_RUNIF = 0x57
_OP_STREAM_NORMAL = 0x58
_OP_STREAM_UNIFORM = 0x59
_OP_STREAM_SKIP = 0x5A

_OP_LITERAL_PACKED = 0x60
_OP_LITERAL_SEQ = 0x61
_OP_PATCH = 0x62
_OP_COLUMNS = 0x63
_OP_ROWS = 0x64

# Baseline codec tags.
_BASE_PACKED = 0x00
_BASE_REPEAT = 0x01
_BASE_FLOAT64 = 0x02

_BUILTINS = frozenset(
    {
        "r_rnorm",
        "r_runif",
        "np_normal",
        "np_uniform",
        "r_stream",
        "np_stream",
        "abs",
        "exp",
        "log",
        "sin",
        "cos",
        "sqrt",
        "qnorm",
        "round",
        "floor",
        "ceil",
        "clip",
        "sort",
        "arange",
        "concat",
        "repeat",
        "slice",
        "filter_gt",
        "filter_lt",
        "filter_between",
        "mean",
        "std",
        "standardize",
        "orthogonalize",
        "literal",
        "patch",
        "columns",
        "rows",
    }
)
_CONSTANTS = frozenset({"pi"})
_STREAM_METHODS = frozenset({"rnorm", "runif", "normal", "uniform", "skip"})


class ProgramError(ValueError):
    """The program source, bytecode, or execution is invalid or violates sandbox limits."""


@dataclass(frozen=True)
class Program:
    """A parsed, validated, canonically encoded vector program."""

    source: str
    bytecode: bytes
    grammar: str = PROGRAM_SCHEMA
    patch_byte_count: int = 0

    @property
    def byte_length(self) -> int:
        return len(self.bytecode)

    @property
    def bit_length(self) -> float:
        return float(len(self.bytecode) * 8)

    @property
    def program_bits(self) -> float:
        return float((len(self.bytecode) - self.patch_byte_count) * 8)

    @property
    def inline_patch_bits(self) -> float:
        return float(self.patch_byte_count * 8)


@dataclass(frozen=True)
class ProgramOutput:
    """Output of executing a `Program` (1D vector or 2D matrix flattened row-major)."""

    values: tuple[float, ...]
    shape: tuple[int, ...]
    columns: tuple[tuple[float, ...], ...]
    patch_indices: tuple[int, ...] = ()

    def __len__(self) -> int:
        return len(self.values)


@dataclass(frozen=True)
class MdlBreakdown:
    """Exact Minimum Description Length accounting in bits against a pinned target."""

    program_bits: float
    patch_bits: float
    total_bits: float
    baseline_bits: float
    bits_saved: float

    @property
    def compression_ratio(self) -> float:
        if self.baseline_bits <= 0.0:
            return 1.0
        return self.total_bits / self.baseline_bits


# --- Internal runtime values ----------------------------------------------------------------


class _RStream:
    """Stateful R MT19937 stream supporting consecutive `.rnorm(n)` and `.runif(n)` calls."""

    __slots__ = ("_word",)

    def __init__(self, seed: int, skip_words: int = 0) -> None:
        self._word = _engine(r_initial_state(seed))
        for _ in range(skip_words):
            self._word()

    def runif(self, n: int) -> tuple[float, ...]:
        w = self._word
        return tuple(_r_unif(w) for _ in range(n))

    def rnorm(self, n: int) -> tuple[float, ...]:
        w = self._word
        out: list[float] = []
        for _ in range(n):
            u = int(_R_BIG * _r_unif(w)) + _r_unif(w)
            out.append(_STD_NORMAL.inv_cdf(u / _R_BIG))
        return tuple(out)

    def skip(self, words: int) -> None:
        w = self._word
        for _ in range(words):
            w()


class _NpStream:
    """Stateful NumPy legacy RandomState stream with cached second polar normal."""

    __slots__ = ("_word", "_cached_normal")

    def __init__(self, seed: int, skip_words: int = 0) -> None:
        self._word = _engine(numpy_legacy_initial_state(seed))
        self._cached_normal: float | None = None
        for _ in range(skip_words):
            self._word()

    def uniform(self, n: int) -> tuple[float, ...]:
        w = self._word
        return tuple(_np_double(w) for _ in range(n))

    def normal(self, n: int) -> tuple[float, ...]:
        w = self._word
        out: list[float] = []
        for _ in range(n):
            if self._cached_normal is not None:
                out.append(self._cached_normal)
                self._cached_normal = None
                continue
            while True:
                x1 = 2.0 * _np_double(w) - 1.0
                x2 = 2.0 * _np_double(w) - 1.0
                r2 = x1 * x1 + x2 * x2
                if 0.0 < r2 < 1.0:
                    break
            f = math.sqrt(-2.0 * math.log(r2) / r2)
            out.append(f * x2)
            self._cached_normal = f * x1
        return tuple(out)

    def skip(self, words: int) -> None:
        w = self._word
        for _ in range(words):
            w()


@dataclass(frozen=True)
class _Matrix:
    """Internal 2D matrix result with row-major flat values and column slices."""

    shape: tuple[int, int]
    columns: tuple[tuple[float, ...], ...]
    values: tuple[float, ...]


# --- Low-level canonical binary helpers -----------------------------------------------------


def _encode_uleb128(value: int) -> bytes:
    if value < 0:
        raise ProgramError(f"negative value for unsigned varint: {value}")
    out = bytearray()
    while value >= 0x80:
        out.append((value & 0x7F) | 0x80)
        value >>= 7
    out.append(value)
    return bytes(out)


def _decode_uleb128(data: bytes, pos: int, *, max_value: int = (1 << 64) - 1) -> tuple[int, int]:
    value = 0
    shift = 0
    while True:
        if pos >= len(data):
            raise ProgramError("truncated varint in bytecode")
        b = data[pos]
        pos += 1
        if shift > 63:
            raise ProgramError("varint exceeds 64-bit limit")
        value |= (b & 0x7F) << shift
        if b < 0x80:
            if shift > 0 and b == 0:
                raise ProgramError("non-canonical varint encoding")
            if value > max_value:
                raise ProgramError(f"varint out of range: {value}")
            return value, pos
        shift += 7


def _encode_sleb128(value: int) -> bytes:
    zigzag = (value << 1) if value >= 0 else ((-value << 1) - 1)
    return _encode_uleb128(zigzag)


def _decode_sleb128(
    data: bytes,
    pos: int,
    *,
    min_value: int = -(1 << 63),
    max_value: int = (1 << 63) - 1,
) -> tuple[int, int]:
    raw, pos = _decode_uleb128(data, pos)
    value = (raw >> 1) ^ -(raw & 1)
    if value < min_value or value > max_value:
        raise ProgramError(f"signed varint out of range: {value}")
    return value, pos


def _encode_scalar(val: int | float) -> bytes:
    if isinstance(val, bool):
        raise ProgramError("boolean cannot be encoded as a numeric scalar")
    if isinstance(val, int):
        if 0 <= val <= _SMALL_INT_MAX:
            return bytes([_SMALL_INT_BASE + val])
        if val < -(1 << 62) or val >= (1 << 62):
            raise ProgramError(f"integer constant out of range: {val}")
        return bytes([_OP_INT]) + _encode_sleb128(val)
    if isinstance(val, float):
        if not math.isfinite(val):
            raise ProgramError(f"non-finite float constant: {val!r}")
        # Preserve signed zero via float64.
        if val == 0.0 and math.copysign(1.0, val) < 0.0:
            return bytes([_OP_FLOAT64]) + struct.pack(">d", val)
        dec = Decimal(repr(val))
        exp = dec.as_tuple().exponent
        if isinstance(exp, int) and -MAX_ROUND_DIGITS <= exp <= 0:
            scale = -exp
            mantissa = int(dec.scaleb(scale))
            if -(1 << 53) < mantissa < (1 << 53) and float(Decimal(mantissa).scaleb(-scale)) == val:
                candidate = bytes([_OP_DECIMAL, scale]) + _encode_sleb128(mantissa)
                if len(candidate) < 9:
                    return candidate
        return bytes([_OP_FLOAT64]) + struct.pack(">d", val)
    raise ProgramError(f"unsupported scalar constant type: {type(val).__name__}")


def _decode_scalar(data: bytes, pos: int) -> tuple[int | float, int]:
    if pos >= len(data):
        raise ProgramError("truncated scalar constant")
    op = data[pos]
    pos += 1
    if _SMALL_INT_BASE <= op <= _SMALL_INT_BASE + _SMALL_INT_MAX:
        return op - _SMALL_INT_BASE, pos
    if op == _OP_INT:
        return _decode_sleb128(data, pos, min_value=-(1 << 62), max_value=(1 << 62) - 1)
    if op == _OP_DECIMAL:
        if pos >= len(data):
            raise ProgramError("truncated decimal constant")
        scale = data[pos]
        pos += 1
        if scale > MAX_ROUND_DIGITS:
            raise ProgramError(f"decimal scale out of range: {scale}")
        mantissa, pos = _decode_sleb128(data, pos, min_value=-(1 << 53), max_value=(1 << 53))
        val = float(Decimal(mantissa).scaleb(-scale))
        if not math.isfinite(val):
            raise ProgramError("decoded decimal is non-finite")
        return val, pos
    if op == _OP_FLOAT64:
        if pos + 8 > len(data):
            raise ProgramError("truncated float64 constant")
        (val,) = struct.unpack(">d", data[pos : pos + 8])
        if not math.isfinite(val):
            raise ProgramError("non-finite float64 in bytecode")
        return val, pos + 8
    raise ProgramError(f"invalid scalar tag: 0x{op:02x}")


def _pack_unsigned_bits(deltas: Sequence[int], width: int) -> bytes:
    if width == 0 or not deltas:
        return b""
    acc = 0
    for i, d in enumerate(deltas):
        acc |= d << (i * width)
    return acc.to_bytes((len(deltas) * width + 7) // 8, "little")


def _unpack_unsigned_bits(payload: bytes, n: int, width: int) -> tuple[int, ...]:
    if width == 0:
        return (0,) * n
    expected = (n * width + 7) // 8
    if len(payload) != expected:
        raise ProgramError("bit-packed payload length mismatch")
    bits = int.from_bytes(payload, "little")
    mask = (1 << width) - 1
    return tuple((bits >> (i * width)) & mask for i in range(n))


def _literal_scalar(v: int | float) -> int | float:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ProgramError("literal contains non-numeric value")
    if isinstance(v, int):
        if -(1 << 62) <= v < (1 << 62):
            return v
        fv = float(v)
        if not math.isfinite(fv):
            raise ProgramError("literal contains non-finite value")
        return fv
    if not math.isfinite(v):
        raise ProgramError("literal contains non-finite value")
    if v.is_integer() and not (v == 0.0 and math.copysign(1.0, v) < 0.0):
        iv = int(v)
        if -(1 << 62) <= iv < (1 << 62):
            return iv
    return v


def _encode_literal_vector(values: Sequence[int | float]) -> bytes:
    n = len(values)
    if n < 1 or n > MAX_LITERAL_LEN:
        raise ProgramError(f"literal length must be in 1..{MAX_LITERAL_LEN}, got {n}")
    normalized_vals = [_literal_scalar(v) for v in values]

    seq_buf = bytearray([_OP_LITERAL_SEQ])
    seq_buf.extend(_encode_uleb128(n))
    for v in normalized_vals:
        seq_buf.extend(_encode_scalar(v))

    # Try compact uniformly scaled bit-packed encoding if exact float round-trip holds.
    packed_candidate: bytes | None = None
    try:
        decs = [
            (Decimal(v) if isinstance(v, int) else Decimal(repr(v))).normalize()
            for v in normalized_vals
        ]
        exps = [d.as_tuple().exponent for d in decs]
        if all(isinstance(e, int) for e in exps):
            nonzero_exps = [
                e for d, e in zip(decs, exps) if d != 0 and isinstance(e, int)
            ]
            min_exp = min(nonzero_exps) if nonzero_exps else 0
            if min_exp > MAX_ROUND_DIGITS:
                min_exp = MAX_ROUND_DIGITS
            if -MAX_ROUND_DIGITS <= min_exp <= MAX_ROUND_DIGITS:
                ints = [int(d.scaleb(-min_exp)) for d in decs]
                if all(
                    (
                        (rt := float(Decimal(k).scaleb(min_exp))) == float(v)
                        and math.copysign(1.0, rt) == math.copysign(1.0, float(v))
                    )
                    for k, v in zip(ints, normalized_vals)
                ):
                    lo = min(ints)
                    span = max(ints) - lo
                    width = span.bit_length()
                    if width <= 64 and -(1 << 62) <= lo < (1 << 62):
                        buf = bytearray([_OP_LITERAL_PACKED])
                        buf.extend(_encode_uleb128(n))
                        buf.extend(_encode_sleb128(min_exp))
                        buf.extend(_encode_sleb128(lo))
                        buf.append(width)
                        buf.extend(_pack_unsigned_bits([k - lo for k in ints], width))
                        packed_candidate = bytes(buf)
    except (InvalidOperation, ValueError, OverflowError):
        packed_candidate = None

    if packed_candidate is not None and len(packed_candidate) < len(seq_buf):
        return packed_candidate
    return bytes(seq_buf)


# --- Public patch encoding and normalization ------------------------------------------------


def normalize_patches(
    patches: Mapping[int, float] | Iterable[tuple[int, float]] | None,
) -> tuple[tuple[int, float], ...]:
    """Validate and canonically sort `(index, value)` patch pairs."""
    if patches is None:
        return ()
    items = patches.items() if isinstance(patches, Mapping) else patches
    seen: set[int] = set()
    normalized: list[tuple[int, float]] = []
    for raw_idx, raw_val in items:
        if isinstance(raw_idx, bool) or not isinstance(raw_idx, int) or raw_idx < 0:
            raise ProgramError(f"patch index must be a non-negative integer, got {raw_idx!r}")
        if raw_idx in seen:
            raise ProgramError(f"duplicate patch index: {raw_idx}")
        if isinstance(raw_val, bool) or not isinstance(raw_val, (int, float)):
            raise ProgramError(f"patch value at {raw_idx} must be a finite number")
        val = float(raw_val)
        if not math.isfinite(val):
            raise ProgramError(f"patch value at {raw_idx} must be finite")
        seen.add(raw_idx)
        normalized.append((raw_idx, val))
        if len(normalized) > MAX_PATCHES:
            raise ProgramError(f"patch count exceeds limit ({MAX_PATCHES})")
    normalized.sort(key=lambda pair: pair[0])
    return tuple(normalized)


def encode_patches(
    patches: Mapping[int, float] | Iterable[tuple[int, float]] | None,
) -> bytes:
    """Canonical binary encoding of an explicit patch table (empty -> `b''`)."""
    pairs = normalize_patches(patches)
    if not pairs:
        return b""
    buf = bytearray([_OP_PATCH])
    buf.extend(_encode_uleb128(len(pairs)))
    for idx, val in pairs:
        buf.extend(_encode_uleb128(idx))
        buf.extend(_encode_scalar(val))
    return bytes(buf)


def apply_patches(
    values: Sequence[float],
    patches: Mapping[int, float] | Iterable[tuple[int, float]] | None,
) -> tuple[float, ...]:
    """Return a copy of `values` with validated `(index, value)` patches applied."""
    pairs = normalize_patches(patches)
    if not pairs:
        return tuple(values)
    out = list(values)
    n = len(out)
    for idx, val in pairs:
        if idx >= n:
            raise ProgramError(f"patch index {idx} out of range for vector of length {n}")
        out[idx] = val
    return tuple(out)


# --- AST parser & compiler to canonical bytecode --------------------------------------------


def _check_identifier(name: str) -> None:
    if not name or name.startswith("_"):
        raise ProgramError(f"identifier {name!r} is forbidden in {PROGRAM_SCHEMA}")
    if name in _BUILTINS or name in _CONSTANTS:
        raise ProgramError(f"cannot bind reserved name {name!r}")


def _extract_const_number(node: ast.expr, depth: int = 0) -> int | float:
    if depth > MAX_EXPR_DEPTH:
        raise ProgramError(f"constant nesting exceeds maximum depth ({MAX_EXPR_DEPTH})")
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ProgramError("expected a numeric literal")
        if isinstance(node.value, float) and not math.isfinite(node.value):
            raise ProgramError("non-finite numeric literal")
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        inner = _extract_const_number(node.operand, depth + 1)
        return inner if isinstance(node.op, ast.UAdd) else -inner
    raise ProgramError("expected a numeric constant")


def _bind_args(
    name: str,
    call: ast.Call,
    params: Sequence[str],
    defaults: Mapping[str, ast.expr | None],
) -> list[ast.expr | None]:
    for arg in call.args:
        if isinstance(arg, ast.Starred):
            raise ProgramError(f"{name}: starred arguments are not allowed")
    for kw in call.keywords:
        if kw.arg is None:
            raise ProgramError(f"{name}: **kwargs are not allowed")
    if len(call.args) > len(params):
        raise ProgramError(f"{name}: expected at most {len(params)} arguments, got {len(call.args)}")

    bound: dict[str, ast.expr | None] = {}
    for pname, arg in zip(params, call.args):
        bound[pname] = arg
    for kw in call.keywords:
        assert kw.arg is not None
        if kw.arg not in params:
            raise ProgramError(f"{name}: unexpected keyword argument {kw.arg!r}")
        if kw.arg in bound:
            raise ProgramError(f"{name}: multiple values for argument {kw.arg!r}")
        bound[kw.arg] = kw.value

    result: list[ast.expr | None] = []
    for pname in params:
        if pname in bound:
            result.append(bound[pname])
        elif pname in defaults:
            result.append(defaults[pname])
        else:
            raise ProgramError(f"{name}: missing required argument {pname!r}")
    return result


class _Compiler:
    def __init__(self) -> None:
        self.slots: dict[str, int] = {}
        self.buf = bytearray(BYTECODE_MAGIC)
        self.patch_bytes = 0
        self.node_count = 0

    def _tick_node(self) -> None:
        self.node_count += 1
        if self.node_count > MAX_AST_NODES:
            raise ProgramError(f"program exceeds maximum AST node count ({MAX_AST_NODES})")

    def _emit_opt_expr(self, node: ast.expr | None, depth: int) -> None:
        if node is None:
            self.buf.append(_OP_NONE)
        else:
            self._compile_expr(node, depth + 1)

    def compile_module(self, tree: ast.Module) -> tuple[bytes, int]:
        if not tree.body:
            raise ProgramError("program must contain at least one expression")
        if len(tree.body) > MAX_STATEMENTS:
            raise ProgramError(f"program exceeds maximum statement count ({MAX_STATEMENTS})")

        last_idx = len(tree.body) - 1
        for i, stmt in enumerate(tree.body):
            self._tick_node()
            if isinstance(stmt, ast.Assign):
                if i == last_idx:
                    raise ProgramError("final statement must be an output expression, not an assignment")
                if len(stmt.targets) != 1 or not isinstance(stmt.targets[0], ast.Name):
                    raise ProgramError("only simple single-variable assignments are allowed")
                name = stmt.targets[0].id
                _check_identifier(name)
                self._compile_expr(stmt.value, 0)
                if name in self.slots:
                    slot = self.slots[name]
                else:
                    if len(self.slots) >= MAX_VARIABLES:
                        raise ProgramError(f"program exceeds maximum variable count ({MAX_VARIABLES})")
                    slot = len(self.slots)
                    self.slots[name] = slot
                self.buf.extend((_OP_STORE_VAR, slot))
            elif isinstance(stmt, ast.Expr):
                if i == last_idx:
                    if isinstance(stmt.value, ast.Tuple):
                        self._compile_tuple_output(stmt.value, 0)
                    else:
                        self._compile_expr(stmt.value, 0)
                else:
                    # Only stream.skip(...) is allowed as a non-final expression statement.
                    if not (
                        isinstance(stmt.value, ast.Call)
                        and isinstance(stmt.value.func, ast.Attribute)
                        and stmt.value.func.attr == "skip"
                    ):
                        raise ProgramError(
                            "non-final statements must be variable assignments or stream.skip(words)"
                        )
                    self._compile_expr(stmt.value, 0)
                    self.buf.append(_OP_POP)
            else:
                raise ProgramError(
                    f"statement type {type(stmt).__name__!r} is not allowed in {PROGRAM_SCHEMA}"
                )

        self.buf.append(_OP_END)
        if len(self.buf) > MAX_BYTECODE_BYTES:
            raise ProgramError(f"compiled bytecode exceeds limit ({MAX_BYTECODE_BYTES} bytes)")
        return bytes(self.buf), self.patch_bytes

    def _compile_tuple_output(self, node: ast.Tuple, depth: int) -> None:
        self._tick_node()
        if not node.elts or len(node.elts) > MAX_MULTI_ARGS:
            raise ProgramError(f"tuple output must have 1..{MAX_MULTI_ARGS} columns")
        for elt in node.elts:
            self._compile_expr(elt, depth + 1)
        self.buf.append(_OP_COLUMNS)
        self.buf.extend(_encode_uleb128(len(node.elts)))

    def _compile_expr(self, node: ast.expr, depth: int) -> None:
        if depth > MAX_EXPR_DEPTH:
            raise ProgramError(f"expression nesting exceeds maximum depth ({MAX_EXPR_DEPTH})")
        self._tick_node()

        if isinstance(node, ast.Constant):
            val = node.value
            if val is None:
                self.buf.append(_OP_NONE)
            elif isinstance(val, bool):
                self.buf.extend((_OP_BOOL, 1 if val else 0))
            elif isinstance(val, (int, float)):
                self.buf.extend(_encode_scalar(val))
            else:
                raise ProgramError(f"constant of type {type(val).__name__!r} is not allowed")
            return

        if isinstance(node, ast.Name):
            name = node.id
            if name.startswith("_"):
                raise ProgramError(f"identifier {name!r} is forbidden")
            if name == "pi":
                self.buf.append(_OP_PI)
                return
            if name not in self.slots:
                raise ProgramError(f"undefined variable {name!r}")
            self.buf.append(_LOAD_VAR_BASE + self.slots[name])
            return

        if isinstance(node, ast.UnaryOp):
            if isinstance(node.op, ast.UAdd):
                self._compile_expr(node.operand, depth + 1)
                return
            if isinstance(node.op, ast.USub):
                if isinstance(node.operand, ast.Constant) and not isinstance(
                    node.operand.value, bool
                ) and isinstance(node.operand.value, (int, float)):
                    self.buf.extend(_encode_scalar(-node.operand.value))
                    return
                self._compile_expr(node.operand, depth + 1)
                self.buf.append(_OP_NEG)
                return
            raise ProgramError(f"unary operator {type(node.op).__name__!r} is not allowed")

        if isinstance(node, ast.BinOp):
            op_map = {
                ast.Add: _OP_ADD,
                ast.Sub: _OP_SUB,
                ast.Mult: _OP_MUL,
                ast.Div: _OP_DIV,
                ast.Pow: _OP_POW,
            }
            opcode = op_map.get(type(node.op))
            if opcode is None:
                raise ProgramError(f"binary operator {type(node.op).__name__!r} is not allowed")
            self._compile_expr(node.left, depth + 1)
            self._compile_expr(node.right, depth + 1)
            self.buf.append(opcode)
            return

        if isinstance(node, ast.List):
            if not node.elts or len(node.elts) > MAX_LITERAL_LEN:
                raise ProgramError(f"list literal must have 1..{MAX_LITERAL_LEN} elements")
            vals = [_extract_const_number(e) for e in node.elts]
            self.buf.extend(_encode_literal_vector(vals))
            return

        if isinstance(node, ast.Subscript):
            self._compile_expr(node.value, depth + 1)
            if isinstance(node.slice, ast.Slice):
                self._emit_opt_expr(node.slice.lower, depth + 1)
                self._emit_opt_expr(node.slice.upper, depth + 1)
                self._emit_opt_expr(node.slice.step, depth + 1)
                self.buf.append(_OP_SLICE)
            else:
                self._compile_expr(node.slice, depth + 1)
                self.buf.append(_OP_INDEX)
            return

        if isinstance(node, ast.Call):
            self._compile_call(node, depth + 1)
            return

        raise ProgramError(
            f"expression type {type(node).__name__!r} is not allowed in {PROGRAM_SCHEMA}"
        )

    def _compile_call(self, call: ast.Call, depth: int) -> None:
        # Whitelisted method call on a bound stream variable: s.rnorm(n), etc.
        if isinstance(call.func, ast.Attribute):
            if not isinstance(call.func.value, ast.Name):
                raise ProgramError("attribute access is only allowed on bound stream variables")
            attr = call.func.attr
            if attr.startswith("_") or attr not in _STREAM_METHODS:
                raise ProgramError(f"method {attr!r} is not allowed")
            target_name = call.func.value.id
            if target_name not in self.slots:
                raise ProgramError(f"undefined stream variable {target_name!r}")
            method_ops = {
                "rnorm": (_OP_STREAM_RNORM, ("n",)),
                "runif": (_OP_STREAM_RUNIF, ("n",)),
                "normal": (_OP_STREAM_NORMAL, ("n",)),
                "uniform": (_OP_STREAM_UNIFORM, ("n",)),
                "skip": (_OP_STREAM_SKIP, ("words",)),
            }
            op, params = method_ops[attr]
            args = _bind_args(f"{target_name}.{attr}", call, params, {})
            self.buf.append(_LOAD_VAR_BASE + self.slots[target_name])
            assert args[0] is not None
            self._compile_expr(args[0], depth + 1)
            self.buf.append(op)
            return

        if not isinstance(call.func, ast.Name):
            raise ProgramError("only named built-in calls and stream method calls are allowed")
        fn = call.func.id
        if fn.startswith("_") or fn not in _BUILTINS:
            raise ProgramError(f"unknown or disallowed function {fn!r}")

        # Special syntax builtins: literal([...]), patch(v, {idx: val}), variadics.
        if fn == "literal":
            if call.keywords or len(call.args) != 1:
                raise ProgramError("literal() takes exactly one list/tuple of numeric constants")
            arg = call.args[0]
            if not isinstance(arg, (ast.List, ast.Tuple)):
                raise ProgramError("literal() argument must be a list or tuple of numeric constants")
            if not arg.elts or len(arg.elts) > MAX_LITERAL_LEN:
                raise ProgramError(f"literal() must contain 1..{MAX_LITERAL_LEN} numbers")
            vals = [_extract_const_number(e) for e in arg.elts]
            self.buf.extend(_encode_literal_vector(vals))
            return

        if fn == "patch":
            if call.keywords or len(call.args) != 2:
                raise ProgramError("patch() takes exactly (vector, {index: value})")
            vec_node, mapping_node = call.args
            if not isinstance(mapping_node, ast.Dict):
                raise ProgramError("patch() second argument must be a dict literal {index: value}")
            raw_pairs: list[tuple[int, float]] = []
            for k_node, v_node in zip(mapping_node.keys, mapping_node.values):
                if k_node is None:
                    raise ProgramError("dict unpacking is not allowed in patch()")
                k_val = _extract_const_number(k_node)
                if not isinstance(k_val, int):
                    raise ProgramError("patch() keys must be integer constants")
                v_val = float(_extract_const_number(v_node))
                raw_pairs.append((k_val, v_val))
            self._compile_expr(vec_node, depth + 1)
            encoded_patch = encode_patches(raw_pairs)
            if encoded_patch:
                self.buf.extend(encoded_patch)
                self.patch_bytes += len(encoded_patch)
            return

        if fn in ("concat", "columns", "rows"):
            if call.keywords or any(isinstance(a, ast.Starred) for a in call.args):
                raise ProgramError(f"{fn}() takes positional arguments only")
            if not call.args or len(call.args) > MAX_MULTI_ARGS:
                raise ProgramError(f"{fn}() takes 1..{MAX_MULTI_ARGS} arguments")
            for a in call.args:
                self._compile_expr(a, depth + 1)
            op = {"concat": _OP_CONCAT, "columns": _OP_COLUMNS, "rows": _OP_ROWS}[fn]
            self.buf.append(op)
            self.buf.extend(_encode_uleb128(len(call.args)))
            return

        if fn == "arange":
            if call.keywords:
                bound = _bind_args(
                    "arange",
                    call,
                    ("start", "stop", "step"),
                    {"step": ast.Constant(1)},
                )
            elif len(call.args) == 1:
                bound = [ast.Constant(0), call.args[0], ast.Constant(1)]
            elif len(call.args) == 2:
                bound = [call.args[0], call.args[1], ast.Constant(1)]
            elif len(call.args) == 3:
                bound = [call.args[0], call.args[1], call.args[2]]
            else:
                raise ProgramError("arange() takes 1 to 3 arguments")
            for argument in bound:
                assert argument is not None
                self._compile_expr(argument, depth + 1)
            self.buf.append(_OP_ARANGE)
            return

        if fn == "slice":
            if call.keywords:
                bound = _bind_args(
                    "slice",
                    call,
                    ("v", "start", "stop", "step"),
                    {"start": None, "stop": None, "step": None},
                )
            elif len(call.args) == 3:
                bound = [call.args[0], call.args[1], call.args[2], None]
            elif len(call.args) == 4:
                bound = [call.args[0], call.args[1], call.args[2], call.args[3]]
            else:
                raise ProgramError("slice() takes (v, start, stop[, step])")
            assert bound[0] is not None
            self._compile_expr(bound[0], depth + 1)
            for opt in bound[1:]:
                self._emit_opt_expr(opt, depth + 1)
            self.buf.append(_OP_SLICE)
            return

        # Standard fixed-signature builtins.
        specs: dict[str, tuple[int, tuple[str, ...], dict[str, ast.expr | None]]] = {
            "r_rnorm": (_OP_R_RNORM, ("seed", "n", "skip"), {"skip": ast.Constant(0)}),
            "r_runif": (_OP_R_RUNIF, ("seed", "n", "skip"), {"skip": ast.Constant(0)}),
            "np_normal": (_OP_NP_NORMAL, ("seed", "n", "skip"), {"skip": ast.Constant(0)}),
            "np_uniform": (_OP_NP_UNIFORM, ("seed", "n", "skip"), {"skip": ast.Constant(0)}),
            "r_stream": (_OP_R_STREAM, ("seed", "skip"), {"skip": ast.Constant(0)}),
            "np_stream": (_OP_NP_STREAM, ("seed", "skip"), {"skip": ast.Constant(0)}),
            "abs": (_OP_ABS, ("x",), {}),
            "exp": (_OP_EXP, ("x",), {}),
            "log": (_OP_LOG, ("x",), {}),
            "sin": (_OP_SIN, ("x",), {}),
            "cos": (_OP_COS, ("x",), {}),
            "sqrt": (_OP_SQRT, ("x",), {}),
            "qnorm": (
                _OP_QNORM, ("p", "mean", "sd"), {"mean": ast.Constant(0), "sd": ast.Constant(1)}
            ),
            "round": (_OP_ROUND, ("x", "ndigits"), {"ndigits": ast.Constant(0)}),
            "floor": (_OP_FLOOR, ("x",), {}),
            "ceil": (_OP_CEIL, ("x",), {}),
            "clip": (_OP_CLIP, ("x", "lo", "hi"), {}),
            "sort": (_OP_SORT, ("v", "reverse"), {"reverse": ast.Constant(False)}),
            "repeat": (_OP_REPEAT, ("v", "k"), {}),
            "filter_gt": (_OP_FILTER_GT, ("v", "lo", "n"), {"n": None}),
            "filter_lt": (_OP_FILTER_LT, ("v", "hi", "n"), {"n": None}),
            "filter_between": (_OP_FILTER_BETWEEN, ("v", "lo", "hi", "n"), {"n": None}),
            "mean": (_OP_MEAN, ("v",), {}),
            "std": (_OP_STD, ("v", "ddof"), {"ddof": ast.Constant(0)}),
            "standardize": (_OP_STANDARDIZE, ("v", "ddof"), {"ddof": ast.Constant(0)}),
            "orthogonalize": (_OP_ORTHOGONALIZE, ("z", "x"), {}),
        }
        opcode, parameters, defaults = specs[fn]
        bound = _bind_args(fn, call, parameters, defaults)
        for argument in bound:
            self._emit_opt_expr(argument, depth + 1)
        self.buf.append(opcode)


# --- Bytecode decoder & validator (with canonical source reconstruction) --------------------


def _format_const(val: int | float) -> str:
    return repr(val)


def _decode_and_validate(data: bytes, *, prefix: bool = False) -> tuple[str, int, int]:
    """Validate every bytecode instruction and reconstruct canonical DSL source."""
    if not isinstance(data, (bytes, bytearray)):
        raise ProgramError("bytecode must be bytes")
    raw = bytes(data)
    if len(raw) > MAX_BYTECODE_BYTES:
        raise ProgramError(f"bytecode exceeds limit ({MAX_BYTECODE_BYTES} bytes)")
    if len(raw) <= len(BYTECODE_MAGIC) or raw[: len(BYTECODE_MAGIC)] != BYTECODE_MAGIC:
        raise ProgramError("invalid bytecode header or empty program")

    pos = len(BYTECODE_MAGIC)
    stack: list[str] = []
    assigned: set[int] = set()
    stmts: list[str] = []
    patch_bytes = 0
    op_count = 0

    def pop_args(k: int) -> list[str]:
        if len(stack) < k:
            raise ProgramError("bytecode stack underflow")
        items = stack[-k:]
        del stack[-k:]
        return items

    def push(expr: str) -> None:
        if len(stack) >= MAX_STACK_DEPTH:
            raise ProgramError("bytecode stack overflow")
        stack.append(expr)

    saw_end = False
    while pos < len(raw):
        op_count += 1
        if op_count > MAX_OPS:
            raise ProgramError(f"bytecode exceeds maximum operation count ({MAX_OPS})")
        start_pos = pos
        op = raw[pos]
        pos += 1

        if op == _OP_END:
            if not prefix and pos != len(raw):
                raise ProgramError("trailing bytes after END opcode in bytecode")
            saw_end = True
            break
        if _SMALL_INT_BASE <= op <= _SMALL_INT_BASE + _SMALL_INT_MAX:
            push(str(op - _SMALL_INT_BASE))
        elif _LOAD_VAR_BASE <= op <= _LOAD_VAR_BASE + MAX_VARIABLES - 1:
            slot = op - _LOAD_VAR_BASE
            if slot not in assigned:
                raise ProgramError(f"bytecode reads unassigned slot {slot}")
            push(f"v{slot}")
        elif op in (_OP_INT, _OP_DECIMAL, _OP_FLOAT64):
            val, pos = _decode_scalar(raw, start_pos)
            push(_format_const(val))
        elif op == _OP_PI:
            push("pi")
        elif op == _OP_NONE:
            push("None")
        elif op == _OP_BOOL:
            if pos >= len(raw) or raw[pos] not in (0, 1):
                raise ProgramError("invalid boolean byte in bytecode")
            push("True" if raw[pos] == 1 else "False")
            pos += 1
        elif op == _OP_STORE_VAR:
            if pos >= len(raw):
                raise ProgramError("truncated STORE_VAR")
            slot = raw[pos]
            pos += 1
            if slot >= MAX_VARIABLES:
                raise ProgramError(f"variable slot out of range: {slot}")
            (expr,) = pop_args(1)
            assigned.add(slot)
            stmts.append(f"v{slot} = {expr}")
        elif op == _OP_POP:
            (expr,) = pop_args(1)
            stmts.append(expr)
        elif op in (_OP_ADD, _OP_SUB, _OP_MUL, _OP_DIV, _OP_POW):
            sym = {
                _OP_ADD: "+",
                _OP_SUB: "-",
                _OP_MUL: "*",
                _OP_DIV: "/",
                _OP_POW: "**",
            }[op]
            lhs, rhs = pop_args(2)
            push(f"({lhs} {sym} {rhs})")
        elif op == _OP_NEG:
            (x,) = pop_args(1)
            push(f"(-{x})")
        elif op in (_OP_ABS, _OP_EXP, _OP_LOG, _OP_SIN, _OP_COS, _OP_SQRT, _OP_FLOOR, _OP_CEIL, _OP_MEAN):
            name = {
                _OP_ABS: "abs",
                _OP_EXP: "exp",
                _OP_LOG: "log",
                _OP_SIN: "sin",
                _OP_COS: "cos",
                _OP_SQRT: "sqrt",
                _OP_FLOOR: "floor",
                _OP_CEIL: "ceil",
                _OP_MEAN: "mean",
            }[op]
            (x,) = pop_args(1)
            push(f"{name}({x})")
        elif op == _OP_ROUND:
            x, nd = pop_args(2)
            push(f"round({x}, {nd})")
        elif op == _OP_CLIP:
            x, lo, hi = pop_args(3)
            push(f"clip({x}, {lo}, {hi})")
        elif op == _OP_QNORM:
            p, mean, sd = pop_args(3)
            push(f"qnorm({p}, {mean}, {sd})")
        elif op == _OP_SORT:
            v, rev = pop_args(2)
            push(f"sort({v}, {rev})")
        elif op == _OP_ARANGE:
            a, b, c = pop_args(3)
            push(f"arange({a}, {b}, {c})")
        elif op in (_OP_CONCAT, _OP_COLUMNS, _OP_ROWS):
            count, pos = _decode_uleb128(raw, pos, max_value=MAX_MULTI_ARGS)
            if count < 1:
                raise ProgramError("variadic op count must be >= 1")
            args = pop_args(count)
            name = {_OP_CONCAT: "concat", _OP_COLUMNS: "columns", _OP_ROWS: "rows"}[op]
            push(f"{name}({', '.join(args)})")
        elif op == _OP_REPEAT:
            v, k = pop_args(2)
            push(f"repeat({v}, {k})")
        elif op == _OP_SLICE:
            v, a, b, s = pop_args(4)
            push(f"slice({v}, {a}, {b}, {s})")
        elif op == _OP_INDEX:
            v, idx = pop_args(2)
            push(f"{v}[{idx}]")
        elif op == _OP_FILTER_GT:
            v, lo, n = pop_args(3)
            push(f"filter_gt({v}, {lo}, {n})")
        elif op == _OP_FILTER_LT:
            v, hi, n = pop_args(3)
            push(f"filter_lt({v}, {hi}, {n})")
        elif op == _OP_FILTER_BETWEEN:
            v, lo, hi, n = pop_args(4)
            push(f"filter_between({v}, {lo}, {hi}, {n})")
        elif op == _OP_STD:
            v, ddof = pop_args(2)
            push(f"std({v}, {ddof})")
        elif op == _OP_STANDARDIZE:
            v, ddof = pop_args(2)
            push(f"standardize({v}, {ddof})")
        elif op == _OP_ORTHOGONALIZE:
            z, x = pop_args(2)
            push(f"orthogonalize({z}, {x})")
        elif op in (_OP_R_RNORM, _OP_R_RUNIF, _OP_NP_NORMAL, _OP_NP_UNIFORM):
            name = {
                _OP_R_RNORM: "r_rnorm",
                _OP_R_RUNIF: "r_runif",
                _OP_NP_NORMAL: "np_normal",
                _OP_NP_UNIFORM: "np_uniform",
            }[op]
            seed, n, skip = pop_args(3)
            push(f"{name}({seed}, {n}, {skip})")
        elif op in (_OP_R_STREAM, _OP_NP_STREAM):
            name = "r_stream" if op == _OP_R_STREAM else "np_stream"
            seed, skip = pop_args(2)
            push(f"{name}({seed}, {skip})")
        elif op in (
            _OP_STREAM_RNORM,
            _OP_STREAM_RUNIF,
            _OP_STREAM_NORMAL,
            _OP_STREAM_UNIFORM,
            _OP_STREAM_SKIP,
        ):
            method = {
                _OP_STREAM_RNORM: "rnorm",
                _OP_STREAM_RUNIF: "runif",
                _OP_STREAM_NORMAL: "normal",
                _OP_STREAM_UNIFORM: "uniform",
                _OP_STREAM_SKIP: "skip",
            }[op]
            stream_expr, arg = pop_args(2)
            push(f"{stream_expr}.{method}({arg})")
        elif op == _OP_LITERAL_PACKED:
            literal_count, pos = _decode_uleb128(raw, pos, max_value=MAX_LITERAL_LEN)
            if literal_count < 1:
                raise ProgramError("literal length must be >= 1")
            exp, pos = _decode_sleb128(raw, pos, min_value=-MAX_ROUND_DIGITS, max_value=MAX_ROUND_DIGITS)
            minimum, pos = _decode_sleb128(raw, pos, min_value=-(1 << 62), max_value=(1 << 62) - 1)
            if pos >= len(raw):
                raise ProgramError("truncated packed literal width")
            width = raw[pos]
            pos += 1
            if width > 64:
                raise ProgramError(f"packed literal bit width out of range: {width}")
            nbytes = (literal_count * width + 7) // 8
            if pos + nbytes > len(raw):
                raise ProgramError("truncated packed literal payload")
            deltas = _unpack_unsigned_bits(raw[pos : pos + nbytes], literal_count, width)
            pos += nbytes
            vals = [float(Decimal(minimum + d).scaleb(exp)) for d in deltas]
            if not all(math.isfinite(v) for v in vals):
                raise ProgramError("non-finite value in packed literal")
            push(f"literal([{', '.join(repr(v) for v in vals)}])")
        elif op == _OP_LITERAL_SEQ:
            literal_count, pos = _decode_uleb128(raw, pos, max_value=MAX_LITERAL_LEN)
            if literal_count < 1:
                raise ProgramError("literal length must be >= 1")
            vals_repr: list[str] = []
            for _ in range(literal_count):
                val, pos = _decode_scalar(raw, pos)
                vals_repr.append(repr(float(val)))
            push(f"literal([{', '.join(vals_repr)}])")
        elif op == _OP_PATCH:
            count, pos = _decode_uleb128(raw, pos, max_value=MAX_PATCHES)
            prev_idx = -1
            items_repr: list[str] = []
            for _ in range(count):
                patch_index, pos = _decode_uleb128(raw, pos, max_value=MAX_VECTOR_LEN - 1)
                if patch_index <= prev_idx:
                    raise ProgramError("patch indices in bytecode must be strictly increasing")
                prev_idx = patch_index
                val, pos = _decode_scalar(raw, pos)
                items_repr.append(f"{patch_index}: {repr(float(val))}")
            patch_bytes += pos - start_pos
            (v,) = pop_args(1)
            push(f"patch({v}, {{{', '.join(items_repr)}}})")
        else:
            raise ProgramError(f"unknown bytecode opcode: 0x{op:02x}")

    if not saw_end:
        raise ProgramError("truncated bytecode (missing END opcode)")
    if len(stack) != 1:
        raise ProgramError(f"bytecode must leave exactly 1 output on stack, left {len(stack)}")
    stmts.append(stack[0])
    return "\n".join(stmts), patch_bytes, pos


# --- Bytecode VM execution ------------------------------------------------------------------


def _as_int(val: Any, name: str, *, lo: int | None = None, hi: int | None = None) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ProgramError(f"{name} must be an integer")
    if lo is not None and val < lo:
        raise ProgramError(f"{name} must be >= {lo}, got {val}")
    if hi is not None and val > hi:
        raise ProgramError(f"{name} must be <= {hi}, got {val}")
    return val


def _as_float(val: Any, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ProgramError(f"{name} must be a finite scalar")
    out = float(val)
    if not math.isfinite(out):
        raise ProgramError(f"{name} must be finite")
    return out


def _as_vector(val: Any, name: str) -> tuple[float, ...]:
    if not isinstance(val, tuple):
        raise ProgramError(f"{name} must be a 1D numeric vector")
    if not val:
        raise ProgramError(f"{name} must be non-empty")
    return val


def _is_scalar(val: Any) -> bool:
    return not isinstance(val, bool) and isinstance(val, (int, float))


def _broadcast_binary(lhs: Any, rhs: Any, fn: Any) -> float | tuple[float, ...]:
    if _is_scalar(lhs) and _is_scalar(rhs):
        res = fn(float(lhs), float(rhs))
        if not math.isfinite(res):
            raise ProgramError("arithmetic operation produced non-finite value")
        return res
    if isinstance(lhs, tuple) and _is_scalar(rhs):
        r = float(rhs)
        out = tuple(fn(x, r) for x in lhs)
    elif _is_scalar(lhs) and isinstance(rhs, tuple):
        l = float(lhs)
        out = tuple(fn(l, y) for y in rhs)
    elif isinstance(lhs, tuple) and isinstance(rhs, tuple):
        if len(lhs) != len(rhs):
            raise ProgramError(f"vector length mismatch: {len(lhs)} vs {len(rhs)}")
        out = tuple(fn(x, y) for x, y in zip(lhs, rhs))
    else:
        raise ProgramError("binary arithmetic requires scalars or 1D vectors")
    if not all(math.isfinite(v) for v in out):
        raise ProgramError("arithmetic operation produced non-finite value")
    return out


def _safe_div(a: float, b: float) -> float:
    if b == 0.0:
        raise ProgramError("division by zero")
    res = a / b
    if not math.isfinite(res):
        raise ProgramError("division overflow")
    return res


def _safe_pow(a: float, b: float) -> float:
    if abs(b) > MAX_EXPONENT_ABS:
        raise ProgramError(f"exponent magnitude exceeds limit ({MAX_EXPONENT_ABS})")
    if a == 0.0 and b < 0.0:
        raise ProgramError("zero cannot be raised to a negative power")
    if a < 0.0 and b != int(b):
        raise ProgramError("negative base with fractional exponent is not real")
    try:
        res = float(math.pow(a, b))
    except (OverflowError, ValueError) as exc:
        raise ProgramError(f"power error: {exc}") from exc
    if not math.isfinite(res):
        raise ProgramError("power overflow")
    return res


def _apply_unary(val: Any, fn: Any) -> float | tuple[float, ...]:
    if _is_scalar(val):
        res = fn(float(val))
        if not math.isfinite(res):
            raise ProgramError("operation produced non-finite value")
        return res
    if isinstance(val, tuple):
        out = tuple(fn(x) for x in val)
        if not all(math.isfinite(v) for v in out):
            raise ProgramError("operation produced non-finite value")
        return out
    raise ProgramError("operation requires a scalar or 1D vector")


def _safe_exp(x: float) -> float:
    try:
        res = math.exp(x)
    except OverflowError as exc:
        raise ProgramError("exp overflow") from exc
    if not math.isfinite(res):
        raise ProgramError("exp overflow")
    return res


def _safe_log(x: float) -> float:
    if x <= 0.0:
        raise ProgramError("log requires strictly positive input")
    return math.log(x)


def _safe_sqrt(x: float) -> float:
    if x < 0.0:
        raise ProgramError("sqrt requires non-negative input")
    return math.sqrt(x)


def _qnorm(p: float, mean: float, sd: float) -> float:
    """R's lower-tail normal quantile on the finite-output domain."""
    if not 0.0 < p < 1.0:
        raise ProgramError("qnorm requires 0 < p < 1")
    return mean + sd * _STD_NORMAL.inv_cdf(p)


def _safe_fmean(vec: tuple[float, ...], name: str) -> float:
    try:
        mu = float(statistics.fmean(vec))
    except (OverflowError, ValueError) as exc:
        raise ProgramError(f"{name} overflow: {exc}") from exc
    if not math.isfinite(mu):
        raise ProgramError(f"{name} produced non-finite value")
    return mu


def _safe_round(x: float, nd: int) -> float:
    try:
        res = float(round(x, nd))
    except (OverflowError, ValueError) as exc:
        raise ProgramError(f"round overflow: {exc}") from exc
    if not math.isfinite(res):
        raise ProgramError("round produced non-finite value")
    return res


def _execute_bytecode(raw: bytes, *, apply_patches_flag: bool = True) -> ProgramOutput:
    if not isinstance(raw, (bytes, bytearray)):
        raise ProgramError("bytecode must be bytes")
    if len(raw) > MAX_BYTECODE_BYTES:
        raise ProgramError(f"bytecode exceeds limit ({MAX_BYTECODE_BYTES} bytes)")
    if len(raw) <= len(BYTECODE_MAGIC) or raw[: len(BYTECODE_MAGIC)] != BYTECODE_MAGIC:
        raise ProgramError("invalid bytecode header")

    pos = len(BYTECODE_MAGIC)
    stack: list[Any] = []
    slots: dict[int, Any] = {}
    op_count = 0
    total_skip_words = 0
    recorded_patches: set[int] = set()

    def consume_skip(words: int) -> None:
        nonlocal total_skip_words
        total_skip_words += words
        if total_skip_words > MAX_SKIP_WORDS:
            raise ProgramError(
                f"cumulative skip words ({total_skip_words}) exceeds limit ({MAX_SKIP_WORDS})"
            )

    def pop_args(k: int) -> list[Any]:
        if len(stack) < k:
            raise ProgramError("bytecode stack underflow")
        items = stack[-k:]
        del stack[-k:]
        return items

    def push(val: Any) -> None:
        if len(stack) >= MAX_STACK_DEPTH:
            raise ProgramError("bytecode stack overflow")
        stack.append(val)

    saw_end = False
    while pos < len(raw):
        op_count += 1
        if op_count > MAX_OPS:
            raise ProgramError(f"execution exceeded maximum operation count ({MAX_OPS})")
        start_pos = pos
        op = raw[pos]
        pos += 1

        if op == _OP_END:
            if pos != len(raw):
                raise ProgramError("trailing bytes after END opcode")
            saw_end = True
            break
        if _SMALL_INT_BASE <= op <= _SMALL_INT_BASE + _SMALL_INT_MAX:
            push(op - _SMALL_INT_BASE)
        elif _LOAD_VAR_BASE <= op <= _LOAD_VAR_BASE + MAX_VARIABLES - 1:
            slot = op - _LOAD_VAR_BASE
            if slot not in slots:
                raise ProgramError(f"read from unassigned slot {slot}")
            push(slots[slot])
        elif op in (_OP_INT, _OP_DECIMAL, _OP_FLOAT64):
            val, pos = _decode_scalar(raw, start_pos)
            push(val)
        elif op == _OP_PI:
            push(math.pi)
        elif op == _OP_NONE:
            push(None)
        elif op == _OP_BOOL:
            if pos >= len(raw) or raw[pos] not in (0, 1):
                raise ProgramError("invalid boolean byte")
            push(raw[pos] == 1)
            pos += 1
        elif op == _OP_STORE_VAR:
            if pos >= len(raw):
                raise ProgramError("truncated STORE_VAR")
            slot = raw[pos]
            pos += 1
            if slot >= MAX_VARIABLES:
                raise ProgramError(f"variable slot out of range: {slot}")
            (val,) = pop_args(1)
            slots[slot] = val
        elif op == _OP_POP:
            pop_args(1)
        elif op == _OP_ADD:
            a, b = pop_args(2)
            push(_broadcast_binary(a, b, lambda x, y: x + y))
        elif op == _OP_SUB:
            a, b = pop_args(2)
            push(_broadcast_binary(a, b, lambda x, y: x - y))
        elif op == _OP_MUL:
            a, b = pop_args(2)
            push(_broadcast_binary(a, b, lambda x, y: x * y))
        elif op == _OP_DIV:
            a, b = pop_args(2)
            push(_broadcast_binary(a, b, _safe_div))
        elif op == _OP_POW:
            a, b = pop_args(2)
            push(_broadcast_binary(a, b, _safe_pow))
        elif op == _OP_NEG:
            (a,) = pop_args(1)
            push(_apply_unary(a, lambda x: -x))
        elif op == _OP_ABS:
            (a,) = pop_args(1)
            push(_apply_unary(a, abs))
        elif op == _OP_EXP:
            (a,) = pop_args(1)
            push(_apply_unary(a, _safe_exp))
        elif op == _OP_LOG:
            (a,) = pop_args(1)
            push(_apply_unary(a, _safe_log))
        elif op == _OP_SIN:
            (a,) = pop_args(1)
            push(_apply_unary(a, math.sin))
        elif op == _OP_COS:
            (a,) = pop_args(1)
            push(_apply_unary(a, math.cos))
        elif op == _OP_SQRT:
            (a,) = pop_args(1)
            push(_apply_unary(a, _safe_sqrt))
        elif op == _OP_QNORM:
            p, mean_raw, sd_raw = pop_args(3)
            mean = _as_float(mean_raw, "mean")
            sd = _as_float(sd_raw, "sd")
            if sd < 0:
                raise ProgramError("qnorm requires sd >= 0")
            push(_apply_unary(p, lambda x: _qnorm(x, mean, sd)))
        elif op == _OP_ROUND:
            a, nd_raw = pop_args(2)
            nd = _as_int(nd_raw, "ndigits", lo=-MAX_ROUND_DIGITS, hi=MAX_ROUND_DIGITS)
            push(_apply_unary(a, lambda x: _safe_round(x, nd)))
        elif op == _OP_FLOOR:
            (a,) = pop_args(1)
            push(_apply_unary(a, lambda x: float(math.floor(x))))
        elif op == _OP_CEIL:
            (a,) = pop_args(1)
            push(_apply_unary(a, lambda x: float(math.ceil(x))))
        elif op == _OP_CLIP:
            a, lo_raw, hi_raw = pop_args(3)
            lo = _as_float(lo_raw, "lo")
            hi = _as_float(hi_raw, "hi")
            if lo > hi:
                raise ProgramError(f"clip requires lo <= hi, got {lo} > {hi}")
            push(_apply_unary(a, lambda x: lo if x < lo else hi if x > hi else x))
        elif op == _OP_SORT:
            v_raw, rev_raw = pop_args(2)
            v = _as_vector(v_raw, "sort")
            if not isinstance(rev_raw, bool):
                raise ProgramError("sort reverse argument must be a bool")
            push(tuple(sorted(v, reverse=rev_raw)))
        elif op == _OP_ARANGE:
            start_raw, stop_raw, step_raw = pop_args(3)
            start = _as_float(start_raw, "start")
            stop = _as_float(stop_raw, "stop")
            step = _as_float(step_raw, "step")
            if step == 0.0:
                raise ProgramError("arange step must be non-zero")
            span = (stop - start) / step
            if not math.isfinite(span) or span <= 0.0:
                raise ProgramError("arange produced an empty range")
            count = math.ceil(span)
            if count > MAX_VECTOR_LEN:
                raise ProgramError(f"arange length {count} exceeds limit ({MAX_VECTOR_LEN})")
            # Adjust for float rounding where start + (count - 1) * step reaches/passes stop.
            vals = [start + i * step for i in range(count)]
            if not all(math.isfinite(v) for v in vals):
                raise ProgramError("arange produced non-finite value")
            while vals and ((step > 0.0 and vals[-1] >= stop) or (step < 0.0 and vals[-1] <= stop)):
                vals.pop()
            if not vals:
                raise ProgramError("arange produced an empty range")
            push(tuple(vals))
        elif op == _OP_CONCAT:
            count, pos = _decode_uleb128(raw, pos, max_value=MAX_MULTI_ARGS)
            if count < 1:
                raise ProgramError("concat count must be >= 1")
            parts = pop_args(count)
            total = 0
            normalized_parts: list[tuple[float, ...]] = []
            for p in parts:
                if _is_scalar(p):
                    total += 1
                    normalized_parts.append((float(p),))
                elif isinstance(p, tuple):
                    total += len(p)
                    normalized_parts.append(p)
                else:
                    raise ProgramError("concat requires scalars or 1D vectors")
                if total > MAX_VECTOR_LEN:
                    raise ProgramError(f"concat length exceeds limit ({MAX_VECTOR_LEN})")
            if total == 0:
                raise ProgramError("concat produced an empty vector")
            merged: list[float] = []
            for p in normalized_parts:
                merged.extend(p)
            push(tuple(merged))
        elif op == _OP_REPEAT:
            v_raw, k_raw = pop_args(2)
            k = _as_int(k_raw, "k", lo=1, hi=MAX_VECTOR_LEN)
            if _is_scalar(v_raw):
                vec: tuple[float, ...] = (float(v_raw),)
            else:
                vec = _as_vector(v_raw, "repeat")
            if len(vec) * k > MAX_VECTOR_LEN:
                raise ProgramError(f"repeat length {len(vec) * k} exceeds limit ({MAX_VECTOR_LEN})")
            push(vec * k)
        elif op == _OP_SLICE:
            v_raw, start_raw, stop_raw, step_raw = pop_args(4)
            vec = _as_vector(v_raw, "slice")
            a = None if start_raw is None else _as_int(start_raw, "start")
            b = None if stop_raw is None else _as_int(stop_raw, "stop")
            s = None if step_raw is None else _as_int(step_raw, "step")
            if s == 0:
                raise ProgramError("slice step cannot be zero")
            sliced = vec[slice(a, b, s)]
            if not sliced:
                raise ProgramError("slice produced an empty vector")
            push(sliced)
        elif op == _OP_INDEX:
            v_raw, idx_raw = pop_args(2)
            vec = _as_vector(v_raw, "index")
            idx = _as_int(idx_raw, "index")
            if idx < -len(vec) or idx >= len(vec):
                raise ProgramError(f"index {idx} out of range for vector of length {len(vec)}")
            push(vec[idx])
        elif op == _OP_FILTER_GT:
            v_raw, lo_raw, n_raw = pop_args(3)
            vec = _as_vector(v_raw, "filter_gt")
            lo = _as_float(lo_raw, "lo")
            n = None if n_raw is None else _as_int(n_raw, "n", lo=1, hi=MAX_VECTOR_LEN)
            selected = [x for x in vec if x > lo]
            if n is not None:
                if len(selected) < n:
                    raise ProgramError(f"filter_gt found {len(selected)} values > {lo}, need {n}")
                selected = selected[:n]
            elif not selected:
                raise ProgramError("filter_gt produced an empty vector")
            push(tuple(selected))
        elif op == _OP_FILTER_LT:
            v_raw, hi_raw, n_raw = pop_args(3)
            vec = _as_vector(v_raw, "filter_lt")
            hi = _as_float(hi_raw, "hi")
            n = None if n_raw is None else _as_int(n_raw, "n", lo=1, hi=MAX_VECTOR_LEN)
            selected = [x for x in vec if x < hi]
            if n is not None:
                if len(selected) < n:
                    raise ProgramError(f"filter_lt found {len(selected)} values < {hi}, need {n}")
                selected = selected[:n]
            elif not selected:
                raise ProgramError("filter_lt produced an empty vector")
            push(tuple(selected))
        elif op == _OP_FILTER_BETWEEN:
            v_raw, lo_raw, hi_raw, n_raw = pop_args(4)
            vec = _as_vector(v_raw, "filter_between")
            lo = _as_float(lo_raw, "lo")
            hi = _as_float(hi_raw, "hi")
            if lo >= hi:
                raise ProgramError(f"filter_between requires lo < hi, got {lo} >= {hi}")
            n = None if n_raw is None else _as_int(n_raw, "n", lo=1, hi=MAX_VECTOR_LEN)
            selected = [x for x in vec if lo < x < hi]
            if n is not None:
                if len(selected) < n:
                    raise ProgramError(
                        f"filter_between found {len(selected)} values in ({lo}, {hi}), need {n}"
                    )
                selected = selected[:n]
            elif not selected:
                raise ProgramError("filter_between produced an empty vector")
            push(tuple(selected))
        elif op == _OP_MEAN:
            (v_raw,) = pop_args(1)
            vec = _as_vector(v_raw, "mean")
            push(_safe_fmean(vec, "mean"))
        elif op == _OP_STD:
            v_raw, ddof_raw = pop_args(2)
            vec = _as_vector(v_raw, "std")
            ddof = _as_int(ddof_raw, "ddof", lo=0, hi=1)
            if len(vec) <= ddof:
                raise ProgramError(f"std(ddof={ddof}) needs at least {ddof + 1} values")
            mu = _safe_fmean(vec, "std")
            try:
                var = math.fsum((x - mu) ** 2 for x in vec) / (len(vec) - ddof)
                sd = math.sqrt(var)
            except (OverflowError, ValueError) as exc:
                raise ProgramError(f"std overflow: {exc}") from exc
            if not math.isfinite(sd):
                raise ProgramError("std produced non-finite value")
            push(sd)
        elif op == _OP_STANDARDIZE:
            v_raw, ddof_raw = pop_args(2)
            vec = _as_vector(v_raw, "standardize")
            ddof = _as_int(ddof_raw, "ddof", lo=0, hi=1)
            if len(vec) <= ddof:
                raise ProgramError(f"standardize(ddof={ddof}) needs at least {ddof + 1} values")
            mu = _safe_fmean(vec, "standardize")
            try:
                var = math.fsum((x - mu) ** 2 for x in vec) / (len(vec) - ddof)
                sd = math.sqrt(var)
            except (OverflowError, ValueError) as exc:
                raise ProgramError(f"standardize overflow: {exc}") from exc
            if not math.isfinite(sd):
                raise ProgramError("standardize produced non-finite value")
            if sd == 0.0:
                raise ProgramError("standardize requires non-zero standard deviation")
            out_std = tuple((x - mu) / sd for x in vec)
            if not all(math.isfinite(v) for v in out_std):
                raise ProgramError("standardize produced non-finite value")
            push(out_std)
        elif op == _OP_ORTHOGONALIZE:
            z_raw, x_raw = pop_args(2)
            z_vec = _as_vector(z_raw, "z")
            x_vec = _as_vector(x_raw, "x")
            if len(z_vec) != len(x_vec):
                raise ProgramError(f"orthogonalize length mismatch: {len(z_vec)} vs {len(x_vec)}")
            mz = _safe_fmean(z_vec, "orthogonalize")
            mx = _safe_fmean(x_vec, "orthogonalize")
            zc = [zi - mz for zi in z_vec]
            xc = [xi - mx for xi in x_vec]
            if not (all(math.isfinite(v) for v in zc) and all(math.isfinite(v) for v in xc)):
                raise ProgramError("orthogonalize centering overflow")
            try:
                sxx = math.fsum(xi * xi for xi in xc)
            except (OverflowError, ValueError) as exc:
                raise ProgramError(f"orthogonalize overflow: {exc}") from exc
            if not math.isfinite(sxx):
                raise ProgramError("orthogonalize produced non-finite norm")
            if sxx == 0.0:
                push(tuple(zc))
            else:
                try:
                    sxz = math.fsum(zi * xi for zi, xi in zip(zc, xc))
                except (OverflowError, ValueError) as exc:
                    raise ProgramError(f"orthogonalize overflow: {exc}") from exc
                if not math.isfinite(sxz):
                    raise ProgramError("orthogonalize produced non-finite inner product")
                beta = sxz / sxx
                if not math.isfinite(beta):
                    raise ProgramError("orthogonalize produced non-finite slope")
                resid = tuple(zi - beta * xi for zi, xi in zip(zc, xc))
                if not all(math.isfinite(v) for v in resid):
                    raise ProgramError("orthogonalize produced non-finite residual")
                push(resid)
        elif op in (_OP_R_RNORM, _OP_R_RUNIF, _OP_NP_NORMAL, _OP_NP_UNIFORM):
            seed_raw, n_raw, skip_raw = pop_args(3)
            seed = _as_int(seed_raw, "seed", lo=-(1 << 31), hi=(1 << 32) - 1)
            n = _as_int(n_raw, "n", lo=1, hi=MAX_VECTOR_LEN)
            skip = _as_int(skip_raw, "skip", lo=0, hi=MAX_SKIP_WORDS)
            consume_skip(skip)
            stream_name = {
                _OP_R_RNORM: "r_mt:rnorm",
                _OP_R_RUNIF: "r_mt:runif",
                _OP_NP_NORMAL: "numpy_legacy:standard_normal",
                _OP_NP_UNIFORM: "numpy_legacy:random_sample",
            }[op]
            push(tuple(draws(stream_name, seed, n, skip_words=skip)))
        elif op == _OP_R_STREAM:
            seed_raw, skip_raw = pop_args(2)
            seed = _as_int(seed_raw, "seed", lo=-(1 << 31), hi=(1 << 32) - 1)
            skip = _as_int(skip_raw, "skip", lo=0, hi=MAX_SKIP_WORDS)
            consume_skip(skip)
            push(_RStream(seed, skip))
        elif op == _OP_NP_STREAM:
            seed_raw, skip_raw = pop_args(2)
            seed = _as_int(seed_raw, "seed", lo=-(1 << 31), hi=(1 << 32) - 1)
            skip = _as_int(skip_raw, "skip", lo=0, hi=MAX_SKIP_WORDS)
            consume_skip(skip)
            push(_NpStream(seed, skip))
        elif op == _OP_STREAM_RNORM:
            st, n_raw = pop_args(2)
            if not isinstance(st, _RStream):
                raise ProgramError(".rnorm() requires an r_stream")
            n = _as_int(n_raw, "n", lo=1, hi=MAX_VECTOR_LEN)
            push(st.rnorm(n))
        elif op == _OP_STREAM_RUNIF:
            st, n_raw = pop_args(2)
            if not isinstance(st, _RStream):
                raise ProgramError(".runif() requires an r_stream")
            n = _as_int(n_raw, "n", lo=1, hi=MAX_VECTOR_LEN)
            push(st.runif(n))
        elif op == _OP_STREAM_NORMAL:
            st, n_raw = pop_args(2)
            if not isinstance(st, _NpStream):
                raise ProgramError(".normal() requires an np_stream")
            n = _as_int(n_raw, "n", lo=1, hi=MAX_VECTOR_LEN)
            push(st.normal(n))
        elif op == _OP_STREAM_UNIFORM:
            st, n_raw = pop_args(2)
            if not isinstance(st, _NpStream):
                raise ProgramError(".uniform() requires an np_stream")
            n = _as_int(n_raw, "n", lo=1, hi=MAX_VECTOR_LEN)
            push(st.uniform(n))
        elif op == _OP_STREAM_SKIP:
            st, words_raw = pop_args(2)
            if not isinstance(st, (_RStream, _NpStream)):
                raise ProgramError(".skip() requires an r_stream or np_stream")
            words = _as_int(words_raw, "words", lo=0, hi=MAX_SKIP_WORDS)
            consume_skip(words)
            st.skip(words)
            push(None)
        elif op == _OP_LITERAL_PACKED:
            n, pos = _decode_uleb128(raw, pos, max_value=MAX_LITERAL_LEN)
            if n < 1:
                raise ProgramError("literal length must be >= 1")
            exp, pos = _decode_sleb128(raw, pos, min_value=-MAX_ROUND_DIGITS, max_value=MAX_ROUND_DIGITS)
            lo, pos = _decode_sleb128(raw, pos, min_value=-(1 << 62), max_value=(1 << 62) - 1)
            if pos >= len(raw):
                raise ProgramError("truncated packed literal width")
            width = raw[pos]
            pos += 1
            if width > 64:
                raise ProgramError(f"packed literal bit width out of range: {width}")
            nbytes = (n * width + 7) // 8
            if pos + nbytes > len(raw):
                raise ProgramError("truncated packed literal payload")
            deltas = _unpack_unsigned_bits(raw[pos : pos + nbytes], n, width)
            pos += nbytes
            lit_vals = tuple(float(Decimal(lo + d).scaleb(exp)) for d in deltas)
            if not all(math.isfinite(v) for v in lit_vals):
                raise ProgramError("non-finite value in packed literal")
            push(lit_vals)
        elif op == _OP_LITERAL_SEQ:
            n, pos = _decode_uleb128(raw, pos, max_value=MAX_LITERAL_LEN)
            if n < 1:
                raise ProgramError("literal length must be >= 1")
            literals: list[float] = []
            for _ in range(n):
                scalar_value, pos = _decode_scalar(raw, pos)
                literals.append(float(scalar_value))
            push(tuple(literals))
        elif op == _OP_PATCH:
            count, pos = _decode_uleb128(raw, pos, max_value=MAX_PATCHES)
            pairs: list[tuple[int, float]] = []
            prev_idx = -1
            for _ in range(count):
                idx, pos = _decode_uleb128(raw, pos, max_value=MAX_VECTOR_LEN - 1)
                if idx <= prev_idx:
                    raise ProgramError("patch indices in bytecode must be strictly increasing")
                prev_idx = idx
                scalar_value, pos = _decode_scalar(raw, pos)
                pairs.append((idx, float(scalar_value)))
            (vec_raw,) = pop_args(1)
            vec = _as_vector(vec_raw, "patch")
            for idx, _ in pairs:
                if idx >= len(vec):
                    raise ProgramError(f"patch index {idx} out of range for vector of length {len(vec)}")
                recorded_patches.add(idx)
            if apply_patches_flag and pairs:
                patched = list(vec)
                for idx, val in pairs:
                    patched[idx] = val
                push(tuple(patched))
            else:
                push(vec)
        elif op == _OP_COLUMNS:
            count, pos = _decode_uleb128(raw, pos, max_value=MAX_MULTI_ARGS)
            if count < 1:
                raise ProgramError("columns count must be >= 1")
            cols_raw = pop_args(count)
            cols = tuple(_as_vector(c, "columns") for c in cols_raw)
            nrows = len(cols[0])
            if any(len(c) != nrows for c in cols):
                raise ProgramError("columns() requires all column vectors to have equal length")
            if nrows * count > MAX_VECTOR_LEN:
                raise ProgramError(f"matrix size {nrows * count} exceeds limit ({MAX_VECTOR_LEN})")
            flat = tuple(cols[j][i] for i in range(nrows) for j in range(count))
            push(_Matrix(shape=(nrows, count), columns=cols, values=flat))
        elif op == _OP_ROWS:
            count, pos = _decode_uleb128(raw, pos, max_value=MAX_MULTI_ARGS)
            if count < 1:
                raise ProgramError("rows count must be >= 1")
            rows_raw = pop_args(count)
            rows = tuple(_as_vector(r, "rows") for r in rows_raw)
            ncols = len(rows[0])
            if any(len(r) != ncols for r in rows):
                raise ProgramError("rows() requires all row vectors to have equal length")
            if count * ncols > MAX_VECTOR_LEN:
                raise ProgramError(f"matrix size {count * ncols} exceeds limit ({MAX_VECTOR_LEN})")
            flat = tuple(rows[i][j] for i in range(count) for j in range(ncols))
            cols = tuple(tuple(rows[i][j] for i in range(count)) for j in range(ncols))
            push(_Matrix(shape=(count, ncols), columns=cols, values=flat))
        else:
            raise ProgramError(f"unknown bytecode opcode: 0x{op:02x}")

    if not saw_end:
        raise ProgramError("truncated bytecode (missing END opcode)")
    if len(stack) != 1:
        raise ProgramError(f"program must produce exactly 1 output, got {len(stack)}")
    result = stack[0]
    patch_indices = tuple(sorted(recorded_patches))
    if isinstance(result, _Matrix):
        return ProgramOutput(
            values=result.values,
            shape=result.shape,
            columns=result.columns,
            patch_indices=patch_indices,
        )
    if isinstance(result, tuple):
        return ProgramOutput(
            values=result,
            shape=(len(result),),
            columns=(result,),
            patch_indices=patch_indices,
        )
    if _is_scalar(result):
        val_t = (float(result),)
        return ProgramOutput(
            values=val_t,
            shape=(1,),
            columns=(val_t,),
            patch_indices=patch_indices,
        )
    raise ProgramError("program output must be a numeric scalar, 1D vector, or 2D matrix")


# --- Public DSL parse / encode / decode / run API -------------------------------------------


def parse_program(source: str) -> Program:
    """Safely parse and compile DSL source into a validated `Program`."""
    if not isinstance(source, str) or not source.strip():
        raise ProgramError("program source must be a non-empty string")
    try:
        size = len(source.encode("utf-8"))
    except UnicodeEncodeError as exc:
        raise ProgramError("program source is not valid Unicode text") from exc
    if size > MAX_SOURCE_BYTES:
        raise ProgramError(f"program source exceeds limit ({MAX_SOURCE_BYTES} bytes)")
    try:
        tree = ast.parse(source, mode="exec")
    except (SyntaxError, RecursionError, MemoryError) as exc:
        raise ProgramError(f"syntax error: {exc}") from exc
    compiler = _Compiler()
    try:
        bytecode, patch_bytes = compiler.compile_module(tree)
    except ProgramError:
        raise
    except (OverflowError, ValueError) as exc:
        # A hexadecimal integer can be too large for a float or for Python to print in an error.
        raise ProgramError("numeric constant is out of range") from exc
    # Verify our own emitted bytecode satisfies the strict decoder invariant.
    _decode_and_validate(bytecode)
    return Program(
        source=source.strip(),
        bytecode=bytecode,
        grammar=PROGRAM_SCHEMA,
        patch_byte_count=patch_bytes,
    )


def encode_program(program: Program | str) -> bytes:
    """Return the canonical `seed42-program/1` bytecode for `program`."""
    if isinstance(program, str):
        return parse_program(program).bytecode
    if not isinstance(program, Program):
        raise ProgramError("expected a Program or DSL source string")
    return program.bytecode


def decode_program(data: bytes) -> Program:
    """Validate and decode canonical `seed42-program/1` bytecode back into a `Program`."""
    canonical_source, patch_bytes, _ = _decode_and_validate(data)
    return Program(
        source=canonical_source,
        bytecode=bytes(data),
        grammar=PROGRAM_SCHEMA,
        patch_byte_count=patch_bytes,
    )


def decode_program_prefix(data: bytes) -> Program:
    """Read one program up to its END instruction, leaving later payload bytes alone."""
    source, patches, size = _decode_and_validate(data[:MAX_BYTECODE_BYTES], prefix=True)
    return Program(source=source, bytecode=bytes(data[:size]), grammar=PROGRAM_SCHEMA, patch_byte_count=patches)


def run_program(program: Program | str, *, apply_patches: bool = True) -> ProgramOutput:
    """Execute a validated `Program` (or DSL source string) in the sandboxed bytecode VM."""
    prog = parse_program(program) if isinstance(program, str) else program
    if not isinstance(prog, Program):
        raise ProgramError("expected a Program or DSL source string")
    return _execute_bytecode(prog.bytecode, apply_patches_flag=apply_patches)


# --- Frozen baseline encoding & MDL breakdown -----------------------------------------------


def _encode_packed_ints(ints: Sequence[int], min_exp: int) -> bytes:
    lo = min(ints)
    width = (max(ints) - lo).bit_length()
    if width > 64:
        raise ValueError("bit width exceeds 64")
    buf = bytearray([_BASE_PACKED])
    buf.extend(_encode_sleb128(min_exp))
    buf.extend(_encode_sleb128(lo))
    buf.append(width)
    buf.extend(_pack_unsigned_bits([k - lo for k in ints], width))
    return bytes(buf)


def _shortest_period(xs: Sequence[int]) -> int:
    """Compute the smallest repeating width, allowing an incomplete last block.

    A shift by k works when the first and last n-k values agree. The KMP
    prefix function finds the longest such overlap in a single pass.
    """
    overlap = [0] * len(xs)
    width = 0
    for i in range(1, len(xs)):
        while width and xs[i] != xs[width]:
            width = overlap[width - 1]
        if xs[i] == xs[width]:
            width += 1
        overlap[i] = width
    return len(xs) - width


def encode_baseline(target: Target, *, allow_repeat: bool = True) -> bytes:
    """Frozen baseline. Disable pattern coding for the direct storage comparison."""
    values = target.values
    n = len(values)
    if target.precision.kind is PrecisionKind.FIXED_DECIMALS and target.precision.decimals is not None:
        min_exp = -target.precision.decimals
    else:
        min_exp = min(v.exponent for v in values)

    options: list[bytes] = []
    # Fallback float64 literal guarantees termination even for extreme exponents.
    fallback = bytearray([_BASE_FLOAT64])
    for v in values:
        fallback.extend(struct.pack(">d", v.number))
    options.append(bytes(fallback))

    if -30 <= min_exp <= 30:
        try:
            ints = [int(v.decimal.scaleb(-min_exp)) for v in values]
            if all(Decimal(k).scaleb(min_exp) == v.decimal for k, v in zip(ints, values)):
                packed = _encode_packed_ints(ints, min_exp)
                options.append(packed)
                # Exact repeating-pattern literal (period k in 1 .. n // 2).
                if allow_repeat and n >= 2 and (k := _shortest_period(ints)) <= n // 2:
                    rep = bytearray([_BASE_REPEAT])
                    rep.extend(_encode_uleb128(k))
                    rep.extend(_encode_packed_ints(ints[:k], min_exp))
                    options.append(bytes(rep))
        except (InvalidOperation, ValueError, OverflowError):
            pass

    return min(options, key=len)


def decode_baseline(data: bytes, n: int, *, _allow_repeat: bool = True) -> tuple[Decimal, ...]:
    """Decode a frozen baseline payload back into exact `Decimal` values."""
    if not isinstance(data, (bytes, bytearray)) or n < 1 or not data:
        raise ProgramError("invalid baseline payload or target length")
    tag = data[0]
    pos = 1
    if tag == _BASE_PACKED:
        min_exp, pos = _decode_sleb128(data, pos, min_value=-30, max_value=30)
        lo, pos = _decode_sleb128(data, pos)
        if pos >= len(data):
            raise ProgramError("truncated baseline packed width")
        width = data[pos]
        pos += 1
        if width > 64:
            raise ProgramError(f"invalid baseline bit width: {width}")
        nbytes = (n * width + 7) // 8
        if pos + nbytes != len(data):
            raise ProgramError("baseline packed payload size mismatch")
        deltas = _unpack_unsigned_bits(data[pos : pos + nbytes], n, width)
        return tuple(Decimal(lo + d).scaleb(min_exp) for d in deltas)
    if tag == _BASE_REPEAT:
        if not _allow_repeat:
            raise ProgramError("nested repeat tags are not allowed in baseline")
        k, pos = _decode_uleb128(data, pos, max_value=n)
        if k < 1:
            raise ProgramError("baseline repeat period must be >= 1")
        unit = decode_baseline(data[pos:], k, _allow_repeat=False)
        return tuple(unit[i % k] for i in range(n))
    if tag == _BASE_FLOAT64:
        if len(data) != 1 + 8 * n:
            raise ProgramError("baseline float64 payload size mismatch")
        out: list[Decimal] = []
        for i in range(n):
            (val,) = struct.unpack(">d", data[1 + 8 * i : 1 + 8 * (i + 1)])
            if not math.isfinite(val):
                raise ProgramError("non-finite float in baseline")
            out.append(Decimal(repr(val)))
        return tuple(out)
    raise ProgramError(f"unknown baseline tag: 0x{tag:02x}")


def baseline_bits(target: Target) -> float:
    """Exact bit length of the frozen baseline encoding for `target`."""
    return float(len(encode_baseline(target)) * 8)


def mdl_breakdown(
    program: Program | str,
    target: Target,
    patches: Mapping[int, float] | Iterable[tuple[int, float]] | None = None,
) -> MdlBreakdown:
    """Compute exact MDL bits (`program_bits`, `patch_bits`, `total_bits`, `baseline_bits`, `bits_saved`)."""
    prog = parse_program(program) if isinstance(program, str) else program
    if not isinstance(prog, Program):
        raise ProgramError("expected a Program or DSL source string")
    ext_patch_bytes = len(encode_patches(patches))
    p_bits = prog.program_bits
    patch_bits = prog.inline_patch_bits + float(ext_patch_bytes * 8)
    total_bits = p_bits + patch_bits
    base_bits = baseline_bits(target)
    return MdlBreakdown(
        program_bits=p_bits,
        patch_bits=patch_bits,
        total_bits=total_bits,
        baseline_bits=base_bits,
        bits_saved=base_bits - total_bits,
    )
