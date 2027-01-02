"""Confined Python 3.13 execution harness and deterministic Levin work meter.

Runs erased `seed42-program/2` modules (`generate(n[, shape])` for batch mode or
`predict(earlier[, observed])` for sequential mode) in a fresh child interpreter
(`python3 -S -s -B`) with scrubbed single-threaded BLAS environment variables,
pre-imported allowlisted runtime modules, Linux OS/kernel confinement (Landlock
ABI 1–6 + seccomp-BPF + rlimits + active `_must_fail` verification), and flat
numeric pipe IPC (no pickle or object stand-ins).

Deterministic work accounting combines CPython 3.13 `sys.monitoring`
(`PY_START | JUMP | CALL` via `set_local_events` on submission code objects)
with thin C-call work accounting for allowlisted NumPy/SciPy/`seed42_r`
entrypoints, pricing excess work via Levin's Kt speed prior above a generous
free-tier floor (`W_0 * n`).

Stdlib-only host dependency (Python 3.13 runtime target; `numpy`, `scipy`, and
`seed42.r_rng` are pre-imported dynamically when installed).
"""

from __future__ import annotations

import builtins
import collections.abc
import contextlib
import errno
import importlib
import importlib.abc
import importlib.machinery
import importlib.util
import json
import math
import numbers
import operator
import os
import pkgutil
import platform
import resource
import select
import signal
import struct
import subprocess
import sys
import time
import types
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, ROUND_HALF_EVEN, ROUND_HALF_UP, localcontext
from enum import Enum
from fractions import Fraction
from pathlib import Path
from typing import Any, BinaryIO, Generic, TypeVar, overload

from . import confinement

T = TypeVar("T")

# ----------------------------------------- Public Types & Constants
DEFAULT_W0_PER_OBS = 64
DEFAULT_ALPHA = 1.0
DEFAULT_RSS_LIMIT_MB = 512
_MAX_FRAME_BYTES = 64 << 20  # 64 MiB upper bound on IPC frame reads
_MAX_GRID_EXPONENT = 308
_MIN_GRID_EXPONENT = -4096
_POLL_INTERVAL_S = 0.02

ALLOWED_STDLIB_MODULES: frozenset[str] = frozenset(
    {
        "array",
        "bisect",
        "collections",
        "collections.abc",
        "copy",
        "decimal",
        "fractions",
        "functools",
        "heapq",
        "itertools",
        "math",
        "numbers",
        "operator",
        "random",
        "re",
        "statistics",
        "string",
        "struct",
        "typing",
    }
)

ALLOWED_NUMPY_MODULES: tuple[str, ...] = (
    "numpy",
    "numpy.linalg",
    "numpy.fft",
    "numpy.polynomial",
    "numpy.random",
)

ALLOWED_SCIPY_SUBMODULES: tuple[str, ...] = (
    "special",
    "stats",
    "signal",
    "interpolate",
    "optimize",
    "linalg",
    "integrate",
    "fft",
)

ALLOWED_SCIPY_MODULES: tuple[str, ...] = (
    "scipy",
    *(f"scipy.{sub}" for sub in ALLOWED_SCIPY_SUBMODULES),
)

# Dataset packages and internal verifier modules that must never be present in the worker.
_MUST_BE_ABSENT_MODULES: tuple[str, ...] = (
    "scipy.datasets",
    "sklearn.datasets",
    "statsmodels.datasets",
    "seaborn",
    "vega_datasets",
    "pydataset",
    "rdatasets",
    "nltk",
    "pooch",
    "seed42.challenges",
    "seed42.seal",
    "seed42.verify",
)

# Blocked stdlib/compressor/OS modules scrubbed from sys.modules before submission runs.
_SCRUBBED_SYS_MODULES: tuple[str, ...] = (
    "scipy.datasets",
    "zlib",
    "_zlib",
    "lzma",
    "_lzma",
    "bz2",
    "_bz2",
    "gzip",
    "base64",
    "binascii",
    "os",
    "posix",
    "nt",
    "subprocess",
    "socket",
    "_socket",
    "pathlib",
    "ctypes",
    "_ctypes",
    "pickle",
    "_pickle",
    "marshal",
    "importlib",
    "inspect",
    "gc",
    "time",
    "datetime",
    "secrets",
    "multiprocessing",
    "threading",
    "http",
    "urllib",
    "io",
    "_io",
    "shutil",
    "tempfile",
    "glob",
    "signal",
    "resource",
)

# Modules that allowlisted stdlib calls may touch lazily after Landlock engages.
_IMPORTED_LATE: tuple[str, ...] = (
    "contextlib",
    "copyreg",
    "unicodedata",
    "warnings",
    "weakref",
    *(
        f"encodings.{codec}"
        for codec in (
            "ascii",
            "latin_1",
            "raw_unicode_escape",
            "unicode_escape",
            "utf_16",
            "utf_16_be",
            "utf_16_le",
            "utf_32",
            "utf_32_be",
            "utf_32_le",
            "utf_8_sig",
        )
    ),
)


class RunMode(str, Enum):
    """Execution mode for a `seed42-program/2` module."""

    BATCH = "batch"
    SEQUENTIAL = "sequential"


class RoundingMode(str, Enum):
    """Supported deterministic rounding rules for grid quantization."""

    HALF_EVEN = "half_even"
    HALF_UP = "half_up"


class RunErrorKind(Enum):
    """Typed classification of sandboxed program execution failures."""

    TIMEOUT = "timeout"
    WORK_LIMIT = "work_limit"
    MEMORY_LIMIT = "memory_limit"
    CONFINEMENT = "confinement"
    RUNTIME = "runtime"
    BAD_RETURN = "bad_return"
    NONDETERMINISTIC = "nondeterministic"
    IMPORT_BLOCKED = "import_blocked"


class ProgramRunError(RuntimeError):
    """Typed error raised when executing a Python 3.13 DGP fails."""

    def __init__(self, kind: RunErrorKind, detail: str) -> None:
        self.kind = kind
        self.detail = detail
        super().__init__(f"{kind.value}: {detail}")


@dataclass(frozen=True)
class RunConfig:
    """Configuration for confined execution, resource caps, and speed prior."""

    cpu_limit_s: float | None = None
    work_limit: int | None = None
    rss_limit_mb: int = DEFAULT_RSS_LIMIT_MB
    w0_per_obs: int = DEFAULT_W0_PER_OBS
    alpha: float = DEFAULT_ALPHA
    confine: bool = True
    check_determinism: bool = False
    open_loop: bool = False


@dataclass(frozen=True)
class RunResult:
    """Verified deterministic outputs, work counts, and resource usage of one run."""

    predictions: tuple[float, ...]
    quantized_predictions: tuple[str, ...] | None
    py_steps: int
    c_work: int
    work_units: int
    speed_bits: int
    cpu_seconds: float
    confined: bool


class PrefixView(collections.abc.Sequence[T], Generic[T]):
    """O(1) immutable sequence view over `backing[:limit]`.

    Passed as `earlier` (and optionally `observed`) to sequential `predict`
    entrypoints so `if earlier:`, `len(earlier)`, `earlier[-1]`, slicing
    (`-> tuple`), iteration, and `np.asarray(earlier)` all work cleanly without
    copying `O(n^2)` prefixes or breaking truthiness.
    """

    __slots__ = ("_backing", "_limit")
    _backing: Sequence[T]
    _limit: int

    def __init__(self, backing: Sequence[T], limit: int) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise TypeError("limit must be an int")
        if limit < 0 or limit > len(backing):
            raise ValueError(f"limit {limit} out of bounds for backing length {len(backing)}")
        object.__setattr__(self, "_backing", backing)
        object.__setattr__(self, "_limit", limit)

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("PrefixView is immutable")

    def __delattr__(self, name: str) -> None:
        raise AttributeError("PrefixView is immutable")

    def __len__(self) -> int:
        return self._limit

    def __bool__(self) -> bool:
        return self._limit > 0

    @overload
    def __getitem__(self, index: int) -> T: ...

    @overload
    def __getitem__(self, index: slice) -> tuple[T, ...]: ...

    def __getitem__(self, index: int | slice) -> T | tuple[T, ...]:
        limit = self._limit
        if isinstance(index, slice):
            start, stop, step = index.indices(limit)
            if step == 1:
                return tuple(self._backing[start:stop])
            return tuple(self._backing[i] for i in range(start, stop, step))
        idx = operator.index(index)
        if idx < 0:
            idx += limit
        if idx < 0 or idx >= limit:
            raise IndexError("PrefixView index out of range")
        return self._backing[idx]

    def __iter__(self) -> Iterator[T]:
        backing = self._backing
        for i in range(self._limit):
            yield backing[i]

    def __reversed__(self) -> Iterator[T]:
        backing = self._backing
        for i in range(self._limit - 1, -1, -1):
            yield backing[i]

    def __eq__(self, other: object) -> bool:
        if isinstance(other, PrefixView):
            if self._limit != other._limit:
                return False
            return all(a == b for a, b in zip(self, other))
        return NotImplemented

    def __repr__(self) -> str:
        preview = tuple(self._backing[: min(self._limit, 8)])
        suffix = ", ..." if self._limit > 8 else ""
        inner = ", ".join(repr(x) for x in preview)
        return f"PrefixView([{inner}{suffix}], len={self._limit})"

    def __array__(self, dtype: Any = None, copy: bool | None = None) -> Any:
        np_mod = sys.modules.get("numpy")
        if np_mod is None:
            raise RuntimeError("numpy is not loaded")
        if copy is False:
            raise ValueError("PrefixView requires copying to produce an ndarray")
        return np_mod.array(self._backing[: self._limit], dtype=dtype)


def default_cpu_limit_s(n: int) -> float:
    """Default single-core CPU cap: `min(5.0, max(2.0, 0.005 * n))` seconds."""
    if n <= 0:
        raise ValueError("n must be positive")
    return min(5.0, max(2.0, 0.005 * n))


def default_work_limit(n: int) -> int:
    """Default deterministic work cap: `max(2_000_000, 4_000 * n)` work units."""
    if n <= 0:
        raise ValueError("n must be positive")
    return max(2_000_000, 4_000 * n)


def compute_speed_bits(
    work_units: int,
    n: int,
    *,
    w0: int = DEFAULT_W0_PER_OBS,
    alpha: float = DEFAULT_ALPHA,
) -> int:
    """Compute Levin Kt speed prior bits above the free-tier budget `w0 * n`.

    Formula: `ceil(alpha * max(0.0, log2(work_units / (w0 * n))))`.
    """
    if isinstance(n, bool) or not isinstance(n, int) or n <= 0:
        raise ValueError("n must be a positive integer")
    if isinstance(w0, bool) or not isinstance(w0, int) or w0 <= 0:
        raise ValueError("w0 must be a positive integer")
    if isinstance(work_units, bool) or not isinstance(work_units, int) or work_units < 0:
        raise ValueError("work_units must be a non-negative integer")
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not math.isfinite(alpha) or alpha < 0.0:
        raise ValueError("alpha must be finite and non-negative")
    if work_units == 0 or alpha == 0.0:
        return 0
    budget = w0 * n
    if work_units <= budget:
        return 0
    return math.ceil(alpha * max(0.0, math.log2(work_units / budget)))


# ----------------------------------------- Shared Numeric & Quantization Helpers
def _normalize_float_value(val: float) -> float:
    return 0.0 if val == 0.0 else val


def _quantize_decimal_simple(value: float, exponent: int, rounding: RoundingMode) -> Decimal:
    mode = ROUND_HALF_EVEN if rounding is RoundingMode.HALF_EVEN else ROUND_HALF_UP
    quantum = Decimal(1).scaleb(exponent)
    dec = Decimal.from_float(value)
    try:
        qdec = dec.quantize(quantum, rounding=mode)
    except InvalidOperation:
        with localcontext() as ctx:
            ctx.prec = max(64, abs(exponent) + 340)
            qdec = dec.quantize(quantum, rounding=mode)
    if qdec == 0:
        return Decimal(0).scaleb(exponent)
    return qdec


def _quantize_on_quantum(
    value: float,
    exponent: int,
    rounding: RoundingMode,
    quantum: tuple[int, int],
) -> Decimal:
    """Quantize a finite float onto the display grid `(exponent, q, r)` preserving `exponent`."""
    q, r = quantum
    norm = _normalize_float_value(value)
    if q == 1 and r == 0:
        return _quantize_decimal_simple(norm, exponent, rounding)
    scale = Fraction(10) ** exponent
    frac = (Fraction(norm) - Fraction(r) * scale) / (Fraction(q) * scale)
    quo, rem = divmod(frac.numerator, frac.denominator)
    twice_rem = 2 * rem
    if twice_rem < frac.denominator:
        step = quo
    elif twice_rem > frac.denominator:
        step = quo + 1
    elif rounding is RoundingMode.HALF_EVEN:
        step = quo if quo % 2 == 0 else quo + 1
    else:
        # HALF_UP: ties away from zero, matching decimal.ROUND_HALF_UP.
        step = quo + 1 if frac.numerator >= 0 else quo
    scaled_int = step * q + r
    digits = len(str(abs(scaled_int)))
    with localcontext() as ctx:
        ctx.prec = max(64, digits + abs(exponent) + 16)
        return Decimal(scaled_int).scaleb(exponent)


def _parse_mode(mode: RunMode | str) -> RunMode:
    if isinstance(mode, RunMode):
        return mode
    if isinstance(mode, str):
        try:
            return RunMode(mode)
        except ValueError as exc:
            raise ValueError(f"unsupported mode {mode!r}; expected 'batch' or 'sequential'") from exc
    raise ValueError(f"unsupported mode type {type(mode).__name__}")


def _parse_rounding(rounding: RoundingMode | Enum | str) -> RoundingMode:
    if isinstance(rounding, RoundingMode):
        return rounding
    raw = rounding.value if isinstance(rounding, Enum) else rounding
    if isinstance(raw, str):
        try:
            return RoundingMode(raw)
        except ValueError as exc:
            raise ValueError(
                f"unsupported rounding rule {raw!r}; expected 'half_even' or 'half_up'"
            ) from exc
    raise ValueError(f"unsupported rounding rule type {type(rounding).__name__}")


def _validate_quantum(quantum: tuple[int, int]) -> tuple[int, int]:
    if not isinstance(quantum, tuple) or len(quantum) != 2:
        raise ValueError("quantum must be a (q, r) 2-tuple")
    q, r = quantum
    if isinstance(q, bool) or not isinstance(q, int) or q < 1:
        raise ValueError("quantum q must be an integer >= 1")
    if isinstance(r, bool) or not isinstance(r, int) or not (0 <= r < q):
        raise ValueError("quantum r must satisfy 0 <= r < q")
    return (q, r)


# ----------------------------------------- Framing IPC Helpers
def _write_frame(stream: BinaryIO, payload: Mapping[str, Any]) -> None:
    raw = json.dumps(payload, allow_nan=False, separators=(",", ":")).encode("utf-8")
    stream.write(struct.pack(">Q", len(raw)))
    stream.write(raw)
    stream.flush()


def _read_exact_blocking(stream: BinaryIO, size: int) -> bytes:
    chunks = bytearray()
    while len(chunks) < size:
        piece = stream.read(size - len(chunks))
        if not piece:
            raise EOFError("unexpected EOF on worker pipe")
        chunks.extend(piece)
    return bytes(chunks)


def _read_frame_blocking(stream: BinaryIO, max_bytes: int = _MAX_FRAME_BYTES) -> dict[str, Any]:
    header = _read_exact_blocking(stream, 8)
    (length,) = struct.unpack(">Q", header)
    if length > max_bytes:
        raise ValueError(f"IPC frame too large: {length} bytes")
    raw = _read_exact_blocking(stream, length)
    obj = json.loads(raw.decode("utf-8"))
    if not isinstance(obj, dict):
        raise ValueError("IPC frame payload must be a JSON object")
    return obj


# ----------------------------------------- Worker Runtime (Executed Inside Child)
class _WorkLimitExceeded(BaseException):
    """Raised deterministically by `sys.monitoring` / C-work proxies when `W_max` is exceeded."""


class _ConfinementViolation(BaseException):
    """Raised when submission code attempts prohibited frame/runtime introspection."""


class _BlockedImportError(ImportError):
    """Raised when submission code attempts to import a disallowed module."""


class _BadReturnError(ValueError):
    """Raised when a submission entrypoint returns a non-conforming value."""


# Frame and traceback attributes blocked unconditionally (no math code uses these).
_BLOCKED_FRAME_ATTRS: frozenset[str] = frozenset(
    {
        "tb_frame",
        "tb_next",
        "f_back",
        "f_locals",
        "f_globals",
        "f_builtins",
        "f_code",
        "f_trace",
        "gi_frame",
        "gi_code",
        "cr_frame",
        "cr_code",
        "ag_frame",
        "ag_code",
        "__traceback__",
        "__getattribute__",
    }
)

# Function/class introspection attributes blocked in submission code and attrgetter.
_BLOCKED_SUBMISSION_ATTRS: frozenset[str] = frozenset(
    {
        "__subclasses__",
        "__closure__",
        "__globals__",
        "__builtins__",
        "__code__",
        "__loader__",
        "__spec__",
    }
)

_ALL_BLOCKED_INTROSPECTION_ATTRS: frozenset[str] = (
    _BLOCKED_FRAME_ATTRS | _BLOCKED_SUBMISSION_ATTRS
)
_SUBMISSION_FILENAMES: frozenset[str] = frozenset({"<seed42_submission>", "<eval>", "<exec>"})


class _SubmissionLoader(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """In-memory loader that exposes only the erased submission module."""

    def __init__(self, module_name: str, source: str) -> None:
        self._module_name = module_name
        self._source = source

    def find_spec(
        self,
        fullname: str,
        path: Any = None,
        target: Any = None,
    ) -> importlib.machinery.ModuleSpec | None:
        if fullname != self._module_name:
            return None
        return importlib.util.spec_from_loader(fullname, self, is_package=False)

    def exec_module(self, module: types.ModuleType) -> None:
        exec(compile(self._source, f"<{self._module_name}>", "exec"), module.__dict__)


class _WorkTracker:
    """Read-only interface to closure-private deterministic `py_steps` and `c_work` counters."""

    __slots__ = (
        "_get_state",
        "_add_c_work",
        "_check_projected",
        "_on_py_start",
        "_on_jump",
        "_on_call",
        "_work_limit",
    )
    _get_state: Callable[[], tuple[int, int, bool]]
    _add_c_work: Callable[[int], None]
    _check_projected: Callable[[int], None]
    _on_py_start: Callable[[Any, int], None]
    _on_jump: Callable[[Any, int, int], None]
    _on_call: Callable[[Any, int, Any, Any], None]
    _work_limit: int

    def __init__(self, work_limit: int, np_ndarray: type[Any] | None = None) -> None:
        py_steps = 0
        c_work = 0
        limit_exceeded = False
        nd = np_ndarray
        ceil = math.ceil
        log2 = math.log2

        def _get_state() -> tuple[int, int, bool]:
            return py_steps, c_work, limit_exceeded

        def _add_c_work(units: int) -> None:
            nonlocal c_work, limit_exceeded
            if units > 0:
                c_work += units
            if py_steps + c_work > work_limit:
                limit_exceeded = True
                raise _WorkLimitExceeded()

        def _check_projected(units: int) -> None:
            nonlocal c_work, limit_exceeded
            if units > 0 and py_steps + c_work + units > work_limit:
                c_work += units
                limit_exceeded = True
                raise _WorkLimitExceeded()

        def _on_py_start(_code: Any, _offset: int) -> None:
            nonlocal py_steps, limit_exceeded
            py_steps += 1
            if py_steps + c_work > work_limit:
                limit_exceeded = True
                raise _WorkLimitExceeded()

        def _on_jump(_code: Any, _offset: int, _dest: int) -> None:
            nonlocal py_steps, limit_exceeded
            py_steps += 1
            if py_steps + c_work > work_limit:
                limit_exceeded = True
                raise _WorkLimitExceeded()

        def _on_call(_code: Any, _offset: int, callable_obj: Any, arg0: Any) -> None:
            nonlocal py_steps, c_work, limit_exceeded
            py_steps += 1
            if nd is not None and type(arg0) is nd:
                size = int(arg0.size)
                if size > 0:
                    name = getattr(callable_obj, "__name__", "")
                    if name in ("sort", "argsort"):
                        c_work += size * ceil(log2(size + 1))
                    elif name in (
                        "sum", "mean", "std", "var", "min", "max", "prod", "cumsum", "cumprod",
                        "argmin", "argmax", "any", "all", "copy", "astype", "clip", "round",
                        "dot", "tolist", "fill", "ptp",
                    ):
                        c_work += size
            if py_steps + c_work > work_limit:
                limit_exceeded = True
                raise _WorkLimitExceeded()

        object.__setattr__(self, "_get_state", _get_state)
        object.__setattr__(self, "_add_c_work", _add_c_work)
        object.__setattr__(self, "_check_projected", _check_projected)
        object.__setattr__(self, "_on_py_start", _on_py_start)
        object.__setattr__(self, "_on_jump", _on_jump)
        object.__setattr__(self, "_on_call", _on_call)
        object.__setattr__(self, "_work_limit", work_limit)

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("WorkTracker is read-only")

    def __delattr__(self, name: str) -> None:
        raise AttributeError("WorkTracker is read-only")

    @property
    def work_limit(self) -> int:
        return self._work_limit

    @property
    def py_steps(self) -> int:
        return self._get_state()[0]

    @property
    def c_work(self) -> int:
        return self._get_state()[1]

    @property
    def limit_exceeded(self) -> bool:
        return self._get_state()[2]

    @property
    def total(self) -> int:
        steps, cw, _ = self._get_state()
        return steps + cw

    def add_c_work(self, units: int) -> None:
        self._add_c_work(units)

    def check_projected(self, units: int) -> None:
        """Fail fast before running a large C/PRNG call that exceeds `work_limit`."""
        self._check_projected(units)

    @property
    def on_py_start(self) -> Callable[[Any, int], None]:
        return self._on_py_start

    @property
    def on_jump(self) -> Callable[[Any, int, int], None]:
        return self._on_jump

    @property
    def on_call(self) -> Callable[[Any, int, Any, Any], None]:
        return self._on_call


def _array_size(obj: Any) -> int:
    if hasattr(obj, "size") and isinstance(getattr(obj, "size"), int):
        return max(0, int(obj.size))
    if isinstance(obj, (list, tuple, PrefixView, range)):
        return len(obj)
    return 0


def _array_shape(obj: Any) -> tuple[int, ...] | None:
    shape = getattr(obj, "shape", None)
    if isinstance(shape, tuple) and all(isinstance(d, int) for d in shape):
        return shape
    return None


def _estimate_c_call_work(
    module_name: str,
    func_name: str,
    args: tuple[Any, ...],
    kwargs: Mapping[str, Any],
    result: Any,
) -> int:
    """Thin deterministic FLOP/element work estimate for NumPy/SciPy C calls."""
    out_size = _array_size(result)
    max_in = max((_array_size(a) for a in args), default=0)
    if kwargs:
        kw_max = max((_array_size(v) for v in kwargs.values()), default=0)
        if kw_max > max_in:
            max_in = kw_max

    if module_name.endswith(".fft") or func_name in (
        "fft", "ifft", "rfft", "irfft", "fft2", "ifft2", "fftn", "ifftn", "sort", "argsort",
    ):
        n = max(out_size, max_in, 1)
        return n * math.ceil(math.log2(n + 1))

    if func_name in ("matmul", "dot", "vdot", "inner", "outer", "tensordot", "einsum"):
        if len(args) >= 2:
            s0 = _array_shape(args[0])
            s1 = _array_shape(args[1])
            if s0 is not None and s1 is not None:
                if len(s0) == 2 and len(s1) == 2:
                    return max(1, s0[0] * s0[1] * s1[1])
                if len(s0) == 2 and len(s1) == 1:
                    return max(1, s0[0] * s0[1])
                if len(s0) == 1 and len(s1) == 2:
                    return max(1, s0[0] * s1[1])
                if len(s0) == 1 and len(s1) == 1:
                    return max(1, s0[0])
        return max(1, out_size, max_in)

    if module_name.endswith(".linalg") or func_name in (
        "solve", "lstsq", "svd", "cholesky", "inv", "pinv", "eig", "eigh", "eigvals",
        "eigvalsh", "qr", "det", "slogdet", "matrix_rank", "lu",
    ):
        if args:
            s0 = _array_shape(args[0])
            if s0 is not None and len(s0) >= 2:
                m, k = s0[-2], s0[-1]
                batch = math.prod(s0[:-2]) if len(s0) > 2 else 1
                return max(1, batch * m * k * min(m, k))
        return max(1, out_size, max_in)

    if module_name.startswith(("scipy.optimize", "scipy.integrate")):
        return 100 + max(out_size, max_in)

    if func_name in ("convolve", "correlate") and len(args) >= 2:
        n0, n1 = _array_size(args[0]), _array_size(args[1])
        if n0 > 0 and n1 > 0:
            return n0 * n1

    return max(1, out_size, max_in)


class _SafeModuleProxy:
    """Read-only proxy exposing non-leaking attributes of an allowlisted stdlib module."""

    __slots__ = ("_name", "_attrs")

    def __init__(self, name: str, attrs: dict[str, Any]) -> None:
        object.__setattr__(self, "_name", name)
        object.__setattr__(self, "_attrs", attrs)

    def __getattr__(self, item: str) -> Any:
        attrs = object.__getattribute__(self, "_attrs")
        if item in attrs:
            return attrs[item]
        raise AttributeError(f"module '{object.__getattribute__(self, '_name')}' has no attribute '{item}'")

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("allowed runtime modules are read-only")

    def __delattr__(self, name: str) -> None:
        raise AttributeError("allowed runtime modules are read-only")

    def __dir__(self) -> list[str]:
        return sorted(object.__getattribute__(self, "_attrs"))

    def __repr__(self) -> str:
        return f"<module '{object.__getattribute__(self, '_name')}' (seed42 sandbox)>"


def _build_safe_stdlib_proxy(
    mod_name: str,
    mod: types.ModuleType,
    allowed_names: frozenset[str],
) -> _SafeModuleProxy:
    attrs: dict[str, Any] = {"__name__": mod_name}
    blocked_attrs = frozenset({"SystemRandom"}) if mod_name == "random" else frozenset()
    for key, val in vars(mod).items():
        if key in ("__builtins__", "__loader__", "__spec__", "__file__", "__cached__", "__path__"):
            continue
        if key in blocked_attrs:
            continue
        if isinstance(val, types.ModuleType) and val.__name__ not in allowed_names:
            continue
        attrs[key] = val
    raw_all = attrs.get("__all__")
    if isinstance(raw_all, (list, tuple)):
        attrs["__all__"] = tuple(k for k in raw_all if isinstance(k, str) and k in attrs)
    else:
        attrs["__all__"] = tuple(k for k in attrs if not k.startswith("_"))
    return _SafeModuleProxy(mod_name, attrs)


class _CostedRngProxy:
    """Thin work-accounting wrapper for NumPy `Generator` / `RandomState`."""

    __slots__ = ("_rng", "_tracker")

    _DOUBLE_WORD_METHODS = frozenset(
        {"normal", "standard_normal", "randn", "gamma", "standard_gamma", "beta", "lognormal"}
    )

    def __init__(self, rng: Any, tracker: _WorkTracker) -> None:
        object.__setattr__(self, "_rng", rng)
        object.__setattr__(self, "_tracker", tracker)

    def __getattr__(self, item: str) -> Any:
        if item.startswith("_"):
            raise AttributeError(item)
        rng = object.__getattribute__(self, "_rng")
        tracker = object.__getattribute__(self, "_tracker")
        attr = getattr(rng, item)
        if not callable(attr):
            return attr
        multiplier = 2 if item in self._DOUBLE_WORD_METHODS else 1

        def _wrapped(*args: Any, **kwargs: Any) -> Any:
            result = attr(*args, **kwargs)
            count = max(1, _array_size(result))
            tracker.add_c_work(multiplier * count)
            return result

        return _wrapped


class _CostedCallable:
    """Work-billed proxy preserving attributes/methods on NumPy ufuncs and SciPy objects."""

    __slots__ = ("_mod_name", "_name", "_target", "_tracker")

    def __init__(self, mod_name: str, name: str, target: Any, tracker: _WorkTracker) -> None:
        object.__setattr__(self, "_mod_name", mod_name)
        object.__setattr__(self, "_name", name)
        object.__setattr__(self, "_target", target)
        object.__setattr__(self, "_tracker", tracker)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        target = object.__getattribute__(self, "_target")
        tracker = object.__getattribute__(self, "_tracker")
        mod_name = object.__getattribute__(self, "_mod_name")
        name = object.__getattribute__(self, "_name")
        result = target(*args, **kwargs)
        tracker.add_c_work(_estimate_c_call_work(mod_name, name, args, kwargs, result))
        # Preserve work accounting on frozen SciPy distributions returned by e.g. stats.norm(0, 1).
        if mod_name == "scipy.stats" and hasattr(result, "rvs") and hasattr(result, "cdf"):
            return _CostedCallable(mod_name, f"{name}()", result, tracker)
        return result

    def __getattr__(self, item: str) -> Any:
        if item in ("__name__", "__qualname__"):
            return getattr(object.__getattribute__(self, "_target"), item, object.__getattribute__(self, "_name"))
        if item.startswith("_"):
            raise AttributeError(item)
        target = object.__getattribute__(self, "_target")
        tracker = object.__getattribute__(self, "_tracker")
        mod_name = object.__getattribute__(self, "_mod_name")
        name = object.__getattribute__(self, "_name")
        attr = getattr(target, item)
        if isinstance(attr, types.ModuleType):
            raise AttributeError(item)
        if callable(attr) and not isinstance(attr, type):
            return _CostedCallable(mod_name, f"{name}.{item}", attr, tracker)
        return attr

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("allowed runtime callables are read-only")

    def __delattr__(self, name: str) -> None:
        raise AttributeError("allowed runtime callables are read-only")

    def __repr__(self) -> str:
        return repr(object.__getattribute__(self, "_target"))


def _build_costed_module(
    mod_name: str,
    mod: types.ModuleType,
    tracker: _WorkTracker,
    *,
    submodules: Mapping[str, Any] | None = None,
    allowed_submodules: frozenset[str] | None = None,
) -> _SafeModuleProxy:
    attrs: dict[str, Any] = {"__name__": mod_name}
    sub_map = dict(submodules or {})
    for key, val in vars(mod).items():
        if key.startswith("__") and key != "__version__":
            continue
        if key in sub_map:
            attrs[key] = sub_map[key]
            continue
        if isinstance(val, types.ModuleType):
            if allowed_submodules is not None and key in allowed_submodules and key in sub_map:
                attrs[key] = sub_map[key]
            continue
        if mod_name == "numpy.random" and key in ("default_rng", "RandomState"):
            def _make_rng_factory(fn: Callable[..., Any]) -> Callable[..., Any]:
                def _factory(*args: Any, **kwargs: Any) -> Any:
                    tracker.add_c_work(1)
                    return _CostedRngProxy(fn(*args, **kwargs), tracker)
                return _factory
            attrs[key] = _make_rng_factory(val)
            continue
        if callable(val) and not isinstance(val, type):
            attrs[key] = _CostedCallable(mod_name, key, val, tracker)
        else:
            attrs[key] = val
    for sub_key, sub_val in sub_map.items():
        attrs[sub_key] = sub_val
    attrs["__all__"] = tuple(k for k in attrs if not k.startswith("_"))
    return _SafeModuleProxy(mod_name, attrs)


def _build_costed_r_rng_proxy(
    r_rng_mod: types.ModuleType,
    tracker: _WorkTracker,
    rng_registry: list[Any],
) -> _SafeModuleProxy:
    """Expose `seed42.r_rng` as `seed42_r`, billing `RRng.words_consumed` deltas 1:1."""
    base_cls = getattr(r_rng_mod, "RRng")

    class _CostedRRng:
        __slots__ = ("_inner", "_billed")

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            skip_words = kwargs.get("skip_words", 0)
            if isinstance(skip_words, int) and not isinstance(skip_words, bool) and skip_words > 0:
                tracker.check_projected(skip_words)
            inner = base_cls(*args, **kwargs)
            object.__setattr__(self, "_inner", inner)
            object.__setattr__(self, "_billed", 0)
            rng_registry.append(self)
            self._sync()

        def _sync(self) -> None:
            inner = object.__getattribute__(self, "_inner")
            billed = object.__getattribute__(self, "_billed")
            current = int(inner.words_consumed)
            delta = current - billed
            if delta > 0:
                object.__setattr__(self, "_billed", current)
                tracker.add_c_work(delta)

        @property
        def words_consumed(self) -> int:
            return int(object.__getattribute__(self, "_inner").words_consumed)

        def skip(self, words: int) -> None:
            if isinstance(words, int) and not isinstance(words, bool) and words > 0:
                tracker.check_projected(words)
            object.__getattribute__(self, "_inner").skip(words)
            self._sync()

        def __getattr__(self, item: str) -> Any:
            if item.startswith("_"):
                raise AttributeError(item)
            inner = object.__getattribute__(self, "_inner")
            attr = getattr(inner, item)
            if not callable(attr):
                return attr

            def _wrapped(*args: Any, **kwargs: Any) -> Any:
                result = attr(*args, **kwargs)
                self._sync()
                return result

            return _wrapped

    exports = tuple(getattr(r_rng_mod, "ALLOWED_EXPORTS", ()))
    if not exports:
        exports = ("RRng", "RStream", "NormalKind", "SampleKind", "r_round_even", "r_round_half_up")
    attrs: dict[str, Any] = {"__name__": "seed42_r", "ALLOWED_EXPORTS": exports}
    for name in exports:
        if name in ("RRng", "RStream"):
            attrs[name] = _CostedRRng
        elif hasattr(r_rng_mod, name):
            attrs[name] = getattr(r_rng_mod, name)
    return _SafeModuleProxy("seed42_r", attrs)


def _make_restricted_import(
    allowed_modules: Mapping[str, Any],
    orig_import: Callable[..., Any],
    getframe: Callable[[int], types.FrameType],
    sys_modules: Mapping[str, types.ModuleType],
) -> Callable[..., Any]:
    """Strict submission `__import__` allowing only pre-loaded allowlisted modules."""
    blocked_prefixes = (
        "scipy.datasets",
        "scipy.io",
        "numpy.ctypeslib",
        "numpy.testing",
        "numpy.f2py",
        "seed42",
    )

    def _is_internal_safe_module(mod_name: str) -> bool:
        if mod_name not in sys_modules:
            return False
        if mod_name in _MUST_BE_ABSENT_MODULES or mod_name in _SCRUBBED_SYS_MODULES:
            return False
        if mod_name.startswith(blocked_prefixes):
            return False
        return True

    def _restricted_import(
        name: str,
        globals_: Any = None,
        locals_: Any = None,
        fromlist: Sequence[str] | None = None,
        level: int = 0,
    ) -> Any:
        # Allow internal lazy imports from already-preloaded trusted library frames
        # (and C-API PyImport_Import calls like NumPy's `ndarray.sum()` -> `numpy._core._methods`),
        # strictly restricted to safe modules already resident in sys.modules.
        caller_file = ""
        try:
            caller_file = getframe(1).f_code.co_filename
        except ValueError:
            caller_file = ""

        if caller_file and caller_file not in _SUBMISSION_FILENAMES:
            if level != 0 or _is_internal_safe_module(name):
                return orig_import(name, globals_, locals_, fromlist or (), level)
        elif (
            level == 0
            and globals_ is None
            and locals_ is None
            and fromlist == ["__doc__"]
            and name.startswith(("numpy._", "scipy._"))
            and _is_internal_safe_module(name)
        ):
            return orig_import(name, globals_, locals_, fromlist, level)

        if level != 0:
            raise _BlockedImportError("relative imports are not allowed")
        if name not in allowed_modules:
            raise _BlockedImportError(f"import of '{name}' is not allowed")
        target = allowed_modules[name]
        if fromlist:
            for item in fromlist:
                if item == "*":
                    continue
                sub_full = f"{name}.{item}"
                if name == "scipy" and sub_full not in allowed_modules:
                    raise _BlockedImportError(f"import of '{sub_full}' is not allowed")
                if sub_full in _MUST_BE_ABSENT_MODULES or sub_full in _SCRUBBED_SYS_MODULES:
                    raise _BlockedImportError(f"import of '{sub_full}' is not allowed")
                if not hasattr(target, item):
                    raise _BlockedImportError(f"cannot import '{item}' from '{name}'")
                attr = getattr(target, item)
                if isinstance(attr, types.ModuleType) and attr.__name__ not in allowed_modules:
                    raise _BlockedImportError(f"import of '{attr.__name__}' is not allowed")
            return target
        root_name = name.partition(".")[0]
        return allowed_modules[root_name]

    return _restricted_import


def _collect_code_objects(code: types.CodeType) -> list[types.CodeType]:
    found: list[types.CodeType] = [code]
    stack: list[types.CodeType] = [code]
    while stack:
        current = stack.pop()
        for const in current.co_consts:
            if isinstance(const, types.CodeType):
                found.append(const)
                stack.append(const)
    return found


def _coerce_finite_scalar(raw: Any, where: str, np_bool: type[Any] | None = None) -> float:
    if type(raw) is float:
        if not math.isfinite(raw):
            raise _BadReturnError(f"{where}: non-finite float")
        return 0.0 if raw == 0.0 else raw
    if type(raw) is int:
        try:
            val = float(raw)
        except OverflowError as exc:
            raise _BadReturnError(f"{where}: integer overflow converting to float") from exc
        if not math.isfinite(val):
            raise _BadReturnError(f"{where}: non-finite value")
        return 0.0 if val == 0.0 else val
    if isinstance(raw, bool) or (np_bool is not None and isinstance(raw, np_bool)):
        raise _BadReturnError(f"{where}: boolean is not a valid real scalar")
    if isinstance(raw, complex):
        raise _BadReturnError(f"{where}: complex number is not a valid real scalar")
    if isinstance(raw, Decimal):
        if not raw.is_finite():
            raise _BadReturnError(f"{where}: non-finite Decimal")
        try:
            val = float(raw)
        except (OverflowError, ValueError) as exc:
            raise _BadReturnError(f"{where}: Decimal overflow converting to float") from exc
        if not math.isfinite(val):
            raise _BadReturnError(f"{where}: non-finite scalar")
        return 0.0 if val == 0.0 else val
    if isinstance(raw, numbers.Real):
        try:
            val = float(raw)
        except (OverflowError, TypeError, ValueError) as exc:
            raise _BadReturnError(f"{where}: cannot convert to float") from exc
        if type(val) is not float or not math.isfinite(val):
            raise _BadReturnError(f"{where}: non-finite scalar")
        return 0.0 if val == 0.0 else val
    raise _BadReturnError(f"{where}: expected finite real scalar, got {type(raw).__name__}")


def _flatten_nested_sequence(
    seq: Any,
    shape: tuple[int, ...],
    np_bool: type[Any] | None,
    out: list[float],
) -> None:
    if not isinstance(seq, collections.abc.Sequence) or isinstance(seq, (str, bytes, bytearray)):
        raise _BadReturnError(f"expected sequence for shape {shape}, got {type(seq).__name__}")
    dim = shape[0]
    if len(seq) != dim:
        raise _BadReturnError(f"expected length {dim}, got {len(seq)}")
    if len(shape) == 1:
        for i, item in enumerate(seq):
            out.append(_coerce_finite_scalar(item, f"element {i}", np_bool))
    else:
        rest = shape[1:]
        for item in seq:
            _flatten_nested_sequence(item, rest, np_bool, out)


def _coerce_batch_result(
    raw: Any,
    n: int,
    shape: tuple[int, ...],
    np_ndarray: type[Any] | None,
    np_bool: type[Any] | None,
) -> list[float]:
    if np_ndarray is not None and isinstance(raw, np_ndarray):
        if raw.dtype.kind not in ("i", "u", "f"):
            raise _BadReturnError(f"ndarray dtype {raw.dtype} is not a real numeric dtype")
        if raw.ndim == 1:
            if raw.shape != (n,):
                raise _BadReturnError(f"expected 1D ndarray of shape ({n},), got {raw.shape}")
        elif raw.shape != shape:
            raise _BadReturnError(f"expected ndarray of shape {shape} or ({n},), got {raw.shape}")
        flat = raw.reshape(-1).tolist()
        return [_coerce_finite_scalar(v, f"predictions[{i}]", np_bool) for i, v in enumerate(flat)]

    if isinstance(raw, (str, bytes, bytearray)) or not isinstance(raw, collections.abc.Sequence):
        raise _BadReturnError(f"batch generate must return a sequence or ndarray, got {type(raw).__name__}")

    if len(raw) == n and (len(shape) == 1 or (n > 0 and not isinstance(raw[0], collections.abc.Sequence))):
        return [_coerce_finite_scalar(v, f"predictions[{i}]", np_bool) for i, v in enumerate(raw)]

    if len(shape) > 1:
        out: list[float] = []
        _flatten_nested_sequence(raw, shape, np_bool, out)
        if len(out) != n:
            raise _BadReturnError(f"flattened length {len(out)} does not match n={n}")
        return out

    raise _BadReturnError(f"expected {n} values, got {len(raw)}")


_CONFINEMENT_ERROR_CLS = confinement.ConfinementError


def _safe_error_detail(exc: BaseException) -> str:
    if isinstance(
        exc,
        (_BlockedImportError, _BadReturnError, _ConfinementViolation, _CONFINEMENT_ERROR_CLS),
    ):
        return str(exc)[:500]
    if type(exc).__module__ == "builtins":
        return f"{type(exc).__name__}: {str(exc)[:400]}"
    return type(exc).__name__


def _worker_main(reader: BinaryIO, writer: BinaryIO, init: Mapping[str, Any]) -> None:
    """Entrypoint inside the fresh `-S -s -B` worker child process."""
    # Capture references needed after scrubbing sys.modules.
    os_exit = os._exit
    getrusage = resource.getrusage
    rusage_self = resource.RUSAGE_SELF
    is_linux = platform.system() == "Linux"
    monitoring = getattr(sys, "monitoring", None)
    sys_modules = sys.modules
    sys_meta_path = sys.meta_path

    if monitoring is None:
        _write_frame(
            writer,
            {
                "ok": False,
                "error_kind": RunErrorKind.CONFINEMENT.value,
                "detail": "CPython 3.12+ sys.monitoring is required",
            },
        )
        os_exit(0)

    loaded_stdlib: dict[str, types.ModuleType] = {}
    loaded_numpy: dict[str, types.ModuleType] = {}
    loaded_scipy: dict[str, types.ModuleType] = {}
    r_rng_mod: types.ModuleType | None = None

    try:
        extra_paths = init.get("extra_paths") or []
        for p in extra_paths:
            if isinstance(p, str) and p not in sys.path:
                sys.path.append(p)

        # Pre-import pure-computation stdlib modules and late codecs.
        for mod_name in sorted(ALLOWED_STDLIB_MODULES):
            loaded_stdlib[mod_name] = importlib.import_module(mod_name)
        for late_name in _IMPORTED_LATE:
            with contextlib.suppress(ImportError):
                importlib.import_module(late_name)

        # Dynamically pre-import optional numpy/scipy before confinement.
        try:
            np_mod = importlib.import_module("numpy")
            loaded_numpy["numpy"] = np_mod
            for sub in ALLOWED_NUMPY_MODULES[1:]:
                loaded_numpy[sub] = importlib.import_module(sub)
            # Warm up single-threaded OpenBLAS before Landlock & RLIMIT_NPROC engage.
            np_mod.dot(np_mod.ones(2, dtype=np_mod.float64), np_mod.ones(2, dtype=np_mod.float64))
        except ImportError:
            loaded_numpy.clear()

        if loaded_numpy:
            try:
                scipy_mod = importlib.import_module("scipy")
                loaded_scipy["scipy"] = scipy_mod
                for sub in ALLOWED_SCIPY_SUBMODULES:
                    full = f"scipy.{sub}"
                    loaded_scipy[full] = importlib.import_module(full)
                # Warm up scipy.integrate.quad lazy callback wrapper before scrubbing ctypes.
                with contextlib.suppress(Exception):
                    loaded_scipy["scipy.integrate"].quad(lambda x: 1.0, 0.0, 1.0)
            except ImportError:
                loaded_scipy.clear()

        # Dynamically load seed42.r_rng in memory when supplied by parent.
        r_rng_sources = init.get("r_rng_sources")
        if isinstance(r_rng_sources, Mapping):
            pkg = sys_modules.get("seed42")
            if pkg is None:
                pkg = types.ModuleType("seed42")
                pkg.__path__ = []
                sys_modules["seed42"] = pkg
            if "generators" in r_rng_sources:
                gen_mod = types.ModuleType("seed42.generators")
                gen_mod.__package__ = "seed42"
                sys_modules["seed42.generators"] = gen_mod
                setattr(pkg, "generators", gen_mod)
                exec(compile(r_rng_sources["generators"], "<seed42.generators>", "exec"), gen_mod.__dict__)
            if "r_rng" in r_rng_sources:
                rr_mod = types.ModuleType("seed42.r_rng")
                rr_mod.__package__ = "seed42"
                sys_modules["seed42.r_rng"] = rr_mod
                setattr(pkg, "r_rng", rr_mod)
                exec(compile(r_rng_sources["r_rng"], "<seed42.r_rng>", "exec"), rr_mod.__dict__)
                r_rng_mod = rr_mod

        # Verify blocked dataset / verifier modules are absent from sys.modules.
        for absent in _MUST_BE_ABSENT_MODULES:
            if absent in sys_modules:
                raise confinement.ConfinementError(f"blocked module '{absent}' is present in worker")

        # Apply OS confinement BEFORE clearing sys.path (confinement imports ctypes/_socket)
        # and BEFORE receiving a single byte of submission source.
        confine_flag = bool(init.get("confine", True))
        cpu_seconds = max(1, int(math.ceil(float(init.get("cpu_limit_s", 2.0)))))
        memory_bytes = int(init.get("memory_bytes", confinement.DEFAULT_MEMORY_BYTES))
        if confine_flag:
            confinement.confine_worker(
                cpu_seconds=cpu_seconds,
                memory_bytes=memory_bytes,
                file_bytes=0,
            )
        else:
            confinement.limit(
                cpu_seconds=cpu_seconds,
                memory_bytes=memory_bytes,
                file_bytes=0,
                no_new_fds=False,
            )

        # Clear import search paths after confinement has loaded ctypes/_socket.
        sys.path[:] = []

        # Scrub blocked modules from sys.modules (keeping only safe references in locals).
        for bad in _SCRUBBED_SYS_MODULES:
            sys_modules.pop(bad, None)
        for key in list(sys_modules):
            if key == "seed42" or key.startswith("seed42.") or key == "scipy.datasets" or key.startswith("scipy.datasets."):
                sys_modules.pop(key, None)

        # Post-scrub verification of key blocked modules.
        for check_absent in (
            "scipy.datasets", "zlib", "lzma", "bz2", "gzip", "base64", "binascii", "os",
        ):
            if check_absent in sys_modules:
                raise confinement.ConfinementError(
                    f"blocked module '{check_absent}' remained in sys.modules after scrub"
                )

        _write_frame(writer, {"ok": True, "confined": confine_flag})
    except Exception as exc:  # noqa: BLE001
        _write_frame(
            writer,
            {
                "ok": False,
                "error_kind": RunErrorKind.CONFINEMENT.value,
                "detail": _safe_error_detail(exc),
            },
        )
        os_exit(0)

    # Phase 2: read submission request. Keep reader open only in streaming sequential mode.
    try:
        req = _read_frame_blocking(reader)
    except Exception as exc:  # noqa: BLE001
        _write_frame(
            writer,
            {
                "ok": False,
                "error_kind": RunErrorKind.RUNTIME.value,
                "detail": f"failed to read task payload: {_safe_error_detail(exc)}",
            },
        )
        os_exit(0)

    source: str = req["source"]
    mode = _parse_mode(req["mode"])
    entrypoint_name: str = req["entrypoint_name"]
    arity: int = int(req["arity"])
    n: int = int(req["n"])
    shape: tuple[int, ...] = tuple(int(d) for d in req["shape"])
    open_loop: bool = bool(req["open_loop"])
    stream_steps: bool = bool(req.get("stream_steps", False))
    reply_token: str = str(req["reply_token"])
    exponents: list[int] | None = req.get("exponents")
    rounding = _parse_rounding(req["rounding"])
    quantum = (int(req["quantum"][0]), int(req["quantum"][1]))
    work_limit = int(req["work_limit"])

    if not stream_steps:
        with contextlib.suppress(OSError):
            reader.close()

    # Bind self-contained IPC closures in a separate frame so writer/reader/token
    # never sit in f_locals and never look up scrubbed module globals.
    def _make_ipc(
        r_stream: BinaryIO,
        w_stream: BinaryIO,
        tok: str,
    ) -> tuple[
        Callable[[dict[str, Any]], None],
        Callable[[], dict[str, Any]],
        Callable[[], None],
        Callable[[], None],
    ]:
        pack = struct.pack
        unpack = struct.unpack
        dumps = json.dumps
        loads = json.loads
        max_bytes = _MAX_FRAME_BYTES

        def _send(payload: dict[str, Any]) -> None:
            payload["token"] = tok
            raw = dumps(payload, allow_nan=False, separators=(",", ":")).encode("utf-8")
            w_stream.write(pack(">Q", len(raw)))
            w_stream.write(raw)
            w_stream.flush()

        def _read_exact(size: int) -> bytes:
            buf = bytearray()
            while len(buf) < size:
                piece = r_stream.read(size - len(buf))
                if not piece:
                    raise EOFError("unexpected EOF on worker pipe")
                buf.extend(piece)
            return bytes(buf)

        def _recv() -> dict[str, Any]:
            (length,) = unpack(">Q", _read_exact(8))
            if length > max_bytes:
                raise ValueError(f"IPC frame too large: {length} bytes")
            obj = loads(_read_exact(length).decode("utf-8"))
            if not isinstance(obj, dict):
                raise ValueError("IPC frame payload must be a JSON object")
            return obj

        def _close_r() -> None:
            with contextlib.suppress(OSError):
                r_stream.close()

        def _close_all() -> None:
            with contextlib.suppress(OSError):
                r_stream.close()
            with contextlib.suppress(OSError):
                w_stream.close()

        return _send, _recv, _close_r, _close_all

    _send_reply, _recv_step_feedback, _close_reader, _close_ipc = _make_ipc(
        reader, writer, reply_token
    )
    del req, reply_token, writer, reader
    frame_type = types.FrameType
    traceback_type = types.TracebackType
    code_type = types.CodeType
    violation_detail: list[str] = []

    def _raise_violation(msg: str) -> None:
        if not violation_detail:
            violation_detail.append(msg)
        raise _ConfinementViolation(msg)

    # Seed ambient global RNGs deterministically.
    loaded_stdlib["random"].seed(0)
    np_ndarray: type[Any] | None = None
    np_bool: type[Any] | None = None
    if "numpy" in loaded_numpy:
        loaded_numpy["numpy"].random.seed(0)
        np_ndarray = loaded_numpy["numpy"].ndarray
        np_bool = loaded_numpy["numpy"].bool_

    tracker = _WorkTracker(work_limit=work_limit, np_ndarray=np_ndarray)
    rng_registry: list[Any] = []

    def _sync_r_rngs() -> None:
        for rng_obj in rng_registry:
            rng_obj._sync()

    # Construct read-only / work-billed runtime module map for submission imports.
    allowed_names = set(ALLOWED_STDLIB_MODULES)
    allowed_names.update(loaded_numpy)
    allowed_names.update(loaded_scipy)
    if r_rng_mod is not None:
        allowed_names.add("seed42_r")
    allowed_frozen = frozenset(allowed_names)

    allowed_modules: dict[str, Any] = {}
    for mod_name, mod_obj in loaded_stdlib.items():
        allowed_modules[mod_name] = _build_safe_stdlib_proxy(mod_name, mod_obj, allowed_frozen)
    if "collections" in allowed_modules and "collections.abc" in allowed_modules:
        object.__getattribute__(allowed_modules["collections"], "_attrs")["abc"] = (
            allowed_modules["collections.abc"]
        )

    # Guard operator.attrgetter against dynamic frame/traceback/code introspection.
    if "operator" in allowed_modules:
        orig_attrgetter = loaded_stdlib["operator"].attrgetter

        def _guarded_attrgetter(*attrs: str) -> Callable[[Any], Any]:
            for spec in attrs:
                if isinstance(spec, str):
                    for part in spec.split("."):
                        if part in _ALL_BLOCKED_INTROSPECTION_ATTRS:
                            _raise_violation(f"attrgetter access to '{part}' is not allowed")
            getter = orig_attrgetter(*attrs)

            def _checked(obj: Any) -> Any:
                if isinstance(obj, (frame_type, traceback_type, code_type)):
                    _raise_violation("frame/traceback introspection is not allowed")
                return getter(obj)

            return _checked

        object.__getattribute__(allowed_modules["operator"], "_attrs")["attrgetter"] = (
            _guarded_attrgetter
        )

    if loaded_numpy:
        np_subs: dict[str, Any] = {}
        for sub_full in ALLOWED_NUMPY_MODULES[1:]:
            sub_attr = sub_full.partition(".")[2]
            proxy = _build_costed_module(sub_full, loaded_numpy[sub_full], tracker)
            allowed_modules[sub_full] = proxy
            np_subs[sub_attr] = proxy
        allowed_modules["numpy"] = _build_costed_module(
            "numpy",
            loaded_numpy["numpy"],
            tracker,
            submodules=np_subs,
            allowed_submodules=frozenset(np_subs),
        )

    if loaded_scipy:
        sp_subs: dict[str, Any] = {}
        for sub_name in ALLOWED_SCIPY_SUBMODULES:
            full = f"scipy.{sub_name}"
            if full in loaded_scipy:
                proxy = _build_costed_module(full, loaded_scipy[full], tracker)
                allowed_modules[full] = proxy
                sp_subs[sub_name] = proxy
        allowed_modules["scipy"] = _SafeModuleProxy(
            "scipy",
            {"__name__": "scipy", "__all__": tuple(sp_subs), **sp_subs},
        )

    if r_rng_mod is not None:
        allowed_modules["seed42_r"] = _build_costed_r_rng_proxy(r_rng_mod, tracker, rng_registry)

    # Lock down import machinery for submission execution.
    getframe = sys._getframe
    orig_import = builtins.__import__
    sys_meta_path[:] = [_SubmissionLoader("_seed42_submission", source)]
    restricted_import = _make_restricted_import(
        allowed_modules, orig_import, getframe, sys_modules
    )
    builtins.__import__ = restricted_import

    # Acquire a free sys.monitoring tool id.
    tool_id: int | None = None
    for candidate in range(6):
        if monitoring.get_tool(candidate) is None:
            tool_id = candidate
            break
    if tool_id is None:
        _send_reply(
            {
                "ok": False,
                "error_kind": RunErrorKind.CONFINEMENT.value,
                "detail": "no free sys.monitoring tool id available",
            }
        )
        os_exit(0)

    events = monitoring.events
    event_mask = events.PY_START | events.JUMP | events.CALL
    on_start = tracker.on_py_start
    on_jump = tracker.on_jump
    on_call = tracker.on_call
    monitoring.use_tool_id(tool_id, "seed42_work")
    monitoring.register_callback(tool_id, events.PY_START, on_start)
    monitoring.register_callback(tool_id, events.JUMP, on_jump)
    monitoring.register_callback(tool_id, events.CALL, on_call)

    code_objects: list[types.CodeType] = []
    seen_code_ids: set[int] = set()

    def _check_code_names(co: types.CodeType) -> None:
        for sub_c in _collect_code_objects(co):
            for name in sub_c.co_names:
                if name in _ALL_BLOCKED_INTROSPECTION_ATTRS:
                    _raise_violation(f"access to '{name}' is not allowed")

    def _attach_monitoring(co: types.CodeType, *, check_names: bool = False) -> None:
        if check_names:
            _check_code_names(co)
        for sub_c in _collect_code_objects(co):
            cid = id(sub_c)
            if cid not in seen_code_ids:
                seen_code_ids.add(cid)
                monitoring.set_local_events(tool_id, sub_c, event_mask)
                code_objects.append(sub_c)

    orig_compile = builtins.compile
    orig_eval = builtins.eval
    orig_exec = builtins.exec
    orig_getattr = builtins.getattr
    orig_hasattr = builtins.hasattr
    orig_setattr = builtins.setattr
    orig_delattr = builtins.delattr
    orig_vars = builtins.vars
    sentinel = object()

    def _caller_is_submission() -> bool:
        try:
            # 0: _caller_is_submission -> 1: _guard_attr_access -> 2: _guarded_* -> 3: caller
            return getframe(3).f_code.co_filename in _SUBMISSION_FILENAMES
        except ValueError:
            return False

    def _guard_attr_access(obj: Any, attr: Any) -> None:
        if isinstance(obj, (frame_type, traceback_type, code_type)):
            _raise_violation("frame/traceback introspection is not allowed")
        if isinstance(attr, str):
            if attr in _BLOCKED_FRAME_ATTRS:
                _raise_violation(f"access to '{attr}' is not allowed")
            if attr in _BLOCKED_SUBMISSION_ATTRS and _caller_is_submission():
                _raise_violation(f"access to '{attr}' is not allowed")

    def _guarded_getattr(obj: Any, attr: str, default: Any = sentinel, /) -> Any:
        _guard_attr_access(obj, attr)
        if default is sentinel:
            return orig_getattr(obj, attr)
        return orig_getattr(obj, attr, default)

    def _guarded_hasattr(obj: Any, attr: str, /) -> bool:
        _guard_attr_access(obj, attr)
        return orig_hasattr(obj, attr)

    def _guarded_setattr(obj: Any, attr: str, value: Any, /) -> None:
        _guard_attr_access(obj, attr)
        orig_setattr(obj, attr, value)

    def _guarded_delattr(obj: Any, attr: str, /) -> None:
        _guard_attr_access(obj, attr)
        orig_delattr(obj, attr)

    def _guarded_vars(obj: Any = sentinel, /) -> Any:
        if obj is sentinel:
            frame = getframe(1)
            return frame.f_locals
        if isinstance(obj, (frame_type, traceback_type, code_type, _WorkTracker, _SafeModuleProxy, _CostedCallable)):
            _raise_violation("vars() on runtime internals is not allowed")
        return orig_vars(obj)

    def _monitored_compile(
        source_arg: Any, filename: Any, mode_arg: Any, *args: Any, **kwargs: Any
    ) -> Any:
        from_subm = False
        try:
            from_subm = getframe(1).f_code.co_filename in _SUBMISSION_FILENAMES
        except ValueError:
            from_subm = False
        co = orig_compile(source_arg, filename, mode_arg, *args, **kwargs)
        if isinstance(co, code_type):
            _attach_monitoring(co, check_names=from_subm or filename in _SUBMISSION_FILENAMES)
        return co

    def _monitored_eval(expr: Any, globals_: Any = None, locals_: Any = None, /) -> Any:
        if isinstance(expr, (str, bytes)):
            expr = _monitored_compile(expr, "<eval>", "eval")
        elif isinstance(expr, code_type):
            _attach_monitoring(expr, check_names=True)
        if globals_ is None:
            frame = getframe(1)
            globals_ = frame.f_globals
            if locals_ is None:
                locals_ = frame.f_locals
        elif locals_ is None:
            locals_ = globals_
        return orig_eval(expr, globals_, locals_)

    def _monitored_exec(
        obj: Any, globals_: Any = None, locals_: Any = None, /, *, closure: Any = None
    ) -> Any:
        from_subm = False
        try:
            from_subm = getframe(1).f_code.co_filename in _SUBMISSION_FILENAMES
        except ValueError:
            from_subm = False
        if isinstance(obj, (str, bytes)):
            fname = "<exec>" if from_subm else "<stdlib_exec>"
            obj = _monitored_compile(obj, fname, "exec")
        elif isinstance(obj, code_type):
            _attach_monitoring(obj, check_names=from_subm)
        if globals_ is None:
            frame = getframe(1)
            globals_ = frame.f_globals
            if locals_ is None:
                locals_ = frame.f_locals
        elif locals_ is None:
            locals_ = globals_
        if closure is not None:
            return orig_exec(obj, globals_, locals_, closure=closure)
        return orig_exec(obj, globals_, locals_)

    builtins.compile = _monitored_compile  # type: ignore[assignment]
    builtins.eval = _monitored_eval  # type: ignore[assignment]
    builtins.exec = _monitored_exec  # type: ignore[assignment]
    builtins.getattr = _guarded_getattr  # type: ignore[assignment]
    builtins.hasattr = _guarded_hasattr  # type: ignore[assignment]
    builtins.setattr = _guarded_setattr  # type: ignore[assignment]
    builtins.delattr = _guarded_delattr  # type: ignore[assignment]
    builtins.vars = _guarded_vars  # type: ignore[assignment]

    # Scrub sensitive IPC/OS helpers from module globals before running submission code.
    mod_globals = globals()
    for _drop in (
        "_write_frame",
        "_read_frame_blocking",
        "_read_exact_blocking",
        "_worker_main",
        "confinement",
        "os",
        "sys",
        "resource",
        "subprocess",
        "select",
        "signal",
    ):
        mod_globals.pop(_drop, None)

    try:
        compiled = orig_compile(source, "<seed42_submission>", "exec")
        _attach_monitoring(compiled, check_names=True)

        subm_ns: dict[str, Any] = {
            "__name__": "_seed42_submission",
            "__builtins__": builtins.__dict__,
        }
        orig_exec(compiled, subm_ns)
        _sync_r_rngs()

        entrypoint = subm_ns.get(entrypoint_name)
        if entrypoint is None or not callable(entrypoint):
            raise _BadReturnError(f"entrypoint '{entrypoint_name}' is missing or not callable")

        predictions: list[float] | None = None
        quantized_predictions: list[str] | None = None

        if mode is RunMode.BATCH:
            raw_out = entrypoint(n) if arity == 1 else entrypoint(n, shape)
            _sync_r_rngs()
            predictions = _coerce_batch_result(raw_out, n, shape, np_ndarray, np_bool)
            if exponents is not None:
                quantized_predictions = [
                    str(_quantize_on_quantum(pred, exponents[i], rounding, quantum))
                    for i, pred in enumerate(predictions)
                ]
        elif stream_steps:
            # Streaming rollout: parent holds all observed_values; future observations
            # never exist in this process before predict(t) returns.
            earlier_buf: list[float] = []
            observed_buf: list[bool] = []
            for t in range(n):
                earlier_view = PrefixView(earlier_buf, t)
                if arity == 1:
                    raw_val = entrypoint(earlier_view)
                else:
                    raw_val = entrypoint(earlier_view, PrefixView(observed_buf, t))
                _sync_r_rngs()
                pred = _coerce_finite_scalar(raw_val, f"predict step {t}", np_bool)
                if tracker.limit_exceeded or tracker.total > work_limit:
                    raise _WorkLimitExceeded()
                _send_reply(
                    {
                        "step": t,
                        "pred": pred,
                        "py_steps": tracker.py_steps,
                        "c_work": tracker.c_work,
                    }
                )
                fb = _recv_step_feedback()
                if fb.get("done"):
                    break
                earlier_buf.append(_normalize_float_value(float(fb["feed"])))
                observed_buf.append(bool(fb["obs"]))
            _close_reader()
        else:
            # Open-loop sequential rollout: no observations exist at all.
            earlier_buf = []
            observed_buf = []
            predictions = []
            quantized_predictions = [] if exponents is not None else None
            for t in range(n):
                earlier_view = PrefixView(earlier_buf, t)
                if arity == 1:
                    raw_val = entrypoint(earlier_view)
                else:
                    raw_val = entrypoint(earlier_view, PrefixView(observed_buf, t))
                _sync_r_rngs()
                pred = _coerce_finite_scalar(raw_val, f"predict step {t}", np_bool)
                predictions.append(pred)
                if exponents is not None:
                    qdec = _quantize_on_quantum(pred, exponents[t], rounding, quantum)
                    assert quantized_predictions is not None
                    quantized_predictions.append(str(qdec))
                    fed_pred = _normalize_float_value(float(qdec))
                else:
                    fed_pred = pred
                earlier_buf.append(fed_pred)
                observed_buf.append(False)

        if violation_detail:
            _send_reply(
                {
                    "ok": False,
                    "error_kind": RunErrorKind.CONFINEMENT.value,
                    "detail": violation_detail[0],
                }
            )
            os_exit(0)

        # Verify monitoring state was not tampered with during execution.
        local_ok = all(monitoring.get_local_events(tool_id, c) == event_mask for c in code_objects)
        tool_ok = monitoring.get_tool(tool_id) == "seed42_work"
        prev_start = monitoring.register_callback(tool_id, events.PY_START, None)
        prev_jump = monitoring.register_callback(tool_id, events.JUMP, None)
        prev_call = monitoring.register_callback(tool_id, events.CALL, None)
        tampered = (
            not tool_ok
            or not local_ok
            or prev_start is not on_start
            or prev_jump is not on_jump
            or prev_call is not on_call
        )
        if tampered:
            _send_reply(
                {
                    "ok": False,
                    "error_kind": RunErrorKind.CONFINEMENT.value,
                    "detail": "sys.monitoring state was altered during execution",
                }
            )
            os_exit(0)

        if tracker.limit_exceeded or tracker.total > work_limit:
            _send_reply(
                {
                    "ok": False,
                    "error_kind": RunErrorKind.WORK_LIMIT.value,
                    "detail": f"work units {tracker.total} exceeded limit {work_limit}",
                }
            )
            os_exit(0)

        usage = getrusage(rusage_self)
        peak_rss = int(usage.ru_maxrss * 1024) if is_linux else int(usage.ru_maxrss)
        if stream_steps:
            _send_reply(
                {
                    "ok": True,
                    "done": True,
                    "py_steps": tracker.py_steps,
                    "c_work": tracker.c_work,
                    "peak_rss_bytes": peak_rss,
                }
            )
        else:
            _send_reply(
                {
                    "ok": True,
                    "predictions": predictions,
                    "quantized_predictions": quantized_predictions,
                    "py_steps": tracker.py_steps,
                    "c_work": tracker.c_work,
                    "peak_rss_bytes": peak_rss,
                }
            )
    except _WorkLimitExceeded:
        _send_reply(
            {
                "ok": False,
                "error_kind": RunErrorKind.WORK_LIMIT.value,
                "detail": f"work units {tracker.total} exceeded limit {work_limit}",
            }
        )
    except _ConfinementViolation as exc:
        _send_reply(
            {
                "ok": False,
                "error_kind": RunErrorKind.CONFINEMENT.value,
                "detail": _safe_error_detail(exc),
            }
        )
    except MemoryError:
        _send_reply(
            {
                "ok": False,
                "error_kind": RunErrorKind.MEMORY_LIMIT.value,
                "detail": "worker exceeded memory limit (MemoryError)",
            }
        )
    except _BlockedImportError as exc:
        _send_reply(
            {
                "ok": False,
                "error_kind": RunErrorKind.IMPORT_BLOCKED.value,
                "detail": _safe_error_detail(exc),
            }
        )
    except _BadReturnError as exc:
        _send_reply(
            {
                "ok": False,
                "error_kind": RunErrorKind.BAD_RETURN.value,
                "detail": _safe_error_detail(exc),
            }
        )
    except BaseException as exc:  # noqa: BLE001
        if tracker.limit_exceeded or tracker.total > work_limit:
            kind = RunErrorKind.WORK_LIMIT
            detail = f"work units {tracker.total} exceeded limit {work_limit}"
        else:
            kind = RunErrorKind.RUNTIME
            detail = _safe_error_detail(exc)
        _send_reply({"ok": False, "error_kind": kind.value, "detail": detail})
    finally:
        with contextlib.suppress(Exception):
            for c in code_objects:
                monitoring.set_local_events(tool_id, c, 0)
            monitoring.free_tool_id(tool_id)
        _close_ipc()
        os_exit(0)


# ----------------------------------------- Parent Process Driver
# Reads confinement.py and py_runner.py from the initial pipe frame so the child
# needs no repository path on sys.path or the filesystem.
_BOOT = (
    "import json, struct, sys, types\n"
    "reader = open(int(sys.argv[1]), 'rb')\n"
    "writer = open(int(sys.argv[2]), 'wb')\n"
    "sys.argv[:] = []\n"
    "hdr = b''\n"
    "while len(hdr) < 8:\n"
    "    chunk = reader.read(8 - len(hdr))\n"
    "    if not chunk: raise SystemExit(1)\n"
    "    hdr += chunk\n"
    "(nbytes,) = struct.unpack('>Q', hdr)\n"
    "buf = bytearray()\n"
    "while len(buf) < nbytes:\n"
    "    chunk = reader.read(nbytes - len(buf))\n"
    "    if not chunk: raise SystemExit(1)\n"
    "    buf.extend(chunk)\n"
    "init = json.loads(buf.decode('utf-8'))\n"
    "pkg = sys.modules['seed42'] = types.ModuleType('seed42')\n"
    "pkg.__path__ = []\n"
    "for name in ('confinement', 'py_runner'):\n"
    "    mod = sys.modules['seed42.' + name] = types.ModuleType('seed42.' + name)\n"
    "    mod.__package__ = 'seed42'\n"
    "    setattr(pkg, name, mod)\n"
    "    exec(compile(init[name + '_source'], f'<seed42.{name}>', 'exec'), mod.__dict__)\n"
    "sys.modules['seed42.py_runner']._worker_main(reader, writer, init)\n"
)


def _package_source(filename: str) -> str:
    raw = pkgutil.get_data("seed42", filename)
    if raw is not None:
        return raw.decode("utf-8")
    path = Path(__file__).resolve().with_name(filename)
    return path.read_text(encoding="utf-8")


def _load_optional_r_rng_sources() -> dict[str, str] | None:
    """Load `seed42/r_rng.py` (and `generators.py`) dynamically when installed."""
    raw_rrng: bytes | None = None
    with contextlib.suppress(OSError, KeyError):
        raw_rrng = pkgutil.get_data("seed42", "r_rng.py")
    if raw_rrng is None:
        candidate = Path(__file__).resolve().with_name("r_rng.py")
        if not candidate.is_file():
            return None
        raw_rrng = candidate.read_bytes()
    raw_gen: bytes | None = None
    with contextlib.suppress(OSError, KeyError):
        raw_gen = pkgutil.get_data("seed42", "generators.py")
    if raw_gen is None:
        gen_path = Path(__file__).resolve().with_name("generators.py")
        raw_gen = gen_path.read_bytes() if gen_path.is_file() else b""
    return {
        "generators": raw_gen.decode("utf-8"),
        "r_rng": raw_rrng.decode("utf-8"),
    }


def _collect_scientific_paths() -> list[str]:
    """Return directories containing installed `numpy`/`scipy` for pre-confinement import."""
    paths: list[str] = []
    seen: set[str] = set()
    for pkg_name in ("numpy", "scipy"):
        spec = importlib.util.find_spec(pkg_name)
        if spec is not None and spec.origin is not None:
            parent_dir = str(Path(spec.origin).resolve().parent.parent)
            if parent_dir not in seen:
                seen.add(parent_dir)
                paths.append(parent_dir)
    for entry in sys.path:
        if entry and ("site-packages" in entry or "dist-packages" in entry):
            resolved = str(Path(entry).resolve())
            if resolved not in seen and os.path.isdir(resolved):
                seen.add(resolved)
                paths.append(resolved)
    return paths


def _process_cpu_time(pid: int) -> float | None:
    if platform.system() != "Linux":
        return None
    try:
        return time.clock_gettime((~pid << 3) | 2)
    except OSError:
        return None


def _process_rss_bytes(pid: int) -> int | None:
    if platform.system() != "Linux":
        return None
    try:
        status_text = Path(f"/proc/{pid}/status").read_text(encoding="utf-8")
    except OSError:
        return None
    peak_kb = 0
    for line in status_text.splitlines():
        if line.startswith(("VmRSS:", "VmHWM:")):
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                peak_kb = max(peak_kb, int(parts[1]))
    return peak_kb * 1024 if peak_kb > 0 else None


def _wait4_reap(proc: subprocess.Popen[bytes]) -> tuple[int, resource.struct_rusage]:
    _, status, rusage = os.wait4(proc.pid, 0)
    if os.WIFSIGNALED(status):
        proc.returncode = -os.WTERMSIG(status)
    elif os.WIFEXITED(status):
        proc.returncode = os.WEXITSTATUS(status)
    else:
        proc.returncode = -1
    return status, rusage


class _MonitoredPipeReader:
    """Buffered non-blocking reader for consecutive length-prefixed JSON frames."""

    __slots__ = ("_fd", "_buf")

    def __init__(self, reader_fd: int) -> None:
        os.set_blocking(reader_fd, False)
        self._fd = reader_fd
        self._buf = bytearray()

    def read_frame(
        self,
        *,
        pid: int,
        cpu_base: float | None,
        cpu_limit_s: float,
        wall_deadline: float,
        rss_limit_bytes: int | None,
    ) -> tuple[dict[str, Any] | None, RunErrorKind | None, str]:
        """Read one length-prefixed JSON frame while enforcing CPU, wall, and RSS caps."""
        buf = self._buf
        expected_len: int | None = None
        if len(buf) >= 8:
            (expected_len,) = struct.unpack(">Q", buf[:8])
            if expected_len > _MAX_FRAME_BYTES:
                return None, RunErrorKind.RUNTIME, f"worker response exceeded {_MAX_FRAME_BYTES} bytes"
            if len(buf) >= 8 + expected_len:
                raw = bytes(buf[8 : 8 + expected_len])
                del buf[: 8 + expected_len]
                return self._decode(raw)

        while True:
            now = time.monotonic()
            if now >= wall_deadline:
                return (
                    None,
                    RunErrorKind.TIMEOUT,
                    f"execution exceeded wall deadline ({cpu_limit_s:.2f}s CPU cap)",
                )

            if cpu_base is not None:
                current_cpu = _process_cpu_time(pid)
                if current_cpu is not None and (current_cpu - cpu_base) > cpu_limit_s:
                    return (
                        None,
                        RunErrorKind.TIMEOUT,
                        f"CPU time {current_cpu - cpu_base:.3f}s exceeded limit {cpu_limit_s:.2f}s",
                    )

            if rss_limit_bytes is not None:
                rss = _process_rss_bytes(pid)
                if rss is not None and rss > rss_limit_bytes:
                    return (
                        None,
                        RunErrorKind.MEMORY_LIMIT,
                        f"RSS {rss / (1 << 20):.1f} MiB exceeded limit {rss_limit_bytes / (1 << 20):.0f} MiB",
                    )

            timeout = min(_POLL_INTERVAL_S, max(0.0, wall_deadline - now))
            ready, _, _ = select.select([self._fd], [], [], timeout)
            if not ready:
                continue

            try:
                chunk = os.read(self._fd, 65536)
            except BlockingIOError:
                continue
            except OSError as exc:
                if exc.errno in (errno.EAGAIN, errno.EWOULDBLOCK):
                    continue
                return None, None, f"pipe read failed: {exc}"

            if not chunk:
                if not buf:
                    return None, None, "worker closed pipe without response"
                return None, None, "worker closed pipe with truncated frame"

            buf.extend(chunk)
            if expected_len is None and len(buf) >= 8:
                (expected_len,) = struct.unpack(">Q", buf[:8])
                if expected_len > _MAX_FRAME_BYTES:
                    return (
                        None,
                        RunErrorKind.RUNTIME,
                        f"worker response exceeded {_MAX_FRAME_BYTES} bytes",
                    )
            if expected_len is not None and len(buf) >= 8 + expected_len:
                raw = bytes(buf[8 : 8 + expected_len])
                del buf[: 8 + expected_len]
                return self._decode(raw)

    @staticmethod
    def _decode(raw: bytes) -> tuple[dict[str, Any] | None, RunErrorKind | None, str]:
        try:
            obj = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            return None, RunErrorKind.RUNTIME, f"malformed JSON from worker: {exc}"
        if not isinstance(obj, dict):
            return None, RunErrorKind.RUNTIME, "worker reply must be a JSON object"
        return obj, None, ""


def _build_worker_env(hash_seed: int) -> dict[str, str]:
    env = {
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
        "BLIS_NUM_THREADS": "1",
        "OPENBLAS_CORETYPE": "Haswell",
        "PYTHONHASHSEED": str(hash_seed),
        "PYTHONSAFEPATH": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "TZ": "UTC",
        "LC_ALL": "C.UTF-8",
    }
    if "LD_LIBRARY_PATH" in os.environ:
        env["LD_LIBRARY_PATH"] = os.environ["LD_LIBRARY_PATH"]
    return env


def _run_once(
    erased_source: str,
    *,
    mode: RunMode,
    entrypoint_name: str,
    arity: int,
    n: int,
    shape: tuple[int, ...],
    observed_values: tuple[float | None, ...] | None,
    step_feedback: Callable[[int, float, str | None], tuple[float, bool]] | None,
    exponents: tuple[int, ...] | None,
    rounding: RoundingMode,
    quantum: tuple[int, int],
    config: RunConfig,
    hash_seed: int,
) -> RunResult:
    import secrets

    cpu_limit_s = config.cpu_limit_s if config.cpu_limit_s is not None else default_cpu_limit_s(n)
    work_limit = config.work_limit if config.work_limit is not None else default_work_limit(n)
    rss_limit_bytes = config.rss_limit_mb * (1 << 20)
    stream_steps = (
        mode is RunMode.SEQUENTIAL
        and not config.open_loop
        and (observed_values is not None or step_feedback is not None)
    )
    reply_token = secrets.token_hex(16)

    its_reader, writer_fd = os.pipe()
    reader_fd, its_writer = os.pipe()
    proc: subprocess.Popen[bytes] | None = None
    reaped = False
    writer_file: BinaryIO | None = None

    try:
        try:
            proc = subprocess.Popen(
                [
                    sys.executable,
                    "-S",
                    "-s",
                    "-B",
                    "-c",
                    _BOOT,
                    str(its_reader),
                    str(its_writer),
                ],
                env=_build_worker_env(hash_seed),
                cwd="/",
                pass_fds=(its_reader, its_writer),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        finally:
            os.close(its_reader)
            os.close(its_writer)

        writer_file = os.fdopen(writer_fd, "wb")
        writer_fd = -1
        pipe_reader = _MonitoredPipeReader(reader_fd)

        init_payload: dict[str, Any] = {
            "confinement_source": _package_source("confinement.py"),
            "py_runner_source": _package_source("py_runner.py"),
            "extra_paths": _collect_scientific_paths(),
            "r_rng_sources": _load_optional_r_rng_sources(),
            "confine": config.confine,
            "cpu_limit_s": max(2.0, cpu_limit_s + 1.0),
            "memory_bytes": confinement.DEFAULT_MEMORY_BYTES,
        }
        _write_frame(writer_file, init_payload)

        # Phase 1: wait for worker confinement confirmation before sending submission code.
        ready_msg, err_kind, err_detail = pipe_reader.read_frame(
            pid=proc.pid,
            cpu_base=None,
            cpu_limit_s=15.0,
            wall_deadline=time.monotonic() + 15.0,
            rss_limit_bytes=None,
        )
        if err_kind is not None or ready_msg is None:
            raise ProgramRunError(
                RunErrorKind.CONFINEMENT,
                err_detail or "worker failed during confinement startup",
            )
        if not ready_msg.get("ok"):
            kind_str = str(ready_msg.get("error_kind", RunErrorKind.CONFINEMENT.value))
            kind = (
                RunErrorKind(kind_str)
                if kind_str in {k.value for k in RunErrorKind}
                else RunErrorKind.CONFINEMENT
            )
            raise ProgramRunError(kind, str(ready_msg.get("detail", "confinement failed")))
        confined = bool(ready_msg.get("confined", False))
        if config.confine and not confined:
            raise ProgramRunError(RunErrorKind.CONFINEMENT, "worker did not confirm confinement")

        cpu_base = _process_cpu_time(proc.pid)

        # Phase 2: transmit submission task. Never send observed_values up front:
        # in sequential mode they are streamed one step at a time AFTER each pred_t.
        task_payload: dict[str, Any] = {
            "source": erased_source,
            "mode": mode.value,
            "entrypoint_name": entrypoint_name,
            "arity": arity,
            "n": n,
            "shape": list(shape),
            "exponents": None if (exponents is None or stream_steps) else list(exponents),
            "rounding": rounding.value,
            "quantum": [quantum[0], quantum[1]],
            "work_limit": work_limit,
            "rss_limit_bytes": rss_limit_bytes,
            "open_loop": config.open_loop,
            "stream_steps": stream_steps,
            "reply_token": reply_token,
        }
        _write_frame(writer_file, task_payload)
        if not stream_steps:
            writer_file.close()
            writer_file = None

        wall_budget = max(cpu_limit_s * 3.0, cpu_limit_s + 5.0)
        wall_deadline = time.monotonic() + wall_budget
        reply: dict[str, Any] | None = None
        mon_err_kind: RunErrorKind | None = None
        mon_err_detail = ""
        streamed_preds: list[float] = []
        streamed_qpreds: list[str] | None = [] if exponents is not None else None
        prev_py_steps = 0
        prev_c_work = 0

        if stream_steps:
            assert observed_values is not None or step_feedback is not None
            assert writer_file is not None
            step_writer = writer_file
            step_failed = False
            for t in range(n):
                step_msg, mon_err_kind, mon_err_detail = pipe_reader.read_frame(
                    pid=proc.pid,
                    cpu_base=cpu_base,
                    cpu_limit_s=cpu_limit_s,
                    wall_deadline=wall_deadline,
                    rss_limit_bytes=rss_limit_bytes,
                )
                if mon_err_kind is not None or step_msg is None:
                    step_failed = True
                    break
                if step_msg.get("ok") is False:
                    reply = step_msg
                    step_failed = True
                    break
                if step_msg.get("token") != reply_token:
                    mon_err_kind = RunErrorKind.CONFINEMENT
                    mon_err_detail = "worker step reply failed token verification"
                    step_failed = True
                    break
                if step_msg.get("step") != t:
                    mon_err_kind = RunErrorKind.CONFINEMENT
                    mon_err_detail = f"unexpected step index {step_msg.get('step')!r} (expected {t})"
                    step_failed = True
                    break
                raw_pred = step_msg.get("pred")
                if (
                    isinstance(raw_pred, bool)
                    or not isinstance(raw_pred, (int, float))
                    or not math.isfinite(raw_pred)
                ):
                    mon_err_kind = RunErrorKind.BAD_RETURN
                    mon_err_detail = f"step {t}: prediction is not a finite real number"
                    step_failed = True
                    break
                step_py = step_msg.get("py_steps")
                step_cw = step_msg.get("c_work")
                if (
                    isinstance(step_py, bool)
                    or not isinstance(step_py, int)
                    or isinstance(step_cw, bool)
                    or not isinstance(step_cw, int)
                    or step_py < 1
                    or step_py < prev_py_steps
                    or step_cw < prev_c_work
                ):
                    mon_err_kind = RunErrorKind.CONFINEMENT
                    mon_err_detail = f"step {t}: non-monotonic work counter detected"
                    step_failed = True
                    break
                if step_py + step_cw > work_limit:
                    mon_err_kind = RunErrorKind.WORK_LIMIT
                    mon_err_detail = f"work units {step_py + step_cw} exceeded limit {work_limit}"
                    step_failed = True
                    break
                prev_py_steps = step_py
                prev_c_work = step_cw

                pred = _normalize_float_value(float(raw_pred))
                streamed_preds.append(pred)
                if exponents is not None:
                    qdec = _quantize_on_quantum(pred, exponents[t], rounding, quantum)
                    assert streamed_qpreds is not None
                    streamed_qpreds.append(str(qdec))
                    fed_pred = _normalize_float_value(float(qdec))
                else:
                    fed_pred = pred

                try:
                    if t < n - 1:
                        if step_feedback is not None:
                            qstr = streamed_qpreds[-1] if streamed_qpreds is not None else None
                            fb_val, fb_obs = step_feedback(t, pred, qstr)
                            if (
                                isinstance(fb_val, bool)
                                or not isinstance(fb_val, (int, float))
                                or not math.isfinite(fb_val)
                            ):
                                raise ValueError(f"step_feedback({t}) returned non-finite feed value")
                            if not isinstance(fb_obs, bool):
                                raise ValueError(f"step_feedback({t}) returned non-bool observed flag")
                            _write_frame(
                                step_writer,
                                {"feed": _normalize_float_value(float(fb_val)), "obs": fb_obs},
                            )
                        else:
                            assert observed_values is not None
                            obs_val = observed_values[t]
                            if obs_val is not None:
                                _write_frame(step_writer, {"feed": obs_val, "obs": True})
                            else:
                                _write_frame(step_writer, {"feed": fed_pred, "obs": False})
                    else:
                        _write_frame(step_writer, {"done": True})
                        step_writer.close()
                        writer_file = None
                except OSError as exc:
                    mon_err_kind = None
                    mon_err_detail = f"failed writing step feedback: {exc}"
                    step_failed = True
                    break

            if not step_failed:
                reply, mon_err_kind, mon_err_detail = pipe_reader.read_frame(
                    pid=proc.pid,
                    cpu_base=cpu_base,
                    cpu_limit_s=cpu_limit_s,
                    wall_deadline=wall_deadline,
                    rss_limit_bytes=rss_limit_bytes,
                )
        else:
            reply, mon_err_kind, mon_err_detail = pipe_reader.read_frame(
                pid=proc.pid,
                cpu_base=cpu_base,
                cpu_limit_s=cpu_limit_s,
                wall_deadline=wall_deadline,
                rss_limit_bytes=rss_limit_bytes,
            )

        # Terminate if still running and reap with kernel rusage.
        with contextlib.suppress(ProcessLookupError):
            if mon_err_kind is not None or reply is None:
                proc.kill()
        try:
            status, rusage = _wait4_reap(proc)
            reaped = True
        except ChildProcessError:
            status = 0
            rusage = resource.getrusage(resource.RUSAGE_CHILDREN)
            reaped = True

        total_cpu = float(rusage.ru_utime + rusage.ru_stime)
        run_cpu = max(0.0, total_cpu - (cpu_base or 0.0))
        kernel_peak_rss = (
            int(rusage.ru_maxrss * 1024)
            if platform.system() == "Linux"
            else int(rusage.ru_maxrss)
        )

        if mon_err_kind is not None:
            raise ProgramRunError(mon_err_kind, mon_err_detail)

        if reply is None:
            if os.WIFSIGNALED(status):
                sig = os.WTERMSIG(status)
                if sig == signal.SIGXCPU:
                    raise ProgramRunError(
                        RunErrorKind.TIMEOUT,
                        f"worker terminated by SIGXCPU after {run_cpu:.3f}s",
                    )
                if sig == signal.SIGSYS:
                    raise ProgramRunError(
                        RunErrorKind.CONFINEMENT,
                        "worker terminated by seccomp SIGSYS",
                    )
                if kernel_peak_rss > rss_limit_bytes:
                    raise ProgramRunError(
                        RunErrorKind.MEMORY_LIMIT,
                        f"worker killed after exceeding RSS limit ({kernel_peak_rss / (1 << 20):.1f} MiB)",
                    )
                if run_cpu >= cpu_limit_s * 0.9:
                    raise ProgramRunError(
                        RunErrorKind.TIMEOUT,
                        f"worker killed after exceeding CPU limit ({run_cpu:.3f}s)",
                    )
                raise ProgramRunError(RunErrorKind.RUNTIME, f"worker terminated by signal {sig}")
            raise ProgramRunError(
                RunErrorKind.RUNTIME,
                mon_err_detail or "worker exited without producing a result",
            )

        if reply.get("token") != reply_token:
            raise ProgramRunError(
                RunErrorKind.CONFINEMENT,
                "worker reply failed token verification",
            )

        if not reply.get("ok"):
            kind_str = str(reply.get("error_kind", RunErrorKind.RUNTIME.value))
            valid_kinds = {k.value: k for k in RunErrorKind}
            kind = valid_kinds.get(kind_str, RunErrorKind.RUNTIME)
            raise ProgramRunError(kind, str(reply.get("detail", "worker execution failed")))

        if run_cpu > cpu_limit_s:
            raise ProgramRunError(
                RunErrorKind.TIMEOUT,
                f"CPU time {run_cpu:.3f}s exceeded limit {cpu_limit_s:.2f}s",
            )

        reported_rss = int(reply.get("peak_rss_bytes", 0))
        effective_rss = max(kernel_peak_rss, reported_rss)
        if effective_rss > rss_limit_bytes:
            raise ProgramRunError(
                RunErrorKind.MEMORY_LIMIT,
                f"peak RSS {effective_rss / (1 << 20):.1f} MiB exceeded limit {config.rss_limit_mb} MiB",
            )

        norm_preds: list[float]
        quantized_tuple: tuple[str, ...] | None
        if stream_steps:
            if not reply.get("done") or len(streamed_preds) != n:
                raise ProgramRunError(
                    RunErrorKind.CONFINEMENT,
                    "streaming worker ended without completing all steps",
                )
            norm_preds = streamed_preds
            quantized_tuple = tuple(streamed_qpreds) if streamed_qpreds is not None else None
        else:
            raw_preds = reply.get("predictions")
            if not isinstance(raw_preds, list) or len(raw_preds) != n:
                raise ProgramRunError(
                    RunErrorKind.BAD_RETURN,
                    f"worker returned invalid predictions length (expected {n})",
                )
            norm_preds = []
            for i, item in enumerate(raw_preds):
                if isinstance(item, bool) or not isinstance(item, (int, float)) or not math.isfinite(item):
                    raise ProgramRunError(
                        RunErrorKind.BAD_RETURN,
                        f"prediction[{i}] is not a finite real number",
                    )
                norm_preds.append(_normalize_float_value(float(item)))

            raw_qpreds = reply.get("quantized_predictions")
            if exponents is not None:
                if not isinstance(raw_qpreds, list) or len(raw_qpreds) != n or not all(
                    isinstance(s, str) for s in raw_qpreds
                ):
                    raise ProgramRunError(
                        RunErrorKind.BAD_RETURN,
                        "worker returned malformed quantized predictions",
                    )
                quantized_tuple = tuple(raw_qpreds)
            else:
                quantized_tuple = None

        py_steps = reply.get("py_steps")
        c_work = reply.get("c_work")
        if (
            isinstance(py_steps, bool)
            or not isinstance(py_steps, int)
            or py_steps < max(1, prev_py_steps)
            or isinstance(c_work, bool)
            or not isinstance(c_work, int)
            or c_work < prev_c_work
        ):
            raise ProgramRunError(
                RunErrorKind.CONFINEMENT,
                "worker returned invalid or below-minimum work counts",
            )

        work_units = py_steps + c_work
        if work_units > work_limit:
            raise ProgramRunError(
                RunErrorKind.WORK_LIMIT,
                f"work units {work_units} exceeded limit {work_limit}",
            )

        speed_bits = compute_speed_bits(
            work_units,
            n,
            w0=config.w0_per_obs,
            alpha=config.alpha,
        )

        return RunResult(
            predictions=tuple(norm_preds),
            quantized_predictions=quantized_tuple,
            py_steps=py_steps,
            c_work=c_work,
            work_units=work_units,
            speed_bits=speed_bits,
            cpu_seconds=run_cpu,
            confined=confined,
        )
    finally:
        if writer_file is not None:
            with contextlib.suppress(OSError):
                writer_file.close()
        if writer_fd >= 0:
            with contextlib.suppress(OSError):
                os.close(writer_fd)
        with contextlib.suppress(OSError):
            os.close(reader_fd)
        if proc is not None and not reaped:
            with contextlib.suppress(ProcessLookupError):
                proc.kill()
            with contextlib.suppress(ChildProcessError):
                _wait4_reap(proc)


def run_python_program(
    erased_source: str,
    *,
    mode: str,
    entrypoint_name: str,
    arity: int,
    n: int,
    shape: tuple[int, ...] = (),
    observed_values: tuple[float | None, ...] | None = None,
    step_feedback: Callable[[int, float, str | None], tuple[float, bool]] | None = None,
    exponents: tuple[int, ...] | None = None,
    rounding: str = "half_even",
    quantum: tuple[int, int] = (1, 0),
    config: RunConfig | None = None,
) -> RunResult:
    """Execute an erased `seed42-program/2` source module in a confined child process."""
    if not isinstance(erased_source, str):
        raise ValueError("erased_source must be a string")
    run_mode = _parse_mode(mode)
    if not isinstance(entrypoint_name, str) or not entrypoint_name.isidentifier():
        raise ValueError(f"invalid entrypoint_name: {entrypoint_name!r}")
    if isinstance(arity, bool) or arity not in (1, 2):
        raise ValueError(f"arity must be 1 or 2, got {arity!r}")
    if isinstance(n, bool) or not isinstance(n, int) or n <= 0:
        raise ValueError("n must be a positive integer")

    resolved_shape = (n,) if not shape else tuple(shape)
    if any(isinstance(d, bool) or not isinstance(d, int) or d <= 0 for d in resolved_shape):
        raise ValueError(f"shape dimensions must be positive integers, got {resolved_shape!r}")
    if math.prod(resolved_shape) != n:
        raise ValueError(f"shape {resolved_shape!r} product does not equal n={n}")

    rounding_mode = _parse_rounding(rounding)
    valid_quantum = _validate_quantum(quantum)

    valid_exponents: tuple[int, ...] | None = None
    if exponents is not None:
        if len(exponents) != n:
            raise ValueError(f"exponents length ({len(exponents)}) must match n ({n})")
        exp_list: list[int] = []
        for i, exp in enumerate(exponents):
            if isinstance(exp, bool) or not isinstance(exp, int):
                raise ValueError(f"exponents[{i}] must be an integer")
            if not (_MIN_GRID_EXPONENT <= exp <= _MAX_GRID_EXPONENT):
                raise ValueError(f"exponents[{i}]={exp} out of supported range")
            exp_list.append(exp)
        valid_exponents = tuple(exp_list)

    cfg = config if config is not None else RunConfig()
    if cfg.cpu_limit_s is not None and (
        isinstance(cfg.cpu_limit_s, bool)
        or not math.isfinite(cfg.cpu_limit_s)
        or cfg.cpu_limit_s <= 0.0
    ):
        raise ValueError("config.cpu_limit_s must be finite and positive")
    if cfg.work_limit is not None and (
        isinstance(cfg.work_limit, bool) or not isinstance(cfg.work_limit, int) or cfg.work_limit <= 0
    ):
        raise ValueError("config.work_limit must be a positive integer")
    if isinstance(cfg.rss_limit_mb, bool) or not isinstance(cfg.rss_limit_mb, int) or cfg.rss_limit_mb <= 0:
        raise ValueError("config.rss_limit_mb must be a positive integer")
    if isinstance(cfg.w0_per_obs, bool) or not isinstance(cfg.w0_per_obs, int) or cfg.w0_per_obs <= 0:
        raise ValueError("config.w0_per_obs must be a positive integer")
    if isinstance(cfg.alpha, bool) or not math.isfinite(cfg.alpha) or cfg.alpha < 0.0:
        raise ValueError("config.alpha must be finite and non-negative")

    if step_feedback is not None:
        if not callable(step_feedback):
            raise ValueError("step_feedback must be callable")
        if observed_values is not None:
            raise ValueError("cannot specify both observed_values and step_feedback")
        if run_mode is not RunMode.SEQUENTIAL or cfg.open_loop:
            raise ValueError("step_feedback is only valid in closed-loop sequential mode")

    valid_observed: tuple[float | None, ...] | None = None
    if run_mode is RunMode.SEQUENTIAL and not cfg.open_loop and observed_values is not None:
        if len(observed_values) != n:
            raise ValueError(f"observed_values length ({len(observed_values)}) must match n ({n})")
        obs_list: list[float | None] = []
        for i, val in enumerate(observed_values):
            if val is None:
                obs_list.append(None)
            elif isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
                raise ValueError(f"observed_values[{i}] must be None or a finite number")
            else:
                obs_list.append(_normalize_float_value(float(val)))
        valid_observed = tuple(obs_list)

    if not hasattr(sys, "monitoring"):
        raise ProgramRunError(
            RunErrorKind.CONFINEMENT,
            "CPython 3.12+ with sys.monitoring is required to run seed42-program/2",
        )

    if cfg.confine:
        try:
            confinement.check_available()
        except confinement.ConfinementError as exc:
            raise ProgramRunError(RunErrorKind.CONFINEMENT, str(exc)) from exc

    first = _run_once(
        erased_source,
        mode=run_mode,
        entrypoint_name=entrypoint_name,
        arity=arity,
        n=n,
        shape=resolved_shape,
        observed_values=valid_observed,
        step_feedback=step_feedback,
        exponents=valid_exponents,
        rounding=rounding_mode,
        quantum=valid_quantum,
        config=cfg,
        hash_seed=0,
    )

    if cfg.check_determinism:
        second = _run_once(
            erased_source,
            mode=run_mode,
            entrypoint_name=entrypoint_name,
            arity=arity,
            n=n,
            shape=resolved_shape,
            observed_values=valid_observed,
            step_feedback=step_feedback,
            exponents=valid_exponents,
            rounding=rounding_mode,
            quantum=valid_quantum,
            config=cfg,
            hash_seed=42,
        )
        if (
            first.predictions != second.predictions
            or first.quantized_predictions != second.quantized_predictions
            or first.work_units != second.work_units
            or first.py_steps != second.py_steps
            or first.c_work != second.c_work
        ):
            raise ProgramRunError(
                RunErrorKind.NONDETERMINISTIC,
                "outputs or work counts differed between PYTHONHASHSEED=0 and PYTHONHASHSEED=42",
            )

    return first
