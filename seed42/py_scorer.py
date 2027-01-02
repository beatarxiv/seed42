"""Kraft-verified AST-PCFG MDL scorer and canonical eraser for `seed42-program/2`.

Provenance: adapted from `kenosis/scorer.py` at `kenosis@a7738d6` (MIT License) with three
Seed42-specific, Kraft-verified adaptations for scientific Python 3.13 DGPs:

1. **Contract entrypoint erasure (`public_api=frozenset()`):**
   Every valid submission defines exactly one contract entrypoint — either batch
   `generate(n[, shape])` or sequential `predict(earlier[, observed])` — validated before
   erasure. Because the runner invokes the entrypoint positionally, its name and parameter
   names are alpha-renamed alongside all other module bindings, and `PythonProgramScore`
   returns `entrypoint_name` so the runner executes `erased_source` byte-for-byte.
2. **Local import-alias erasure:**
   Single-segment `import numpy` and aliased `import numpy as np` (and `from M import f` /
   `from M import f as g`) canonicalize to the same erased private binding (`as _p_k`),
   while external module and imported symbol names remain charged in the external table.
3. **4-way Kraft-verified short-decimal float branch:**
   Extends `_kraft_float_bits` with a short-decimal branch (`scale` in `1..12`, exact
   IEEE-754 float64 round-trip) so clean decimal parameters such as `0.1` (10 bits) or
   `0.085` (22 bits) are not priced as 69-bit repeating binary64 mantissas.

Static import and syntax checks here are reproducibility and lint filters only; OS/kernel
confinement in the runner is the sole security boundary.

Stdlib-only (Python 3.10+).
"""

from __future__ import annotations

import ast
import hashlib
import heapq
import math
import struct
from collections import defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from enum import Enum, IntEnum
from fractions import Fraction
from typing import Any, TypeGuard

from .py313 import (
    BUILTIN_NAMES,
    NODE_FIELDS,
    VALUE_ATTRIBUTES,
    iter_fields,
    parse_source,
    write_source,
)

PROGRAM_V2_SCHEMA = "seed42-program/2"
DEFAULT_MAX_SOURCE_BYTES = 65_536
MAX_SHORT_DECIMAL_SCALE = 12


class ProgramMode(IntEnum):
    """Execution mode of a `seed42-program/2` module."""

    BATCH = 0
    SEQUENTIAL = 1


class ProgramErrorKind(str, Enum):
    """Typed failure categories for `seed42-program/2` static validation and scoring."""

    SYNTAX = "syntax"
    TOO_LARGE = "too_large"
    MISSING_ENTRYPOINT = "missing_entrypoint"
    AMBIGUOUS_ENTRYPOINT = "ambiguous_entrypoint"
    BAD_SIGNATURE = "bad_signature"
    DISALLOWED_IMPORT = "disallowed_import"
    DISALLOWED_SYNTAX = "disallowed_syntax"
    AST_ROUNDTRIP = "ast_roundtrip"


class PythonProgramError(ValueError):
    """A `seed42-program/2` source file failed parsing, validation, or canonical erasure."""

    def __init__(self, kind: ProgramErrorKind, detail: str) -> None:
        super().__init__(f"{kind.value}: {detail}")
        self.kind = kind
        self.detail = detail


@dataclass(frozen=True)
class PythonProgramScore:
    """Validated, canonicalized, Kraft-verified MDL score for one `seed42-program/2` module."""

    mode: ProgramMode
    entrypoint_arity: int
    erased_source: str
    entrypoint_name: str
    exact_bits: float
    program_bits: int
    imports: tuple[str, ...]
    source_sha256: str


DEFAULT_ALLOWED_IMPORTS: frozenset[str] = frozenset(
    {
        # Pure-computation Python 3.13 standard library subset
        "__future__",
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
        # Pinned scientific numeric stack (pure-math scipy submodules only)
        "numpy",
        "numpy.fft",
        "numpy.linalg",
        "numpy.polynomial",
        "numpy.random",
        "scipy.fft",
        "scipy.integrate",
        "scipy.interpolate",
        "scipy.linalg",
        "scipy.optimize",
        "scipy.signal",
        "scipy.special",
        "scipy.stats",
        # Seed42 stdlib R-compatibility helper
        "seed42_r",
    }
)

DEFAULT_BLOCKED_IMPORTS: frozenset[str] = frozenset(
    {
        # OS, filesystem, process, network, runtime introspection, and clocks
        "os",
        "posix",
        "nt",
        "sys",
        "io",
        "pathlib",
        "shutil",
        "tempfile",
        "glob",
        "subprocess",
        "socket",
        "ssl",
        "http",
        "urllib",
        "ftplib",
        "smtplib",
        "webbrowser",
        "ctypes",
        "_ctypes",
        "cffi",
        "pickle",
        "_pickle",
        "marshal",
        "shelve",
        "importlib",
        "runpy",
        "code",
        "codeop",
        "inspect",
        "dis",
        "ast",
        "gc",
        "builtins",
        "time",
        "datetime",
        "secrets",
        "multiprocessing",
        "threading",
        "concurrent",
        "asyncio",
        "signal",
        "resource",
        "fcntl",
        "pty",
        "termios",
        # Generic binary compressors & encodings
        "zlib",
        "bz2",
        "lzma",
        "gzip",
        "zipfile",
        "tarfile",
        "base64",
        "binascii",
        # Bundled dataset / network / internal packages
        "scipy.datasets",
        "scipy.io",
        "numpy.ctypeslib",
        "numpy.testing",
        "numpy.f2py",
        "numpy.distutils",
        "sklearn",
        "sklearn.datasets",
        "statsmodels",
        "statsmodels.datasets",
        "seaborn",
        "vega_datasets",
        "pydataset",
        "rdatasets",
        "nltk",
        "pooch",
        "requests",
        "httpx",
        "seed42",
        "random.SystemRandom",
    }
)

# Dangerous builtins flagged by fast static lint (OS confinement remains the real boundary).
_DISALLOWED_BUILTINS: frozenset[str] = frozenset(
    {
        "__import__",
        "breakpoint",
        "compile",
        "copyright",
        "credits",
        "eval",
        "exec",
        "exit",
        "globals",
        "help",
        "input",
        "license",
        "locals",
        "open",
        "quit",
        "vars",
    }
)

# Interpreter-internal and escape-gadget attributes flagged by fast static lint.
_DISALLOWED_ATTRIBUTES: frozenset[str] = frozenset(
    {
        "__builtins__",
        "__closure__",
        "__code__",
        "__globals__",
        "__import__",
        "__loader__",
        "__self__",
        "__spec__",
        "__subclasses__",
        "f_back",
        "f_builtins",
        "f_code",
        "f_globals",
        "f_locals",
        "gi_frame",
        "cr_frame",
        "ag_frame",
        "tb_frame",
    }
)

# Python 3.10 compatibility for Python 3.11+/3.12+ AST node classes.
_TRY_STAR_CLS: type[ast.AST] | None = getattr(ast, "TryStar", None)
_TRY_TYPES: tuple[type[ast.AST], ...] = (
    (ast.Try, _TRY_STAR_CLS) if _TRY_STAR_CLS is not None else (ast.Try,)
)
_TYPE_PARAM_TYPES: tuple[type[ast.AST], ...] = tuple(
    cls
    for cls in (
        getattr(ast, "TypeVar", None),
        getattr(ast, "ParamSpec", None),
        getattr(ast, "TypeVarTuple", None),
    )
    if cls is not None
)
_TYPE_ALIAS_CLS: type[ast.AST] | None = getattr(ast, "TypeAlias", None)

BUILTIN_NAME_SET: frozenset[str] = frozenset(BUILTIN_NAMES)
BUILTIN_INDEX_BITS: int = math.ceil(math.log2(len(BUILTIN_NAMES)))
BUILTIN_INDEX_BITS_EXACT: float = math.log2(len(BUILTIN_NAMES))

# Diagnostic builtin exceptions whose 0-arg constructor `Exc()` carries no semantic payload.
ERASABLE_BUILTIN_EXCEPTIONS: frozenset[str] = frozenset(
    {
        "Exception",
        "ArithmeticError",
        "AssertionError",
        "AttributeError",
        "BufferError",
        "EOFError",
        "FloatingPointError",
        "IndexError",
        "KeyError",
        "LookupError",
        "MemoryError",
        "NameError",
        "NotImplementedError",
        "OverflowError",
        "RecursionError",
        "ReferenceError",
        "RuntimeError",
        "TypeError",
        "UnboundLocalError",
        "ValueError",
        "ZeroDivisionError",
    }
)

# Prefix-free name category code (exact Kraft sum = 1/2 + 1/4 + 1/8 + 1/16 + 1/16 = 1).
NAME_CATEGORY_CODEWORDS: dict[str, str] = {
    "local": "0",
    "external": "10",
    "builtin": "110",
    "helper": "1110",
    "private": "1111",
}
NAME_CATEGORY_BITS: dict[str, int] = {k: len(v) for k, v in NAME_CATEGORY_CODEWORDS.items()}

# Prefix-free attribute category code (exact Kraft sum = 1/2 + 1/4 + 1/4 = 1).
ATTR_CATEGORY_CODEWORDS: dict[str, str] = {
    "private": "0",
    "pkg_internal": "10",
    "external": "11",
}
ATTR_CATEGORY_BITS: dict[str, int] = {k: len(v) for k, v in ATTR_CATEGORY_CODEWORDS.items()}

# Prefix-free literal type tags (exact Kraft sum = 1).
LITERAL_TYPE_CODEWORDS: dict[str, str] = {
    "int": "0",
    "str": "10",
    "float": "110",
    "singleton": "1110",
    "bytes": "11110",
    "complex": "11111",
}
LITERAL_TYPE_BITS: dict[str, int] = {k: len(v) for k, v in LITERAL_TYPE_CODEWORDS.items()}

# Prefix-free 4-way float branch codewords (exact Kraft sum = 1/2 + 1/4 + 1/8 + 1/8 = 1).
FLOAT_BRANCH_CODEWORDS: dict[str, str] = {
    "special": "0",
    "short_decimal": "10",
    "stripped_b64": "110",
    "full_b64": "111",
}
FLOAT_BRANCH_BITS: dict[str, int] = {k: len(v) for k, v in FLOAT_BRANCH_CODEWORDS.items()}

# Exact rational probability tables for raw scalar AST fields (each sums to 1).
FORMATTED_VALUE_CONVERSION_PROBS: dict[int, Fraction] = {
    -1: Fraction(1, 2),
    115: Fraction(1, 4),
    114: Fraction(1, 8),
    97: Fraction(1, 8),
}
FORMATTED_VALUE_CONVERSION_BITS: dict[int, float] = {
    k: -math.log2(float(p)) for k, p in FORMATTED_VALUE_CONVERSION_PROBS.items()
}

MATCH_SINGLETON_PROBS: dict[Any, Fraction] = {
    None: Fraction(1, 2),
    True: Fraction(3, 8),
    False: Fraction(1, 8),
}
MATCH_SINGLETON_BITS: dict[Any, float] = {
    k: -math.log2(float(p)) for k, p in MATCH_SINGLETON_PROBS.items()
}

COMPREHENSION_IS_ASYNC_PROBS: dict[int, Fraction] = {
    0: Fraction(15, 16),
    1: Fraction(1, 16),
}
COMPREHENSION_IS_ASYNC_BITS: dict[int, float] = {
    k: -math.log2(float(p)) for k, p in COMPREHENSION_IS_ASYNC_PROBS.items()
}

# Distinguishable special float table (11 entries -> 4-bit index, 2^4 = 16 >= 11).
SPECIAL_FINITE_FLOATS: tuple[float, ...] = (0.0, -0.0, 1.0, -1.0, 2.0, -2.0, 0.5, -0.5)
SPECIAL_FLOAT_LABELS: tuple[str, ...] = (
    "+0.0",
    "-0.0",
    "1.0",
    "-1.0",
    "2.0",
    "-2.0",
    "0.5",
    "-0.5",
    "+inf",
    "-inf",
    "nan",
)
SPECIAL_FLOAT_INDEX_BITS: int = math.ceil(math.log2(len(SPECIAL_FLOAT_LABELS)))

# Syntactic/erased AST fields always canonicalized to None/[] and never carrying payload.
_ERASED_SYNTAX_FIELDS: frozenset[str] = frozenset(
    {
        "type_comment",
        "type_ignores",
        "kind",
        "annotation",
        "returns",
        "simple",
    }
)

# Non-AST raw fields explicitly encoded by the scorer (verified against NODE_FIELDS).
_ENCODED_RAW_FIELDS: frozenset[tuple[str, str]] = frozenset(
    {
        ("Name", "id"),
        ("Attribute", "attr"),
        ("Constant", "value"),
        ("FunctionDef", "name"),
        ("AsyncFunctionDef", "name"),
        ("ClassDef", "name"),
        ("arg", "arg"),
        ("keyword", "arg"),
        ("alias", "name"),
        ("alias", "asname"),
        ("ImportFrom", "module"),
        ("ImportFrom", "level"),
        ("ExceptHandler", "name"),
        ("Global", "names"),
        ("Nonlocal", "names"),
        ("FormattedValue", "conversion"),
        ("comprehension", "is_async"),
        ("MatchClass", "kwd_attrs"),
        ("MatchSingleton", "value"),
        ("MatchAs", "name"),
        ("MatchStar", "name"),
        ("MatchMapping", "rest"),
        ("TypeVar", "name"),
        ("ParamSpec", "name"),
        ("TypeVarTuple", "name"),
        ("TypeAlias", "name"),
        # Legacy deprecated AST aliases still present in CPython 3.13 NODE_FIELDS
        ("Bytes", "s"),
        ("Str", "s"),
        ("Num", "n"),
        ("NameConstant", "value"),
        ("TypeIgnore", "lineno"),
        ("TypeIgnore", "tag"),
    }
)

_NULLABLE_AST_LIST_SLOTS: frozenset[tuple[str, str]] = frozenset(
    {
        ("Dict", "keys"),
        ("arguments", "kw_defaults"),
    }
)

_NONEMPTY_STMT_LIST_SLOTS: frozenset[tuple[str, str]] = frozenset(
    {
        ("FunctionDef", "body"),
        ("AsyncFunctionDef", "body"),
        ("ClassDef", "body"),
        ("If", "body"),
        ("For", "body"),
        ("AsyncFor", "body"),
        ("While", "body"),
        ("With", "body"),
        ("AsyncWith", "body"),
        ("Try", "body"),
        ("TryStar", "body"),
        ("ExceptHandler", "body"),
    }
)

_NONEMPTY_TARGETS_SLOTS: frozenset[tuple[str, str]] = frozenset({("Assign", "targets")})


# ----------------------------------------- Prefix Codes & Tree-Bigram PCFG
def _build_huffman_from_weights(weights: dict[str, int]) -> tuple[dict[str, str], dict[str, int]]:
    """Build deterministic canonical Huffman prefix code over every Python 3.13 AST node kind."""
    heap: list[tuple[int, str, Any]] = []
    for name in NODE_FIELDS:
        w = max(1, int(weights.get(name, 1)))
        heapq.heappush(heap, (w, name, name))

    while len(heap) > 1:
        w1, k1, n1 = heapq.heappop(heap)
        w2, k2, n2 = heapq.heappop(heap)
        heapq.heappush(heap, (w1 + w2, min(k1, k2), (n1, n2)))

    codewords: dict[str, str] = {}

    def _assign(node: Any, prefix: str) -> None:
        if isinstance(node, str):
            codewords[node] = prefix or "0"
            return
        left, right = node
        _assign(left, prefix + "0")
        _assign(right, prefix + "1")

    _assign(heap[0][2], "")
    lengths = {k: len(v) for k, v in codewords.items()}
    return codewords, lengths


def _is_prefix_free(codewords: list[str]) -> bool:
    s = sorted(codewords)
    return all(not b.startswith(a) for a, b in zip(s, s[1:]))


def _elias_gamma_nonneg(n: int) -> int:
    """Kraft-valid prefix code length for integer n >= 0 (encodes n + 1 >= 1)."""
    return 2 * (n + 1).bit_length() - 1


def _elias_delta_pos(m: int) -> int:
    """Kraft-valid prefix code length for integer m >= 1."""
    assert m >= 1
    bit_len = m.bit_length()
    return (2 * bit_len.bit_length() - 1) + (bit_len - 1)


def _zigzag_int_bits(n: int) -> int:
    """Exact-Kraft prefix code over all integers Z."""
    z = 0 if n == 0 else (2 * n - 1 if n > 0 else -2 * n)
    return _elias_delta_pos(z + 1)


_BASE_CLEAN_EXPR: dict[str, int] = {
    "Name": 65536,
    "Constant": 40960,
    "Attribute": 32768,
    "Call": 32768,
    "Subscript": 16384,
    "BinOp": 16384,
    "UnaryOp": 8192,
    "Compare": 4096,
    "Tuple": 8192,
    "List": 4096,
    "Dict": 2048,
    "JoinedStr": 2048,
    "Slice": 2048,
    "GeneratorExp": 2048,
    "ListComp": 2048,
    "Set": 1024,
    "DictComp": 512,
    "SetComp": 512,
    "Lambda": 512,
    "Starred": 512,
    "Await": 256,
    "Yield": 256,
    "YieldFrom": 256,
    "BoolOp": 512,
    "IfExp": 256,
    "NamedExpr": 1,
}

_BIGRAM_CONTEXT_WEIGHTS: dict[str, dict[str, int]] = {
    "root": {"Module": 65536},
    "stmt_body": {
        "Assign": 65536,
        "If": 65536,
        "Return": 65536,
        "Expr": 32768,
        "For": 32768,
        "AugAssign": 16384,
        "Raise": 16384,
        "FunctionDef": 16384,
        "ClassDef": 8192,
        "Try": 8192,
        "Import": 4096,
        "ImportFrom": 4096,
        "Pass": 4096,
        "Continue": 4096,
        "Break": 4096,
        "While": 4096,
        "With": 4096,
        "Assert": 2048,
        "Delete": 2048,
        "AnnAssign": 2048,
        "Global": 512,
        "Nonlocal": 512,
        "AsyncFunctionDef": 512,
        "AsyncFor": 256,
        "AsyncWith": 256,
        "Match": 256,
    },
    "if_orelse": {
        "If": 131072,
        "Return": 32768,
        "Assign": 32768,
        "Expr": 16384,
        "Raise": 16384,
        "AugAssign": 8192,
        "For": 8192,
        "Pass": 4096,
        "Break": 4096,
        "Continue": 4096,
        "Try": 2048,
        "While": 2048,
        "With": 2048,
        "Delete": 1024,
        "Assert": 1024,
    },
    "expr_stmt_value": {
        "Call": 262144,
        "Yield": 8192,
        "YieldFrom": 4096,
        "Await": 4096,
        "Constant": 1024,
        "BoolOp": 1,
        "IfExp": 1,
        "NamedExpr": 1,
        "ListComp": 1,
        "SetComp": 1,
        "DictComp": 1,
        "GeneratorExp": 1,
        "Tuple": 1,
        "List": 1,
        "Subscript": 1,
    },
    "ifexp_test": {
        "Compare": 65536,
        "Name": 65536,
        "Call": 32768,
        "UnaryOp": 32768,
        "Attribute": 32768,
        "BoolOp": 16384,
        "Subscript": 16384,
        "BinOp": 8192,
        "Constant": 4096,
        "IfExp": 1,
        "NamedExpr": 1,
        "ListComp": 1,
        "SetComp": 1,
        "DictComp": 1,
        "GeneratorExp": 1,
        "Lambda": 1,
    },
    "ifexp_branch": {
        "Name": 131072,
        "Constant": 131072,
        "Attribute": 65536,
        "Call": 65536,
        "Subscript": 32768,
        "BinOp": 32768,
        "UnaryOp": 16384,
        "Tuple": 16384,
        "List": 8192,
        "JoinedStr": 8192,
        "Dict": 4096,
        "Set": 2048,
        "IfExp": 1,
        "NamedExpr": 1,
        "BoolOp": 1,
        "ListComp": 1,
        "SetComp": 1,
        "DictComp": 1,
        "GeneratorExp": 1,
        "Lambda": 1,
    },
    "cond_test": {
        "Compare": 131072,
        "Name": 65536,
        "Call": 65536,
        "UnaryOp": 32768,
        "BoolOp": 32768,
        "Attribute": 32768,
        "Subscript": 16384,
        "BinOp": 8192,
        "Constant": 4096,
        "NamedExpr": 1,
        "IfExp": 1,
        "ListComp": 1,
        "DictComp": 1,
        "SetComp": 1,
        "Lambda": 1,
    },
    "boolop_value": {
        "Compare": 131072,
        "Name": 65536,
        "Call": 65536,
        "UnaryOp": 32768,
        "Attribute": 32768,
        "Subscript": 16384,
        "BoolOp": 8192,
        "BinOp": 8192,
        "Constant": 4096,
        "NamedExpr": 1,
        "IfExp": 1,
        "ListComp": 1,
        "SetComp": 1,
        "DictComp": 1,
        "GeneratorExp": 1,
        "Tuple": 1,
        "List": 1,
        "Dict": 1,
        "Lambda": 1,
    },
    "subscript_value": {
        "Name": 131072,
        "Attribute": 65536,
        "Subscript": 32768,
        "Call": 16384,
        "Constant": 2048,
        "BinOp": 1024,
        "ListComp": 1,
        "Tuple": 1,
        "List": 1,
        "Dict": 1,
        "IfExp": 1,
        "NamedExpr": 1,
        "BoolOp": 1,
        "GeneratorExp": 1,
    },
    "comp_elt": {
        "Name": 131072,
        "Attribute": 65536,
        "Call": 65536,
        "Subscript": 32768,
        "BinOp": 32768,
        "Tuple": 32768,
        "UnaryOp": 16384,
        "Constant": 16384,
        "JoinedStr": 8192,
        "List": 4096,
        "Dict": 2048,
        "Compare": 2048,
        "NamedExpr": 1,
        "IfExp": 1,
        "BoolOp": 1,
        "ListComp": 1,
        "SetComp": 1,
        "DictComp": 1,
        "GeneratorExp": 1,
        "Lambda": 1,
    },
    "return_value": {
        "Name": 131072,
        "Constant": 65536,
        "Call": 65536,
        "BinOp": 32768,
        "Attribute": 32768,
        "Tuple": 32768,
        "Subscript": 16384,
        "UnaryOp": 16384,
        "Compare": 16384,
        "List": 8192,
        "Dict": 8192,
        "JoinedStr": 4096,
        "GeneratorExp": 4096,
        "ListComp": 4096,
        "Set": 2048,
        "DictComp": 1024,
        "SetComp": 1024,
        "Lambda": 512,
        "IfExp": 128,
        "BoolOp": 128,
        "NamedExpr": 1,
    },
    "container_elt": {
        "Name": 131072,
        "Constant": 131072,
        "Attribute": 65536,
        "Call": 65536,
        "Subscript": 32768,
        "BinOp": 32768,
        "UnaryOp": 16384,
        "Tuple": 16384,
        "List": 8192,
        "Dict": 4096,
        "JoinedStr": 4096,
        "Starred": 4096,
        "Compare": 2048,
        "NamedExpr": 1,
        "IfExp": 1,
        "BoolOp": 1,
        "ListComp": 1,
        "SetComp": 1,
        "DictComp": 1,
        "GeneratorExp": 1,
    },
    "call_arg": {
        "Name": 131072,
        "Constant": 131072,
        "Attribute": 65536,
        "Call": 65536,
        "Subscript": 32768,
        "BinOp": 32768,
        "UnaryOp": 16384,
        "Tuple": 16384,
        "List": 8192,
        "Dict": 8192,
        "GeneratorExp": 8192,
        "ListComp": 4096,
        "JoinedStr": 8192,
        "Starred": 4096,
        "Compare": 4096,
        "Lambda": 2048,
        "Set": 2048,
        "NamedExpr": 1,
        "IfExp": 1,
        "BoolOp": 1,
    },
    "general_expr": _BASE_CLEAN_EXPR,
    "ctx_slot": {
        "Load": 131072,
        "Store": 32768,
        "Del": 2048,
    },
    "op_slot": {
        "Eq": 16384,
        "NotEq": 8192,
        "Lt": 8192,
        "LtE": 8192,
        "Gt": 8192,
        "GtE": 8192,
        "Add": 16384,
        "Sub": 16384,
        "Mult": 16384,
        "Div": 8192,
        "FloorDiv": 8192,
        "Mod": 8192,
        "Pow": 4096,
        "BitAnd": 8192,
        "BitOr": 8192,
        "BitXor": 4096,
        "LShift": 8192,
        "RShift": 8192,
        "And": 16384,
        "Or": 16384,
        "Not": 16384,
        "USub": 16384,
        "Invert": 4096,
        "UAdd": 1024,
        "In": 16384,
        "NotIn": 8192,
        "Is": 16384,
        "IsNot": 16384,
        "MatMult": 512,
    },
    "struct_slot": {
        "arguments": 65536,
        "arg": 131072,
        "alias": 32768,
        "ExceptHandler": 16384,
        "withitem": 8192,
        "comprehension": 16384,
        "keyword": 32768,
        "FormattedValue": 16384,
        "Constant": 16384,
        "match_case": 2048,
    },
    "target_slot": {
        "Name": 131072,
        "Attribute": 32768,
        "Subscript": 16384,
        "Tuple": 32768,
        "List": 4096,
        "Starred": 2048,
    },
}

BIGRAM_PCFG_CODEWORDS: dict[str, dict[str, str]] = {}
BIGRAM_PCFG_BITS: dict[str, dict[str, int]] = {}
for _ctx_name, _ctx_weights in _BIGRAM_CONTEXT_WEIGHTS.items():
    _cw, _bl = _build_huffman_from_weights(_ctx_weights)
    BIGRAM_PCFG_CODEWORDS[_ctx_name] = _cw
    BIGRAM_PCFG_BITS[_ctx_name] = _bl


def classify_parent_slot(parent_type: str, field_name: str) -> str:
    """Deterministic mapping from `(parent_ast_type, field_name)` to a bigram PCFG context."""
    if parent_type == "<ROOT>":
        return "root"
    if field_name == "ctx":
        return "ctx_slot"
    if field_name in ("op", "ops"):
        return "op_slot"
    if field_name in (
        "args",
        "posonlyargs",
        "kwonlyargs",
        "vararg",
        "kwarg",
        "names",
        "handlers",
        "items",
        "generators",
        "keywords",
        "cases",
    ) and parent_type in (
        "FunctionDef",
        "AsyncFunctionDef",
        "Lambda",
        "arguments",
        "Import",
        "ImportFrom",
        "Try",
        "TryStar",
        "With",
        "AsyncWith",
        "ListComp",
        "SetComp",
        "DictComp",
        "GeneratorExp",
        "Call",
        "ClassDef",
        "Match",
    ):
        if parent_type == "Call" and field_name == "args":
            return "call_arg"
        return "struct_slot"
    if parent_type == "JoinedStr" and field_name == "values":
        return "struct_slot"
    if field_name == "orelse" and parent_type == "If":
        return "if_orelse"
    if field_name in ("body", "orelse", "finalbody") and parent_type in (
        "Module",
        "FunctionDef",
        "AsyncFunctionDef",
        "ClassDef",
        "If",
        "For",
        "AsyncFor",
        "While",
        "With",
        "AsyncWith",
        "Try",
        "TryStar",
        "ExceptHandler",
        "match_case",
    ):
        return "stmt_body"
    if parent_type == "Expr" and field_name == "value":
        return "expr_stmt_value"
    if parent_type == "IfExp":
        return "ifexp_test" if field_name == "test" else "ifexp_branch"
    if (parent_type in ("If", "While", "Assert") and field_name == "test") or (
        parent_type == "comprehension" and field_name == "ifs"
    ):
        return "cond_test"
    if parent_type == "BoolOp" and field_name == "values":
        return "boolop_value"
    if parent_type == "Subscript" and field_name == "value":
        return "subscript_value"
    if parent_type in ("ListComp", "SetComp", "GeneratorExp") and field_name == "elt":
        return "comp_elt"
    if parent_type == "DictComp" and field_name in ("key", "value"):
        return "comp_elt"
    if parent_type == "Return" and field_name == "value":
        return "return_value"
    if (parent_type in ("Tuple", "List", "Set") and field_name == "elts") or (
        parent_type == "Dict" and field_name in ("keys", "values")
    ):
        return "container_elt"
    if (parent_type == "Call" and field_name == "args") or (
        parent_type == "keyword" and field_name == "value"
    ):
        return "call_arg"
    if field_name in ("target", "targets") and parent_type in (
        "Assign",
        "AugAssign",
        "AnnAssign",
        "For",
        "AsyncFor",
        "comprehension",
        "Delete",
        "NamedExpr",
    ):
        return "target_slot"
    return "general_expr"


def _audit_ast_field_completeness() -> list[str]:
    """Verify every non-AST raw field in Python 3.13 `NODE_FIELDS` is erased or explicitly priced."""
    ast_child_fields: frozenset[str] = frozenset(
        {
            "target",
            "targets",
            "value",
            "values",
            "left",
            "right",
            "op",
            "ops",
            "operand",
            "comparators",
            "test",
            "body",
            "orelse",
            "finalbody",
            "handlers",
            "type",
            "exc",
            "cause",
            "msg",
            "func",
            "args",
            "keywords",
            "posonlyargs",
            "kwonlyargs",
            "vararg",
            "kwarg",
            "defaults",
            "kw_defaults",
            "bases",
            "decorator_list",
            "elts",
            "keys",
            "elt",
            "key",
            "generators",
            "iter",
            "ifs",
            "items",
            "context_expr",
            "optional_vars",
            "slice",
            "lower",
            "upper",
            "step",
            "ctx",
            "format_spec",
            "subject",
            "cases",
            "pattern",
            "patterns",
            "guard",
            "cls",
            "kwd_patterns",
            "type_params",
            "bound",
            "default_value",
            "argtypes",
        }
    )
    unaccounted: list[str] = []
    for cname, fields in NODE_FIELDS.items():
        for fname in fields:
            if fname in _ERASED_SYNTAX_FIELDS:
                continue
            if (cname, fname) in _ENCODED_RAW_FIELDS:
                continue
            if fname in ast_child_fields:
                continue
            if cname in ("Import", "ImportFrom") and fname == "names":
                continue
            unaccounted.append(f"{cname}.{fname}")
    return sorted(unaccounted)


def verify_kraft_inequality() -> dict[str, Any]:
    """Verify exact rational Kraft's inequality (`sum 2^{-l_i} <= 1`) and field completeness.

    Raises `AssertionError` if any prefix table, literal code, or AST field accounting fails.
    """
    per_context: dict[str, dict[str, Any]] = {}
    all_ctx_ok = True
    for ctx_name, bits_map in BIGRAM_PCFG_BITS.items():
        ksum = sum(Fraction(1, 1 << b) for b in bits_map.values())
        pfree = _is_prefix_free(list(BIGRAM_PCFG_CODEWORDS[ctx_name].values()))
        ok = (ksum == Fraction(1, 1)) and pfree
        if not ok:
            all_ctx_ok = False
        per_context[ctx_name] = {
            "kraft_sum": str(ksum),
            "prefix_free": pfree,
            "ok": ok,
        }

    cat_kraft = sum(Fraction(1, 1 << b) for b in NAME_CATEGORY_BITS.values())
    cat_pfree = _is_prefix_free(list(NAME_CATEGORY_CODEWORDS.values()))

    attr_cat_kraft = sum(Fraction(1, 1 << b) for b in ATTR_CATEGORY_BITS.values())
    attr_cat_pfree = _is_prefix_free(list(ATTR_CATEGORY_CODEWORDS.values()))

    lit_type_kraft = sum(Fraction(1, 1 << b) for b in LITERAL_TYPE_BITS.values())
    lit_type_pfree = _is_prefix_free(list(LITERAL_TYPE_CODEWORDS.values()))

    float_branch_kraft = sum(Fraction(1, 1 << b) for b in FLOAT_BRANCH_BITS.values())
    float_branch_pfree = _is_prefix_free(list(FLOAT_BRANCH_CODEWORDS.values()))

    conv_kraft = sum(FORMATTED_VALUE_CONVERSION_PROBS.values())
    match_sing_kraft = sum(MATCH_SINGLETON_PROBS.values())
    comp_async_kraft = sum(COMPREHENSION_IS_ASYNC_PROBS.values())

    int_partial = sum(Fraction(1, 1 << _zigzag_int_bits(n)) for n in range(-512, 513))
    gamma_partial = sum(Fraction(1, 1 << _elias_gamma_nonneg(k)) for k in range(1024))
    short_dec_scale_sum = sum(
        Fraction(1, 1 << _elias_gamma_nonneg(s - 1)) for s in range(1, MAX_SHORT_DECIMAL_SCALE + 1)
    )

    # Exact 4-way float Kraft upper bound:
    # '0' (special 11/16) + '10' (short decimal <= scale_sum * 1) + '110' (stripped 53/64) + '111' (full 1)
    special_float_slots_ok = len(SPECIAL_FLOAT_LABELS) <= (1 << SPECIAL_FLOAT_INDEX_BITS)
    float_special_kraft = Fraction(len(SPECIAL_FLOAT_LABELS), 1 << (1 + SPECIAL_FLOAT_INDEX_BITS))
    float_short_dec_kraft = Fraction(1, 4) * short_dec_scale_sum
    float_stripped_kraft = Fraction(53, 512)
    float_full_kraft = Fraction(1, 8)
    float_kraft_upper = (
        float_special_kraft + float_short_dec_kraft + float_stripped_kraft + float_full_kraft
    )
    # Conservative bound replacing short_dec_scale_sum with 1 (exact fraction 421/512)
    float_kraft_bound = float_special_kraft + Fraction(1, 4) + float_stripped_kraft + float_full_kraft

    singleton_kraft = Fraction(4, 4)
    builtin_kraft = Fraction(len(BUILTIN_NAMES), 1 << BUILTIN_INDEX_BITS)
    opt_kraft = Fraction(1, 2) + Fraction(1, 2)
    byte_kraft = Fraction(256, 1 << 8)

    unaccounted_fields = _audit_ast_field_completeness()
    fields_complete = len(unaccounted_fields) == 0

    checks: dict[str, bool] = {
        "all_contexts_exact_kraft_1": all_ctx_ok,
        "name_category_kraft": cat_kraft == 1 and cat_pfree,
        "attr_category_kraft": attr_cat_kraft == 1 and attr_cat_pfree,
        "literal_type_kraft": lit_type_kraft == 1 and lit_type_pfree,
        "float_branch_kraft": float_branch_kraft == 1 and float_branch_pfree,
        "float_total_kraft": special_float_slots_ok
        and float_kraft_upper <= 1
        and float_kraft_bound == Fraction(421, 512),
        "formatted_value_conversion_kraft": conv_kraft == 1,
        "match_singleton_kraft": match_sing_kraft == 1,
        "comprehension_is_async_kraft": comp_async_kraft == 1,
        "int_partial_kraft": int_partial <= 1,
        "gamma_partial_kraft": gamma_partial <= 1,
        "short_decimal_scale_kraft": short_dec_scale_sum <= 1,
        "singleton_kraft": singleton_kraft == 1,
        "builtin_kraft": builtin_kraft <= 1,
        "opt_kraft": opt_kraft == 1,
        "byte_kraft": byte_kraft == 1,
        "all_ast_fields_accounted_for": fields_complete,
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise AssertionError(
            f"Kraft inequality or AST field completeness check failed: {failed} "
            f"(unaccounted_fields={unaccounted_fields})"
        )

    return {
        "all_valid": True,
        "ast_type_count": len(NODE_FIELDS),
        "num_bigram_contexts": len(BIGRAM_PCFG_BITS),
        "float_kraft_upper": str(float_kraft_upper),
        "float_kraft_bound": str(float_kraft_bound),
        "short_decimal_scale_kraft": str(short_dec_scale_sum),
        "builtin_vocab_size": len(BUILTIN_NAMES),
        "unaccounted_fields": unaccounted_fields,
        "contexts": per_context,
    }


# ----------------------------------------- Validation (Imports, Lint, Entrypoint)
def _is_private_name(name: str) -> bool:
    return name.startswith("_") and not (name.startswith("__") and name.endswith("__"))


def _is_dunder_name(name: str) -> bool:
    return len(name) >= 4 and name.startswith("__") and name.endswith("__")


def _matches_module_prefix(name: str, prefixes: frozenset[str]) -> bool:
    if name in prefixes:
        return True
    cur = name
    while "." in cur:
        cur = cur.rpartition(".")[0]
        if cur in prefixes:
            return True
    return False


def _validate_and_collect_imports(
    tree: ast.Module,
    allowed_imports: frozenset[str],
    blocked_imports: frozenset[str],
) -> tuple[str, ...]:
    """Validate every import statement against allowlist/blocklist and return sorted runtime imports."""
    collected: set[str] = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                mod = alias.name
                if _matches_module_prefix(mod, blocked_imports):
                    raise PythonProgramError(
                        ProgramErrorKind.DISALLOWED_IMPORT,
                        f"blocked import {mod!r}",
                    )
                if not _matches_module_prefix(mod, allowed_imports):
                    raise PythonProgramError(
                        ProgramErrorKind.DISALLOWED_IMPORT,
                        f"import {mod!r} is not in allowed imports",
                    )
                if mod != "__future__":
                    collected.add(mod)

        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                raise PythonProgramError(
                    ProgramErrorKind.DISALLOWED_IMPORT,
                    "relative imports are not allowed in single-file programs",
                )
            mod = node.module or ""
            if not mod:
                raise PythonProgramError(
                    ProgramErrorKind.DISALLOWED_IMPORT,
                    "empty module in from-import",
                )
            if mod == "__future__":
                for alias in node.names:
                    if alias.name != "annotations" or alias.asname is not None:
                        raise PythonProgramError(
                            ProgramErrorKind.DISALLOWED_IMPORT,
                            f"unsupported __future__ import {alias.name!r}",
                        )
                continue

            if _matches_module_prefix(mod, blocked_imports):
                raise PythonProgramError(
                    ProgramErrorKind.DISALLOWED_IMPORT,
                    f"blocked import {mod!r}",
                )

            mod_allowed = _matches_module_prefix(mod, allowed_imports)
            for alias in node.names:
                if alias.name == "*":
                    raise PythonProgramError(
                        ProgramErrorKind.DISALLOWED_IMPORT,
                        f"star import from {mod!r} is not allowed",
                    )
                if alias.name.startswith("_"):
                    raise PythonProgramError(
                        ProgramErrorKind.DISALLOWED_IMPORT,
                        f"importing private symbol {mod}.{alias.name} is not allowed",
                    )
                full = f"{mod}.{alias.name}"
                if _matches_module_prefix(full, blocked_imports) or alias.name in blocked_imports:
                    raise PythonProgramError(
                        ProgramErrorKind.DISALLOWED_IMPORT,
                        f"blocked import {full!r}",
                    )
                if full in allowed_imports:
                    collected.add(full)
                elif mod_allowed:
                    collected.add(mod)
                else:
                    raise PythonProgramError(
                        ProgramErrorKind.DISALLOWED_IMPORT,
                        f"import {full!r} is not in allowed imports",
                    )

    return tuple(sorted(collected))


def _lint_disallowed_syntax(tree: ast.Module) -> None:
    """Fast static lint rejecting disallowed builtins and runtime-introspection attributes."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in _DISALLOWED_BUILTINS:
            raise PythonProgramError(
                ProgramErrorKind.DISALLOWED_SYNTAX,
                f"disallowed builtin {node.id!r}",
            )
        if isinstance(node, ast.Attribute) and node.attr in _DISALLOWED_ATTRIBUTES:
            raise PythonProgramError(
                ProgramErrorKind.DISALLOWED_SYNTAX,
                f"disallowed attribute {node.attr!r}",
            )


def _own_scope(stmts: Iterable[ast.AST]) -> Iterator[ast.AST]:
    """Yield AST nodes belonging directly to a body, without descending into nested defs/lambdas."""
    queue: list[ast.AST] = list(stmts)
    for node in queue:
        yield node
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            queue.extend(ast.iter_child_nodes(node))


def _validate_entrypoint(tree: ast.Module) -> tuple[ProgramMode, str, int]:
    """Validate that `tree` defines exactly one contract entrypoint (`generate` or `predict`)."""
    entry_names = ("generate", "predict")
    defs: dict[str, list[ast.FunctionDef | ast.AsyncFunctionDef]] = {"generate": [], "predict": []}
    other_bindings: set[str] = set()

    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) and stmt.name in defs:
            defs[stmt.name].append(stmt)
        else:
            for sub in _own_scope([stmt]):
                if isinstance(sub, ast.ClassDef) and sub.name in entry_names:
                    other_bindings.add(sub.name)
                elif (
                    isinstance(sub, ast.Name)
                    and isinstance(sub.ctx, (ast.Store, ast.Del))
                    and sub.id in entry_names
                ):
                    other_bindings.add(sub.id)
                elif isinstance(sub, (ast.Import, ast.ImportFrom)):
                    for alias in sub.names:
                        bound = alias.asname or alias.name.split(".")[0]
                        if bound in entry_names:
                            other_bindings.add(bound)

    found_names = {
        name for name in entry_names if defs[name] or name in other_bindings
    }
    if not found_names:
        raise PythonProgramError(
            ProgramErrorKind.MISSING_ENTRYPOINT,
            "program must define either top-level generate(n[, shape]) or predict(earlier[, observed])",
        )
    if len(found_names) > 1:
        raise PythonProgramError(
            ProgramErrorKind.AMBIGUOUS_ENTRYPOINT,
            "program must not define both generate and predict",
        )

    orig_name = next(iter(found_names))
    if orig_name in other_bindings and not defs[orig_name]:
        raise PythonProgramError(
            ProgramErrorKind.BAD_SIGNATURE,
            f"entrypoint {orig_name!r} must be a top-level def statement",
        )
    if len(defs[orig_name]) > 1 or orig_name in other_bindings:
        raise PythonProgramError(
            ProgramErrorKind.AMBIGUOUS_ENTRYPOINT,
            f"entrypoint {orig_name!r} is defined or rebound more than once",
        )

    fn = defs[orig_name][0]
    if isinstance(fn, ast.AsyncFunctionDef):
        raise PythonProgramError(
            ProgramErrorKind.BAD_SIGNATURE,
            f"entrypoint {orig_name!r} must not be async",
        )
    if fn.decorator_list:
        raise PythonProgramError(
            ProgramErrorKind.BAD_SIGNATURE,
            f"entrypoint {orig_name!r} must not use decorators",
        )
    if any(isinstance(sub, (ast.Yield, ast.YieldFrom)) for sub in _own_scope(fn.body)):
        raise PythonProgramError(
            ProgramErrorKind.BAD_SIGNATURE,
            f"entrypoint {orig_name!r} must return a value, not yield",
        )

    args = fn.args
    if args.vararg is not None or args.kwarg is not None or args.kwonlyargs:
        raise PythonProgramError(
            ProgramErrorKind.BAD_SIGNATURE,
            f"entrypoint {orig_name!r} must accept only 1 or 2 positional parameters",
        )
    arity = len(args.posonlyargs) + len(args.args)
    if arity not in (1, 2):
        raise PythonProgramError(
            ProgramErrorKind.BAD_SIGNATURE,
            f"entrypoint {orig_name!r} must take 1 or 2 positional arguments, got {arity}",
        )

    mode = ProgramMode.BATCH if orig_name == "generate" else ProgramMode.SEQUENTIAL
    return mode, orig_name, arity


# ----------------------------------------- Canonical Erasure (Single Module)
def _is_docstring_stmt(stmt: ast.stmt) -> bool:
    return (
        isinstance(stmt, ast.Expr)
        and isinstance(stmt.value, ast.Constant)
        and isinstance(stmt.value.value, str)
    )


def _is_future_annotations_import(stmt: ast.stmt) -> bool:
    return (
        isinstance(stmt, ast.ImportFrom)
        and stmt.level == 0
        and stmt.module == "__future__"
        and len(stmt.names) == 1
        and stmt.names[0].name == "annotations"
        and stmt.names[0].asname is None
    )


class _LocalName(str):
    """Marker subclass for local variables and parameters renamed by the canonicalizer."""


def _is_local_canon(name: str) -> bool:
    return isinstance(name, _LocalName)


def _strip_docstrings_and_annotations(tree: ast.Module) -> ast.Module:
    """Strip docstrings, `from __future__ import annotations`, and type annotations."""

    class _Stripper(ast.NodeTransformer):
        def _clean_body(
            self, body: list[ast.stmt], *, strip_doc: bool, strip_future: bool = False
        ) -> list[ast.stmt]:
            stmts = list(body)
            if strip_doc and stmts and _is_docstring_stmt(stmts[0]):
                stmts = stmts[1:]
            out: list[ast.stmt] = []
            for stmt in stmts:
                if strip_future and _is_future_annotations_import(stmt):
                    continue
                res = self.visit(stmt)
                if res is None:
                    continue
                if isinstance(res, list):
                    out.extend(res)
                else:
                    out.append(res)
            return out or [ast.Pass()]

        def visit_Module(self, node: ast.Module) -> ast.Module:
            node.body = self._clean_body(node.body, strip_doc=True, strip_future=True)
            node.type_ignores = []
            return node

        def visit_ClassDef(self, node: ast.ClassDef) -> ast.ClassDef:
            node.bases = [self.visit(b) for b in node.bases]
            node.keywords = [self.visit(k) for k in node.keywords]
            node.decorator_list = [self.visit(d) for d in node.decorator_list]
            node.body = self._clean_body(node.body, strip_doc=True)
            return node

        def _visit_fn(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> ast.AST:
            node.returns = None
            node.type_comment = None
            node.args = self.visit(node.args)
            node.decorator_list = [self.visit(d) for d in node.decorator_list]
            node.body = self._clean_body(node.body, strip_doc=True)
            return node

        visit_FunctionDef = _visit_fn
        visit_AsyncFunctionDef = _visit_fn

        def visit_arg(self, node: ast.arg) -> ast.arg:
            node.annotation = None
            node.type_comment = None
            return node

        def visit_Assign(self, node: ast.Assign) -> ast.Assign:
            node.type_comment = None
            self.generic_visit(node)
            return node

        def visit_For(self, node: ast.For) -> ast.For:
            node.type_comment = None
            node.target = self.visit(node.target)
            node.iter = self.visit(node.iter)
            node.body = self._clean_body(node.body, strip_doc=False)
            if node.orelse:
                node.orelse = self._clean_body(node.orelse, strip_doc=False)
            return node

        def visit_AsyncFor(self, node: ast.AsyncFor) -> ast.AsyncFor:
            node.type_comment = None
            node.target = self.visit(node.target)
            node.iter = self.visit(node.iter)
            node.body = self._clean_body(node.body, strip_doc=False)
            if node.orelse:
                node.orelse = self._clean_body(node.orelse, strip_doc=False)
            return node

        def visit_While(self, node: ast.While) -> ast.While:
            node.test = self.visit(node.test)
            node.body = self._clean_body(node.body, strip_doc=False)
            if node.orelse:
                node.orelse = self._clean_body(node.orelse, strip_doc=False)
            return node

        def visit_If(self, node: ast.If) -> ast.If:
            node.test = self.visit(node.test)
            node.body = self._clean_body(node.body, strip_doc=False)
            if node.orelse:
                node.orelse = self._clean_body(node.orelse, strip_doc=False)
            return node

        def visit_With(self, node: ast.With) -> ast.With:
            node.type_comment = None
            node.items = [self.visit(it) for it in node.items]
            node.body = self._clean_body(node.body, strip_doc=False)
            return node

        def visit_AsyncWith(self, node: ast.AsyncWith) -> ast.AsyncWith:
            node.type_comment = None
            node.items = [self.visit(it) for it in node.items]
            node.body = self._clean_body(node.body, strip_doc=False)
            return node

        def _visit_try(self, node: Any) -> Any:
            node.body = self._clean_body(node.body, strip_doc=False)
            for h in node.handlers:
                if h.type is not None:
                    h.type = self.visit(h.type)
                h.body = self._clean_body(h.body, strip_doc=False)
            if node.orelse:
                node.orelse = self._clean_body(node.orelse, strip_doc=False)
            if node.finalbody:
                node.finalbody = self._clean_body(node.finalbody, strip_doc=False)
            return node

        visit_Try = _visit_try
        if _TRY_STAR_CLS is not None:
            visit_TryStar = _visit_try

        def visit_Match(self, node: ast.Match) -> ast.Match:
            node.subject = self.visit(node.subject)
            for c in node.cases:
                c.pattern = self.visit(c.pattern)
                if c.guard is not None:
                    c.guard = self.visit(c.guard)
                c.body = self._clean_body(c.body, strip_doc=False)
            return node

        def visit_Constant(self, node: ast.Constant) -> ast.Constant:
            node.kind = None
            return node

        def visit_AnnAssign(self, node: ast.AnnAssign) -> ast.AST | None:
            if node.value is None:
                return None
            assign = ast.Assign(targets=[self.visit(node.target)], value=self.visit(node.value))
            return ast.copy_location(assign, node)

    stripped = _Stripper().visit(tree)
    assert isinstance(stripped, ast.Module)
    return ast.fix_missing_locations(stripped)


def _collect_all_bound_names(tree: ast.Module) -> dict[str, int]:
    counts: dict[str, int] = {}

    def _bump(name: str | None) -> None:
        if name:
            counts[name] = counts.get(name, 0) + 1

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            _bump(node.name)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            _bump(node.id)
        elif isinstance(node, ast.arg):
            _bump(node.arg)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            _bump(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                if alias.name != "*":
                    _bump(alias.asname or alias.name.split(".")[0])
        elif isinstance(node, (ast.MatchAs, ast.MatchStar)) and node.name:
            _bump(node.name)
        elif isinstance(node, ast.MatchMapping) and node.rest:
            _bump(node.rest)
    return counts


def _resolve_erasable_exceptions(tree: ast.Module) -> frozenset[str]:
    """Identify unshadowed diagnostic builtin exceptions and trivial custom subclasses."""
    bound_counts = _collect_all_bound_names(tree)
    has_dunder_mut = False
    mutated_attrs: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and isinstance(node.ctx, (ast.Store, ast.Del)):
            mutated_attrs.add(node.attr)
            if _is_dunder_name(node.attr):
                has_dunder_mut = True

    safe: set[str] = {
        name for name in ERASABLE_BUILTIN_EXCEPTIONS if bound_counts.get(name, 0) == 0
    }
    if not has_dunder_mut:
        changed = True
        while changed:
            changed = False
            for stmt in tree.body:
                if (
                    isinstance(stmt, ast.ClassDef)
                    and stmt.name not in safe
                    and bound_counts.get(stmt.name, 0) == 1
                    and stmt.name not in mutated_attrs
                    and not stmt.decorator_list
                    and not stmt.keywords
                    and stmt.bases
                    and all(isinstance(b, ast.Name) and b.id in safe for b in stmt.bases)
                    and all(isinstance(s, ast.Pass) or _is_docstring_stmt(s) for s in stmt.body)
                ):
                    safe.add(stmt.name)
                    changed = True
    return frozenset(safe)


def _is_pure_str_const_expr(expr: ast.AST) -> bool:
    if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
        return True
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Add):
        return _is_pure_str_const_expr(expr.left) and _is_pure_str_const_expr(expr.right)
    return False


def _erase_safe_raises_in_module(tree: ast.Module, safe_exc_names: frozenset[str]) -> None:
    """Normalize safe `raise Exc(...)` / `raise Exc` -> `raise Exc()` in place."""

    def _is_erasable_raise(node: ast.Raise) -> bool:
        if isinstance(node.exc, ast.Name) and node.exc.id in safe_exc_names:
            return True
        if (
            isinstance(node.exc, ast.Call)
            and isinstance(node.exc.func, ast.Name)
            and node.exc.func.id in safe_exc_names
        ):
            return True
        return False

    def _find_dead_msg_assign_ids(fn_body: list[ast.stmt]) -> set[int]:
        assigns_by_var: dict[str, list[ast.Assign]] = defaultdict(list)
        store_counts: dict[str, int] = defaultdict(int)
        read_in_raise: set[str] = set()
        read_outside: set[str] = set()
        nonlocal_or_global: set[str] = set()

        def _scan(node: ast.AST, in_raise_args: bool) -> None:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load):
                        read_outside.add(sub.id)
                return
            if isinstance(node, (ast.Global, ast.Nonlocal)):
                nonlocal_or_global.update(node.names)
                return
            if isinstance(node, ast.Assign):
                if len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                    vname = node.targets[0].id
                    store_counts[vname] += 1
                    assigns_by_var[vname].append(node)
                    _scan(node.value, False)
                    return
                for t in node.targets:
                    for sub in ast.walk(t):
                        if isinstance(sub, ast.Name) and isinstance(sub.ctx, (ast.Store, ast.Del)):
                            store_counts[sub.id] += 1
                _scan(node.value, False)
                return
            if isinstance(node, ast.AugAssign):
                if isinstance(node.target, ast.Name):
                    store_counts[node.target.id] += 1
                    read_outside.add(node.target.id)
                _scan(node.value, False)
                return
            if isinstance(node, ast.Raise) and _is_erasable_raise(node):
                if isinstance(node.exc, ast.Call):
                    for a in node.exc.args:
                        _scan(a, True)
                    for kw in node.exc.keywords:
                        _scan(kw.value, True)
                if node.cause is not None:
                    _scan(node.cause, False)
                return
            if isinstance(node, ast.Name):
                if isinstance(node.ctx, ast.Load):
                    (read_in_raise if in_raise_args else read_outside).add(node.id)
                elif isinstance(node.ctx, (ast.Store, ast.Del)):
                    store_counts[node.id] += 1
                return
            for ch in ast.iter_child_nodes(node):
                _scan(ch, in_raise_args)

        for s in fn_body:
            _scan(s, False)

        dead_ids: set[int] = set()
        for vname, assigns in assigns_by_var.items():
            if (
                vname in read_in_raise
                and vname not in read_outside
                and vname not in nonlocal_or_global
                and store_counts[vname] == len(assigns)
                and all(_is_pure_str_const_expr(a.value) for a in assigns)
            ):
                for a in assigns:
                    dead_ids.add(id(a))
        return dead_ids

    def _transform_stmts(stmts: list[ast.stmt], dead_assign_ids: set[int]) -> list[ast.stmt]:
        out: list[ast.stmt] = []
        for stmt in stmts:
            if isinstance(stmt, ast.Assign) and id(stmt) in dead_assign_ids:
                continue
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                stmt.body = _transform_stmts(stmt.body, _find_dead_msg_assign_ids(stmt.body))
                out.append(stmt)
                continue
            if isinstance(stmt, ast.ClassDef):
                stmt.body = _transform_stmts(stmt.body, set())
                out.append(stmt)
                continue
            if isinstance(stmt, ast.Raise) and _is_erasable_raise(stmt):
                if isinstance(stmt.exc, ast.Name):
                    stmt.exc = ast.copy_location(
                        ast.Call(func=stmt.exc, args=[], keywords=[]), stmt.exc
                    )
                elif isinstance(stmt.exc, ast.Call) and (stmt.exc.args or stmt.exc.keywords):
                    stmt.exc.args = []
                    stmt.exc.keywords = []
                out.append(stmt)
                continue
            for attr in ("body", "orelse", "finalbody"):
                sub = getattr(stmt, attr, None)
                if isinstance(sub, list) and sub:
                    setattr(stmt, attr, _transform_stmts(sub, dead_assign_ids))
            if isinstance(stmt, _TRY_TYPES):
                for h in stmt.handlers:  # type: ignore[attr-defined]
                    h.body = _transform_stmts(h.body, dead_assign_ids)
            elif isinstance(stmt, ast.Match):
                for c in stmt.cases:
                    c.body = _transform_stmts(c.body, dead_assign_ids)
            out.append(stmt)
        return out or [ast.Pass()]

    tree.body = _transform_stmts(tree.body, set())
    ast.fix_missing_locations(tree)


def _iter_arg_names(args: ast.arguments) -> list[str]:
    names: list[str] = [a.arg for a in (*args.posonlyargs, *args.args)]
    if args.vararg:
        names.append(args.vararg.arg)
    names.extend(a.arg for a in args.kwonlyargs)
    if args.kwarg:
        names.append(args.kwarg.arg)
    return names


def _is_renameable_import_alias(node: ast.Import | ast.ImportFrom, alias: ast.alias) -> bool:
    """True when an import alias binds a single local name that can be alpha-renamed safely.

    Dotted `import scipy.stats` without `as` binds parent package `scipy`, so changing it to
    `import scipy.stats as _p_0` would change semantics and is excluded here.
    """
    if isinstance(node, ast.ImportFrom):
        return alias.name != "*"
    return alias.asname is not None or "." not in alias.name


def _collect_scope_bindings(
    stmts: list[ast.stmt],
) -> tuple[set[str], set[str], set[str], list[str]]:
    """Return `(globals_set, nonlocals_set, fixed_imports, locals_ordered)` for a body.

    Renameable local imports (`import numpy as np`, `import math`, `from math import sin`) are
    placed in `locals_ordered` so their local binding names are alpha-renamed consistently.
    """
    globals_set: set[str] = set()
    nonlocals_set: set[str] = set()
    fixed_imports: set[str] = set()
    locals_ordered: list[str] = []
    seen_locals: set[str] = set()

    def _add_local(name: str | None) -> None:
        if name and name not in seen_locals:
            seen_locals.add(name)
            locals_ordered.append(name)

    def _walk(node: ast.AST) -> None:
        if isinstance(node, ast.Global):
            globals_set.update(node.names)
            return
        if isinstance(node, ast.Nonlocal):
            nonlocals_set.update(node.names)
            return
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                if alias.name == "*":
                    continue
                if _is_renameable_import_alias(node, alias):
                    _add_local(alias.asname or alias.name)
                else:
                    fixed_imports.add(alias.name.split(".")[0])
            return
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            _add_local(node.name)
            for d in node.decorator_list:
                _walk(d)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for d in node.args.defaults:
                    _walk(d)
                for default in node.args.kw_defaults:
                    if default is not None:
                        _walk(default)
            else:
                for b in node.bases:
                    _walk(b)
                for kw in node.keywords:
                    _walk(kw.value)
            return
        if isinstance(node, ast.Lambda):
            for d in node.args.defaults:
                _walk(d)
            for default in node.args.kw_defaults:
                if default is not None:
                    _walk(default)
            return
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            if node.generators:
                _walk(node.generators[0].iter)
            for sub in ast.walk(node):
                if isinstance(sub, ast.NamedExpr) and isinstance(sub.target, ast.Name):
                    _add_local(sub.target.id)
            return
        if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            _add_local(node.id)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            _add_local(node.name)
        elif isinstance(node, (ast.MatchAs, ast.MatchStar)) and node.name:
            _add_local(node.name)
        elif isinstance(node, ast.MatchMapping) and node.rest:
            _add_local(node.rest)
        for child in ast.iter_child_nodes(node):
            _walk(child)

    for s in stmts:
        _walk(s)

    excluded = globals_set | nonlocals_set | fixed_imports
    locals_filtered = [n for n in locals_ordered if n not in excluded]
    return globals_set, nonlocals_set, fixed_imports, locals_filtered


def _collect_top_level_bindings(mod: ast.Module) -> tuple[list[str], set[str]]:
    """Return `(renameable_top_level_names_in_order, fixed_top_level_imports)`."""
    _, _, fixed_imports, names = _collect_scope_bindings(mod.body)
    for node in ast.walk(mod):
        if isinstance(node, ast.Global):
            names.extend(name for name in node.names if name not in fixed_imports)
    ordered = [name for name in dict.fromkeys(names) if not _is_dunder_name(name)]
    return ordered, fixed_imports


def _collect_comp_targets(generators: list[ast.comprehension]) -> list[str]:
    targets: list[str] = []
    seen: set[str] = set()

    def _visit_target(t: ast.AST) -> None:
        if isinstance(t, ast.Name):
            if t.id not in seen:
                seen.add(t.id)
                targets.append(t.id)
        else:
            for ch in ast.iter_child_nodes(t):
                _visit_target(ch)

    for gen in generators:
        _visit_target(gen.target)
    return targets


def _function_variables(tree: ast.Module) -> set[int]:
    """Return `id(Name)` for all references to a function's own parameters/locals."""
    found: set[int] = set()
    for function in ast.walk(tree):
        if isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            body = function.body if isinstance(function.body, list) else [function.body]
            own = list(_own_scope(body))
            bound = {n.id for n in own if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
            for n in own:
                if isinstance(n, (ast.Import, ast.ImportFrom)):
                    for alias in n.names:
                        if alias.name != "*":
                            bound.add(alias.asname or alias.name.split(".")[0])
            bound -= {name for n in own if isinstance(n, ast.Global) for name in n.names}
            bound.update(_iter_arg_names(function.args))
            found |= {id(n) for n in ast.walk(function) if isinstance(n, ast.Name) and n.id in bound}
    return found


def _is_slots(stmt: ast.stmt) -> bool:
    return isinstance(stmt, ast.Assign) and any(
        isinstance(t, ast.Name) and t.id == "__slots__" for t in stmt.targets
    )


def _strings(tree: ast.AST) -> Iterator[str]:
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            yield node.value


def _attributes_defined(tree: ast.AST) -> Iterator[str]:
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and isinstance(node.ctx, (ast.Store, ast.Del)):
            yield node.attr
        elif isinstance(node, ast.ClassDef):
            *_, class_level = _collect_scope_bindings(node.body)
            yield from (name for name in class_level if not _is_dunder_name(name))
            for stmt in filter(_is_slots, node.body):
                yield from (text for text in _strings(stmt) if text.isidentifier())


def _attributes_in_strings(tree: ast.Module) -> Iterator[str]:
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            maker = getattr(node.func, "attr", getattr(node.func, "id", ""))
            if maker not in ("namedtuple", "SimpleNamespace"):
                continue
            all_here = all(kw.arg for kw in node.keywords) and all(
                isinstance(arg, (ast.Constant, ast.List, ast.Tuple)) for arg in node.args[1:2]
            )
            source: ast.AST = node if all_here else tree
            yield from (n.arg for n in ast.walk(source) if isinstance(n, ast.keyword) and n.arg)
            for text in _strings(source):
                yield from text.replace(",", " ").split()
        elif isinstance(node, ast.ClassDef):
            for stmt in filter(_is_slots, node.body):
                for text in _strings(stmt):
                    yield from () if text.isidentifier() else text.split()


def _is_maker(stmt: ast.stmt) -> TypeGuard[ast.FunctionDef]:
    return isinstance(stmt, ast.FunctionDef) and stmt.name in ("__init__", "__new__")


_FnKey = tuple[bool, str]  # (is_top_level, name)


@dataclass(frozen=True)
class _Parameters:
    new_names: dict[_FnKey, dict[str, str]]
    loose: frozenset[str]
    passed: dict[_FnKey | None, set[str]]


def _plan_single_module_renames(
    tree: ast.Module,
    allowed_imports: frozenset[str],
) -> tuple[dict[str, str], dict[str, str], set[str]]:
    """Plan deterministic `_p_i` / `__p_i` renames for top-level bindings and private attributes.

    Because Seed42 uses `public_api=frozenset()`, every top-level function, variable, class, and
    renameable import alias is alpha-renamed in document order.
    """
    top_ordered, fixed_imports = _collect_top_level_bindings(tree)
    top_set = set(top_ordered)

    # Track names that hold imported external modules so their attribute lookups stay untouched.
    listed_modules: set[str] = set(fixed_imports)
    for node in _own_scope(tree.body):
        if isinstance(node, ast.Import):
            for alias in node.names:
                listed_modules.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            for alias in node.names:
                full = f"{node.module}.{alias.name}"
                if full in allowed_imports:
                    listed_modules.add(alias.asname or alias.name)

    fixed_attrs = set(_attributes_in_strings(tree))
    attrs_defined = list(_attributes_defined(tree))
    attr_set = {
        name
        for name in attrs_defined
        if name not in fixed_attrs
        and _is_private_name(name)
        and name not in VALUE_ATTRIBUTES
    }

    in_use: set[str] = set(BUILTIN_NAME_SET) | fixed_imports
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            in_use.add(node.id)
        elif isinstance(node, ast.Attribute):
            in_use.add(node.attr)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            in_use.add(node.name)
        elif isinstance(node, ast.arg):
            in_use.add(node.arg)

    new_names: dict[str, str] = {}
    counts = {"_p_": 0, "__p_": 0}
    rename_targets = top_set | attr_set
    for name in (*top_ordered, *attrs_defined):
        if name in new_names or name not in rename_targets:
            continue
        prefix = "__p_" if name.startswith("__") and not name.endswith("__") else "_p_"
        while (new := f"{prefix}{counts[prefix]}") in in_use and new not in rename_targets:
            counts[prefix] += 1
        counts[prefix] += 1
        new_names[name] = new

    return (
        {name: new for name, new in new_names.items() if name in top_set},
        {name: new for name, new in new_names.items() if name in attr_set},
        listed_modules,
    )


def _new_parameter_names(
    tree: ast.Module,
    top_renames: dict[str, str],
    attr_renames: dict[str, str],
    variables: set[int],
) -> _Parameters:
    """Identify top-level functions and private methods whose parameters can be alpha-renamed."""
    signatures: dict[_FnKey, list[dict[str, str]]] = defaultdict(list)
    accepts: dict[_FnKey | None, set[str]] = defaultdict(set)
    as_value: set[_FnKey | None] = set()
    classes: set[_FnKey | None] = set()
    decorators: list[tuple[_FnKey, ast.expr]] = []

    def _target(expr: ast.AST) -> _FnKey | None:
        if isinstance(expr, ast.Name):
            return None if id(expr) in variables else (True, expr.id)
        if isinstance(expr, ast.Attribute):
            return (False, expr.attr)
        return None

    in_functions: set[int] = set()
    scopes: list[tuple[bool, dict[str, str], list[ast.stmt]]] = [(True, top_renames, tree.body)]
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            scopes.append((True, {}, node.body))
            in_functions.update(id(inner) for inner in ast.walk(node) if inner is not node)
        elif isinstance(node, ast.ClassDef):
            scopes.append((False, attr_renames, node.body))
        elif isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Store):
            as_value.add((False, node.attr))

    for is_top, renamed, body in scopes:
        for node in _own_scope(body):
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                if not is_top:
                    as_value.add((False, node.id))
                elif id(node) not in variables:
                    as_value.add((True, node.id))
                continue
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            fn_key: _FnKey = (is_top, node.name)
            decorators.extend((fn_key, dec) for dec in node.decorator_list)
            callees: list[ast.FunctionDef | ast.AsyncFunctionDef]
            if isinstance(node, ast.ClassDef):
                callees = [stmt for stmt in node.body if _is_maker(stmt)]
                classes.add(fn_key)
            else:
                callees = [node]
            parameters = [_iter_arg_names(callee.args) for callee in callees]
            accepts[fn_key].update(*parameters)
            if node.name in renamed and callees == [node]:
                signatures[fn_key].append(
                    {}
                    if id(node) in in_functions
                    else {name: _LocalName(f"arg_{i}") for i, name in enumerate(parameters[0])}
                )

    for fn_key, decorator in decorators:
        if _target(getattr(decorator, "func", decorator)) in accepts:
            as_value.add(fn_key)
    for value in as_value:
        accepts.pop(value, None)

    takes_a_dict: set[_FnKey | None] = set()
    loose: set[str] = set()
    passed: dict[_FnKey | None, set[str]] = defaultdict(set)
    to_builtins: set[str] = set()
    strings: set[str] = set()
    called: set[int] = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            called.add(id(node.func))
            target = _target(node.func)
            builtin = isinstance(node.func, ast.Name) and node.func.id in BUILTIN_NAME_SET
            for kw in node.keywords:
                if kw.arg is None:
                    takes_a_dict.add(target)
                    passed[target] |= accepts.get(target, set())
                elif kw.arg in accepts.get(target, ()):
                    passed[target].add(kw.arg)
                else:
                    (to_builtins if builtin else loose).add(kw.arg)
        elif isinstance(node, (ast.Name, ast.Attribute)) and isinstance(node.ctx, ast.Load):
            if id(node) not in called and id(node) not in variables:
                as_value |= {_target(node), (False, getattr(node, "id", ""))}
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            strings.add(node.value)

    if takes_a_dict:
        loose |= to_builtins | strings

    to_classes = loose | passed[(False, "__init__")] | passed[(False, "__new__")]
    new_names = {
        fn_key: found[0]
        for fn_key, found in signatures.items()
        if fn_key not in takes_a_dict
        and all(other == found[0] for other in found)
        and (fn_key not in as_value or loose.isdisjoint(found[0]))
        and (fn_key not in classes or to_classes.isdisjoint(found[0]))
    }
    return _Parameters(new_names, frozenset(loose), passed)


def _collect_class_body_bound_names(body: list[ast.stmt]) -> set[str]:
    _, _, fixed_imports, names = _collect_scope_bindings(body)
    return fixed_imports | set(names)


def _analyze_nested_fn_params(
    stmts: list[ast.stmt],
    *,
    own_param_names: set[str],
    globals_set: set[str],
    nonlocals_set: set[str],
    fixed_imports: set[str],
    child_fn_depth: int,
) -> dict[str, dict[str, str]]:
    """Identify nested functions whose parameters can be alpha-renamed with all keyword call sites."""
    defs_by_name: dict[str, list[ast.FunctionDef | ast.AsyncFunctionDef]] = defaultdict(list)
    other_bindings: set[str] = (
        set(own_param_names) | set(globals_set) | set(nonlocals_set) | set(fixed_imports)
    )

    def _collect_direct_defs(node: ast.AST) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            defs_by_name[node.name].append(node)
            return
        if isinstance(node, ast.ClassDef):
            other_bindings.add(node.name)
            return
        if isinstance(node, ast.Lambda):
            return
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            for sub in ast.walk(node):
                if isinstance(sub, ast.NamedExpr) and isinstance(sub.target, ast.Name):
                    other_bindings.add(sub.target.id)
            return
        if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            other_bindings.add(node.id)
        elif isinstance(node, (ast.ExceptHandler, ast.MatchAs, ast.MatchStar)) and node.name:
            other_bindings.add(node.name)
        elif isinstance(node, ast.MatchMapping) and node.rest:
            other_bindings.add(node.rest)
        for ch in ast.iter_child_nodes(node):
            _collect_direct_defs(ch)

    for s in stmts:
        _collect_direct_defs(s)

    candidates = {
        name: defs[0]
        for name, defs in defs_by_name.items()
        if len(defs) == 1 and name not in other_bindings and not defs[0].decorator_list
    }
    if not candidates:
        return {}

    unsafe: set[str] = set()

    def _scan(node: ast.AST, active: frozenset[str], *, in_class_body: bool = False) -> None:
        if not active:
            return
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in active:
                for kw in node.keywords:
                    if kw.arg is None:
                        unsafe.add(node.func.id)
            else:
                _scan(node.func, active, in_class_body=in_class_body)
            for a in node.args:
                _scan(a, active, in_class_body=in_class_body)
            for kw in node.keywords:
                _scan(kw.value, active, in_class_body=in_class_body)
            return
        if isinstance(node, ast.Name):
            if node.id in active:
                if in_class_body and isinstance(node.ctx, (ast.Store, ast.Del)):
                    return
                unsafe.add(node.id)
            return
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for d in node.decorator_list:
                _scan(d, active, in_class_body=in_class_body)
            for d in node.args.defaults:
                _scan(d, active, in_class_body=in_class_body)
            for default in node.args.kw_defaults:
                if default is not None:
                    _scan(default, active, in_class_body=in_class_body)
            g_s, nl_s, fi_s, loc_s = _collect_scope_bindings(node.body)
            shadowed = (set(_iter_arg_names(node.args)) | set(loc_s) | fi_s | g_s) - nl_s
            for s in node.body:
                _scan(s, active - shadowed, in_class_body=False)
            return
        if isinstance(node, ast.ClassDef):
            for d in node.decorator_list:
                _scan(d, active, in_class_body=in_class_body)
            for b in node.bases:
                _scan(b, active, in_class_body=in_class_body)
            for kw in node.keywords:
                _scan(kw.value, active, in_class_body=in_class_body)
            bound_so_far: set[str] = set()
            for s in node.body:
                cls_active = active - bound_so_far
                if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    for d in s.decorator_list:
                        _scan(d, cls_active, in_class_body=True)
                    for d in s.args.defaults:
                        _scan(d, cls_active, in_class_body=True)
                    for default in s.args.kw_defaults:
                        if default is not None:
                            _scan(default, cls_active, in_class_body=True)
                    g_s, nl_s, fi_s, loc_s = _collect_scope_bindings(s.body)
                    shadowed = (set(_iter_arg_names(s.args)) | set(loc_s) | fi_s | g_s) - nl_s
                    for ms in s.body:
                        _scan(ms, active - shadowed, in_class_body=False)
                else:
                    _scan(s, cls_active, in_class_body=True)
                bound_so_far.update(_collect_class_body_bound_names([s]))
            return
        if isinstance(node, ast.Lambda):
            for d in node.args.defaults:
                _scan(d, active, in_class_body=in_class_body)
            for default in node.args.kw_defaults:
                if default is not None:
                    _scan(default, active, in_class_body=in_class_body)
            _scan(node.body, active - set(_iter_arg_names(node.args)), in_class_body=False)
            return
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            if node.generators:
                _scan(node.generators[0].iter, active, in_class_body=in_class_body)
            comp_active = active - set(_collect_comp_targets(node.generators))
            for idx, gen in enumerate(node.generators):
                if idx > 0:
                    _scan(gen.iter, comp_active, in_class_body=False)
                for cond in gen.ifs:
                    _scan(cond, comp_active, in_class_body=False)
            if isinstance(node, ast.DictComp):
                _scan(node.key, comp_active, in_class_body=False)
                _scan(node.value, comp_active, in_class_body=False)
            else:
                _scan(node.elt, comp_active, in_class_body=False)
            return
        for ch in ast.iter_child_nodes(node):
            _scan(ch, active, in_class_body=in_class_body)

    active0 = frozenset(candidates.keys())
    for s in stmts:
        _scan(s, active0, in_class_body=False)

    child_sfx = f"d{child_fn_depth}_"
    result: dict[str, dict[str, str]] = {}
    for name, fn_node in candidates.items():
        if name in unsafe:
            continue
        g_s, nl_s, fi_s, _ = _collect_scope_bindings(fn_node.body)
        preserved = g_s | nl_s | fi_s
        pmap: dict[str, str] = {}
        arg_idx = 0
        for an in _iter_arg_names(fn_node.args):
            while f"arg_{child_sfx}{arg_idx}" in preserved:
                arg_idx += 1
            pmap[an] = _LocalName(f"arg_{child_sfx}{arg_idx}")
            arg_idx += 1
        result[name] = pmap
    return result


class _SingleModuleCanonicalizer(ast.NodeTransformer):
    """Deterministic alpha-renamer producing runnable erased Python AST."""

    def __init__(
        self,
        top_renames: dict[str, str],
        attr_renames: dict[str, str],
        listed_modules: set[str],
        variables: set[int],
        parameters: _Parameters,
    ) -> None:
        self.top_renames = top_renames
        self.attr_renames = attr_renames
        self.listed_modules = listed_modules
        self.variables = variables
        self.parameters = parameters
        self.classes: list[_FnKey] = []
        self.scopes: list[dict[str, str]] = [top_renames]
        self.fn_param_scopes: list[dict[str, dict[str, str] | None]] = [
            {name: parameters.new_names.get((True, name)) for name in top_renames}
        ]
        self.fn_depth: int = 0
        self.comp_depth: int = 0
        self.erased_priv_str_node_ids: set[int] = set()

    def _lookup_fn_param_map(self, name: str) -> dict[str, str] | None:
        for frame in reversed(self.fn_param_scopes):
            if name in frame:
                return frame[name]
        return None

    def _lookup(self, name: str) -> str:
        for scope in reversed(self.scopes):
            if name in scope:
                return scope[name]
        return name

    def _lookup_enclosing(self, name: str) -> str:
        for scope in reversed(self.scopes[:-1]):
            if name in scope:
                return scope[name]
        return name

    def visit_Name(self, node: ast.Name) -> ast.Name:
        node.id = self._lookup(node.id)
        return node

    def visit_Global(self, node: ast.Global) -> ast.Global:
        node.names = [self.top_renames.get(n, n) for n in node.names]
        return node

    def visit_Nonlocal(self, node: ast.Nonlocal) -> ast.Nonlocal:
        node.names = [self._lookup_enclosing(n) for n in node.names]
        return node

    def visit_Import(self, node: ast.Import) -> ast.Import:
        for alias in node.names:
            if _is_renameable_import_alias(node, alias):
                orig = alias.asname or alias.name
                alias.asname = self._lookup(orig)
        return node

    def visit_ImportFrom(self, node: ast.ImportFrom) -> ast.ImportFrom:
        for alias in node.names:
            if _is_renameable_import_alias(node, alias):
                orig = alias.asname or alias.name
                alias.asname = self._lookup(orig)
        return node

    def _new_attribute(self, owner: ast.AST, name: str) -> str:
        cur = owner
        while isinstance(cur, ast.Attribute):
            cur = cur.value
        if (
            isinstance(cur, ast.Name)
            and cur.id in self.listed_modules
            and id(cur) not in self.variables
        ):
            return name
        return self.attr_renames.get(name, name)

    def visit_Attribute(self, node: ast.Attribute) -> ast.Attribute:
        node.attr = self._new_attribute(node.value, node.attr)
        node.value = self.visit(node.value)
        return node

    def visit_Call(self, node: ast.Call) -> ast.Call:
        if (
            isinstance(node.func, ast.Name)
            and node.func.id in ("getattr", "hasattr", "setattr", "delattr")
            and len(node.args) >= 2
            and isinstance(node.args[1], ast.Constant)
            and isinstance(node.args[1].value, str)
        ):
            new_name = self._new_attribute(node.args[0], node.args[1].value)
            if new_name != node.args[1].value:
                node.args[1].value = new_name
                self.erased_priv_str_node_ids.add(id(node.args[1]))

        if isinstance(node.func, ast.Name):
            new_parameters = self._lookup_fn_param_map(node.func.id)
        elif isinstance(node.func, ast.Attribute):
            new_parameters = self.parameters.new_names.get((False, node.func.attr))
        else:
            new_parameters = None

        node.func = self.visit(node.func)
        node.args = [self.visit(a) for a in node.args]
        for kw in node.keywords:
            if kw.arg is not None and new_parameters is not None:
                kw.arg = new_parameters.get(kw.arg, kw.arg)
            kw.value = self.visit(kw.value)
        return node

    def _visit_class_assign_target(self, target: ast.expr) -> ast.expr:
        if isinstance(target, ast.Name):
            target.id = self.attr_renames.get(target.id, target.id)
            return target
        if isinstance(target, (ast.Tuple, ast.List)):
            target.elts = [self._visit_class_assign_target(e) for e in target.elts]
            return target
        if isinstance(target, ast.Starred):
            target.value = self._visit_class_assign_target(target.value)
            return target
        return self.visit(target)

    def visit_ClassDef(self, node: ast.ClassDef) -> ast.ClassDef:
        self.classes.append((len(self.scopes) == 1, node.name))
        node.name = self._lookup(node.name)
        node.bases = [self.visit(b) for b in node.bases]
        node.keywords = [self.visit(k) for k in node.keywords]
        node.decorator_list = [self.visit(d) for d in node.decorator_list]

        bound_so_far: set[str] = set()
        new_body: list[ast.stmt] = []
        for stmt in node.body:
            stmt_bound = _collect_class_body_bound_names([stmt])
            cls_scope: dict[str, str] = {}
            cls_param_frame: dict[str, dict[str, str] | None] = {}
            nested = not isinstance(
                stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Assign)
            )
            for bname in bound_so_far | stmt_bound if nested else bound_so_far:
                cls_scope[bname] = self.attr_renames.get(bname, bname)
                cls_param_frame[bname] = (
                    self.parameters.new_names.get((False, bname)) if self.fn_depth == 0 else None
                )

            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                new_body.append(
                    self._visit_function(
                        stmt,
                        is_method=True,
                        header_scope=cls_scope,
                        header_param_frame=cls_param_frame,
                    )
                )
            elif isinstance(stmt, ast.Assign):
                for sub in ast.walk(stmt.value) if _is_slots(stmt) else ():
                    if isinstance(sub, ast.Constant) and sub.value in self.attr_renames:
                        sub.value = self.attr_renames[sub.value]
                        self.erased_priv_str_node_ids.add(id(sub))
                self.scopes.append(cls_scope)
                self.fn_param_scopes.append(cls_param_frame)
                stmt.value = self.visit(stmt.value)
                stmt.targets = [self._visit_class_assign_target(t) for t in stmt.targets]
                self.fn_param_scopes.pop()
                self.scopes.pop()
                new_body.append(stmt)
            elif isinstance(stmt, ast.ClassDef):
                self.scopes.append(cls_scope)
                self.fn_param_scopes.append(cls_param_frame)
                orig_cls_name = stmt.name
                visited_cls = self.visit_ClassDef(stmt)
                visited_cls.name = self.attr_renames.get(orig_cls_name, orig_cls_name)
                self.fn_param_scopes.pop()
                self.scopes.pop()
                new_body.append(visited_cls)
            else:
                self.scopes.append(cls_scope)
                self.fn_param_scopes.append(cls_param_frame)
                new_body.append(self.visit(stmt))
                self.fn_param_scopes.pop()
                self.scopes.pop()

            bound_so_far.update(stmt_bound)

        node.body = new_body
        self.classes.pop()
        return node

    def _rename_arguments(self, args: ast.arguments, mapping: dict[str, str]) -> ast.arguments:
        args.defaults = [self.visit(d) for d in args.defaults]
        args.kw_defaults = [self.visit(d) if d is not None else None for d in args.kw_defaults]
        for a in (*args.posonlyargs, *args.args, *args.kwonlyargs):
            a.arg = mapping.get(a.arg, a.arg)
            a.annotation = None
        if args.vararg:
            args.vararg.arg = mapping.get(args.vararg.arg, args.vararg.arg)
            args.vararg.annotation = None
        if args.kwarg:
            args.kwarg.arg = mapping.get(args.kwarg.arg, args.kwarg.arg)
            args.kwarg.annotation = None
        return args

    def _visit_function(
        self,
        node: ast.FunctionDef | ast.AsyncFunctionDef,
        *,
        is_method: bool = False,
        header_scope: dict[str, str] | None = None,
        header_param_frame: dict[str, dict[str, str] | None] | None = None,
    ) -> ast.FunctionDef | ast.AsyncFunctionDef:
        if is_method:
            fn_key = self.classes[-1] if _is_maker(node) else (False, node.name)
            new_parameters = self.parameters.new_names.get(fn_key) if self.fn_depth == 0 else None
            node.name = self.attr_renames.get(node.name, node.name)
        else:
            new_parameters = self.fn_param_scopes[-1].get(node.name)
            node.name = self._lookup(node.name)

        if header_scope is not None:
            self.scopes.append(header_scope)
        if header_param_frame is not None:
            self.fn_param_scopes.append(header_param_frame)
        try:
            node.decorator_list = [self.visit(d) for d in node.decorator_list]
        finally:
            if header_param_frame is not None:
                self.fn_param_scopes.pop()
            if header_scope is not None:
                self.scopes.pop()

        orig_arg_names = _iter_arg_names(node.args)
        globals_set, nonlocals_set, fixed_imports, local_names = _collect_scope_bindings(node.body)

        self.fn_depth += 1
        sfx = "" if self.fn_depth == 1 else f"d{self.fn_depth}_"
        fn_map: dict[str, str] = {}
        preserved_in_scope: set[str] = set(globals_set) | set(nonlocals_set) | set(fixed_imports)

        if new_parameters is not None:
            fn_map.update(new_parameters)
        else:
            renamed = list(node.args.posonlyargs)
            for a in (*node.args.args, *node.args.kwonlyargs):
                preserved_in_scope.add(a.arg)
                fn_map[a.arg] = a.arg
            arg_idx = 0
            for a in renamed:
                while f"arg_{sfx}{arg_idx}" in preserved_in_scope:
                    arg_idx += 1
                fn_map[a.arg] = _LocalName(f"arg_{sfx}{arg_idx}")
                arg_idx += 1
            if node.args.vararg:
                while f"arg_{sfx}{arg_idx}" in preserved_in_scope:
                    arg_idx += 1
                fn_map[node.args.vararg.arg] = _LocalName(f"arg_{sfx}{arg_idx}")
                arg_idx += 1
            if node.args.kwarg:
                while f"arg_{sfx}{arg_idx}" in preserved_in_scope:
                    arg_idx += 1
                fn_map[node.args.kwarg.arg] = _LocalName(f"arg_{sfx}{arg_idx}")
                arg_idx += 1

        used_local_targets = set(fn_map.values()) | preserved_in_scope
        v_idx = 0
        for name in local_names:
            if name not in fn_map:
                while f"v_{sfx}{v_idx}" in used_local_targets:
                    v_idx += 1
                cand = _LocalName(f"v_{sfx}{v_idx}")
                fn_map[name] = cand
                used_local_targets.add(cand)
                v_idx += 1
        for g in globals_set:
            fn_map[g] = self.top_renames.get(g, g)
        for fi in fixed_imports:
            fn_map[fi] = fi
        for nl in nonlocals_set:
            fn_map.pop(nl, None)

        nested_maps = _analyze_nested_fn_params(
            node.body,
            own_param_names=set(orig_arg_names),
            globals_set=globals_set,
            nonlocals_set=nonlocals_set,
            fixed_imports=fixed_imports,
            child_fn_depth=self.fn_depth + 1,
        )
        param_scope_frame: dict[str, dict[str, str] | None] = {
            bound_n: None for bound_n in set(orig_arg_names) | set(local_names)
        }
        for g in globals_set | fixed_imports:
            param_scope_frame[g] = self.fn_param_scopes[0].get(g)
        for nested_n, pmap in nested_maps.items():
            param_scope_frame[nested_n] = pmap

        if header_scope is not None:
            self.scopes.append(header_scope)
        if header_param_frame is not None:
            self.fn_param_scopes.append(header_param_frame)
        try:
            node.args = self._rename_arguments(node.args, fn_map)
        finally:
            if header_param_frame is not None:
                self.fn_param_scopes.pop()
            if header_scope is not None:
                self.scopes.pop()

        self.scopes.append(fn_map)
        self.fn_param_scopes.append(param_scope_frame)
        node.body = [self.visit(s) for s in node.body]
        self.fn_param_scopes.pop()
        self.scopes.pop()
        self.fn_depth -= 1
        return node

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.FunctionDef:
        return self._visit_function(node)  # type: ignore[return-value]

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> ast.AsyncFunctionDef:
        return self._visit_function(node)  # type: ignore[return-value]

    def visit_Lambda(self, node: ast.Lambda) -> ast.Lambda:
        arg_names = _iter_arg_names(node.args)
        self.fn_depth += 1
        sfx = "" if self.fn_depth == 1 else f"d{self.fn_depth}_"
        pos_and_reg = [*node.args.posonlyargs, *node.args.args]
        n_def = len(node.args.defaults)
        defaulted_nodes = pos_and_reg[len(pos_and_reg) - n_def :] if n_def > 0 else []
        reg_set = {id(a) for a in node.args.args}
        preserved_names = {a.arg for a in node.args.kwonlyargs} | {
            a.arg for a in defaulted_nodes if id(a) in reg_set
        }
        preserved_names |= self.parameters.loose & {a.arg for a in node.args.args}

        lam_map: dict[str, str] = {}
        arg_idx = 0
        for name in arg_names:
            if name in preserved_names:
                lam_map[name] = name
            else:
                while f"arg_{sfx}{arg_idx}" in preserved_names:
                    arg_idx += 1
                lam_map[name] = _LocalName(f"arg_{sfx}{arg_idx}")
                arg_idx += 1
        *_, assigned = _collect_scope_bindings([ast.Expr(node.body)])
        for i, name in enumerate(name for name in assigned if name not in lam_map):
            lam_map[name] = _LocalName(f"v_{sfx}{i}")

        node.args = self._rename_arguments(node.args, lam_map)
        self.scopes.append(lam_map)
        self.fn_param_scopes.append({name: None for name in lam_map})
        node.body = self.visit(node.body)
        self.fn_param_scopes.pop()
        self.scopes.pop()
        self.fn_depth -= 1
        return node

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> ast.ExceptHandler:
        if node.type is not None:
            node.type = self.visit(node.type)
        if node.name:
            node.name = self._lookup(node.name)
        node.body = [self.visit(s) for s in node.body]
        return node

    def visit_MatchAs(self, node: ast.MatchAs) -> ast.MatchAs:
        if node.pattern is not None:
            node.pattern = self.visit(node.pattern)
        if node.name:
            node.name = self._lookup(node.name)
        return node

    def visit_MatchStar(self, node: ast.MatchStar) -> ast.MatchStar:
        if node.name:
            node.name = self._lookup(node.name)
        return node

    def visit_MatchMapping(self, node: ast.MatchMapping) -> ast.MatchMapping:
        node.keys = [self.visit(k) for k in node.keys]
        node.patterns = [self.visit(p) for p in node.patterns]
        if node.rest:
            node.rest = self._lookup(node.rest)
        return node

    def visit_MatchClass(self, node: ast.MatchClass) -> ast.MatchClass:
        node.cls = self.visit(node.cls)
        node.patterns = [self.visit(p) for p in node.patterns]
        node.kwd_attrs = [self.attr_renames.get(a, a) for a in node.kwd_attrs]
        node.kwd_patterns = [self.visit(p) for p in node.kwd_patterns]
        return node

    def _visit_comp(
        self, node: ast.ListComp | ast.SetComp | ast.DictComp | ast.GeneratorExp
    ) -> ast.AST:
        if node.generators:
            node.generators[0].iter = self.visit(node.generators[0].iter)
        targets = _collect_comp_targets(node.generators)
        self.comp_depth += 1
        sfx = "" if self.comp_depth == 1 else f"d{self.comp_depth}_"
        comp_map: dict[str, str] = {name: _LocalName(f"c_{sfx}{i}") for i, name in enumerate(targets)}
        self.scopes.append(comp_map)
        self.fn_param_scopes.append({name: None for name in targets})
        for idx, gen in enumerate(node.generators):
            if idx > 0:
                gen.iter = self.visit(gen.iter)
            gen.target = self.visit(gen.target)
            gen.ifs = [self.visit(cond) for cond in gen.ifs]
        if isinstance(node, ast.DictComp):
            node.key = self.visit(node.key)
            node.value = self.visit(node.value)
        else:
            node.elt = self.visit(node.elt)
        self.fn_param_scopes.pop()
        self.scopes.pop()
        self.comp_depth -= 1
        return node

    visit_ListComp = _visit_comp
    visit_SetComp = _visit_comp
    visit_DictComp = _visit_comp
    visit_GeneratorExp = _visit_comp


# ----------------------------------------- Kraft-Verified Literal Pricing (4-Way Float)
def _is_special_float(val: float) -> bool:
    return math.isnan(val) or math.isinf(val) or val in SPECIAL_FINITE_FLOATS


def _short_decimal_bits(val: float) -> int | None:
    """Return short-decimal float branch bit length (`2 + gamma(scale-1) + zigzag_delta(m)`),
    or `None` if `val` does not have an exact IEEE-754 float64 decimal with scale in 1..12.
    """
    if not math.isfinite(val) or val == 0.0:
        return None
    dec = Decimal(repr(val)).normalize()
    exp = dec.as_tuple().exponent
    if not isinstance(exp, int):
        return None
    scale = -exp
    if not (1 <= scale <= MAX_SHORT_DECIMAL_SCALE):
        return None
    mantissa = int(dec.scaleb(scale))
    if not (-(1 << 53) < mantissa < (1 << 53)):
        return None
    try:
        reconstructed = float(Decimal(mantissa).scaleb(-scale))
    except (InvalidOperation, OverflowError):
        return None
    if struct.pack("!d", reconstructed) != struct.pack("!d", val):
        return None
    return FLOAT_BRANCH_BITS["short_decimal"] + _elias_gamma_nonneg(scale - 1) + _zigzag_int_bits(mantissa)


def _kraft_float_bits(val: float) -> int:
    """4-way Kraft-verified float encoding bit length (excludes 3-bit literal type tag)."""
    if _is_special_float(val):
        return FLOAT_BRANCH_BITS["special"] + SPECIAL_FLOAT_INDEX_BITS
    packed = struct.unpack("!Q", struct.pack("!d", abs(val)))[0]
    mant = packed & ((1 << 52) - 1)
    if mant == 0:
        sig_mant = 0
    else:
        trailing_zeros = (mant & -mant).bit_length() - 1
        sig_mant = 52 - trailing_zeros
    best = min(
        FLOAT_BRANCH_BITS["full_b64"] + 64,
        FLOAT_BRANCH_BITS["stripped_b64"] + 1 + 11 + 6 + sig_mant,
    )
    dec_bits = _short_decimal_bits(val)
    if dec_bits is not None and dec_bits < best:
        best = dec_bits
    return best


def _kraft_scalar_literal_bits(val: Any) -> int:
    """Kraft-verified bit length of one scalar Python literal constant."""
    if val is None or isinstance(val, bool) or val is Ellipsis:
        return LITERAL_TYPE_BITS["singleton"] + 2
    if isinstance(val, int):
        return LITERAL_TYPE_BITS["int"] + _zigzag_int_bits(val)
    if isinstance(val, float):
        return LITERAL_TYPE_BITS["float"] + _kraft_float_bits(val)
    if isinstance(val, complex):
        return (
            LITERAL_TYPE_BITS["complex"]
            + _kraft_float_bits(val.real)
            + _kraft_float_bits(val.imag)
        )
    if isinstance(val, str):
        raw = val.encode("utf-8", "surrogatepass")
        return LITERAL_TYPE_BITS["str"] + _elias_gamma_nonneg(len(raw)) + len(raw) * 8
    if isinstance(val, bytes):
        return LITERAL_TYPE_BITS["bytes"] + _elias_gamma_nonneg(len(val)) + len(val) * 8
    return LITERAL_TYPE_BITS["singleton"] + 2


# ----------------------------------------- AST-PCFG Bit Accumulation
@dataclass
class _ScoreAccum:
    node_bits: float = 0.0
    list_len_bits: float = 0.0
    opt_bits: float = 0.0
    cat_bits: float = 0.0
    raw_field_bits: float = 0.0
    local_ref_bits: float = 0.0
    builtin_ref_bits: float = 0.0
    helper_ref_sites: int = 0
    priv_ref_sites: int = 0
    ext_refs: int = 0
    ext_symbols: set[str] | None = None
    literal_bits: int = 0

    def __post_init__(self) -> None:
        if self.ext_symbols is None:
            self.ext_symbols = set()


def _collect_fn_local_names(fn_node: ast.AST) -> frozenset[str]:
    names: set[str] = set()
    if isinstance(fn_node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
        names.update(_iter_arg_names(fn_node.args))
    for sub in ast.walk(fn_node):
        if isinstance(sub, ast.Name) and _is_local_canon(sub.id):
            names.add(sub.id)
        elif isinstance(sub, ast.alias) and sub.asname and _is_local_canon(sub.asname):
            names.add(sub.asname)
        elif isinstance(sub, (ast.ExceptHandler, ast.MatchAs, ast.MatchStar)) and sub.name:
            if _is_local_canon(sub.name):
                names.add(sub.name)
        elif isinstance(sub, ast.MatchMapping) and sub.rest and _is_local_canon(sub.rest):
            names.add(sub.rest)
    return frozenset(names)


def _measure_erased_tree(
    tree: ast.Module,
    *,
    priv_canon_names: frozenset[str],
    public_helpers: frozenset[str],
    erased_priv_str_ids: frozenset[int],
) -> float:
    """Walk canonical erased AST and return exact unrounded bit length."""
    acc = _ScoreAccum()
    assert acc.ext_symbols is not None
    ext_symbols = acc.ext_symbols

    def _charge_symbol_name(
        name: str, local_scope_vars: frozenset[str], scope_var_count: int
    ) -> None:
        if _is_local_canon(name) or name in local_scope_vars:
            acc.cat_bits += NAME_CATEGORY_BITS["local"]
            acc.local_ref_bits += math.log2(scope_var_count + 1)
        elif name in priv_canon_names:
            acc.cat_bits += NAME_CATEGORY_BITS["private"]
            acc.priv_ref_sites += 1
        elif name in public_helpers:
            acc.cat_bits += NAME_CATEGORY_BITS["helper"]
            acc.helper_ref_sites += 1
        elif name in BUILTIN_NAME_SET:
            acc.cat_bits += NAME_CATEGORY_BITS["builtin"]
            acc.builtin_ref_bits += BUILTIN_INDEX_BITS_EXACT
        else:
            acc.cat_bits += NAME_CATEGORY_BITS["external"]
            ext_symbols.add(name)
            acc.ext_refs += 1

    def _charge_def_name(name: str, scope_var_count: int) -> None:
        if _is_local_canon(name):
            acc.cat_bits += NAME_CATEGORY_BITS["local"]
            acc.local_ref_bits += math.log2(scope_var_count + 1)
        elif name in priv_canon_names:
            acc.cat_bits += NAME_CATEGORY_BITS["private"]
            acc.priv_ref_sites += 1
        else:
            acc.cat_bits += NAME_CATEGORY_BITS["external"]
            ext_symbols.add(name)
            acc.ext_refs += 1

    def _charge_optional_local_binding(name: str | None, scope_var_count: int) -> None:
        acc.opt_bits += 1
        if name is not None:
            _charge_symbol_name(name, frozenset(), scope_var_count)

    def _measure(
        node: ast.AST,
        parent_type: str,
        parent_field: str,
        local_scope_vars: frozenset[str],
        scope_var_count: int,
    ) -> None:
        node_type = type(node).__name__
        ctx = classify_parent_slot(parent_type, parent_field)
        acc.node_bits += BIGRAM_PCFG_BITS[ctx][node_type]

        child_local_vars = local_scope_vars
        child_scope_count = scope_var_count
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            fn_locals = _collect_fn_local_names(node)
            child_local_vars = local_scope_vars | fn_locals
            child_scope_count = max(1, len(child_local_vars))

        if isinstance(node, ast.Name):
            _charge_symbol_name(node.id, local_scope_vars, scope_var_count)

        elif isinstance(node, ast.Constant):
            if id(node) in erased_priv_str_ids:
                acc.priv_ref_sites += 1
            else:
                acc.literal_bits += _kraft_scalar_literal_bits(node.value)

        elif isinstance(node, ast.Attribute):
            if node.attr in priv_canon_names:
                acc.cat_bits += ATTR_CATEGORY_BITS["private"]
                acc.priv_ref_sites += 1
            else:
                acc.cat_bits += ATTR_CATEGORY_BITS["external"]
                ext_symbols.add(node.attr)
                acc.ext_refs += 1

        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            _charge_def_name(node.name, scope_var_count)

        elif isinstance(node, ast.arg):
            acc.opt_bits += 1
            if not _is_local_canon(node.arg):
                ext_symbols.add(node.arg)
                acc.ext_refs += 1

        elif isinstance(node, ast.keyword):
            acc.opt_bits += 1
            if node.arg is not None:
                acc.opt_bits += 1
                if _is_local_canon(node.arg):
                    acc.local_ref_bits += math.log2(max(2, scope_var_count + 1))
                else:
                    ext_symbols.add(node.arg)
                    acc.ext_refs += 1

        elif isinstance(node, ast.ImportFrom):
            acc.raw_field_bits += _elias_gamma_nonneg(node.level)
            acc.opt_bits += 1
            if node.module:
                ext_symbols.add(node.module)
                acc.ext_refs += 1

        elif isinstance(node, ast.alias):
            ext_symbols.add(node.name)
            acc.ext_refs += 1
            acc.opt_bits += 1
            if node.asname is not None:
                _charge_symbol_name(node.asname, local_scope_vars, scope_var_count)

        elif isinstance(node, ast.ExceptHandler):
            _charge_optional_local_binding(node.name, scope_var_count)

        elif isinstance(node, ast.Global):
            acc.list_len_bits += _elias_gamma_nonneg(len(node.names))
            for gname in node.names:
                _charge_symbol_name(gname, frozenset(), 1)

        elif isinstance(node, ast.Nonlocal):
            acc.list_len_bits += _elias_gamma_nonneg(len(node.names))
            for nlname in node.names:
                _charge_symbol_name(nlname, local_scope_vars, scope_var_count)

        elif isinstance(node, ast.FormattedValue):
            conv_bits = FORMATTED_VALUE_CONVERSION_BITS.get(node.conversion)
            if conv_bits is None:
                acc.raw_field_bits += 3.0 + _zigzag_int_bits(node.conversion)
            else:
                acc.raw_field_bits += conv_bits

        elif isinstance(node, ast.comprehension):
            acc.raw_field_bits += COMPREHENSION_IS_ASYNC_BITS[1 if node.is_async else 0]

        elif isinstance(node, ast.MatchSingleton):
            val = node.value
            if val is None or isinstance(val, bool):
                acc.raw_field_bits += MATCH_SINGLETON_BITS[val]
            else:
                acc.raw_field_bits += _kraft_scalar_literal_bits(val)

        elif isinstance(node, ast.MatchClass):
            acc.list_len_bits += _elias_gamma_nonneg(len(node.kwd_attrs))
            for kattr in node.kwd_attrs:
                acc.opt_bits += 1
                if kattr in priv_canon_names:
                    acc.priv_ref_sites += 1
                else:
                    ext_symbols.add(kattr)
                    acc.ext_refs += 1

        elif isinstance(node, (ast.MatchAs, ast.MatchStar)):
            _charge_optional_local_binding(node.name, scope_var_count)

        elif isinstance(node, ast.MatchMapping):
            _charge_optional_local_binding(node.rest, scope_var_count)

        elif _TYPE_PARAM_TYPES and isinstance(node, _TYPE_PARAM_TYPES):
            tname = getattr(node, "name", "")
            ext_symbols.add(tname)
            acc.ext_refs += 1

        elif _TYPE_ALIAS_CLS is not None and isinstance(node, _TYPE_ALIAS_CLS):
            _charge_symbol_name(node.name.id, local_scope_vars, scope_var_count)  # type: ignore[attr-defined]

        for field_name, field_val in iter_fields(node):
            if field_name in _ERASED_SYNTAX_FIELDS:
                continue
            if (node_type, field_name) in _ENCODED_RAW_FIELDS:
                continue

            if isinstance(field_val, list):
                n_items = len(field_val)
                if (
                    (node_type, field_name) in _NONEMPTY_STMT_LIST_SLOTS
                    or (node_type, field_name) in _NONEMPTY_TARGETS_SLOTS
                ) and n_items >= 1:
                    acc.list_len_bits += _elias_gamma_nonneg(n_items - 1)
                else:
                    acc.list_len_bits += _elias_gamma_nonneg(n_items)

                is_nullable = (node_type, field_name) in _NULLABLE_AST_LIST_SLOTS
                use_enclosing = isinstance(
                    node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)
                ) and field_name == "decorator_list"
                c_vars = local_scope_vars if use_enclosing else child_local_vars
                c_cnt = scope_var_count if use_enclosing else child_scope_count

                for item in field_val:
                    if is_nullable:
                        acc.opt_bits += 1
                    if isinstance(item, ast.AST):
                        _measure(item, node_type, field_name, c_vars, c_cnt)
            elif isinstance(field_val, ast.AST):
                acc.opt_bits += 1
                _measure(field_val, node_type, field_name, child_local_vars, child_scope_count)
            elif field_val is None:
                acc.opt_bits += 1

    _measure(tree, "<ROOT>", "", frozenset(), 1)

    ext_count = len(ext_symbols)
    ext_table_bits = (
        _elias_gamma_nonneg(ext_count)
        + sum(len(s.encode("utf-8")) * 8 + _elias_gamma_nonneg(len(s.encode("utf-8"))) for s in ext_symbols)
        if ext_count > 0
        else 0
    )
    ext_index_bits = acc.ext_refs * math.log2(ext_count + 1) if ext_count > 0 else 0.0

    num_priv = len(priv_canon_names)
    priv_table_bits = _elias_gamma_nonneg(num_priv) if num_priv > 0 else 0
    priv_index_bits = acc.priv_ref_sites * math.log2(num_priv + 1) if num_priv > 0 else 0.0

    num_helpers = len(public_helpers)
    helper_ref_bits = (
        (_elias_gamma_nonneg(num_helpers) + acc.helper_ref_sites * math.log2(num_helpers + 1))
        if num_helpers > 0 and acc.helper_ref_sites > 0
        else 0.0
    )

    ast_bits = (
        acc.node_bits
        + acc.list_len_bits
        + acc.opt_bits
        + acc.cat_bits
        + acc.raw_field_bits
        + acc.local_ref_bits
        + acc.builtin_ref_bits
        + priv_table_bits
        + priv_index_bits
        + ext_table_bits
        + ext_index_bits
    )
    return ast_bits + float(acc.literal_bits) + helper_ref_bits


# ----------------------------------------- Public Scoring Entrypoint
def score_python_program(
    source: str,
    *,
    allowed_imports: frozenset[str] = DEFAULT_ALLOWED_IMPORTS,
    blocked_imports: frozenset[str] = DEFAULT_BLOCKED_IMPORTS,
    max_bytes: int = DEFAULT_MAX_SOURCE_BYTES,
) -> PythonProgramScore:
    """Validate, erase, and compute the Kraft-verified MDL bit score for a Python 3.13 program."""
    if not isinstance(source, str):
        raise PythonProgramError(ProgramErrorKind.SYNTAX, "program source must be a string")
    try:
        raw_bytes = source.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise PythonProgramError(ProgramErrorKind.SYNTAX, f"invalid UTF-8 source: {exc}") from exc
    if len(raw_bytes) > max_bytes:
        raise PythonProgramError(
            ProgramErrorKind.TOO_LARGE,
            f"program source is {len(raw_bytes)} bytes, exceeding max_bytes={max_bytes}",
        )
    source_sha256 = hashlib.sha256(raw_bytes).hexdigest()

    try:
        parsed = parse_source(source, "<submission>")
    except SyntaxError as exc:
        raise PythonProgramError(ProgramErrorKind.SYNTAX, str(exc)) from exc

    imports = _validate_and_collect_imports(parsed, allowed_imports, blocked_imports)
    _lint_disallowed_syntax(parsed)
    mode, orig_entry_name, entrypoint_arity = _validate_entrypoint(parsed)

    # Erase docstrings, annotations, future-annotations directive, and safe raise messages.
    tree = _strip_docstrings_and_annotations(parsed)
    safe_exc = _resolve_erasable_exceptions(tree)
    _erase_safe_raises_in_module(tree, safe_exc)

    # Re-lint after stripping annotations/docstrings so erased executable text is verified clean.
    _lint_disallowed_syntax(tree)

    variables = _function_variables(tree)
    top_renames, attr_renames, listed_modules = _plan_single_module_renames(tree, allowed_imports)
    parameters = _new_parameter_names(tree, top_renames, attr_renames, variables)

    canonicalizer = _SingleModuleCanonicalizer(
        top_renames, attr_renames, listed_modules, variables, parameters
    )
    erased_tree = canonicalizer.visit(tree)
    assert isinstance(erased_tree, ast.Module)
    ast.fix_missing_locations(erased_tree)

    try:
        erased_source = write_source(erased_tree, "<submission>")
    except SyntaxError as exc:
        raise PythonProgramError(ProgramErrorKind.AST_ROUNDTRIP, str(exc)) from exc

    entrypoint_name = top_renames.get(orig_entry_name)
    if entrypoint_name is None or not any(
        isinstance(stmt, ast.FunctionDef) and stmt.name == entrypoint_name
        for stmt in erased_tree.body
    ):
        raise PythonProgramError(
            ProgramErrorKind.AST_ROUNDTRIP,
            f"canonical erasure lost entrypoint {orig_entry_name!r}",
        )

    priv_canon_names = frozenset({*top_renames.values(), *attr_renames.values()})
    top_post, _ = _collect_top_level_bindings(erased_tree)
    public_helpers = frozenset(name for name in top_post if name not in priv_canon_names)

    exact_bits = _measure_erased_tree(
        erased_tree,
        priv_canon_names=priv_canon_names,
        public_helpers=public_helpers,
        erased_priv_str_ids=frozenset(canonicalizer.erased_priv_str_node_ids),
    )

    return PythonProgramScore(
        mode=mode,
        entrypoint_arity=entrypoint_arity,
        erased_source=erased_source,
        entrypoint_name=entrypoint_name,
        exact_bits=round(exact_bits, 6),
        program_bits=math.ceil(exact_bits),
        imports=imports,
        source_sha256=source_sha256,
    )
