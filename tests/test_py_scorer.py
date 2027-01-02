"""Tests for `seed42.py313` and `seed42.py_scorer` (`seed42-program/2`)."""

from __future__ import annotations

from fractions import Fraction
import math
import struct

import pytest

from seed42.py313 import GRADING_VERSION, parse_source
from seed42.py_scorer import (
    DEFAULT_ALLOWED_IMPORTS,
    DEFAULT_BLOCKED_IMPORTS,
    ProgramErrorKind,
    ProgramMode,
    PythonProgramError,
    score_python_program,
    verify_kraft_inequality,
)


def _exec_erased(erased_source: str, entrypoint_name: str):
    ns: dict[str, object] = {}
    exec(compile(erased_source, "<erased>", "exec"), ns)
    fn = ns[entrypoint_name]
    assert callable(fn)
    return fn


def test_kraft_inequality_and_ast_completeness() -> None:
    report = verify_kraft_inequality()
    assert GRADING_VERSION == (3, 13)
    assert report["all_valid"] is True
    assert report["num_bigram_contexts"] == 18
    assert report["unaccounted_fields"] == []
    assert Fraction(report["float_kraft_upper"]) <= Fraction(421, 512)
    assert Fraction(report["float_kraft_bound"]) == Fraction(421, 512)
    assert Fraction(report["short_decimal_scale_kraft"]) < 1


def test_readable_south_pole_beats_golfed_and_executes_erased() -> None:
    readable = '''
"""Seasonal differencer for monthly CO2."""
from __future__ import annotations

def predict(earlier: tuple[float, ...]) -> float:
    """Next month is this month plus the change at the same time last year."""
    if len(earlier) > 12:
        return earlier[-1] + earlier[-12] - earlier[-13]
    return earlier[-1] if earlier else 342
'''
    golfed = """
def predict(e):
    return e[-1]+e[-12]-e[-13] if len(e)>12 else (e[-1] if e else 342)
"""
    score_read = score_python_program(readable)
    score_golf = score_python_program(golfed)

    assert score_read.mode is ProgramMode.SEQUENTIAL
    assert score_read.entrypoint_arity == 1
    assert score_read.program_bits == math.ceil(score_read.exact_bits)
    assert score_read.program_bits == 298
    assert score_golf.program_bits == 307
    assert score_read.exact_bits < score_golf.exact_bits
    assert score_read.imports == ()

    # Erased source parses cleanly under pinned 3.13 grammar and executes identically.
    parse_source(score_read.erased_source)
    fn_read = _exec_erased(score_read.erased_source, score_read.entrypoint_name)
    fn_golf = _exec_erased(score_golf.erased_source, score_golf.entrypoint_name)
    series = tuple(342.0 + 0.15 * i + (i % 12) * 0.2 for i in range(25))
    for t in range(len(series)):
        assert fn_read(series[:t]) == fn_golf(series[:t])


def test_docstrings_comments_annotations_and_raise_messages_are_free() -> None:
    minimal = """
def predict(earlier):
    if not earlier:
        raise ValueError()
    return earlier[-1]
"""
    documented = '''"""Module docstring."""
from __future__ import annotations

# Leading comment.
def predict(earlier: tuple[float, ...]) -> float:
    """Verbose docstring explaining the fallback."""
    detail = "expected at least one prior observation"
    if not earlier:
        raise ValueError(detail)
    return earlier[-1]
'''
    s_min = score_python_program(minimal)
    s_doc = score_python_program(documented)
    assert s_min.erased_source == s_doc.erased_source
    assert s_min.exact_bits == s_doc.exact_bits
    assert s_min.source_sha256 != s_doc.source_sha256


@pytest.mark.parametrize(
    ("plain", "aliased", "expected_imports"),
    [
        (
            "import numpy\ndef generate(n):\n    return numpy.sin(numpy.arange(n))\n",
            "import numpy as np\ndef generate(n):\n    return np.sin(np.arange(n))\n",
            ("numpy",),
        ),
        (
            "import numpy\ndef generate(n):\n    return numpy.sin(numpy.arange(n))\n",
            "import numpy as numerical_array_lib\ndef generate(n):\n    return numerical_array_lib.sin(numerical_array_lib.arange(n))\n",
            ("numpy",),
        ),
        (
            "from scipy import stats\ndef generate(n):\n    return [stats.norm.ppf(0.5)] * n\n",
            "from scipy import stats as st\ndef generate(n):\n    return [st.norm.ppf(0.5)] * n\n",
            ("scipy.stats",),
        ),
        (
            "import seed42_r\ndef generate(n):\n    return seed42_r.RRng(42).rnorm(n)\n",
            "import seed42_r as r\ndef generate(n):\n    return r.RRng(42).rnorm(n)\n",
            ("seed42_r",),
        ),
        (
            "def generate(n):\n    import math\n    return [math.sin(i) for i in range(n)]\n",
            "def generate(n):\n    import math as m\n    return [m.sin(i) for i in range(n)]\n",
            ("math",),
        ),
    ],
)
def test_local_import_alias_has_zero_extra_bit_cost(
    plain: str, aliased: str, expected_imports: tuple[str, ...]
) -> None:
    s_plain = score_python_program(plain)
    s_alias = score_python_program(aliased)
    assert s_plain.imports == expected_imports
    assert s_alias.imports == expected_imports
    assert s_plain.erased_source == s_alias.erased_source
    assert s_plain.exact_bits == s_alias.exact_bits


def test_short_decimal_float_pricing_and_exact_roundtrip() -> None:
    def _single_float_program_bits(literal: str) -> float:
        src = f"def predict(earlier):\n    return {literal}\n"
        return score_python_program(src).exact_bits

    # Baseline for a full binary64 literal (70 literal bits vs 10/16/22 for short decimals).
    bits_full = _single_float_program_bits("3.141592653589793")
    bits_perturbed = _single_float_program_bits("0.10000000000000002")
    bits_01 = _single_float_program_bits("0.1")
    bits_0085 = _single_float_program_bits("0.085")
    bits_28 = _single_float_program_bits("2.8")
    bits_special = _single_float_program_bits("0.5")

    assert bits_full == bits_perturbed
    assert round(bits_full - bits_01) == 60      # 70 - 10
    assert round(bits_full - bits_28) == 54      # 70 - 16
    assert round(bits_full - bits_0085) == 48    # 70 - 22
    assert round(bits_full - bits_special) == 62  # 70 - 8

    # Verify erased execution preserves bit-exact IEEE-754 floats for all cases.
    for lit in ("0.1", "0.085", "2.8", "0.10000000000000002", "3.141592653589793", "-0.0", "1e-12", "1e-13", "1e30", "5e-324"):
        scored = score_python_program(f"def predict(earlier):\n    return {lit}\n")
        fn = _exec_erased(scored.erased_source, scored.entrypoint_name)
        assert struct.pack("!d", fn(())) == struct.pack("!d", float(lit))


@pytest.mark.parametrize(
    "source",
    [
        "import scipy.datasets\ndef generate(n):\n    return [0] * n\n",
        "from scipy import datasets\ndef generate(n):\n    return [0] * n\n",
        "from scipy.datasets import electro\ndef generate(n):\n    return [0] * n\n",
        "import scipy\ndef generate(n):\n    return [0] * n\n",
        "import zlib\ndef generate(n):\n    return [0] * n\n",
        "import lzma\ndef generate(n):\n    return [0] * n\n",
        "import bz2\ndef generate(n):\n    return [0] * n\n",
        "import gzip\ndef generate(n):\n    return [0] * n\n",
        "import base64\ndef generate(n):\n    return [0] * n\n",
        "import binascii\ndef generate(n):\n    return [0] * n\n",
        "import os\ndef generate(n):\n    return [0] * n\n",
        "from pathlib import os\ndef generate(n):\n    return [0] * n\n",
        "from random import SystemRandom\ndef generate(n):\n    return [0] * n\n",
        "from random import _os\ndef generate(n):\n    return [0] * n\n",
        "from typing import sys\ndef generate(n):\n    return [0] * n\n",
        "import numpy.ctypeslib\ndef generate(n):\n    return [0] * n\n",
        "import seed42.generators\ndef generate(n):\n    return [0] * n\n",
        "from math import *\ndef generate(n):\n    return [0] * n\n",
        "from . import helper\ndef generate(n):\n    return [0] * n\n",
        "def generate(n):\n    if False:\n        import os\n    return [0] * n\n",
    ],
)
def test_disallowed_imports_rejected(source: str) -> None:
    assert "scipy.datasets" in DEFAULT_BLOCKED_IMPORTS
    assert "seed42_r" in DEFAULT_ALLOWED_IMPORTS
    with pytest.raises(PythonProgramError) as exc_info:
        score_python_program(source)
    assert exc_info.value.kind is ProgramErrorKind.DISALLOWED_IMPORT


@pytest.mark.parametrize(
    ("source", "expected_kind"),
    [
        ("def helper(n):\n    return [0] * n\n", ProgramErrorKind.MISSING_ENTRYPOINT),
        (
            "def generate(n):\n    return [0] * n\ndef predict(earlier):\n    return 0\n",
            ProgramErrorKind.AMBIGUOUS_ENTRYPOINT,
        ),
        (
            "def predict(e):\n    return 0\ndef predict(e):\n    return 1\n",
            ProgramErrorKind.AMBIGUOUS_ENTRYPOINT,
        ),
        ("def generate():\n    return []\n", ProgramErrorKind.BAD_SIGNATURE),
        ("def generate(a, b, c):\n    return []\n", ProgramErrorKind.BAD_SIGNATURE),
        ("def generate(*args):\n    return []\n", ProgramErrorKind.BAD_SIGNATURE),
        ("def generate(n, **kw):\n    return []\n", ProgramErrorKind.BAD_SIGNATURE),
        ("def predict(earlier, *, flag=False):\n    return 0\n", ProgramErrorKind.BAD_SIGNATURE),
        ("async def generate(n):\n    return [0] * n\n", ProgramErrorKind.BAD_SIGNATURE),
        ("def predict(earlier):\n    yield 0.0\n", ProgramErrorKind.BAD_SIGNATURE),
        ("generate = lambda n: [0] * n\n", ProgramErrorKind.BAD_SIGNATURE),
        (
            "def _dec(f):\n    return f\n@_dec\ndef generate(n):\n    return [0] * n\n",
            ProgramErrorKind.BAD_SIGNATURE,
        ),
        ("def generate(n):\n    return eval('n')\n", ProgramErrorKind.DISALLOWED_SYNTAX),
        ("def generate(n):\n    return len.__self__.eval('n')\n", ProgramErrorKind.DISALLOWED_SYNTAX),
        ("def generate(n):\n    return [0 * \n", ProgramErrorKind.SYNTAX),
        ("def generate(n):\n    return " + "[" * 105 + "0" + "]" * 105 + "\n", ProgramErrorKind.SYNTAX),
        ("def generate(n):\n    return 0x" + "f" * 4000 + "\n", ProgramErrorKind.SYNTAX),
    ],
)
def test_entrypoint_and_syntax_validation(source: str, expected_kind: ProgramErrorKind) -> None:
    with pytest.raises(PythonProgramError) as exc_info:
        score_python_program(source)
    assert exc_info.value.kind is expected_kind


def test_arity_two_size_limit_and_stateful_erased_execution() -> None:
    batch_2d = """
def generate(n, shape):
    rows, cols = shape
    return [r * 10 + c for r in range(rows) for c in range(cols)]
"""
    s_batch = score_python_program(batch_2d)
    assert s_batch.mode is ProgramMode.BATCH
    assert s_batch.entrypoint_arity == 2
    fn_batch = _exec_erased(s_batch.erased_source, s_batch.entrypoint_name)
    assert fn_batch(6, (2, 3)) == [0, 1, 2, 10, 11, 12]

    stateful_seq = """
class _Ewma:
    __slots__ = ("_alpha", "_level")
    def __init__(self, alpha):
        self._alpha = alpha
        self._level = 0.0
    def _step(self, value, weight=1.0):
        self._level = self._alpha * value * weight + (1.0 - self._alpha) * self._level
        return self._level

_tracker = _Ewma(0.5)

def predict(earlier, observed):
    if not earlier:
        return 0.0
    if observed[-1]:
        return _tracker._step(earlier[-1], weight=1.0)
    return _tracker._level
"""
    s_seq = score_python_program(stateful_seq)
    assert s_seq.mode is ProgramMode.SEQUENTIAL
    assert s_seq.entrypoint_arity == 2
    fn_seq = _exec_erased(s_seq.erased_source, s_seq.entrypoint_name)
    assert fn_seq((), ()) == 0.0
    assert fn_seq((4.0,), (True,)) == 2.0
    assert fn_seq((4.0, 2.0), (True, False)) == 2.0

    with pytest.raises(PythonProgramError) as exc_info:
        score_python_program(batch_2d, max_bytes=16)
    assert exc_info.value.kind is ProgramErrorKind.TOO_LARGE
