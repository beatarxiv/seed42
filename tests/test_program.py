"""Tests for the safe vector program DSL (`seed42-program/1`), MDL codec, and program certificates."""

from __future__ import annotations

import ast
import json
import math
import statistics
import struct
from decimal import Decimal, ROUND_HALF_EVEN
from pathlib import Path

import pytest

from seed42.certificate import (
    CertificateError,
    ProgramClaim,
    ProgramClaimKind,
    load_certificate,
    parse_certificate,
)
from seed42.archive import unpack
from seed42.dgp import Dataset, score_dgp_v1
from seed42.generators import draws
from seed42.program import (
    BYTECODE_MAGIC,
    MAX_BYTECODE_BYTES,
    MAX_SOURCE_BYTES,
    PROGRAM_SCHEMA,
    MdlBreakdown,
    Program,
    ProgramError,
    apply_patches,
    baseline_bits,
    decode_baseline,
    decode_program,
    encode_baseline,
    encode_patches,
    encode_program,
    mdl_breakdown,
    parse_program,
    run_program,
)
from seed42.storage import Method, recover, store
from seed42.target import Target, TargetStore, load_target, parse_target
from seed42.verify import FailureReason, Outcome, ReplayKind, main, verify_certificate

ROOT = Path(__file__).resolve().parent.parent
SYNTHETIC_TARGETS = ROOT / "targets" / "synthetic"
SYNTHETIC_CERTS = ROOT / "certificates" / "synthetic"


def _make_target(
    values: list[str],
    *,
    shape: list[int] | None = None,
    decimals: int | None = 2,
    rounding: str = "half_even",
    target_id: str = "test-target",
) -> Target:
    precision = (
        {"kind": "fixed_decimals", "decimals": decimals}
        if decimals is not None
        else {"kind": "printed"}
    )
    return parse_target(
        {
            "schema": "seed42-target/1",
            "id": target_id,
            "version": 1,
            "source": {
                "kind": "synthetic",
                "citation": "Unit test synthetic target.",
                "locator": "tests/test_program.py",
            },
            "shape": shape if shape is not None else [len(values)],
            "selection": "all test values",
            "precision": precision,
            "rounding": rounding,
            "values": values,
        }
    )


def _fmt_half_even(values: tuple[float, ...], decimals: int = 2) -> list[str]:
    q = Decimal(1).scaleb(-decimals)
    return [str(Decimal.from_float(v).quantize(q, rounding=ROUND_HALF_EVEN)) for v in values]


def _pearson_corr(x: tuple[float, ...], y: tuple[float, ...]) -> float:
    mx, my = statistics.fmean(x), statistics.fmean(y)
    xc = [a - mx for a in x]
    yc = [b - my for b in y]
    num = sum(a * b for a, b in zip(xc, yc))
    den = math.sqrt(sum(a * a for a in xc) * sum(b * b for b in yc))
    return num / den


# --- AST sandbox & security rejections ------------------------------------------------------


def test_program_module_uses_no_eval_or_exec() -> None:
    tree = ast.parse((ROOT / "seed42" / "program.py").read_text(encoding="utf-8"))
    forbidden_calls = {"eval", "exec", "compile", "__import__"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            assert node.func.id not in forbidden_calls


@pytest.mark.parametrize(
    "source",
    [
        "",
        "   \n  ",
        "__import__('os').system('echo pwn')",
        "eval('1 + 1')",
        "exec('x = 1')",
        "open('/etc/passwd')",
        "(1).__class__.__base__.__subclasses__()",
        "s = r_stream(1)\ns.__class__",
        "s = r_stream(1)\ns._word()",
        "x = arange(5)\nx.append(1)",
        "import math\narange(5)",
        "from os import path\narange(5)",
        "for i in arange(5):\n    x = i\narange(5)",
        "while 1:\n    x = 1\narange(5)",
        "[x for x in arange(5)]",
        "(lambda x: x)(1)",
        "def f(x):\n    return x\nf(1)",
        "x = 1\ny = 2",  # final statement is an assignment, not an output expression
        "a, b = 1, 2\na",
        "_hidden = 1\n_hidden",
        "abs = 1\nabs",
        "pi = 3\npi",
        "x = [1, 2, 3]\nconcat(*x)",
        "r_rnorm(**{'seed': 1, 'n': 5})",
        "literal([1, 'bad'])",
        "patch(arange(5), {'0': 1.0})",
        "patch(arange(5), {-1: 1.0})",
        "arange(5) if 1 else arange(5)",
        "1 < 2",
        "1 // 2",
        "1 % 2",
        "abs(" * 80 + "1" + ")" * 80,
        "1 + (" * 80 + "1" + ")" * 80,
        "x = 1\n" * 130 + "x",
        "1 + " * 300 + "1",
        " " * (MAX_SOURCE_BYTES + 1) + "1",
    ],
)
def test_sandbox_rejects_unsafe_or_disallowed_syntax(source: str) -> None:
    with pytest.raises(ProgramError):
        parse_program(source)


@pytest.mark.parametrize(
    "source",
    [
        "2 ** 100000000",
        "10 ** 1000",
        "(-1.0) ** 0.5",
        "0.0 ** -1",
        "1 / 0",
        "exp(1000)",
        "log(0)",
        "log(-2)",
        "sqrt(-1)",
        "qnorm([0.25, 0])",
        "qnorm(1)",
        "qnorm(0.5, sd=-1)",
        "qnorm(0.9, sd=1.7e308)",
        "1e308 * 10",
        "repeat(arange(1000), 1000)",
        "arange(0, 1000000, 1)",
        "arange(0, 1, 1e-9)",
        "r_rnorm(1, 100000)",
        "r_rnorm(1, 10, 1000000)",
        "r_rnorm(True, 10)",
        "True + 1",
        "s = r_stream(1)\ns.normal(5)",
        "s = np_stream(1)\ns.rnorm(5)",
        "s = r_stream(1)\ns",  # cannot return stream object
        "filter_gt(arange(5), 10, 1)",
        "filter_lt(arange(5), -1, 1)",
        "filter_between(arange(5), 2, 1, 1)",
        "standardize(repeat(3.0, 5))",
        "arange(5)[::0]",
        "arange(5)[10]",
        "clip(arange(5), 3, 1)",
        "round(arange(5), 50)",
        "columns(arange(5), arange(6))",
        "patch(arange(5), {5: 1.0})",
        "orthogonalize(literal([1e200, -1e200]), literal([1e200, -1e200]))",
        "std(literal([1e200, -1e200]))",
        "standardize(literal([1e200, -1e200]))",
        "mean(literal([1e308, 1e308]))",
    ],
)
def test_sandbox_rejects_runtime_bombs_and_domain_errors(source: str) -> None:
    with pytest.raises(ProgramError):
        run_program(source)


@pytest.mark.parametrize("source", ["{n}", "2**{n}", "[{n}, 1]", "patch(arange(3), {{0: {n}}})", "'\ud800'"])
def test_unreadable_constants_are_program_errors(source: str) -> None:
    """One bad submission must get a verdict. Any other exception would stop the whole batch."""
    with pytest.raises(ProgramError):
        parse_program(source.format(n="0x" + "f" * 8000))


def test_forged_bytecode_and_nested_baseline_repeat_rejected() -> None:
    for forged in (
        b"S42P\x01\x60\x05\x00\x00",
        b"S42P\x01\x63\x00",
        b"S42P\x01\x64\x00",
        b"S42P\x01\x3c\x00",
        b"S42P\x01\x61\x00",
    ):
        with pytest.raises(ProgramError):
            run_program(Program(source="x", bytecode=forged))
    with pytest.raises(ProgramError):
        decode_baseline(b"\x01\x01" * 2000, 1)


# --- Canonical bytecode round-trip & decoder fuzzing ----------------------------------------


@pytest.mark.parametrize(
    "source",
    [
        "exp(1.2 + 0.4 * r_rnorm(1987654321, 20))",
        "r_runif(7, 15, skip=3) * 10 - 5",
        "qnorm(0.2 + 0.6 * r_runif(11, 15), sd=2, mean=-0.5) + qnorm(0.5)",
        "np_normal(42, 12, 2) + np_uniform(42, 12)",
        "t = arange(24)\n320 + 0.15 * t + 2.5 * sin(2 * pi * t / 12) + 0.6 * cos(4 * pi * t / 12)",
        "z = r_rnorm(99, 60)\nsort(abs(clip(z, -2.5, 2.5)), True)[0:20:2]",
        "z = r_rnorm(12, 80)\nconcat(filter_gt(z, 0.5, 5), filter_lt(z, -0.5, 5), filter_between(z, -0.2, 0.2, 5))",
        "v = repeat(literal([1.25, -2.5, 3.75]), 4)\npatch(floor(v) + ceil(v) + round(v, 1), {0: 9.5, 7: -0.0})",
        "v = literal([0.12345678901234567, -1e-20, 1e20])\nsqrt(abs(v)) + log(abs(v) + 1)",
        "s = r_stream(2026, 4)\ns.skip(3)\nx = 10 + 2 * s.rnorm(12)\ny = 5 + 0.7 * x + orthogonalize(s.rnorm(12), x)\ncolumns(x, y)",
        "s = np_stream(77)\na = standardize(s.normal(10), 1)\nb = s.uniform(10) - mean(a) + std(a, 0) + a[0]\nrows(a, b)",
    ],
)
def test_bytecode_round_trip_executes_identically(source: str) -> None:
    prog = parse_program(source)
    raw = encode_program(prog)
    decoded = decode_program(raw)
    out_orig = run_program(prog)
    out_dec = run_program(decoded)
    assert out_dec == out_orig
    assert encode_program(decoded) == raw
    # Re-parsing the decompiled canonical source also reproduces identical output.
    assert run_program(parse_program(decoded.source)) == out_orig


def test_bytecode_truncation_and_corruption_rejected() -> None:
    raw = encode_program(
        "s = r_stream(42)\nx = 10 + 2 * s.rnorm(8)\npatch(x, {1: 3.14, 5: -2.5})"
    )
    # Every truncated prefix must fail cleanly with ProgramError.
    for cut in range(len(raw)):
        with pytest.raises(ProgramError):
            decode_program(raw[:cut])

    bad_payloads = [
        raw + b"\x00",  # trailing garbage after END
        b"XXXX\x01\x80\x00",  # bad magic
        BYTECODE_MAGIC,  # empty program
        BYTECODE_MAGIC + b"\x00",  # END with empty stack
        BYTECODE_MAGIC + b"\x7F\x00",  # unknown opcode
        BYTECODE_MAGIC + b"\x03" + struct.pack(">d", float("nan")) + b"\x00",  # NaN float64
        BYTECODE_MAGIC + b"\x03" + struct.pack(">d", float("inf")) + b"\x00",  # Inf float64
        BYTECODE_MAGIC + b"\x06\x02\x00",  # invalid bool byte
        BYTECODE_MAGIC + b"\xC0\x00",  # load unassigned slot 0
        BYTECODE_MAGIC + b"\x80\x81\x00",  # 2 values left on stack
        BYTECODE_MAGIC + b"\x20\x00",  # stack underflow on ADD
        BYTECODE_MAGIC + b"\x01\x80\x00\x00",  # non-canonical varint
        BYTECODE_MAGIC + b"\x80\x10\x40\x00",  # slot 64 out of range
        BYTECODE_MAGIC + b"\x80\x62\x02\x03\x81\x01\x82\x00",  # unsorted patch indices (3 then 1)
        BYTECODE_MAGIC + b"\x80" * (MAX_BYTECODE_BYTES + 1),  # oversized
    ]
    for payload in bad_payloads:
        with pytest.raises(ProgramError):
            decode_program(payload)


# --- Seeded streams & statistical/vector operations -----------------------------------------


def test_stateless_and_stateful_streams_match_generators_exactly() -> None:
    # Stateless R & NumPy draws with skip words.
    assert list(run_program("r_rnorm(123, 15, skip=5)").values) == draws("r_mt:rnorm", 123, 15, 5)
    assert list(run_program("r_runif(123, 15, skip=5)").values) == draws("r_mt:runif", 123, 15, 5)
    assert list(run_program("np_normal(42, 15, skip=4)").values) == draws(
        "numpy_legacy:standard_normal", 42, 15, 4
    )
    assert list(run_program("np_uniform(42, 15, skip=4)").values) == draws(
        "numpy_legacy:random_sample", 42, 15, 4
    )

    # Stateful R stream: runif(3) consumes 3 words, skip(2) consumes 2 words, then rnorm(8).
    r_prog = (
        "s = r_stream(42)\n"
        "u = s.runif(3)\n"
        "s.skip(2)\n"
        "z = s.rnorm(8)\n"
        "concat(u, z)"
    )
    expected_r = draws("r_mt:runif", 42, 3, 0) + draws("r_mt:rnorm", 42, 8, 5)
    assert list(run_program(r_prog).values) == expected_r

    # Stateful NumPy stream: odd-length normal(3) caches the 4th polar normal for normal(4).
    np_prog = (
        "s = np_stream(42)\n"
        "a = s.normal(3)\n"
        "b = s.normal(4)\n"
        "concat(a, b)"
    )
    assert list(run_program(np_prog).values) == draws("numpy_legacy:standard_normal", 42, 7, 0)


def test_seasonal_trend_harmonics_and_seeded_noise() -> None:
    src = (
        "t = arange(48)\n"
        "z = r_rnorm(4242, 48)\n"
        "320 + 0.15 * t + 2.8 * sin(2 * pi * t / 12) + 0.7 * cos(4 * pi * t / 12) + 0.3 * (z - mean(z))"
    )
    out = run_program(src)
    assert out.shape == (48,)
    assert out.values[-1] > out.values[0]  # upward trend over 4 years
    target = _make_target(_fmt_half_even(out.values, 2), decimals=2)
    mdl = mdl_breakdown(src, target)
    assert mdl.patch_bits == 0.0
    assert mdl.bits_saved > 50.0


def test_folded_strided_filtered_and_sorted_operations() -> None:
    z = draws("r_mt:rnorm", 77, 120)

    # Folded normal: abs(z)
    folded = run_program("10 + 3 * abs(r_rnorm(77, 20))")
    assert list(folded.values) == pytest.approx([10.0 + 3.0 * abs(v) for v in z[:20]])

    # Strided column: every 4th element starting at offset 1
    strided = run_program("r_rnorm(77, 40)[1::4]")
    assert list(strided.values) == z[1:40:4]
    assert run_program("slice(r_rnorm(77, 40), 1, None, 4)").values == strided.values

    # Filtered draws: gt, lt, between
    f_gt = run_program("filter_gt(r_rnorm(77, 120), 0.5, 10)")
    assert list(f_gt.values) == [v for v in z if v > 0.5][:10]
    f_lt = run_program("filter_lt(r_rnorm(77, 120), -0.5, 10)")
    assert list(f_lt.values) == [v for v in z if v < -0.5][:10]
    f_mid = run_program("filter_between(r_rnorm(77, 120), -0.5, 0.5, 10)")
    assert list(f_mid.values) == [v for v in z if -0.5 < v < 0.5][:10]

    # Sorted ascending & descending
    assert list(run_program("sort(r_rnorm(77, 20))").values) == sorted(z[:20])
    assert list(run_program("sort(r_rnorm(77, 20), reverse=True)").values) == sorted(
        z[:20], reverse=True
    )


def test_correlated_two_column_joint_dgp() -> None:
    src = (
        "s = r_stream(2026)\n"
        "x = 10 + 2 * s.rnorm(20)\n"
        "e = standardize(orthogonalize(s.rnorm(20), x))\n"
        "y = 25 + 4 * (0.8 * standardize(x) + 0.6 * e)\n"
        "columns(x, y)"
    )
    out = run_program(src)
    assert out.shape == (20, 2)
    assert len(out.columns) == 2
    x_col, y_col = out.columns
    # Row-major flat layout interleaves (x[i], y[i]).
    assert out.values[:4] == (x_col[0], y_col[0], x_col[1], y_col[1])
    assert statistics.fmean(y_col) == pytest.approx(25.0, abs=1e-12)
    assert statistics.pstdev(y_col) == pytest.approx(4.0, abs=1e-12)
    assert _pearson_corr(x_col, y_col) == pytest.approx(0.8, abs=1e-12)

    # Top-level tuple (x, y) compiles identically to columns(x, y).
    tuple_src = src.replace("columns(x, y)", "(x, y)")
    assert encode_program(tuple_src) == encode_program(src)


# --- Baseline codec & patch MDL accounting --------------------------------------------------


def test_lossless_storage_selects_the_shortest_method_and_preserves_the_printed_numbers() -> None:
    for readings, method in [
        ([str(x) for x in range(-200, 100)], Method.CHANGES),
        (["1.3", "-2.7"] * 32 + ["1.3"], Method.REPEAT),
        (["1.25", "1.26", "1.23"], Method.DIRECT),
        (["0.1234567890123456789012345678912345", "-0.0070", "2"], Method.DIRECT),
    ]:
        storage = store(_make_target(readings, decimals=None))
        assert storage.method is method
        assert storage.default_bits <= storage.direct_bits
        for stream in (storage.direct, storage.default):
            assert recover(stream, len(readings)) == tuple(readings)


def test_archive_prices_and_preserves_rounding_spelling_and_signed_errors() -> None:
    for readings, decimals, rounding, source, expected_steps in [
        (["5.2", "-1.00", "0.00"], 2, "half_even", "[5.20, -1, 0]", (0, 0, 0)),
        (["1.3", "2.00", "0", "-1.1"], None, "half_up", "[1.25, 2.01, 0, -1.25]", (0, -1, 0, 2)),
        (["-0.00", "0.01", "0.00"], 2, "half_even", "[0, 0.02, 0]", (0, -1, 0)),
    ]:
        target = _make_target(readings, decimals=decimals, rounding=rounding)
        score = score_dgp_v1(Dataset.from_target(target), source)
        assert score.residual_steps == expected_steps
        assert unpack(score.archive.data) == tuple(readings)
        assert recover(store(target).default, len(readings)) == tuple(readings)
        for bad in (score.archive.data[:-1], score.archive.data + b"\x00"):
            with pytest.raises(ProgramError):
                unpack(bad)


def test_shared_printing_rule_is_charged_once_and_keeps_decimal_places() -> None:
    readings = ["346.0", "346.31", "346.5", "347.0"] * 16
    target = _make_target(readings)
    fixed = _make_target([f"{Decimal(x):.2f}" for x in readings])
    score = score_dgp_v1(Dataset.from_target(target), "repeat([346, 346.3, 346.5, 347], 16)")
    assert score.archive.spelling_bits == 8
    assert unpack(score.archive.data) == tuple(readings)
    original, uniform = store(target), store(fixed)
    assert original.direct_bits == uniform.direct_bits + 8
    assert original.default_bits == uniform.default_bits + 8
    for stream in (original.direct, original.default):
        assert recover(stream, len(readings)) == tuple(readings)


def test_baseline_round_trip_and_repeating_pattern_advantage() -> None:
    # Repeating target (period 2 over 30 items) beats non-repeating target of equal range.
    rep_target = _make_target(["1.25", "4.75"] * 15, decimals=2)
    raw_rep = encode_baseline(rep_target)
    assert decode_baseline(raw_rep, 30) == tuple(v.decimal for v in rep_target.values)

    varied_vals = [f"{1.25 + 0.12 * i:.2f}" for i in range(30)]
    varied_target = _make_target(varied_vals, decimals=2)
    raw_var = encode_baseline(varied_target)
    assert decode_baseline(raw_var, 30) == tuple(v.decimal for v in varied_target.values)
    assert baseline_bits(rep_target) < baseline_bits(varied_target)

    # Constant target & mixed printed-precision target round-trip cleanly.
    const_target = _make_target(["5.00"] * 12, decimals=2)
    assert decode_baseline(encode_baseline(const_target), 12) == tuple(
        v.decimal for v in const_target.values
    )
    mixed_target = _make_target(["1", "1.5", "2.25", "3.0"], decimals=None)
    assert decode_baseline(encode_baseline(mixed_target), 4) == tuple(
        v.decimal for v in mixed_target.values
    )


def test_inline_and_external_patches_have_identical_mdl_accounting() -> None:
    base_src = "exp(1.2 + 0.4 * r_rnorm(1987654321, 20))"
    inline_src = f"patch({base_src}, {{3: 9.99, 12: 1.11}})"
    target = load_target(SYNTHETIC_TARGETS / "synthetic-r-lognormal-seed-outside-dictionary.v1.json")

    mdl_ext = mdl_breakdown(base_src, target, patches={3: 9.99, 12: 1.11})
    mdl_inl = mdl_breakdown(inline_src, target)
    assert mdl_inl == mdl_ext
    assert mdl_inl.patch_bits > 0.0
    assert mdl_inl.total_bits == mdl_inl.program_bits + mdl_inl.patch_bits
    assert encode_patches({}) == b""

    # `apply_patches=False` returns pre-patch values while reporting patch_indices.
    out_patched = run_program(inline_src, apply_patches=True)
    out_raw = run_program(inline_src, apply_patches=False)
    assert out_patched.patch_indices == (3, 12)
    assert out_raw.patch_indices == (3, 12)
    assert out_patched.values[3] == 9.99
    assert out_raw.values == run_program(base_src).values
    assert apply_patches(out_raw.values, {3: 9.99, 12: 1.11}) == out_patched.values


# --- Target-bound `kind: "program"` certificates & verifier ---------------------------------


def test_all_synthetic_certificates_verify_against_synthetic_targets() -> None:
    store = TargetStore.from_paths([SYNTHETIC_TARGETS])
    certs = sorted(SYNTHETIC_CERTS.glob("*.json"))
    assert len(certs) >= 5
    program_certs = 0
    for path in certs:
        cert = load_certificate(path)
        verdict = verify_certificate(cert, store)
        assert verdict.ok, f"{path.name}: {verdict.detail}"
        if isinstance(cert.claim, ProgramClaim):
            program_certs += 1
            assert cert.claim.kind is ProgramClaimKind.PROGRAM
            assert verdict.replay_kind is ReplayKind.EXACT_VALUES
            assert verdict.outcome is Outcome.STRONG
            assert verdict.mdl is not None
            assert isinstance(verdict.mdl, MdlBreakdown)
            assert verdict.mdl.bits_saved >= 30.0
            assert verdict.excess_bits == pytest.approx(verdict.mdl.bits_saved)
    assert program_certs >= 3


def test_program_certificate_respects_target_rounding_rules() -> None:
    # Exact binary half-way ties at 1 decimal place: 1.25 -> 1.2 (half_even) vs 1.3 (half_up).
    src = "literal([1.25, 1.75, 2.25, 2.75])"
    t_even = _make_target(["1.2", "1.8", "2.2", "2.8"], decimals=1, rounding="half_even")
    t_up = _make_target(["1.3", "1.8", "2.3", "2.8"], decimals=1, rounding="half_up")

    def cert_for(t: Target) -> object:
        return parse_certificate(
            {
                "schema": "seed42-certificate/1",
                "id": "cert-rounding",
                "target": {"id": t.id, "version": t.version, "digest": t.digest},
                "claim": {"kind": "program", "source": src},
            }
        )

    v_even = verify_certificate(cert_for(t_even), TargetStore([t_even]))
    v_up = verify_certificate(cert_for(t_up), TargetStore([t_up]))
    assert v_even.replay_kind is ReplayKind.EXACT_VALUES and not v_even.mismatches
    assert v_up.replay_kind is ReplayKind.EXACT_VALUES and not v_up.mismatches
    # Literal copy replays all values, but saves <= 0 bits so outcome must be WEAK (never MATCH/STRONG).
    assert v_even.outcome is Outcome.WEAK and not v_even.ok
    assert v_even.mdl is not None and v_even.mdl.bits_saved < 0.0

    # Cross-checking half_even values under half_up must fail on indices 0 and 2.
    t_mismatch = _make_target(["1.2", "1.8", "2.2", "2.8"], decimals=1, rounding="half_up")
    v_bad = verify_certificate(cert_for(t_mismatch), TargetStore([t_mismatch]))
    assert v_bad.outcome is Outcome.MISMATCH
    assert v_bad.failure_reason is FailureReason.VALUE_MISMATCH
    assert v_bad.mismatches == (0, 2)


def test_program_certificate_patches_shape_and_digest_binding() -> None:
    store = TargetStore.from_paths([SYNTHETIC_TARGETS])
    base_cert = json.loads(
        (SYNTHETIC_CERTS / "synthetic-seasonal-trend-noise.json").read_text(encoding="utf-8")
    )

    # 1. Perturb one value in a modified target and recover exact replay with 1 external patch.
    raw_t = json.loads(
        (SYNTHETIC_TARGETS / "synthetic-seasonal-trend-noise.v1.json").read_text(encoding="utf-8")
    )
    raw_t.pop("digest")
    raw_t["values"][5] = "399.99"
    perturbed_target = parse_target(raw_t)

    # Without patch -> VALUE_MISMATCH at index 5.
    unpatched_cert = parse_certificate(
        {
            "schema": "seed42-certificate/1",
            "id": "cert-unpatched",
            "target": {
                "id": perturbed_target.id,
                "version": perturbed_target.version,
                "digest": perturbed_target.digest,
            },
            "claim": base_cert["claim"],
        }
    )
    v_unpatched = verify_certificate(unpatched_cert, TargetStore([perturbed_target]))
    assert v_unpatched.outcome is Outcome.MISMATCH
    assert v_unpatched.failure_reason is FailureReason.VALUE_MISMATCH
    assert v_unpatched.mismatches == (5,)

    # With 1 external patch -> PATCHED (distinct from unpatched EXACT_VALUES), patch_bits > 0, still saves bits.
    patched_cert = parse_certificate(
        {
            "schema": "seed42-certificate/1",
            "id": "cert-patched",
            "target": {
                "id": perturbed_target.id,
                "version": perturbed_target.version,
                "digest": perturbed_target.digest,
            },
            "claim": {**base_cert["claim"], "patches": {"5": "399.99"}},
        }
    )
    v_patched = verify_certificate(patched_cert, TargetStore([perturbed_target]))
    assert v_patched.replay_kind is ReplayKind.PATCHED
    assert v_patched.mdl is not None and v_patched.mdl.patch_bits > 0.0
    assert v_patched.mdl.bits_saved > 0.0

    # Inline patch() in DSL source must also be classified as PATCHED, never EXACT_VALUES.
    lines = base_cert["claim"]["source"].splitlines()
    inline_source = "\n".join([*lines[:-1], f"patch({lines[-1]}, {{5: 399.99}})"])
    inline_patched_cert = parse_certificate(
        {
            "schema": "seed42-certificate/1",
            "id": "cert-inline-patched",
            "target": {
                "id": perturbed_target.id,
                "version": perturbed_target.version,
                "digest": perturbed_target.digest,
            },
            "claim": {**base_cert["claim"], "source": inline_source},
        }
    )
    v_inline = verify_certificate(inline_patched_cert, TargetStore([perturbed_target]))
    assert v_inline.replay_kind is ReplayKind.PATCHED
    assert v_inline.mdl is not None and v_inline.mdl.patch_bits > 0.0

    # Against the original store, the perturbed target's digest is rejected.
    v_digest = verify_certificate(patched_cert, store)
    assert v_digest.outcome is Outcome.MISMATCH
    assert v_digest.failure_reason is FailureReason.TARGET_DIGEST_MISMATCH

    # 2. Transposed 2D matrix shape ((2, 20) vs (20, 2)) fails with SHAPE_MISMATCH.
    joint_cert = json.loads(
        (SYNTHETIC_CERTS / "synthetic-correlated-2col-joint.json").read_text(encoding="utf-8")
    )
    joint_cert["claim"]["source"] = joint_cert["claim"]["source"].replace("columns(x, y)", "rows(x, y)")
    v_shape = verify_certificate(parse_certificate(joint_cert), store)
    assert v_shape.outcome is Outcome.MISMATCH
    assert v_shape.failure_reason is FailureReason.SHAPE_MISMATCH


@pytest.mark.parametrize(
    "bad_claim",
    [
        {"kind": "program", "source": "eval('1')"},
        {"kind": "program", "grammar": "seed42-program/99", "source": "arange(5)"},
        {"kind": "program", "source": "arange(5)", "patches": {"01": 1.0}},
        {"kind": "program", "source": "arange(5)", "patches": {"-1": 1.0}},
        {"kind": "program", "source": "arange(5)", "patches": {"0": "NaN"}},
        {"kind": "program", "source": "arange(5)", "patches": {"0": True}},
        {"kind": "program", "source": "arange(5)", "values": ["1.0", "2.0", "3.0"]},
    ],
)
def test_malformed_program_certificates_rejected(bad_claim: dict) -> None:
    target = load_target(SYNTHETIC_TARGETS / "synthetic-r-lognormal-seed-outside-dictionary.v1.json")
    raw = {
        "schema": "seed42-certificate/1",
        "id": "cert-bad",
        "target": {"id": target.id, "version": target.version, "digest": target.digest},
        "claim": bad_claim,
    }
    with pytest.raises(CertificateError):
        parse_certificate(raw)


def test_cli_verifies_program_certificates(capsys: pytest.CaptureFixture[str]) -> None:
    certs = [str(p) for p in sorted(SYNTHETIC_CERTS.glob("*.json"))]
    rc = main(["--targets", str(SYNTHETIC_TARGETS), *certs])
    out = capsys.readouterr().out
    assert rc == 0
    assert "cert-synthetic-r-lognormal-program" in out
    assert "cert-synthetic-seasonal-trend-noise" in out
    assert "cert-synthetic-correlated-2col-joint" in out
    assert "mdl " in out
    assert ReplayKind.EXACT_VALUES.value in out


def test_integer_literal_vector_encodes_without_fractional_inflation() -> None:
    int_src = "literal([-2, 4, 12, 23, 28, 21, 6, -14, -33, -34, -22, -11])"
    float_src = "literal([-2.0, 4.0, 12.0, 23.0, 28.0, 21.0, 6.0, -14.0, -33.0, -34.0, -22.0, -11.0])"
    tenth_src = "literal([-0.2, 0.4, 1.2, 2.3, 2.8, 2.1, 0.6, -1.4, -3.3, -3.4, -2.2, -1.1])"

    p_int = parse_program(int_src)
    p_float = parse_program(float_src)
    p_tenth = parse_program(tenth_src)

    assert p_int.bytecode == p_float.bytecode
    assert p_int.byte_length == p_tenth.byte_length
    assert encode_program(parse_program(decode_program(p_int.bytecode).source)) == p_int.bytecode
    assert run_program(p_int).values == run_program(p_float).values


def test_skip_words_aligned_with_deep_scanner_limit() -> None:
    out = run_program("r_rnorm(1, 3, 250000)")
    assert len(out.values) == 3
    with pytest.raises(ProgramError):
        run_program("r_rnorm(1, 3, 250001)")
    with pytest.raises(ProgramError):
        run_program("s = r_stream(1)\ns.skip(150000)\ns.skip(150000)\ns.rnorm(3)")
    with pytest.raises(ProgramError):
        run_program("r_rnorm(1, 3, 150000) + r_rnorm(2, 3, 150000)")
