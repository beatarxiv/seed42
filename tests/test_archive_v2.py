"""Tests for `seed42-lossless/2` Python 3.13 archives (`seed42.archive`)."""

from __future__ import annotations

from pathlib import Path

import pytest

from seed42 import confinement
from seed42.archive import (
    ARCHIVE_V2_SCHEMA,
    PythonArchive,
    _PROGRAM_V2,
    pack,
    pack_python,
    unpack,
    unpack_python,
)
from seed42.program import ProgramError, parse_program
from seed42.py_runner import RunConfig, run_python_program
from seed42.py_scorer import ProgramMode
from seed42.r_rng import RRng
from seed42.storage import Quantum, ResidualMode, describe_storage_v2
from seed42.target import RoundingRule, load_target
from seed42.witness import parse_value

REPO_ROOT = Path(__file__).resolve().parents[1]
EMPIRICAL_DIR = REPO_ROOT / "targets" / "empirical"

CHAIT_SOUTH_POLE = '''
"""Seasonal differencer for monthly South Pole CO2."""

def predict(earlier: tuple[float, ...]) -> float:
    """Next month equals this month plus last year's month-over-month change."""
    if len(earlier) > 12:
        return earlier[-1] + earlier[-12] - earlier[-13]
    return earlier[-1] if earlier else 342
'''


@pytest.fixture
def linux_confined() -> None:
    try:
        confinement.check_available()
    except confinement.ConfinementError as exc:
        pytest.skip(str(exc))


def _assert_accounting_invariants(arc: PythonArchive) -> None:
    assert arc.program_bits > 0
    assert arc.settings_bits > 0
    assert arc.spelling_bits >= 0
    assert arc.correction_bits >= 0
    assert arc.padding_bits == 0
    assert arc.residual_bits == (
        arc.settings_bits + arc.spelling_bits + arc.correction_bits + arc.padding_bits
    )
    assert arc.mdl_bits == arc.program_bits + arc.residual_bits
    assert arc.score_bits == arc.mdl_bits + arc.speed_bits
    assert len(arc.predictions) == len(arc.quantized_predictions)
    assert 0 <= arc.exact <= arc.visible
    report = arc.report()
    assert report["schema"] == ARCHIVE_V2_SCHEMA
    assert report["score_bits"] == arc.score_bits


@pytest.mark.usefixtures("linux_confined")
def test_south_pole_sequential_archive_beats_baseline_and_roundtrips() -> None:
    target = load_target(EMPIRICAL_DIR / "south-pole-co2-1984-2025.v1.json")
    texts = tuple(v.text for v in target.values)
    storage_v2 = describe_storage_v2(texts, shape=target.shape)

    arc = pack_python(
        target.values,
        CHAIT_SOUTH_POLE,
        shape=target.shape,
        rounding=target.rounding,
    )
    _assert_accounting_invariants(arc)

    assert arc.mode is ProgramMode.SEQUENTIAL
    assert arc.entrypoint_arity == 1
    assert arc.program_bits == 298
    assert arc.speed_bits == 0
    assert arc.spelling_bits == 8  # _TRIM_FRACTION for e.g. "346.0" vs "346.00"
    assert arc.quantum == Quantum(1, 0)
    assert arc.residual_mode is ResidualMode.GLOBAL_RICE
    assert arc.mask_bytes == 0
    assert arc.visible == 504
    assert arc.exact == 13
    assert arc.score_bits < storage_v2.best.bits
    assert len(arc.predictions) == 504
    assert len(arc.quantized_predictions) == 504

    assert unpack(arc.data) == texts
    assert unpack_python(arc.data) == texts
    # Unified unpack also dispatches v2 automatic baseline archives (tags 10..13).
    for baseline in storage_v2.baselines:
        assert unpack(baseline.archive) == texts


@pytest.mark.usefixtures("linux_confined")
def test_michelson_coarse_quantum_preserves_display_and_roundtrips() -> None:
    target = load_target(EMPIRICAL_DIR / "michelson-speed-of-light-1879.v1.json")
    texts = tuple(v.text for v in target.values)
    source = "def generate(n):\n    return [850] * n\n"

    arc = pack_python(
        target.values,
        source,
        shape=target.shape,
        rounding=target.rounding,
    )
    _assert_accounting_invariants(arc)

    assert arc.mode is ProgramMode.BATCH
    assert arc.entrypoint_arity == 1
    assert arc.quantum == Quantum(10, 0)
    assert arc.spelling_bits == 0
    assert arc.speed_bits == 0
    assert arc.visible == 100
    assert arc.exact == sum(t == "850" for t in texts)
    assert arc.quantized_predictions == ("850",) * 100
    assert all("E" not in s for s in arc.quantized_predictions)
    assert unpack(arc.data) == texts


@pytest.mark.usefixtures("linux_confined")
def test_seed42_r_batch_integration_exact_and_residual() -> None:
    draws = RRng(42).rnorm(24, mean=10.0, sd=2.5)
    exact_values = tuple(parse_value(f"{x:.4f}", fixed_decimals=4) for x in draws)
    source = (
        "import seed42_r as r\n"
        "def generate(n):\n"
        "    return r.RRng(42).rnorm(n, mean=10.0, sd=2.5)\n"
    )

    arc_exact = pack_python(exact_values, source, rounding=RoundingRule.HALF_EVEN)
    _assert_accounting_invariants(arc_exact)
    assert arc_exact.mode is ProgramMode.BATCH
    assert arc_exact.exact == 24
    assert arc_exact.visible == 24
    assert arc_exact.residual_mode is None
    assert arc_exact.correction_bits == 0
    assert arc_exact.work_units >= 48  # 2 words per R inversion normal
    assert arc_exact.speed_bits == 0
    assert unpack(arc_exact.data) == tuple(v.text for v in exact_values)

    # Perturb two cells so Escape-Rice residuals are required alongside RRng replay.
    perturbed = list(exact_values)
    perturbed[5] = parse_value(f"{draws[5] + 0.0007:.4f}", fixed_decimals=4)
    perturbed[19] = parse_value(f"{draws[19] - 0.0012:.4f}", fixed_decimals=4)
    arc_noisy = pack_python(perturbed, source, rounding=RoundingRule.HALF_EVEN)
    _assert_accounting_invariants(arc_noisy)
    assert arc_noisy.exact == 22
    assert arc_noisy.residual_mode is not None
    assert arc_noisy.correction_bits > 0
    assert unpack(arc_noisy.data) == tuple(v.text for v in perturbed)


@pytest.mark.usefixtures("linux_confined")
def test_gapped_sequential_rollout_never_leaks_and_supports_mixed_grid() -> None:
    source = """
def predict(earlier, observed):
    if not earlier:
        return 10.0
    if observed[-1]:
        return earlier[-1] + 1.0
    return earlier[-1] + 0.5
"""
    cells = (
        parse_value("10.0", fixed_decimals=1),
        parse_value("20.0", fixed_decimals=1),
        None,
        None,
        parse_value("100.5", fixed_decimals=1),
        None,
        parse_value("101.5", fixed_decimals=1),
    )
    arc = pack_python(cells, source, rounding=RoundingRule.HALF_EVEN)
    _assert_accounting_invariants(arc)

    assert arc.mode is ProgramMode.SEQUENTIAL
    assert arc.entrypoint_arity == 2
    assert arc.visible == 4
    assert arc.mask_bytes == 1
    assert arc.quantized_predictions == ("10.0", "11.0", "21.0", "21.5", "22.0", "101.5", "102.0")
    assert arc.exact == 1  # step 0 matches 10.0 exactly
    assert unpack(arc.data) == ("10.0", "20.0", None, None, "100.5", None, "101.5")

    # Even if caller passes open_loop=True on unpack, sequential decode still runs teacher-forced.
    assert unpack_python(arc.data, config=RunConfig(open_loop=True)) == (
        "10.0", "20.0", None, None, "100.5", None, "101.5",
    )

    # Mixed-exponent gapped sequential series round-trips cleanly without losing per-cell precision.
    mixed_cells = (
        parse_value("10.0"),
        None,
        parse_value("12.34"),
        parse_value("13"),
        None,
        parse_value("15.500"),
    )
    mixed_arc = pack_python(mixed_cells, source, rounding=RoundingRule.HALF_EVEN)
    _assert_accounting_invariants(mixed_arc)
    assert mixed_arc.quantum == Quantum(1, 0)
    assert mixed_arc.mask_bytes == 1
    assert unpack(mixed_arc.data) == ("10.0", None, "12.34", "13", None, "15.500")


@pytest.mark.usefixtures("linux_confined")
def test_2d_column_rice_block_rice_and_escape_rice_outlier() -> None:
    # 1. 2D COLUMN_RICE with 2-arg batch entrypoint `generate(n, shape)`.
    rows, cols = 50, 2
    source_2d = """
def generate(n, shape):
    r_cnt, c_cnt = shape
    return [[0.0 for _ in range(c_cnt)] for _ in range(r_cnt)]
"""
    col_values = []
    for r in range(rows):
        col_values.append(parse_value(str((r % 5) - 2), fixed_decimals=0))
        col_values.append(parse_value(str(((r * 97) % 4001) - 2000), fixed_decimals=0))

    arc_col = pack_python(col_values, source_2d, shape=(rows, cols))
    _assert_accounting_invariants(arc_col)
    assert arc_col.entrypoint_arity == 2
    assert arc_col.residual_mode is ResidualMode.COLUMN_RICE
    assert unpack(arc_col.data) == tuple(v.text for v in col_values)

    # 2. Multi-scale 1D BLOCK_RICE.
    block_steps = (
        [(i % 3) - 1 for i in range(32)]
        + [((i * 251) % 8001) - 4000 for i in range(32)]
        + [(i % 3) - 1 for i in range(32)]
        + [((i * 37) % 129) - 64 for i in range(32)]
    )
    block_values = tuple(parse_value(str(x), fixed_decimals=0) for x in block_steps)
    zero_src = "def generate(n):\n    return [0] * n\n"
    arc_blk = pack_python(block_values, zero_src)
    _assert_accounting_invariants(arc_blk)
    assert arc_blk.residual_mode is ResidualMode.BLOCK_RICE
    assert unpack(arc_blk.data) == tuple(v.text for v in block_values)

    # 3. Single massive EscapeRice outlier stays compact instead of linear Rice blowup.
    outlier_steps = [0, 1, -1, 0] * 12 + [10_000] + [0, -1, 1, 0] * 12
    outlier_values = tuple(parse_value(str(x), fixed_decimals=0) for x in outlier_steps)
    arc_out = pack_python(outlier_values, zero_src)
    _assert_accounting_invariants(arc_out)
    assert arc_out.correction_bits < 400  # v1 Rice at k=3 would need >2,500 bits for the outlier alone
    assert unpack(arc_out.data) == tuple(v.text for v in outlier_values)


@pytest.mark.usefixtures("linux_confined")
def test_half_up_exact_zero_residual_and_interval_rejection() -> None:
    ties_source = "def generate(n):\n    return [-1.5, -0.5, 0.5, 1.5, 2.5][:n]\n"
    half_up_vals = tuple(parse_value(s, fixed_decimals=0) for s in ("-2", "-1", "1", "2", "3"))
    half_even_vals = tuple(parse_value(s, fixed_decimals=0) for s in ("-2", "0", "0", "2", "2"))

    arc_up = pack_python(half_up_vals, ties_source, rounding=RoundingRule.HALF_UP)
    _assert_accounting_invariants(arc_up)
    assert arc_up.exact == 5
    assert arc_up.residual_mode is None
    assert arc_up.correction_bits == 0
    assert unpack(arc_up.data) == ("-2", "-1", "1", "2", "3")

    arc_even = pack_python(half_even_vals, ties_source, rounding=RoundingRule.HALF_EVEN)
    _assert_accounting_invariants(arc_even)
    assert arc_even.exact == 5
    assert arc_even.residual_mode is None
    assert unpack(arc_even.data) == ("-2", "0", "0", "2", "2")

    # Sequential exact zero-residual archive (no residual payload at all).
    seq_exact_src = """
def predict(earlier):
    if not earlier:
        return 1.5
    return earlier[-1] + 1.0
"""
    seq_vals = tuple(parse_value(s, fixed_decimals=1) for s in ("1.5", "2.5", "3.5", "4.5"))
    arc_seq_exact = pack_python(seq_vals, seq_exact_src, rounding=RoundingRule.HALF_EVEN)
    _assert_accounting_invariants(arc_seq_exact)
    assert arc_seq_exact.exact == 4
    assert arc_seq_exact.residual_mode is None
    assert arc_seq_exact.correction_bits == 0
    assert unpack(arc_seq_exact.data) == ("1.5", "2.5", "3.5", "4.5")

    with pytest.raises(ProgramError):
        pack_python(half_up_vals, ties_source, rounding=RoundingRule.INTERVAL)
    with pytest.raises(ProgramError):
        pack_python(
            seq_vals,
            seq_exact_src,
            config=RunConfig(open_loop=True),
        )


@pytest.mark.usefixtures("linux_confined")
def test_heavy_loop_incurs_positive_speed_bits_and_still_roundtrips() -> None:
    heavy_src = """
def generate(n):
    acc = 0
    for _ in range(2500):
        acc += 1
    return [float(acc + i) for i in range(n)]
"""
    vals = tuple(parse_value(str(2500 + i), fixed_decimals=0) for i in range(8))
    arc = pack_python(vals, heavy_src, rounding=RoundingRule.HALF_EVEN)
    _assert_accounting_invariants(arc)

    assert arc.work_units > 64 * len(vals)
    assert arc.speed_bits > 0
    assert arc.score_bits == arc.mdl_bits + arc.speed_bits
    assert arc.exact == len(vals)
    assert unpack(arc.data) == tuple(v.text for v in vals)


@pytest.mark.usefixtures("linux_confined")
def test_unified_unpack_preserves_legacy_v1_and_rejects_corrupt_v2_archives() -> None:
    # Legacy v1 archive continues to pack and unpack via unified unpack().
    prog_v1 = parse_program("repeat([1.5], 4)")
    v1_cells = tuple(parse_value(s, fixed_decimals=1) for s in ("1.5", "2.0", "1.5", "1.0"))
    v1_arc = pack(prog_v1, RoundingRule.HALF_EVEN, v1_cells, (0, 5, 0, -5))
    assert unpack(v1_arc.data) == ("1.5", "2.0", "1.5", "1.0")
    with pytest.raises(ProgramError):
        unpack_python(v1_arc.data)

    # Build valid exact and noisy v2 archives, then mutate every structural invariant.
    seq_src = "def predict(earlier):\n    return earlier[-1] if earlier else 10\n"
    noisy_vals = tuple(parse_value(s, fixed_decimals=0) for s in ("10", "12", "15", "14"))
    noisy_arc = pack_python(noisy_vals, seq_src)
    exact_vals = tuple(parse_value("10", fixed_decimals=0) for _ in range(4))
    exact_arc = pack_python(exact_vals, seq_src)

    corrupt_samples: list[bytes] = [
        b"",
        bytes([_PROGRAM_V2]),  # truncated: missing flags1 byte
        bytes([0x05, 0x00]),  # unknown tag
        noisy_arc.data[:-1],  # truncated residual payload
        noisy_arc.data + b"\x00",  # extra trailing byte
        exact_arc.data + b"\x00",  # trailing byte after EXACT archive
        # Reserved bits set in flags1 (bit 5..7).
        bytes([noisy_arc.data[0], noisy_arc.data[1] | 0x20]) + noisy_arc.data[2:],
        # Reserved residual mode 3 in flags1 bits 3..4.
        bytes([noisy_arc.data[0], (noisy_arc.data[1] & ~0x18) | 0x18]) + noisy_arc.data[2:],
        # Non-zero residual mode alongside EXACT flag.
        bytes([exact_arc.data[0], exact_arc.data[1] | 0x08]) + exact_arc.data[2:],
        # MIXED_GRID + QUANTUM forbidden combination.
        bytes([exact_arc.data[0] | 0x20, exact_arc.data[1] | 0x04]) + exact_arc.data[2:],
        # Flip ARITY_2 bit so entrypoint signature mismatches header.
        bytes([exact_arc.data[0], exact_arc.data[1] | 0x02]) + exact_arc.data[2:],
    ]
    for bad in corrupt_samples:
        with pytest.raises(ProgramError):
            unpack(bad)

    # Corrupt erased source inside archive (length-preserving disallowed import) must fail with ProgramError.
    padded_src = "def generate(n):\n    x = 123456\n    return [0] * n\n"
    padded_vals = tuple(parse_value("0", fixed_decimals=0) for _ in range(4))
    padded_arc = pack_python(padded_vals, padded_src)
    # Replace the assignment statement with an equal-length `import os` statement so wire framing stays valid.
    assign_idx = padded_arc.erased_source.find("123456")
    assert assign_idx > 0
    line_start = padded_arc.erased_source.rfind("\n", 0, assign_idx) + 1
    line_end = padded_arc.erased_source.find("\n", assign_idx)
    orig_line = padded_arc.erased_source[line_start:line_end].encode("utf-8")
    repl_line = b"    import os" + b" " * (len(orig_line) - len(b"    import os"))
    assert len(repl_line) == len(orig_line)
    tampered = padded_arc.data.replace(orig_line, repl_line, 1)
    assert len(tampered) == len(padded_arc.data) and tampered != padded_arc.data
    with pytest.raises(ProgramError):
        unpack(tampered)

    # Corrupt gap bitmap (all-zero or all-one visible bits) must fail with ProgramError.
    gapped_arc = pack_python(
        (parse_value("10", fixed_decimals=0), None, parse_value("10", fixed_decimals=0)),
        seq_src,
    )
    # In exact 3-cell gapped archive, the last byte is the 1-byte visibility bitmap (0b101 = 5).
    assert gapped_arc.mask_bytes == 1
    assert gapped_arc.data[-1] == 0b101
    for bad_mask in (0b000, 0b111, 0b1101):
        with pytest.raises(ProgramError):
            unpack(gapped_arc.data[:-1] + bytes([bad_mask]))


@pytest.mark.usefixtures("linux_confined")
def test_py_runner_step_feedback_validation() -> None:
    src = "def predict(earlier):\n    return 0.0\n"
    with pytest.raises(ValueError):
        run_python_program(
            src,
            mode="sequential",
            entrypoint_name="predict",
            arity=1,
            n=2,
            observed_values=(0.0, 0.0),
            step_feedback=lambda t, p, q: (p, True),
        )
    with pytest.raises(ValueError):
        run_python_program(
            src,
            mode="batch",
            entrypoint_name="predict",
            arity=1,
            n=2,
            step_feedback=lambda t, p, q: (p, True),
        )
    with pytest.raises(ValueError):
        run_python_program(
            src,
            mode="sequential",
            entrypoint_name="predict",
            arity=1,
            n=2,
            step_feedback=lambda t, p, q: (p, True),
            config=RunConfig(open_loop=True),
        )
    with pytest.raises(ValueError):
        run_python_program(
            src,
            mode="sequential",
            entrypoint_name="predict",
            arity=1,
            n=2,
            step_feedback="not_callable",  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError):
        run_python_program(
            src,
            mode="sequential",
            entrypoint_name="predict",
            arity=1,
            n=2,
            step_feedback=lambda t, p, q: (float("nan"), True),
        )
    with pytest.raises(ValueError):
        run_python_program(
            src,
            mode="sequential",
            entrypoint_name="predict",
            arity=1,
            n=2,
            step_feedback=lambda t, p, q: (0.0, 1),  # type: ignore[arg-type,return-value]
        )
