"""Tests for v2 coarse-quantum symmetry, Escape-Rice multi-mode residuals, and baseline DGPs."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path

import pytest

from seed42.archive import unpack
from seed42.program import ProgramError
from seed42.score import quantize_on_grid
from seed42.storage import (
    EscapeRice,
    Method,
    Printing,
    PrintingStyle,
    Quantum,
    ResidualMode,
    Rice,
    decode_quantum,
    decode_residuals_v2,
    describe_storage_v2,
    detect_quantum,
    encode_quantum,
    encode_residuals_v2,
    quantize_with_quantum,
    reconstruct_with_quantum,
    store,
    unpack_storage_v2,
)
from seed42.target import RoundingRule, load_target

EMPIRICAL_DIR = Path(__file__).resolve().parent.parent / "targets" / "empirical"
EMPIRICAL_TARGETS = (
    "michelson-speed-of-light-1879.v1.json",
    "mauna-loa-co2-1959-1997.v1.json",
    "south-pole-co2-1984-2025.v1.json",
    "arctic-september-extent-1979-2026.v1.json",
)


def test_quantum_detection_wire_codec_and_validation() -> None:
    michelson = load_target(EMPIRICAL_DIR / "michelson-speed-of-light-1879.v1.json")
    assert detect_quantum([v.decimal for v in michelson.values], 0) == Quantum(10, 0)

    cases = [
        (["855", "865", "885", "875"], 0, Quantum(10, 5)),
        (["-15", "-5", "5", "25"], 0, Quantum(10, 5)),
        (["1.00", "1.25", "1.75", "2.00"], -2, Quantum(25, 0)),
        (["1.10", "1.35", "1.85"], -2, Quantum(25, 10)),
        (["850", "850", "850"], 0, Quantum(1, 0)),
        (["850"], 0, Quantum(1, 0)),
        ([], 0, Quantum(1, 0)),
        (["10", "11", "12"], 0, Quantum(1, 0)),
        # Off-grid values for exponent=-1 must not silently truncate.
        (["1.25", "1.50"], -1, Quantum(1, 0)),
    ]
    for raw, exp, expected in cases:
        assert detect_quantum([Decimal(s) for s in raw], exp) == expected

    # Wire round-trip and exact byte sizes.
    assert encode_quantum(Quantum(1, 0)) == b""
    assert decode_quantum(b"", 0) == (Quantum(1, 0), 0)
    assert len(encode_quantum(Quantum(10, 0))) == 1
    assert len(encode_quantum(Quantum(10, 5))) == 2
    assert len(encode_quantum(Quantum(25, 0))) == 1

    for q in (Quantum(2, 0), Quantum(2, 1), Quantum(10, 0), Quantum(10, 5), Quantum(25, 17), Quantum(1000, 999)):
        encoded = encode_quantum(q)
        decoded, next_pos = decode_quantum(encoded + b"\xff\xee", 0)
        assert decoded == q
        assert next_pos == len(encoded)

    for bad_q, bad_r in ((0, 0), (-3, 0), (1, 1), (10, -1), (10, 10)):
        with pytest.raises(ProgramError):
            Quantum(bad_q, bad_r)
    with pytest.raises(ProgramError):
        Quantum(True, 0)  # type: ignore[arg-type]

    # Corrupt wire forms: truncated varint, missing residue, non-canonical r=0, r>=q, bad offset.
    for bad_buf, off in ((b"\x80", 0), (b"\x11", 0), (b"\x11\x00", 0), (b"\x11\x0a", 0), (b"\x10", 5)):
        with pytest.raises(ProgramError):
            decode_quantum(bad_buf, off)


def test_quantize_and_reconstruct_with_quantum_preserves_display_exponent() -> None:
    # Michelson (e=0, q=10, r=0): must keep Decimal('850'), never '8.5E+2'.
    step, dec = quantize_with_quantum(850.0, 0, RoundingRule.HALF_EVEN, Quantum(10, 0))
    assert step == 85
    assert dec == Decimal("850")
    assert str(dec) == "850"
    assert dec.as_tuple().exponent == 0

    rec = reconstruct_with_quantum(85, -11, 0, Quantum(10, 0))
    assert str(rec) == "740"
    assert rec.as_tuple().exponent == 0

    # Shifted quantum (e=0, q=10, r=5).
    s_step, s_dec = quantize_with_quantum(854.0, 0, RoundingRule.HALF_EVEN, Quantum(10, 5))
    assert (s_step, str(s_dec)) == (85, "855")
    assert str(reconstruct_with_quantum(s_step, 2, 0, Quantum(10, 5))) == "875"

    # Fractional quantum (e=-2, q=25, r=0): exact 4.5 tie at 1.125 avoids float-division drift.
    even_step, even_dec = quantize_with_quantum(1.125, -2, RoundingRule.HALF_EVEN, Quantum(25, 0))
    up_step, up_dec = quantize_with_quantum(1.125, -2, RoundingRule.HALF_UP, Quantum(25, 0))
    assert (even_step, str(even_dec), even_dec.as_tuple().exponent) == (4, "1.00", -2)
    assert (up_step, str(up_dec), up_dec.as_tuple().exponent) == (5, "1.25", -2)
    assert str(reconstruct_with_quantum(even_step, 1, -2, Quantum(25, 0))) == "1.25"

    # Exact numerical and exponent parity with v1 quantize_on_grid when Quantum(1, 0).
    for pred in (-2.5, -1.5, -0.5, -0.0, 0.0, 0.125, 0.5, 1.5, 2.5, 2.675, 316.315):
        for exp in (-2, -1, 0):
            for rule in (RoundingRule.HALF_EVEN, RoundingRule.HALF_UP):
                p_step, q_dec = quantize_with_quantum(pred, exp, rule, Quantum(1, 0))
                ref = quantize_on_grid(pred, exp, rule)
                assert q_dec == ref
                assert q_dec.as_tuple().exponent == ref.as_tuple().exponent
                rebuilt = reconstruct_with_quantum(p_step, 0, exp, Quantum(1, 0))
                assert str(q_dec) == str(rebuilt)

    with pytest.raises(ProgramError):
        quantize_with_quantum(1.0, 0, RoundingRule.INTERVAL, Quantum(1, 0))
    for bad_pred in (float("nan"), float("inf"), True):
        with pytest.raises(ProgramError):
            quantize_with_quantum(bad_pred, 0, RoundingRule.HALF_EVEN, Quantum(1, 0))  # type: ignore[arg-type]


def test_escape_rice_outlier_and_normal_parity() -> None:
    # 10,000 outlier at k=3 drops from 2,504 bits (v1 Rice) to <= 44 bits (exact 38 bits).
    outlier = EscapeRice.encode([10_000], k=3)
    assert outlier.Q_MAX == 16
    assert outlier.data_bits <= 44
    assert outlier.decode(1) == (10_000,)

    neg_outlier = EscapeRice.encode([-10_000], k=3)
    assert neg_outlier.data_bits <= 44
    assert neg_outlier.decode(1) == (-10_000,)

    # Normal data (all q_val < 16) matches v1 Rice byte-for-byte with 0 extra bits.
    normal = [0, 1, -1, 2, -3, 5, -7, 12, -15, 3, -4, 0, 8, -6] * 4
    v1_rice = Rice.encode(normal)
    v2_rice = EscapeRice.encode(normal, k=v1_rice.k)
    assert v2_rice.payload == v1_rice.payload
    assert v2_rice.padding_bits == v1_rice.padding_bits
    assert v2_rice.decode(len(normal)) == tuple(normal)

    # Q_MAX boundary (q_val=15 vs q_val=16) and large multi-scale outliers round-trip cleanly.
    boundary = [-64, 63, 64, -65, 0, 7, -8, 8, -9, 10**9, -(10**9)]
    for k in (0, 3, 7, None):
        enc = EscapeRice.encode(boundary, k=k)
        assert enc.decode(len(boundary)) == tuple(boundary)

    # Strict decoder checks: unary overflow (>16 zeros), truncation, trailing byte, bad pad.
    with pytest.raises(ProgramError):
        EscapeRice(0, b"\x00\x00\x00").decode(1)
    with pytest.raises(ProgramError):
        EscapeRice(3, outlier.payload[:-1]).decode(1)
    with pytest.raises(ProgramError):
        EscapeRice(3, outlier.payload + b"\x00").decode(1)
    with pytest.raises(ProgramError):
        EscapeRice(3, outlier.payload[:-1] + bytes([outlier.payload[-1] | 0x01])).decode(1)
    with pytest.raises(ProgramError):
        EscapeRice.encode([1], k=64)


def test_residuals_v2_selects_column_rice_for_2d_heteroscedastic_table() -> None:
    rows, cols = 60, 2
    steps: list[int] = []
    for i in range(rows):
        steps.append((i % 5) - 2)
        steps.append(((i * 97) % 4001) - 2000)

    mode_2d, payload_2d = encode_residuals_v2(steps, shape=(rows, cols))
    mode_1d, payload_1d = encode_residuals_v2(steps)
    assert mode_2d is ResidualMode.COLUMN_RICE
    assert len(payload_2d) < len(payload_1d)
    assert decode_residuals_v2(mode_2d, payload_2d, count=len(steps), shape=(rows, cols)) == tuple(steps)

    # 2D masked table with an entirely masked middle column and gaps.
    mask: list[bool] = []
    masked_steps: list[int] = []
    for r in range(40):
        # col 0: small (with gaps), col 1: all masked out, col 2: large (with gaps)
        keep0 = r % 5 != 0
        mask.append(keep0)
        if keep0:
            masked_steps.append((r % 3) - 1)
        mask.append(False)
        keep2 = r % 7 != 0
        mask.append(keep2)
        if keep2:
            masked_steps.append(((r * 131) % 3001) - 1500)

    m_mode, m_payload = encode_residuals_v2(masked_steps, shape=(40, 3), visible_mask=mask)
    assert m_mode is ResidualMode.COLUMN_RICE
    assert decode_residuals_v2(
        m_mode, m_payload, count=len(masked_steps), shape=(40, 3), visible_mask=mask,
    ) == tuple(masked_steps)

    # Non-canonical non-zero k on the unused column 1 must be rejected.
    corrupt_k = bytearray(m_payload)
    corrupt_k[1] = 2
    with pytest.raises(ProgramError):
        decode_residuals_v2(
            ResidualMode.COLUMN_RICE, bytes(corrupt_k), count=len(masked_steps), shape=(40, 3), visible_mask=mask,
        )

    # End-to-end COLUMN_RICE inside describe_storage_v2 / unpack_storage_v2 (carries cols in archive).
    vals_col: list[str] = []
    for r in range(60):
        base = ((r * 313) % 5000) - 2500
        c0 = base
        c1 = base + (r % 3) - 1
        c2 = c1 + ((r + 1) % 3) - 1
        c3 = c2 + ((r * 197) % 4001) - 2000
        vals_col.extend([str(c0), str(c1), str(c2), str(c3)])
    s_col = describe_storage_v2(vals_col, shape=(60, 4))
    assert s_col.changes is not None and s_col.changes.residual_mode is ResidualMode.COLUMN_RICE
    assert unpack_storage_v2(s_col.changes.archive) == tuple(vals_col)


def test_residuals_v2_selects_block_rice_for_multiscale_series() -> None:
    steps = (
        [(i % 3) - 1 for i in range(32)]
        + [((i * 251) % 8001) - 4000 for i in range(32)]
        + [(i % 3) - 1 for i in range(32)]
        + [((i * 37) % 129) - 64 for i in range(32)]
    )
    mode, payload = encode_residuals_v2(steps)
    global_only = EscapeRice.encode(steps)
    assert mode is ResidualMode.BLOCK_RICE
    assert len(payload) < 1 + len(global_only.payload)
    assert decode_residuals_v2(mode, payload, count=len(steps)) == tuple(steps)

    # Reserved block-size selector 0b11 and truncated payloads must fail.
    with pytest.raises(ProgramError):
        decode_residuals_v2(ResidualMode.BLOCK_RICE, b"\xc0\x00", count=16)
    with pytest.raises(ProgramError):
        decode_residuals_v2(ResidualMode.BLOCK_RICE, payload[:-1], count=len(steps))

    # End-to-end BLOCK_RICE inside describe_storage_v2 / unpack_storage_v2.
    cur = 1000
    series: list[str] = []
    for delta in steps:
        cur += delta
        series.append(str(cur))
    s_blk = describe_storage_v2(series)
    assert s_blk.changes is not None and s_blk.changes.residual_mode is ResidualMode.BLOCK_RICE
    assert unpack_storage_v2(s_blk.changes.archive) == tuple(series)


def test_storage_v2_michelson_coarse_quantum_targets() -> None:
    target = load_target(EMPIRICAL_DIR / "michelson-speed-of-light-1879.v1.json")
    v1 = store(target)
    assert (v1.direct_bits, v1.default_bits) == (944, 856)

    texts = tuple(v.text for v in target.values)
    summary = describe_storage_v2(texts, shape=target.shape)

    assert summary.changes is not None
    assert summary.changes.id == "baseline/changes"
    assert summary.changes.quantum == Quantum(10, 0)
    assert summary.changes.residual_mode is ResidualMode.GLOBAL_RICE
    assert summary.changes.bits <= 544

    assert summary.direct.id == "baseline/direct"
    assert summary.direct.quantum == Quantum(10, 0)
    assert summary.direct.residual_mode is None
    assert summary.direct.bits <= 656

    assert summary.repeat is None
    assert summary.best == summary.changes
    assert summary.baselines[0] == summary.best

    for baseline in summary.baselines:
        assert baseline.bits == 8 * len(baseline.archive)
        assert unpack_storage_v2(baseline.archive) == texts


@pytest.mark.parametrize("filename", EMPIRICAL_TARGETS)
def test_storage_v2_empirical_targets_round_trip(filename: str) -> None:
    target = load_target(EMPIRICAL_DIR / filename)
    texts = tuple(v.text for v in target.values)
    summary = describe_storage_v2(texts, shape=target.shape)

    assert summary.best == summary.baselines[0]
    assert summary.direct in summary.baselines
    if len(target.shape) == 2:
        assert summary.column_changes is not None
        assert summary.column_changes in summary.baselines
    else:
        assert summary.column_changes is None
    for baseline in summary.baselines:
        assert baseline.mask_bytes == 0
        assert baseline.bits == 8 * len(baseline.archive)
        assert unpack_storage_v2(baseline.archive) == texts
        assert unpack(baseline.archive) == texts


def test_storage_v2_mixed_precision_trailing_and_leading_zeros() -> None:
    # 1. Trimmed trailing zeros with bare integers (e.g. "3977.1", "4185.32", "4000").
    trimmed: list[str] = ["3977.1", "4185.32", "4000"]
    cur = 400000
    for i in range(117):
        cur += ((i * 53) % 401) - 200
        if i % 5 == 0:
            v = (cur // 100) * 100
        elif i % 3 == 0:
            v = (cur // 10) * 10
        else:
            v = cur
        text = str(Decimal(v).scaleb(-2)).rstrip("0").rstrip(".")
        trimmed.append(text)
    uniform_fixed = [f"{Decimal(s):.2f}" for s in trimmed]

    s_trim = describe_storage_v2(trimmed)
    s_fixed = describe_storage_v2(uniform_fixed)
    assert s_trim.changes is not None and s_fixed.changes is not None
    # Compact 1-byte PrintingStyle.TRIM_BARE adds only 8 bits over fixed(2), never UTF-8 blowup.
    assert s_trim.best.bits <= s_fixed.best.bits + 8
    assert s_trim.direct.bits <= s_fixed.direct.bits + 8
    for b in s_trim.baselines:
        assert unpack_storage_v2(b.archive) == tuple(trimmed)
        assert unpack(b.archive) == tuple(trimmed)

    # 2. Omitted leading zeros (e.g. "-.19", ".03", ".00", raw NASA GISTEMP style).
    omitted: list[str] = ["-.19", ".03", ".00"]
    val = 3
    for i in range(117):
        val = max(-140, min(140, val + ((i * 29) % 15) - 7))
        raw = f"{Decimal(val).scaleb(-2):.2f}"
        if raw.startswith("0."):
            raw = raw[1:]
        elif raw.startswith("-0."):
            raw = "-." + raw[3:]
        omitted.append(raw)
    normalized = [f"{Decimal(s):.2f}" for s in omitted]

    s_omit = describe_storage_v2(omitted)
    s_norm = describe_storage_v2(normalized)
    assert s_omit.best.bits <= s_norm.best.bits + 8
    assert s_omit.direct.bits <= s_norm.direct.bits + 8
    for b in s_omit.baselines:
        assert unpack_storage_v2(b.archive) == tuple(omitted)
        assert unpack(b.archive) == tuple(omitted)

    # 3. Irregular mixed precision where no global trim rule matches (uses MIXED_GRID parity)
    #    plus tiny fixed(7) strings ("0.0000009") using FIXED_POINT instead of 9E-7 exceptions.
    irregular: list[str] = []
    base = 10000
    for i in range(160):
        base += ((i * 37) % 29) - 14
        r = i % 4
        if r == 0:
            irregular.append(str(base // 1000))
        elif r == 1:
            irregular.append(f"{Decimal((base // 100) * 100).scaleb(-3):.1f}")
        elif r == 2:
            irregular.append(f"{Decimal((base // 10) * 10).scaleb(-3):.2f}")
        else:
            irregular.append(f"{Decimal(base).scaleb(-3):.3f}")
    s_irreg = describe_storage_v2(irregular)
    raw_ascii_bits = sum(len(s) + 1 for s in irregular) * 8
    assert s_irreg.changes is not None
    assert s_irreg.best.bits < raw_ascii_bits // 2
    for b in s_irreg.baselines:
        assert unpack_storage_v2(b.archive) == tuple(irregular)
        assert unpack(b.archive) == tuple(irregular)

    tiny_fixed = [f"{Decimal(((i * 17) % 41) - 20).scaleb(-7):.7f}" for i in range(80)]
    s_tiny = describe_storage_v2(tiny_fixed)
    printing_tiny, _ = Printing.read(s_tiny.direct.archive)
    assert printing_tiny.style is PrintingStyle.FIXED_POINT
    assert not printing_tiny.exceptions
    for b in s_tiny.baselines:
        assert unpack_storage_v2(b.archive) == tuple(tiny_fixed)
        assert unpack(b.archive) == tuple(tiny_fixed)

    # 4. Signed zeros ("-0.0", "-0.00", "-0") inside mixed-grid 1D and 2D series round-trip losslessly.
    negzero_1d = ["-0.0", "0.05", "1.0", "2.25", "-0", "3.50", "-0.00", "4.05"] * 4
    s_nz1 = describe_storage_v2(negzero_1d)
    for b in s_nz1.baselines:
        assert unpack_storage_v2(b.archive) == tuple(negzero_1d)
        assert unpack(b.archive) == tuple(negzero_1d)

    negzero_2d = ["-0.0", "100", "0.05", "105", "1.0", "110", "2.25", "115", "-0.00", "120", "-0", "125"] * 4
    s_nz2 = describe_storage_v2(negzero_2d, shape=(24, 2))
    assert s_nz2.column_changes is not None
    for b in s_nz2.baselines:
        assert unpack_storage_v2(b.archive) == tuple(negzero_2d)
        assert unpack(b.archive) == tuple(negzero_2d)


def test_storage_v2_column_changes_heterogeneous_2d_and_gaps() -> None:
    # Heterogeneous 2D table (120 x 3):
    # - col 0: fixed(1), coarse quantum q=10 (steps of 1.0)
    # - col 1: fixed(0), coarse quantum q=25 (steps of 25)
    # - col 2: fixed(2), unit quantum q=1
    rows, cols = 120, 3
    table: list[str] = []
    c0, c1, c2 = 500, 3500, 1200
    state = 1234567
    for _ in range(rows):
        state = (1103515245 * state + 12345) & 0x7FFFFFFF
        c0 += 10 * (((state >> 16) % 7) - 3)
        state = (1103515245 * state + 12345) & 0x7FFFFFFF
        c1 += 25 * (((state >> 16) % 9) - 4)
        state = (1103515245 * state + 12345) & 0x7FFFFFFF
        c2 += ((state >> 16) % 11) - 5
        table.extend([
            f"{Decimal(c0).scaleb(-1):.1f}",
            str(c1),
            f"{Decimal(c2).scaleb(-2):.2f}",
        ])

    summary = describe_storage_v2(table, shape=(rows, cols))
    assert summary.changes is not None
    assert summary.column_changes is not None
    assert summary.column_changes.id == "baseline/column_changes"
    assert Method(summary.column_changes.id.removeprefix("baseline/")) is Method.COLUMN_CHANGES
    assert summary.column_changes.column_quantums == (
        Quantum(10, 0),
        Quantum(25, 0),
        Quantum(1, 0),
    )
    assert summary.column_changes.bits < summary.changes.bits // 2
    assert summary.best == summary.column_changes
    assert summary.baselines[0] == summary.column_changes

    col_sum = sum(describe_storage_v2(table[c::cols]).best.bits for c in range(cols))
    assert summary.column_changes.bits <= col_sum
    for b in summary.baselines:
        assert unpack_storage_v2(b.archive) == tuple(table)
        assert unpack(b.archive) == tuple(table)

    # Gapped 2D table with shifted per-column quantums, an empty column, a single-value column,
    # and an internally mixed-precision column.
    g_rows, g_cols = 28, 5
    gapped: list[str | None] = []
    for r in range(g_rows):
        v0 = None if r in (0, 7, 19) else str(855 + 10 * ((r * 3 + (r // 2)) % 23))
        v1 = None if r in (2, 27) else f"{Decimal(110 + 25 * ((r * 7 + (r // 2)) % 19)).scaleb(-2):.2f}"
        v2 = None  # completely masked column
        v3 = "42.500" if r == 13 else None  # single-visible-cell column
        if r % 8 == 0:
            v4: str | None = None
        elif r % 4 == 0:
            v4 = f"{4000 + r}"
        elif r % 4 == 1:
            v4 = f"{4000 + r}.1"
        elif r % 4 == 2:
            v4 = f"{4000 + r}.10"
        else:
            v4 = f"{4000 + r}.123"
        gapped.extend([v0, v1, v2, v3, v4])

    s_gap = describe_storage_v2(gapped, shape=(g_rows, g_cols))
    assert s_gap.column_changes is not None
    assert s_gap.column_changes.column_quantums == (
        Quantum(10, 5),
        Quantum(25, 10),
        Quantum(1, 0),
        Quantum(1, 0),
        Quantum(1, 0),
    )
    expected_mask_bytes = (g_rows * g_cols + 7) // 8
    for b in s_gap.baselines:
        assert b.mask_bytes == expected_mask_bytes
        assert b.bits == (len(b.archive) - expected_mask_bytes) * 8
        assert unpack_storage_v2(b.archive) == tuple(gapped)
        assert unpack(b.archive) == tuple(gapped)

    # Degenerate 2D shapes / 0 vertical diffs omit baseline/column_changes cleanly.
    assert describe_storage_v2(["1.0", "2.0", "3.0", "4.0"], shape=(1, 4)).column_changes is None
    assert describe_storage_v2(["1.0", None, None, "2.0"], shape=(2, 2)).column_changes is None


def test_storage_v2_shifted_fractional_repeat_gapped_and_mixed_series() -> None:
    # Shifted quantum (q=10, r=5).
    shifted = [str(855 + 10 * ((i * 7) % 15)) for i in range(40)]
    s_shifted = describe_storage_v2(shifted)
    assert s_shifted.direct.quantum == Quantum(10, 5)
    assert s_shifted.changes is not None and s_shifted.changes.quantum == Quantum(10, 5)
    for b in s_shifted.baselines:
        assert unpack_storage_v2(b.archive) == tuple(shifted)

    # Fractional quantum (e=-2, q=25, r=0).
    fractional = [f"{1 + 0.25 * ((i * 5) % 12):.2f}" for i in range(40)]
    s_frac = describe_storage_v2(fractional)
    assert s_frac.direct.quantum == Quantum(25, 0)
    assert s_frac.changes is not None and s_frac.changes.quantum == Quantum(25, 0)
    for b in s_frac.baselines:
        assert unpack_storage_v2(b.archive) == tuple(fractional)

    # Exact repeating pattern selects baseline/repeat.
    periodic = ["1.25", "4.75"] * 20
    s_rep = describe_storage_v2(periodic)
    assert s_rep.repeat is not None
    assert s_rep.repeat.id == "baseline/repeat"
    assert s_rep.best == s_rep.repeat
    for b in s_rep.baselines:
        assert unpack_storage_v2(b.archive) == tuple(periodic)

    # Gapped series: 1D with trimmed fractions, 2D with gaps, and single-visible-cell series.
    gapped_cases: list[tuple[list[str | None], tuple[int, ...]]] = [
        (["346.0", None, "346.31", "346.5", None, "347.0", "347.25", None], ()),
        ([None, "42.00", None], ()),
        (
            [
                None if (r % 6 == 0 and c == 0) else str(10 * r if c == 0 else 1000 * r + 10 * c)
                for r in range(24)
                for c in range(2)
            ],
            (24, 2),
        ),
    ]
    for values, shape in gapped_cases:
        summary = describe_storage_v2(values, shape=shape)
        expected_mask_bytes = (len(values) + 7) // 8
        for b in summary.baselines:
            assert b.mask_bytes == expected_mask_bytes
            assert b.bits == (len(b.archive) - expected_mask_bytes) * 8
            assert unpack_storage_v2(b.archive) == tuple(values)

    # Mixed-exponent, signed-zero, scientific-notation, and >64-bit decimal fallback series.
    mixed_cases = [
        ["1", "1.5", "2.25", "3.0", "4.00"],
        ["-0.00", "0.00", "0.01", "0.00"],
        ["1e2", "150", "2.0e2", "250"],
        ["0.1234567890123456789012345678912345", "-0.0070", "2"],
        ["0.00", "1e400", "2.50"],
    ]
    for mixed_values in mixed_cases:
        summary = describe_storage_v2(mixed_values)
        for b in summary.baselines:
            assert unpack_storage_v2(b.archive) == tuple(mixed_values)


def test_storage_v2_rejects_corrupt_archives_and_invalid_inputs() -> None:
    samples: list[tuple[list[str | None], tuple[int, ...]]] = [
        (["850", "740", "900", "1070", "930"], ()),
        (["1.25", "4.75"] * 12, ()),
        (["346.0", None, "346.31", "346.5"], ()),
        (["-.19", ".03", ".00", "1.25", "-.05"], ()),
        (["10.0", "12.34", "13", "15.500", "20.00"] * 6, ()),
        (["0.1234567890123456789012345678912345", "-0.0070", "2"], ()),
        (
            [
                None if (r == 2 and c == 0) else (f"{10 * r:.1f}" if c == 0 else str(3000 + 25 * r))
                for r in range(12)
                for c in range(2)
            ],
            (12, 2),
        ),
    ]
    for values, shape in samples:
        summary = describe_storage_v2(values, shape=shape)
        for b in summary.baselines:
            for corrupt in (b.archive[:-1], b.archive + b"\x00"):
                with pytest.raises(ProgramError):
                    unpack_storage_v2(corrupt)

    # Reject non-canonical/reserved printing style bytes and invalid extended v2 changes headers.
    valid_direct = describe_storage_v2(["10", "20", "30"]).direct.archive
    for bad_stream in (
        b"\x18" + valid_direct,  # non-canonical TRIM_FRACTION style byte (canonical is 0x08)
        b"\xc8" + valid_direct,  # reserved printing style code 12
        b"\xf7\x01\x00\x010" + valid_direct,  # reserved printing style code 15 with exceptions
        b"\x28",  # printing style byte with missing body
        b"\xcc",  # truncated extended _V2_CHANGES header (missing byte 1)
        b"\xcc\x02",  # reserved extended _V2_CHANGES subtype 2
        b"\xdc\x11\x02\x02\x00\x00\x00\x00",  # forbidden global QUANTUM flag on COLUMN_CHANGES
        b"\xcc\x91\x02\x02\x00\x00\x00\x00",  # reserved bit 7 set in COLUMN_CHANGES ext_flags
    ):
        with pytest.raises(ProgramError):
            unpack_storage_v2(bad_stream)

    for bad_values, bad_shape in (
        ([], ()),
        ([None, None], ()),
        (["1.0", "NaN"], ()),
        (["1.0", "2.0"], (3,)),
        (["1.0", "2.0"], (0, 2)),
    ):
        with pytest.raises(ProgramError):
            describe_storage_v2(bad_values, shape=bad_shape)
