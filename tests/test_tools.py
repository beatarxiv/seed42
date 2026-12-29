"""Planted-positive and negative-control tests for the C seed scanners in tools/."""

from __future__ import annotations

import math
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import pytest

from seed42.generators import draws

ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = ROOT / "tools"
RSCRIPT = shutil.which("Rscript")
needs_r = pytest.mark.skipif(RSCRIPT is None, reason="Rscript not installed")


@dataclass(frozen=True)
class Hit:
    target_id: str
    seed: int
    fields: dict[str, str]


@dataclass(frozen=True)
class ScanResult:
    hits: tuple[Hit, ...]
    done: dict[str, str]
    stderr: str


def _parse_kv_tokens(tokens: list[str]) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for tok in tokens:
        if "=" in tok:
            k, v = tok.split("=", 1)
            parsed[k] = v
    return parsed


def _run_scanner(binary: Path, args: list[str]) -> ScanResult:
    proc = subprocess.run([str(binary), *args], capture_output=True, text=True, check=True)
    hits: list[Hit] = []
    done: dict[str, str] = {}
    for line in proc.stdout.splitlines():
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "HIT":
            fields = _parse_kv_tokens(parts[2:])
            hits.append(Hit(target_id=parts[1], seed=int(fields["seed"]), fields=fields))
        elif parts[0] == "DONE":
            done = _parse_kv_tokens(parts[1:])
    assert done, f"missing DONE line from {binary.name}; stdout={proc.stdout!r} stderr={proc.stderr!r}"
    assert int(done["hits"]) == len(hits)
    return ScanResult(hits=tuple(hits), done=done, stderr=proc.stderr)


def _format_seq_line(target_id: str, values: list[float], fmt: str = ".6f") -> str:
    return " ".join([target_id, *(format(v, fmt) for v in values)])


def _non_rng_floats(n: int) -> list[float]:
    return [float((i * 7919 + 104723 * (i % 5)) % 104729) / 1000.0 for i in range(1, n + 1)]


def _non_rng_ints(n: int, k: int) -> list[int]:
    return [((i * 7 + (i * i) % 5) % k) + 1 for i in range(1, n + 1)]


def _r_ints(expr: str) -> list[int]:
    code = f"cat({{{expr}}}, sep='\\n')"
    proc = subprocess.run([RSCRIPT, "-e", code], capture_output=True, text=True, check=True)
    return [int(v) for v in proc.stdout.split()]


def _r_sample_rejection(seed: int, k: int, n: int) -> list[int]:
    bits = (k - 1).bit_length()
    mask = (1 << bits) - 1
    out: list[int] = []
    for u in draws("r_mt:runif", seed, 4 * n):
        v = int(65536.0 * u) & mask
        if v < k:
            out.append(v + 1)
            if len(out) == n:
                break
    assert len(out) == n
    return out


@pytest.fixture(scope="module")
def built_tools() -> Path:
    if shutil.which("gcc") is None:
        pytest.skip("gcc not installed")
    if shutil.which("make") is None:
        pytest.skip("make not installed")
    subprocess.run(["make", "-C", str(TOOLS_DIR)], check=True, capture_output=True, text=True)
    return TOOLS_DIR


@pytest.fixture
def work_dir(tmp_path: Path):
    shm = Path("/dev/shm")
    if shm.is_dir():
        with tempfile.TemporaryDirectory(prefix="seed42_tools_", dir=shm) as d:
            yield Path(d)
    else:
        yield tmp_path


# --- rseed_index ----------------------------------------------------------------------------


def test_rseed_index_recovers_rnorm_runif_and_rejects_negative_control(built_tools: Path, work_dir: Path) -> None:
    seed = 12345
    z = draws("r_mt:rnorm", seed, 30)
    tied = [round(5.0 + 1.5 * v, 1) for v in z]
    assert len(set(tied)) < len(tied)

    seqs = work_dir / "rseed_index.txt"
    seqs.write_text(
        "\n".join(
            [
                _format_seq_line("r_norm", [50.0 + 10.0 * v for v in z[:25]], ".4f"),
                _format_seq_line("r_norm_tied", tied, ".1f"),
                _format_seq_line("r_unif", draws("r_mt:runif", seed, 25), ".5f"),
                _format_seq_line("neg_ctrl", _non_rng_floats(25), ".4f"),
            ]
        )
        + "\n"
    )
    res = _run_scanner(built_tools / "rseed_index", [str(seqs), "64", str(seed - 2000), str(seed + 2000)])
    assert any(
        h.target_id == "r_norm" and h.seed == seed and h.fields["stream"] == "rnorm" and h.fields["direction"] == "increasing"
        for h in res.hits
    )
    assert any(
        h.target_id == "r_norm_tied" and h.seed == seed and h.fields["stream"] == "rnorm" and h.fields["direction"] == "increasing"
        for h in res.hits
    )
    assert any(
        h.target_id == "r_unif" and h.seed == seed and h.fields["stream"] == "runif" and h.fields["direction"] == "increasing"
        for h in res.hits
    )
    assert not any(h.target_id == "neg_ctrl" for h in res.hits)

    neg = work_dir / "rseed_index_neg.txt"
    neg.write_text(_format_seq_line("neg_only", _non_rng_floats(25), ".4f") + "\n")
    neg_res = _run_scanner(built_tools / "rseed_index", [str(neg), "64", "0", "4000"])
    assert int(neg_res.done["sequences"]) == 1 and neg_res.hits == ()


# --- numpy_index ----------------------------------------------------------------------------


def test_numpy_index_recovers_normal_uniform_and_rejects_negative_control(built_tools: Path, work_dir: Path) -> None:
    seed = 4242
    seqs = work_dir / "numpy_index.txt"
    seqs.write_text(
        "\n".join(
            [
                _format_seq_line("np_norm", draws("numpy_legacy:standard_normal", seed, 31)[5:], ".6f"),
                _format_seq_line("np_unif", draws("numpy_legacy:random_sample", seed, 29)[3:], ".6f"),
                _format_seq_line("neg_ctrl", _non_rng_floats(26), ".6f"),
            ]
        )
        + "\n"
    )
    res = _run_scanner(built_tools / "numpy_index", [str(seqs), "72", "1", str(seed - 500), str(seed + 500)])
    assert any(
        h.target_id == "np_norm"
        and h.seed == seed
        and h.fields["stream"] == "standard_normal"
        and int(h.fields["offset"]) == 5
        for h in res.hits
    )
    assert any(
        h.target_id == "np_unif"
        and h.seed == seed
        and h.fields["stream"] == "random_sample"
        and int(h.fields["offset"]) == 3
        for h in res.hits
    )
    assert not any(h.target_id == "neg_ctrl" for h in res.hits)

    neg = work_dir / "numpy_index_neg.txt"
    neg.write_text(_format_seq_line("neg_only", _non_rng_floats(26), ".6f") + "\n")
    neg_res = _run_scanner(built_tools / "numpy_index", [str(neg), "72", "1", "0", "1000"])
    assert int(neg_res.done["sequences"]) == 1 and neg_res.hits == ()


# --- rseed_deep -----------------------------------------------------------------------------


def test_rseed_deep_recovers_deep_offsets_in_range_and_seedlist_modes(built_tools: Path, work_dir: Path) -> None:
    seed = 777
    seqs = work_dir / "rseed_deep.txt"
    seqs.write_text(
        "\n".join(
            [
                _format_seq_line("deep_norm", draws("r_mt:rnorm", seed, 25, skip_words=701), ".6f"),
                _format_seq_line("deep_unif", draws("r_mt:runif", seed, 25, skip_words=350), ".6f"),
                _format_seq_line("neg_ctrl", _non_rng_floats(25), ".6f"),
            ]
        )
        + "\n"
    )

    # Range mode across 2 blocks (words 0..1247)
    res_range = _run_scanner(built_tools / "rseed_deep", [str(seqs), "64", "2", str(seed - 50), str(seed + 50)])
    assert any(
        h.target_id == "deep_norm"
        and h.seed == seed
        and h.fields["stream"] == "rnorm"
        and int(h.fields["word_offset"]) == 701
        for h in res_range.hits
    )
    assert any(
        h.target_id == "deep_unif"
        and h.seed == seed
        and h.fields["stream"] == "runif"
        and int(h.fields["word_offset"]) == 350
        for h in res_range.hits
    )
    assert not any(h.target_id == "neg_ctrl" for h in res_range.hits)

    # @seedlist mode with planted seed present
    seed_list = work_dir / "seeds.txt"
    seed_list.write_text("100\n200\n777\n999\n12345\n")
    res_list = _run_scanner(built_tools / "rseed_deep", [str(seqs), "64", "2", f"@{seed_list}"])
    assert any(
        h.target_id == "deep_norm" and h.seed == seed and int(h.fields["word_offset"]) == 701 for h in res_list.hits
    )
    assert any(
        h.target_id == "deep_unif" and h.seed == seed and int(h.fields["word_offset"]) == 350 for h in res_list.hits
    )
    assert not any(h.target_id == "neg_ctrl" for h in res_list.hits)

    # Negative control seed list (planted seed absent)
    neg_seeds = work_dir / "neg_seeds.txt"
    neg_seeds.write_text("100\n200\n999\n12345\n")
    neg_res = _run_scanner(built_tools / "rseed_deep", [str(seqs), "64", "2", f"@{neg_seeds}"])
    assert int(neg_res.done["sequences"]) == 3 and neg_res.hits == ()


# --- rseed_stride ---------------------------------------------------------------------------


def test_rseed_stride_recovers_strided_rnorm_and_rejects_negative_control(built_tools: Path, work_dir: Path) -> None:
    seed = 54321
    # Every 2nd rnorm draw uses word offsets 0, 4, 8, ... (word stride 4).
    strided = draws("r_mt:rnorm", seed, 50)[::2]
    seqs = work_dir / "rseed_stride.txt"
    seqs.write_text(
        "\n".join(
            [
                _format_seq_line("stride4_norm", strided, ".6f"),
                _format_seq_line("neg_ctrl", _non_rng_floats(25), ".6f"),
            ]
        )
        + "\n"
    )
    res = _run_scanner(built_tools / "rseed_stride", [str(seqs), "63", str(seed - 1000), str(seed + 1000)])
    assert any(
        h.target_id == "stride4_norm"
        and h.seed == seed
        and h.fields["stream"] == "rnorm"
        and int(h.fields["stride"]) == 4
        and h.fields["direction"] == "increasing"
        for h in res.hits
    )
    assert not any(h.target_id == "neg_ctrl" for h in res.hits)

    neg = work_dir / "rseed_stride_neg.txt"
    neg.write_text(_format_seq_line("neg_only", _non_rng_floats(25), ".6f") + "\n")
    neg_res = _run_scanner(built_tools / "rseed_stride", [str(neg), "63", "0", "2000"])
    assert int(neg_res.done["sequences"]) == 1 and neg_res.hits == ()


# --- rseed_filter ---------------------------------------------------------------------------


def test_rseed_filter_recovers_rejected_and_folded_columns(built_tools: Path, work_dir: Path) -> None:
    seed = 31415
    z = draws("r_mt:rnorm", seed, 80)
    rejected = [v for v in z if v > 0.25][:25]
    assert len(rejected) == 25
    folded = [abs(v) for v in z[:25]]

    seqs = work_dir / "rseed_filter.txt"
    seqs.write_text(
        "\n".join(
            [
                _format_seq_line("filt_gt", rejected, ".6f"),
                _format_seq_line("filt_fold", folded, ".6f"),
                _format_seq_line("neg_ctrl", _non_rng_floats(25), ".6f"),
            ]
        )
        + "\n"
    )
    res = _run_scanner(built_tools / "rseed_filter", [str(seqs), "64", str(seed - 500), str(seed + 500)])
    assert any(
        h.target_id == "filt_gt"
        and h.seed == seed
        and h.fields["family"] == "reject_gt"
        and h.fields["stream"] == "rnorm"
        and h.fields["direction"] == "increasing"
        for h in res.hits
    )
    assert any(
        h.target_id == "filt_fold"
        and h.seed == seed
        and h.fields["family"] == "fold"
        and h.fields["stream"] == "rnorm"
        and h.fields["direction"] == "increasing"
        for h in res.hits
    )
    assert not any(h.target_id == "neg_ctrl" for h in res.hits)

    neg = work_dir / "rseed_filter_neg.txt"
    neg.write_text(_format_seq_line("neg_only", _non_rng_floats(25), ".6f") + "\n")
    neg_res = _run_scanner(built_tools / "rseed_filter", [str(neg), "64", "0", "1000"])
    assert int(neg_res.done["sequences"]) == 1 and neg_res.hits == ()


# --- rseed_int ------------------------------------------------------------------------------


def test_rseed_int_recovers_integer_families_and_rejects_negative_control(built_tools: Path, work_dir: Path) -> None:
    seed = 2026
    n = 40
    k = 10
    u = draws("r_mt:runif", seed, n)
    rej = _r_sample_rejection(seed, k, n)
    rnd = [int(k * v) + 1 for v in u]
    rru = [round(1.0 + (k - 1) * v) for v in u]
    neg = _non_rng_ints(n, k)

    targets = work_dir / "rseed_int.txt"
    targets.write_text(
        "\n".join(
            [
                "int_rej " + " ".join(str(x) for x in rej),
                "int_rnd " + " ".join(str(x) for x in rnd),
                "int_rru " + " ".join(str(x) for x in rru),
                "neg_ctrl " + " ".join(str(x) for x in neg),
            ]
        )
        + "\n"
    )
    res = _run_scanner(built_tools / "rseed_int", [str(targets), "0", str(seed - 1000), str(seed + 1000)])
    assert any(h.target_id == "int_rej" and h.seed == seed and h.fields["family"] == "sample_rejection" for h in res.hits)
    assert any(h.target_id == "int_rnd" and h.seed == seed and h.fields["family"] == "sample_rounding" for h in res.hits)
    assert any(h.target_id == "int_rru" and h.seed == seed and h.fields["family"] == "round_runif" for h in res.hits)
    assert not any(h.target_id == "neg_ctrl" for h in res.hits)

    neg_file = work_dir / "rseed_int_neg.txt"
    neg_file.write_text("neg_only " + " ".join(str(x) for x in neg) + "\n")
    neg_res = _run_scanner(built_tools / "rseed_int", [str(neg_file), "0", "0", "2000"])
    assert int(neg_res.done["targets"]) == 1 and neg_res.hits == ()


@needs_r
def test_rseed_int_matches_native_r_output(built_tools: Path, work_dir: Path) -> None:
    seed = 42424
    rej = _r_ints(f'set.seed({seed}, sample.kind="Rejection"); sample(1:10, 40, replace=TRUE)')
    rnd = _r_ints(f'suppressWarnings(set.seed({seed}, sample.kind="Rounding")); sample(1:10, 40, replace=TRUE)')
    rru = _r_ints(f"set.seed({seed}); round(runif(40, 1, 10))")

    targets = work_dir / "rseed_int_native_r.txt"
    targets.write_text(
        "\n".join(
            [
                "r_rej " + " ".join(str(x) for x in rej),
                "r_rnd " + " ".join(str(x) for x in rnd),
                "r_rru " + " ".join(str(x) for x in rru),
            ]
        )
        + "\n"
    )
    res = _run_scanner(built_tools / "rseed_int", [str(targets), "0", str(seed - 500), str(seed + 500)])
    assert any(h.target_id == "r_rej" and h.seed == seed and h.fields["family"] == "sample_rejection" for h in res.hits)
    assert any(h.target_id == "r_rnd" and h.seed == seed and h.fields["family"] == "sample_rounding" for h in res.hits)
    assert any(h.target_id == "r_rru" and h.seed == seed and h.fields["family"] == "round_runif" for h in res.hits)


# --- rseed_sorted ---------------------------------------------------------------------------


def test_rseed_sorted_recovers_sorted_and_shuffled_rnorm_and_rejects_negative_control(
    built_tools: Path, work_dir: Path
) -> None:
    seed = 98765
    n = 30
    y = [100.0 + 15.0 * z for z in draws("r_mt:rnorm", seed, n)]
    sorted_y = sorted(y)
    shuffled_y = [y[(i * 7 + 3) % n] for i in range(n)]
    # Smoothly spaced non-R values with 4 decimals so target_bits clears the auto threshold.
    neg_y = [100.0 + 15.0 * math.sin(i * 0.713) + 0.1234 * i for i in range(n)]

    targets = work_dir / "rseed_sorted.txt"
    targets.write_text(
        "\n".join(
            [
                _format_seq_line("sorted_norm", sorted_y, ".4f"),
                _format_seq_line("shuffled_norm", shuffled_y, ".4f"),
                _format_seq_line("neg_ctrl", neg_y, ".4f"),
            ]
        )
        + "\n"
    )
    res = _run_scanner(built_tools / "rseed_sorted", [str(targets), "auto", str(seed - 1000), str(seed + 1000)])
    for tid in ("sorted_norm", "shuffled_norm"):
        matches = [
            h
            for h in res.hits
            if h.target_id == tid and h.seed == seed and h.fields["stream"] == "rnorm" and int(h.fields["n"]) == n
        ]
        assert len(matches) == 1
        assert float(matches[0].fields["a"]) == pytest.approx(100.0, abs=1e-3)
        assert float(matches[0].fields["b"]) == pytest.approx(15.0, abs=1e-3)
        assert matches[0].fields["exact"] == f"{n}/{n}"
    assert not any(h.target_id == "neg_ctrl" for h in res.hits)

    neg = work_dir / "rseed_sorted_neg.txt"
    neg.write_text(_format_seq_line("neg_only", neg_y, ".4f") + "\n")
    neg_res = _run_scanner(built_tools / "rseed_sorted", [str(neg), "auto", "0", "2000"])
    assert int(neg_res.done["targets"]) == 1 and neg_res.hits == ()


def test_rseed_sorted_masked_recovers_linear_and_log_with_interior_gaps(
    built_tools: Path, work_dir: Path
) -> None:
    seed = 54321
    n = 40
    z = draws("r_mt:rnorm", seed, n)
    lin_sorted = sorted(50.0 + 8.0 * v for v in z)
    log_sorted = sorted(math.exp(1.5 + 0.35 * v) for v in z)
    # Withhold interior ranks 12..23 (keeping extremes 0..2 and 37..39 visible).
    visible_idx = [i for i in range(n) if not 12 <= i < 24]
    lin_tokens = " ".join(f"{i}:{lin_sorted[i]:.4f}" for i in visible_idx)
    log_tokens = " ".join(f"{i}:{log_sorted[i]:.4f}" for i in visible_idx)
    neg_y = sorted(50.0 + 8.0 * math.sin(i * 0.713) + 0.1234 * i for i in range(n))
    neg_tokens = " ".join(f"{i}:{neg_y[i]:.4f}" for i in visible_idx)

    targets = work_dir / "rseed_sorted_masked.txt"
    targets.write_text(
        "\n".join(
            [
                f"masked_lin {n} linear {lin_tokens}",
                f"masked_log {n} log {log_tokens}",
                f"neg_ctrl {n} linear {neg_tokens}",
            ]
        )
        + "\n"
    )
    res = _run_scanner(
        built_tools / "rseed_sorted",
        ["--masked", str(targets), "auto", str(seed - 1000), str(seed + 1000)],
    )
    lin_hits = [h for h in res.hits if h.target_id == "masked_lin" and h.seed == seed]
    log_hits = [h for h in res.hits if h.target_id == "masked_log" and h.seed == seed]
    assert len(lin_hits) == 1 and lin_hits[0].fields["mode"] == "linear"
    assert lin_hits[0].fields["exact"] == f"{len(visible_idx)}/{len(visible_idx)}"
    assert float(lin_hits[0].fields["a"]) == pytest.approx(50.0, abs=1e-3)
    assert float(lin_hits[0].fields["b"]) == pytest.approx(8.0, abs=1e-3)
    assert len(log_hits) == 1 and log_hits[0].fields["mode"] == "log"
    assert log_hits[0].fields["exact"] == f"{len(visible_idx)}/{len(visible_idx)}"
    assert float(log_hits[0].fields["a"]) == pytest.approx(1.5, abs=1e-3)
    assert float(log_hits[0].fields["b"]) == pytest.approx(0.35, abs=1e-3)
    assert not any(h.target_id == "neg_ctrl" for h in res.hits)


# --- rseed_fold_any -------------------------------------------------------------------------


def test_rseed_fold_any_recovers_shifted_center_fold_and_rejects_negative_control(
    built_tools: Path, work_dir: Path
) -> None:
    seed = 27182
    z = draws("r_mt:rnorm", seed, 25)
    u = draws("r_mt:runif", seed, 25)
    # Non-zero fold center c = 0.75 (normal) and c = 0.35 (uniform) — outside rseed_filter's c=0.
    folded_norm = [10.0 + 4.0 * abs(v - 0.75) for v in z]
    folded_unif = [abs(v - 0.35) for v in u]

    seqs = work_dir / "rseed_fold_any.txt"
    seqs.write_text(
        "\n".join(
            [
                _format_seq_line("fold_norm_c", folded_norm, ".5f"),
                _format_seq_line("fold_unif_c", folded_unif, ".5f"),
                _format_seq_line("neg_ctrl", _non_rng_floats(25), ".5f"),
            ]
        )
        + "\n"
    )
    res = _run_scanner(
        built_tools / "rseed_fold_any",
        [str(seqs), "both", "64", str(seed - 1000), str(seed + 1000)],
    )
    norm_hits = [
        h for h in res.hits
        if h.target_id == "fold_norm_c" and h.seed == seed and h.fields["stream"] == "rnorm"
    ]
    unif_hits = [
        h for h in res.hits
        if h.target_id == "fold_unif_c" and h.seed == seed and h.fields["stream"] == "runif"
    ]
    assert len(norm_hits) == 1
    assert float(norm_hits[0].fields["c_lo"]) < 0.75 < float(norm_hits[0].fields["c_hi"])
    assert len(unif_hits) == 1
    assert float(unif_hits[0].fields["c_lo"]) < 0.35 < float(unif_hits[0].fields["c_hi"])
    assert not any(h.target_id == "neg_ctrl" for h in res.hits)
