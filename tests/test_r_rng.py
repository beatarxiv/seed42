"""Tests for `seed42.r_rng`: bit-exact R RNG, distributions, sampling, rounding, and work accounting."""

from __future__ import annotations

import math
import shutil
import struct
import subprocess
from pathlib import Path

import pytest

from seed42 import r_rng
from seed42.r_rng import (
    ALLOWED_EXPORTS,
    NormalKind,
    RRng,
    RStream,
    SampleKind,
    r_round_even,
    r_round_half_up,
)

RSCRIPT = shutil.which("Rscript")
needs_r = pytest.mark.skipif(RSCRIPT is None, reason="Rscript not installed")


def test_public_exports_and_kind_parsing() -> None:
    assert ALLOWED_EXPORTS == (
        "RRng",
        "RStream",
        "NormalKind",
        "SampleKind",
        "r_round_even",
        "r_round_half_up",
    )
    assert RStream is RRng
    for name in ALLOWED_EXPORTS:
        assert hasattr(r_rng, name)

    # Both enum instances and canonical R strings parse into typed enums.
    rng_enum = RRng(42, normal_kind=NormalKind.BOX_MULLER, sample_kind=SampleKind.ROUNDING)
    rng_str = RRng(42, normal_kind="Box-Muller", sample_kind="Rounding")
    assert rng_enum.normal_kind is NormalKind.BOX_MULLER
    assert rng_enum.sample_kind is SampleKind.ROUNDING
    assert rng_str.normal_kind is NormalKind.BOX_MULLER
    assert rng_str.sample_kind is SampleKind.ROUNDING

    with pytest.raises(ValueError):
        RRng(42, normal_kind="Ahrens-Dieter")
    with pytest.raises(ValueError):
        RRng(42, sample_kind="Legacy")


def test_bit_exact_regression_vectors_without_r() -> None:
    """Pinned R 4.3.3 reference vectors across every distribution and sampling mode."""
    assert RRng(42).runif(4, 2.0, 5.0) == [
        4.7444181304890662,
        4.8112262398935854,
        2.8584186043590307,
        4.4913428782019764,
    ]
    assert RRng(42).rnorm(4, 10.0, 2.5) == [
        13.427396117866671,
        8.5882545715097791,
        10.907821028343347,
        11.582156512402602,
    ]
    assert RRng(-7).rnorm(3) == [
        -0.44961272857821438,
        -0.65965939010483454,
        -0.0066894441609026542,
    ]
    assert RRng(42, normal_kind=NormalKind.BOX_MULLER).rnorm(4) == [
        0.3101008111337083,
        -0.18390355990972687,
        -0.13723045425473249,
        0.59392645380338971,
    ]
    assert RRng(42, normal_kind=NormalKind.KINDERMAN_RAMAGE).rnorm(4) == [
        -0.79604712330585214,
        1.2877187203943097,
        0.71745084075027032,
        -0.42255828689952585,
    ]
    assert RRng(42).rexp(3, rate=2.5) == [
        0.079334724713555377,
        0.26435810085386041,
        0.11339641511440278,
    ]
    assert RRng(42).rgamma(3, shape=0.5, scale=2.0) == [
        1.5210336696214686,
        0.58739504553944721,
        3.7326870472266127,
    ]
    assert RRng(42).rgamma(3, shape=2.5, rate=1.5) == [
        2.9391398635703188,
        0.85407812903925762,
        1.3788616534685674,
    ]
    assert RRng(42).rchisq(3, df=5) == [
        8.8174195907109567,
        2.5622343871177731,
        4.1365849604057026,
    ]
    assert RRng(42).rt(3, df=5) == [
        1.9151370856546839,
        0.08784220871601052,
        -0.077326986327275235,
    ]
    assert RRng(42).rbeta(3, 0.5, 3.0) == [
        0.049375912760696576,
        0.020869392201724776,
        0.043455154844259096,
    ]
    assert RRng(42).rbeta(3, 2.0, 5.0) == [
        0.18493575735004941,
        0.36476039626371681,
        0.43080701096923063,
    ]
    assert RRng(42).rlnorm(3, -1.2, 0.7) == [
        0.78636903465627617,
        0.20284995321314353,
        0.38836482439957137,
    ]
    assert RRng(42).rweibull(3, 1.5, 2.5) == [
        0.49851000875564677,
        0.40412072295573692,
        2.9029664487872493,
    ]
    assert RRng(42).rcauchy(3, 1.0, 2.0) == [
        0.45155182574632835,
        0.59940121782587785,
        3.5148055010388428,
    ]
    assert RRng(42).rlogis(3, 1.0, 2.0) == [
        5.7475631404425584,
        6.4016535797567826,
        -0.82841588131617372,
    ]
    assert RRng(42).sample(range(18, 56), 8, replace=True) == [54, 18, 42, 27, 53, 35, 41, 24]
    assert RRng(42).sample(range(1, 65537), 5, replace=True) == [61413, 54425, 34020, 8826, 46208]
    assert RRng(42).sample(10) == [1, 5, 10, 8, 2, 4, 6, 9, 7, 3]
    # Tied probabilities exercise R's src/main/sort.c heapsort revsort tie order.
    assert RRng(42).sample(4, 12, replace=True, prob=[0.25] * 4) == [1, 1, 3, 1, 4, 4, 4, 2, 4, 4, 3, 4]
    assert RRng(42).sample(
        15,
        12,
        replace=True,
        prob=[0.05, 0.10, 0.05, 0.15, 0.05, 0.10, 0.05, 0.05, 0.10, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05],
    ) == [15, 15, 2, 13, 10, 7, 11, 4, 5, 11, 12, 11]
    assert RRng(42, sample_kind=SampleKind.ROUNDING).sample(range(18, 56), 8, replace=True) == [
        52, 53, 28, 49, 42, 37, 45, 23,
    ]


@needs_r
def test_live_r_distributions_and_revsort_bit_exact(tmp_path: Path) -> None:
    """Single batched Rscript check verifying 0-ULP float64 equality across all samplers."""
    assert RSCRIPT is not None
    r_code = f"""
    emit <- function(name, vals) {{
      writeBin(as.double(vals), file.path("{tmp_path}", paste0(name, ".bin")))
    }}
    RNGkind("Mersenne-Twister", "Inversion", "Rejection")
    set.seed(42); emit("runif", runif(1000, -3.5, 7.25))
    set.seed(123); emit("rnorm_inv", rnorm(1000, 1.5, 2.0))
    set.seed(-2108641407); emit("rnorm_neg", rnorm(500))
    emit("qnorm", qnorm(c(1e-16, 0.5 * 2^-32, 0.25, 0.5, 1 - 0.5 * 2^-32)))
    set.seed(42); emit("rexp", rexp(1000, 2.5))
    set.seed(42); emit("rgamma_gs", rgamma(1000, 0.3, scale=2.0))
    set.seed(42); emit("rgamma_gd1", rgamma(1000, 1.0, rate=1.0))
    set.seed(42); emit("rgamma_gd2", rgamma(1000, 8.0, rate=0.5))
    set.seed(42); emit("rgamma_gd3", rgamma(1000, 20.0, rate=2.0))
    set.seed(42); emit("rchisq", rchisq(1000, 5))
    set.seed(42); emit("rt_1", rt(1000, 1))
    set.seed(42); emit("rt_inf", rt(200, Inf))
    set.seed(42); emit("rbeta_bc", rbeta(1000, 0.5, 3.0))
    set.seed(42); emit("rbeta_bb", rbeta(1000, 5.0, 2.0))
    set.seed(42); emit("rlnorm", rlnorm(500, -1.2, 0.7))
    set.seed(42); emit("rweibull", rweibull(500, 1.5, 2.5))
    set.seed(42); emit("rcauchy", rcauchy(500, 1.0, 2.0))
    set.seed(42); emit("rlogis", rlogis(500, 1.0, 2.0))
    set.seed(42); emit("samp_rej", sample(18:55, 500, replace=TRUE))
    set.seed(42); emit("samp_bits16", sample(1:65536, 500, replace=TRUE))
    set.seed(42); emit("samp_norep", sample(1:50, 50, replace=FALSE))
    set.seed(42); emit("samp_ties4", sample(1:4, 500, replace=TRUE, prob=rep(0.25, 4)))
    set.seed(42); emit("samp_ties50", sample(1:50, 1000, replace=TRUE, prob=rep(c(.01,.03,.02,.02,.02), 10)))
    set.seed(42); emit("samp_skew201", sample(1:201, 500, replace=TRUE, prob=(1:201)/sum(1:201)))
    suppressWarnings(RNGkind(sample.kind="Rounding"))
    set.seed(42); emit("samp_round", sample(18:55, 500, replace=TRUE))
    RNGkind("Mersenne-Twister", "Box-Muller", "Rejection")
    set.seed(42); emit("rnorm_bm", rnorm(1000))
    RNGkind("Mersenne-Twister", "Kinderman-Ramage", "Rejection")
    set.seed(42); emit("rnorm_kr", rnorm(1000))
    """
    subprocess.run([RSCRIPT, "--vanilla", "-e", r_code], check=True)

    def read_r(name: str) -> list[float]:
        raw = (tmp_path / f"{name}.bin").read_bytes()
        return list(struct.unpack(f"<{len(raw) // 8}d", raw))

    checks = [
        ("runif", RRng(42).runif(1000, -3.5, 7.25)),
        ("rnorm_inv", RRng(123).rnorm(1000, 1.5, 2.0)),
        ("rnorm_neg", RRng(-2108641407).rnorm(500)),
        ("qnorm", [RRng.qnorm(p) for p in (1e-16, 0.5 * 2**-32, 0.25, 0.5, 1 - 0.5 * 2**-32)]),
        ("rexp", RRng(42).rexp(1000, 2.5)),
        ("rgamma_gs", RRng(42).rgamma(1000, 0.3, scale=2.0)),
        ("rgamma_gd1", RRng(42).rgamma(1000, 1.0, rate=1.0)),
        ("rgamma_gd2", RRng(42).rgamma(1000, 8.0, rate=0.5)),
        ("rgamma_gd3", RRng(42).rgamma(1000, 20.0, rate=2.0)),
        ("rchisq", RRng(42).rchisq(1000, 5.0)),
        ("rt_1", RRng(42).rt(1000, 1.0)),
        ("rt_inf", RRng(42).rt(200, math.inf)),
        ("rbeta_bc", RRng(42).rbeta(1000, 0.5, 3.0)),
        ("rbeta_bb", RRng(42).rbeta(1000, 5.0, 2.0)),
        ("rlnorm", RRng(42).rlnorm(500, -1.2, 0.7)),
        ("rweibull", RRng(42).rweibull(500, 1.5, 2.5)),
        ("rcauchy", RRng(42).rcauchy(500, 1.0, 2.0)),
        ("rlogis", RRng(42).rlogis(500, 1.0, 2.0)),
        ("samp_rej", [float(v) for v in RRng(42).sample(range(18, 56), 500, replace=True)]),
        ("samp_bits16", [float(v) for v in RRng(42).sample(range(1, 65537), 500, replace=True)]),
        ("samp_norep", [float(v) for v in RRng(42).sample(50, 50, replace=False)]),
        ("samp_ties4", [float(v) for v in RRng(42).sample(4, 500, replace=True, prob=[0.25] * 4)]),
        ("samp_ties50", [float(v) for v in RRng(42).sample(50, 1000, replace=True, prob=[0.01, 0.03, 0.02, 0.02, 0.02] * 10)]),
        ("samp_skew201", [float(v) for v in RRng(42).sample(201, 500, replace=True, prob=list(range(1, 202)))]),
        ("samp_round", [float(v) for v in RRng(42, sample_kind=SampleKind.ROUNDING).sample(range(18, 56), 500, replace=True)]),
        ("rnorm_bm", RRng(42, normal_kind=NormalKind.BOX_MULLER).rnorm(1000)),
        ("rnorm_kr", RRng(42, normal_kind=NormalKind.KINDERMAN_RAMAGE).rnorm(1000)),
    ]
    for name, actual in checks:
        assert actual == read_r(name), f"bit mismatch on {name}"


def test_walker_alias_threshold_guard() -> None:
    """R switches to Walker's alias method iff sum(n * p > 0.1) > 200 after normalization."""
    # n = 201 skewed (1..201): only 191 weights satisfy n*p > 0.1 -> stays on ProbSampleReplace.
    skewed = RRng(42).sample(201, 10, replace=True, prob=list(range(1, 202)))
    assert len(skewed) == 10

    # n = 201 equal weights: all 201 satisfy n*p = 1.0 > 0.1 -> triggers Walker guard.
    with pytest.raises(NotImplementedError):
        RRng(42).sample(201, 10, replace=True, prob=[1.0] * 201)

    with pytest.raises(NotImplementedError):
        RRng(42).sample(4, 2, replace=False, prob=[0.25] * 4)


def test_r_round_even_and_half_up(tmp_path: Path) -> None:
    # Halfway literals where Python built-in round() diverges from R 4.0+ fround().
    assert r_round_even(3.145, 2) == 3.14
    assert r_round_even(2.675, 2) == 2.67
    assert r_round_even(-7.55, 1) == -7.6
    assert r_round_even(-9.295, 2) == -9.3
    assert r_round_even(-9.205, 2) == -9.2
    assert r_round_even(0.0005, 3) == 0.0
    assert r_round_even(0.0025, 3) == 0.002
    assert r_round_even(1235.0, -1) == 1240.0
    assert r_round_even(1250.0, -2) == 1200.0
    assert r_round_even(1350.0, -2) == 1400.0
    assert math.isnan(r_round_even(math.nan, 2))
    assert math.isinf(r_round_even(math.inf, 2))
    assert math.copysign(1.0, r_round_even(-0.0, 2)) < 0.0
    # Negative zero sign preservation at digits == 0 (matching R's -0.0).
    for neg_zero_case in (r_round_even(-0.5, 0), r_round_even(-0.004, 0), r_round_even(-0.004, 1)):
        assert neg_zero_case == 0.0 and math.copysign(1.0, neg_zero_case) < 0.0

    # Large finite floats must not overflow Decimal's default 28-digit context.
    assert r_round_even(1e30, -2) == 1e30
    assert r_round_even(1e100, -10) == 1e100
    assert r_round_even(1e308, -10) == 1e308
    assert r_round_even(1e-300, 300) == 1e-300

    # Half-away-from-zero rounding (including negative digits via scaleb and large floats).
    assert r_round_half_up(1.125, 2) == 1.13
    assert r_round_half_up(-1.125, 2) == -1.13
    assert r_round_half_up(2.5, 0) == 3.0
    assert r_round_half_up(125.0, -1) == 130.0
    assert r_round_half_up(1e30, 2) == 1e30
    assert r_round_half_up(1e25, 5) == 1e25
    assert r_round_half_up(1e30, -2) == 1e30
    assert r_round_half_up(1e-300, 300) == 1e-300
    assert math.isnan(r_round_half_up(math.nan, 2))

    if RSCRIPT is not None:
        r_code = f"""
        lits <- c(-7.55, 7.55, 1.255, 2.675, 3.145, 35.855, -9.295, -9.205,
                  0.0005, 0.0025, 1.125, 1235.0, 1245.0, 1250.0, 1350.0)
        xs <- c(lits, seq(-5, 5, by=0.005))
        writeBin(xs, "{tmp_path}/xs.bin")
        for (d in -2:4) writeBin(round(xs, d), sprintf("{tmp_path}/r_%d.bin", d))
        """
        subprocess.run([RSCRIPT, "--vanilla", "-e", r_code], check=True)
        xs = struct.unpack(f"<{len((tmp_path / 'xs.bin').read_bytes()) // 8}d", (tmp_path / "xs.bin").read_bytes())
        for d in range(-2, 5):
            raw = (tmp_path / f"r_{d}.bin").read_bytes()
            expected = struct.unpack(f"<{len(raw) // 8}d", raw)
            assert [r_round_even(x, d) for x in xs] == list(expected), f"r_round_even mismatch at d={d}"


def test_words_consumed_accounting() -> None:
    """words_consumed tracks exact 32-bit MT19937 draws across skips, samplers, and degenerate calls."""
    rng = RRng(42, skip_words=7)
    assert rng.words_consumed == 7
    rng.skip(3)
    assert rng.words_consumed == 10
    _ = rng.unif_raw()
    assert rng.words_consumed == 11

    # Degenerate zero-variance/empty calls consume 0 words, matching R.
    assert rng.runif(5, 3.0, 3.0) == [3.0] * 5
    assert rng.rnorm(5, 3.0, 0.0) == [3.0] * 5
    assert rng.rgamma(5, 0.0, scale=1.0) == [0.0] * 5
    assert rng.rexp(5, rate=math.inf) == [0.0] * 5
    assert rng.sample(4, 0) == []
    assert rng.words_consumed == 11

    # Fixed-word draws.
    _ = rng.runif(5)
    assert rng.words_consumed == 16
    _ = rng.rnorm(4)  # Inversion uses 2 words per draw.
    assert rng.words_consumed == 24

    # Variable-word samplers (rgamma + rejection sample + bits=16 sample + weighted sample)
    # must leave the stream synchronized with a fresh RRng skipped to words_consumed.
    _ = rng.rgamma(15, shape=2.5, rate=1.5)
    _ = rng.sample(range(18, 56), 25, replace=True)
    before_b16 = rng.words_consumed
    _ = rng.sample(range(1, 65537), 5, replace=True)
    assert rng.words_consumed - before_b16 == 10  # bits == 16 consumes 2 words per draw
    before_prob = rng.words_consumed
    _ = rng.sample(4, 7, replace=True, prob=[0.25] * 4)
    assert rng.words_consumed - before_prob == 7

    fresh = RRng(42, skip_words=rng.words_consumed)
    assert rng.runif(5) == fresh.runif(5)

    # Box-Muller caches the second variate of each pair (3 draws -> 4 words, 4 draws -> 4 words).
    bm = RRng(42, normal_kind=NormalKind.BOX_MULLER)
    _ = bm.rnorm(3)
    assert bm.words_consumed == 4
    _ = bm.rnorm(1)
    assert bm.words_consumed == 4
    _ = bm.rnorm(1)
    assert bm.words_consumed == 6


@pytest.mark.parametrize(
    "call",
    [
        lambda: RRng(True),
        lambda: RRng(42, skip_words=-1),
        lambda: RRng(42, skip_words=True),
        lambda: RRng(42).skip(-1),
        lambda: RRng(42).runif(-1),
        lambda: RRng(42).runif(3, 5.0, 2.0),
        lambda: RRng(42).rnorm(3, 0.0, -1.0),
        lambda: RRng.qnorm(0.0),
        lambda: RRng.qnorm(1.0),
        lambda: RRng(42).rexp(3, rate=0.0),
        lambda: RRng(42).rgamma(3, shape=1.0, rate=1.0, scale=1.0),
        lambda: RRng(42).rgamma(3, shape=-0.5),
        lambda: RRng(42).rt(3, df=0.0),
        lambda: RRng(42).rbeta(3, 0.0, 1.0),
        lambda: RRng(42).rweibull(3, shape=0.0),
        lambda: RRng(42).sample(True),
        lambda: RRng(42).sample(0),
        lambda: RRng(42).sample([], 1),
        lambda: RRng(42).sample(3, 4, replace=False),
        lambda: RRng(42).sample(3, 2, replace=True, prob=[0.5, 0.5]),
        lambda: RRng(42).sample(3, 2, replace=True, prob=[0.0, 0.0, 0.0]),
        lambda: RRng(42).sample(3, 2, replace=True, prob=[-0.1, 0.6, 0.5]),
        lambda: r_round_even(1.5, True),
        lambda: r_round_half_up(True, 2),
    ],
)
def test_invalid_inputs_raise_value_error(call) -> None:
    with pytest.raises(ValueError):
        call()
