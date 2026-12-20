"""Behavioral tests for seed42.score and seed42.attempts."""

from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path

import pytest

from seed42.attempts import (
    ATTEMPT_SUMMARY_SCHEMA,
    ATTEMPTS_SCHEMA,
    AttemptLog,
    TargetBindingError,
)
from seed42.program import decode_program, encode_program, parse_program, run_program
from seed42.score import (
    FreezeIntegrityError,
    ReplayKind,
    ResidualFamily,
    ScoreError,
    compute_loss,
    compute_replay,
    compute_residual_code,
    freeze_prediction,
    grade_holdout,
    load_frozen_prediction,
    make_mdl_report,
    parse_evaluation_score,
    parse_frozen_prediction,
    residual_pmf,
    save_frozen_prediction,
    score_predictions,
    score_program,
    verify_freeze_digest,
)
from seed42.target import Target, load_target, parse_target


def _make_target(
    values: list[str],
    *,
    target_id: str = "synthetic-test",
    version: int = 1,
    rounding: str = "half_even",
    decimals: int | None = 2,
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
            "version": version,
            "source": {
                "kind": "synthetic",
                "citation": "Synthetic unit test target",
                "locator": "table 1",
            },
            "shape": [len(values)],
            "selection": "all rows",
            "precision": precision,
            "rounding": rounding,
            "values": values,
        }
    )


def test_constant_target_normalized_mse_is_none() -> None:
    target = _make_target(["5.00", "5.00", "5.00", "5.00"])

    exact_loss = compute_loss([5.002, 4.999, 5.0, 5.004], target)
    assert exact_loss.rmse == 0.0
    assert exact_loss.max_abs_error == 0.0
    assert exact_loss.residuals == (0.0, 0.0, 0.0, 0.0)
    assert exact_loss.normalized_mse is None

    noisy_loss = compute_loss([5.00, 5.10, 5.00, 5.00], target)
    assert math.isclose(noisy_loss.rmse, 0.05, rel_tol=1e-12)
    assert math.isclose(noisy_loss.max_abs_error, 0.10, rel_tol=1e-12)
    assert noisy_loss.normalized_mse is None


def test_replay_exact_partial_patched_order_only_and_none() -> None:
    target = _make_target(["1.00", "2.00", "4.00", "8.00"], rounding="half_even")

    exact = compute_replay([1.004, 1.996, 4.001, 7.999], target)
    assert exact.replay_kind is ReplayKind.EXACT
    assert exact.exact_before_patches == 4
    assert exact.exact_after_patches == 4
    assert exact.patch_indices == ()
    assert exact.is_exact and exact.is_lossless

    partial = compute_replay([1.00, 2.00, 3.50, 7.50], target)
    assert partial.replay_kind is ReplayKind.PARTIAL
    assert partial.exact_before_patches == 2
    assert partial.exact_after_patches == 2
    assert not partial.is_exact and not partial.is_lossless

    patched = compute_replay([1.00, 2.00, 3.50, 7.50], target, patches={2: 4.00, 3: 8.00})
    assert patched.replay_kind is ReplayKind.PATCHED
    assert patched.exact_before_patches == 2
    assert patched.exact_after_patches == 4
    assert patched.patch_indices == (2, 3)
    assert not patched.is_exact and patched.is_lossless

    # Shifted by +1000: 0 numerical matches, but exact monotone order agreement.
    order = compute_replay([1001.0, 1002.0, 1004.0, 1008.0], target)
    assert order.replay_kind is ReplayKind.ORDER_ONLY
    assert order.exact_before_patches == 0

    # Reversed rank still counts as order-only; scrambled order is NONE.
    reversed_order = compute_replay([-10.0, -20.0, -40.0, -80.0], target)
    assert reversed_order.replay_kind is ReplayKind.ORDER_ONLY

    none = compute_replay([100.0, 50.0, 200.0, 10.0], target)
    assert none.replay_kind is ReplayKind.NONE
    assert none.exact_before_patches == 0

    # Explicit order_only mode never promotes a lucky numerical hit to EXACT/PARTIAL.
    forced_order = compute_replay([1.00, 2.00, 4.00, 8.00], target, order_only=True)
    assert forced_order.replay_kind is ReplayKind.ORDER_ONLY
    assert forced_order.exact_before_patches == 0


def test_rounding_rules_affect_replay_and_zero_loss_invariant() -> None:
    # 2.5 at 0 decimals: HALF_EVEN rounds 2.5 -> 2, HALF_UP rounds 2.5 -> 3.
    target_even = _make_target(["2", "4", "6"], rounding="half_even", decimals=0)
    target_up = _make_target(["2", "4", "6"], rounding="half_up", decimals=0)

    preds = [2.5, 4.0, 6.0]
    assert compute_replay(preds, target_even).replay_kind is ReplayKind.EXACT
    assert compute_loss(preds, target_even).rmse == 0.0
    assert compute_loss(preds, target_even).normalized_mse == 0.0

    assert compute_replay(preds, target_up).replay_kind is ReplayKind.PARTIAL
    loss_up = compute_loss(preds, target_up)
    assert loss_up.residuals == (-1.0, 0.0, 0.0)
    assert loss_up.rmse > 0.0


def test_mdl_accounting_and_score_round_trip() -> None:
    target = _make_target(["10.00", "20.00", "30.00", "40.00"])
    mdl = make_mdl_report(program_bits=64.0, patch_bits=24.0, baseline_bits=160.0)
    assert mdl.total_bits == 88.0
    assert mdl.bits_saved == 72.0
    assert math.isclose(mdl.compression_ratio, 88.0 / 160.0)

    score = score_predictions(
        [10.00, 20.00, 30.50, 40.00],
        target,
        program_bits=64.0,
        patch_bits=24.0,
        baseline_bits=160.0,
        patches={2: 30.00},
    )
    assert score.replay.replay_kind is ReplayKind.PATCHED
    assert score.replay.exact_before_patches == 3
    assert score.replay.exact_after_patches == 4
    # Loss measures unpatched fit error (index 2 off by -0.50), not patched output.
    assert score.loss.residuals == (0.0, 0.0, -0.5, 0.0)
    assert score.loss.normalized_mse is not None and score.loss.normalized_mse > 0.0
    assert score.mdl.total_bits == score.mdl.program_bits + score.mdl.patch_bits

    restored = parse_evaluation_score(score.to_dict())
    assert restored == score


def test_non_finite_predictions_rejected() -> None:
    target = _make_target(["1.00", "2.00", "3.00"])
    with pytest.raises(ScoreError):
        compute_loss([1.0, float("nan"), 3.0], target)
    with pytest.raises(ScoreError):
        compute_replay([1.0, float("inf"), 3.0], target)


def test_frozen_holdout_tamper_detection_and_direct_vs_derived_split(tmp_path: Path) -> None:
    # Indices 0..3 visible; indices 4,5,6 direct withheld; indices 7,8 derived withheld.
    target = _make_target(
        ["1.00", "2.00", "3.00", "4.00", "5.00", "6.00", "7.00", "18.00", "6.00"],
        target_id="joint-panel",
        version=2,
        rounding="half_even",
    )
    withheld = (4, 5, 6, 7, 8)
    derived = (7, 8)
    # Direct cells: 2/3 exact (index 6 off by 0.50); Derived cells: 2/2 exact.
    frozen = freeze_prediction(
        target_id=target.id,
        target_version=target.version,
        withheld_indices=withheld,
        predictions=[5.001, 5.998, 7.50, 18.00, 6.00],
        solver_id="solver-a",
        program_source="demo_expr",
    )

    # Round-trip through JSON file preserves digest and passes grading.
    freeze_path = tmp_path / "frozen.json"
    save_frozen_prediction(frozen, freeze_path)
    loaded = load_frozen_prediction(freeze_path)
    assert loaded == frozen

    report = grade_holdout(loaded, target, withheld_indices=withheld, derived_indices=derived)
    assert report.freeze_digest == frozen.freeze_digest
    assert report.direct.indices == (4, 5, 6)
    assert report.direct.exact == 2
    assert report.direct.total == 3
    assert math.isclose(report.direct.exact_rate, 2 / 3)
    assert report.direct.rmse > 0.0
    assert report.direct.normalized_mse is not None and report.direct.normalized_mse > 0.0

    assert report.derived is not None
    assert report.derived.indices == (7, 8)
    assert report.derived.exact == 2
    assert report.derived.total == 2
    assert report.derived.exact_rate == 1.0
    assert report.derived.rmse == 0.0
    assert report.derived.normalized_mse == 0.0

    assert report.overall.exact == 4
    assert report.overall.total == 5

    # Tampering with a single prediction value fails digest check (cannot upgrade after reveal).
    tampered_pred = replace(frozen, predictions=(5.001, 5.998, 7.00, 18.00, 6.00))
    with pytest.raises(FreezeIntegrityError):
        verify_freeze_digest(tampered_pred)
    with pytest.raises(FreezeIntegrityError):
        grade_holdout(tampered_pred, target, withheld_indices=withheld, derived_indices=derived)

    # Tampering with serialized JSON payload is rejected on parse.
    raw = frozen.to_dict()
    raw["predictions"][2] = 7.00
    with pytest.raises(FreezeIntegrityError):
        parse_frozen_prediction(raw)

    # Tampering with program_source after freeze is also rejected.
    tampered_src = replace(frozen, program_source="upgraded_expr")
    with pytest.raises(FreezeIntegrityError):
        grade_holdout(tampered_src, target, withheld_indices=withheld)

    # Target version mismatch is rejected.
    other_target = _make_target(
        ["1.00", "2.00", "3.00", "4.00", "5.00", "6.00", "7.00", "18.00", "6.00"],
        target_id="joint-panel",
        version=3,
    )
    with pytest.raises(FreezeIntegrityError):
        grade_holdout(frozen, other_target, withheld_indices=withheld)

    # Derived indices outside withheld_indices are rejected.
    with pytest.raises(ScoreError):
        grade_holdout(frozen, target, withheld_indices=withheld, derived_indices=(0, 7))


def test_attempt_log_round_trip_digest_rejection_and_frontier_monotonicity(tmp_path: Path) -> None:
    target = _make_target(["10.00", "20.00", "30.00", "40.00"], target_id="series-a", version=1)
    other_target = _make_target(["10.00", "20.00", "30.00", "41.00"], target_id="series-a", version=1)
    assert target.digest != other_target.digest

    log_path = tmp_path / "attempts.jsonl"
    log = AttemptLog(target, path=log_path)

    # Attempt 1: baseline mean fit (high loss, moderate MDL)
    s1 = score_predictions([25.0, 25.0, 25.0, 25.0], target, program_bits=40.0, patch_bits=120.0, baseline_bits=200.0)
    # Attempt 2: worse loss, worse MDL (regression should not move frontiers up)
    s2 = score_predictions([0.0, 0.0, 0.0, 0.0], target, program_bits=80.0, patch_bits=150.0, baseline_bits=200.0)
    # Attempt 3: lowest MDL (100 bits) with moderate loss
    s3 = score_predictions([11.0, 20.0, 30.0, 39.0], target, program_bits=60.0, patch_bits=40.0, baseline_bits=200.0)
    # Attempt 4: lowest loss (0.0) with higher MDL (110 bits)
    s4 = score_predictions([10.0, 20.0, 30.0, 40.0], target, program_bits=110.0, patch_bits=0.0, baseline_bits=200.0)

    log.append(s1, stage="mean", solver_id="s", predictions=[25.0, 25.0, 25.0, 25.0])
    log.append(s2, stage="bad-step", solver_id="s")
    log.append(s3, stage="compact-fit", solver_id="s")
    log.append(s4, stage="exact-fit", solver_id="s")

    # Target digest mismatch is rejected on append.
    wrong_score = score_predictions(
        [10.0, 20.0, 30.0, 41.0], other_target, program_bits=40.0, patch_bits=0.0, baseline_bits=200.0
    )
    with pytest.raises(TargetBindingError):
        log.append(wrong_score, stage="wrong-target")

    # Round-trip load from JSONL.
    reloaded = AttemptLog.load(log_path, target)
    assert len(reloaded) == 4
    assert [r.schema for r in reloaded] == [ATTEMPTS_SCHEMA] * 4
    assert reloaded.records == log.records

    # Loading the same JSONL against a different target digest is rejected.
    with pytest.raises(TargetBindingError):
        AttemptLog.load(log_path, other_target)

    # Frontier monotonicity and distinct best-loss vs best-MDL attempts.
    lf = reloaded.loss_frontier()
    mf = reloaded.mdl_frontier()
    assert len(lf) == 4 and len(mf) == 4
    for prev, curr in zip(lf, lf[1:]):
        assert curr.value <= prev.value
    for prev, curr in zip(mf, mf[1:]):
        assert curr.value <= prev.value

    assert [pt.improved for pt in lf] == [True, False, True, True]
    assert [pt.improved for pt in mf] == [True, False, True, False]
    assert reloaded.best_by_loss() is not None and reloaded.best_by_loss().attempt_index == 4
    assert reloaded.best_by_mdl() is not None and reloaded.best_by_mdl().attempt_index == 3

    # Dashboard JSON export.
    summary_path = tmp_path / "summary.json"
    summary = reloaded.export_dashboard_json(summary_path)
    assert summary["schema"] == ATTEMPT_SUMMARY_SCHEMA
    assert summary["attempt_count"] == 4
    assert summary["loss_metric"] == "normalized_mse"
    assert summary["best_loss"]["attempt_index"] == 4
    assert summary["best_mdl"]["attempt_index"] == 3
    assert json.loads(summary_path.read_text(encoding="utf-8")) == summary


def test_attempt_log_on_constant_target_uses_rmse_frontier() -> None:
    target = _make_target(["7.00", "7.00", "7.00", "7.00"], target_id="const")
    log = AttemptLog(target)
    s1 = score_predictions([7.5, 7.5, 7.5, 7.5], target, program_bits=32.0, patch_bits=40.0, baseline_bits=100.0)
    s2 = score_predictions([7.0, 7.0, 7.0, 7.0], target, program_bits=32.0, patch_bits=0.0, baseline_bits=100.0)
    log.append(s1, stage="init")
    log.append(s2, stage="exact")

    lf = log.loss_frontier()
    assert [pt.value for pt in lf] == [0.5, 0.0]
    summary = log.export_dashboard_json()
    assert summary["loss_metric"] == "rmse"
    assert summary["best_loss"]["normalized_mse"] is None


def test_score_program_exact_inline_patch_and_external_patch() -> None:
    target = load_target(
        Path("targets/synthetic/synthetic-r-lognormal-seed-outside-dictionary.v1.json")
    )
    src = "round(exp(1.2 + 0.4 * r_rnorm(1987654321, 20)), 2)"
    prog = parse_program(src)
    decoded = decode_program(encode_program(prog))

    score_exact = score_program(prog, target)
    score_decoded = score_program(decoded, target)
    assert score_exact == score_decoded
    assert score_exact.replay.replay_kind is ReplayKind.EXACT
    assert score_exact.replay.exact_before_patches == 20
    assert score_exact.replay.exact_after_patches == 20
    assert score_exact.replay.patch_indices == ()
    assert score_exact.loss.rmse == 0.0
    assert score_exact.loss.normalized_mse == 0.0
    assert score_exact.mdl.patch_bits == 0.0
    assert score_exact.mdl.total_bits == score_exact.mdl.program_bits
    assert score_exact.mdl.bits_saved > 0.0
    assert score_exact.mdl.compression_ratio < 1.0

    # Altered target value at index 5: inline patch vs external patch both yield PATCHED with exact MDL.
    altered_vals = [v.text for v in target.values]
    altered_vals[5] = "99.99"
    altered_target = _make_target(altered_vals, target_id="altered-lognormal", rounding="half_even")

    score_partial = score_program(src, altered_target)
    assert score_partial.replay.replay_kind is ReplayKind.PARTIAL
    assert score_partial.replay.exact_before_patches == 19
    assert score_partial.replay.exact_after_patches == 19
    assert score_partial.loss.rmse > 0.0

    inline_src = f"patch({src}, {{5: 99.99}})"
    score_inline = score_program(inline_src, altered_target)
    assert score_inline.replay.replay_kind is ReplayKind.PATCHED
    assert score_inline.replay.exact_before_patches == 19
    assert score_inline.replay.exact_after_patches == 20
    assert score_inline.replay.patch_indices == (5,)
    assert score_inline.mdl.patch_bits > 0.0
    assert score_inline.mdl.total_bits == score_inline.mdl.program_bits + score_inline.mdl.patch_bits
    # Unpatched fit error is still captured in LossReport.
    assert score_inline.loss.rmse == score_partial.loss.rmse

    score_ext = score_program(src, altered_target, patches={5: 99.99})
    assert score_ext.replay.replay_kind is ReplayKind.PATCHED
    assert score_ext.replay.exact_before_patches == 19
    assert score_ext.replay.exact_after_patches == 20
    assert score_ext.replay.patch_indices == (5,)
    assert score_ext.mdl.patch_bits > 0.0
    assert score_ext.mdl.total_bits == score_ext.mdl.program_bits + score_ext.mdl.patch_bits


def test_score_program_rejects_length_mismatch_and_invalid_dsl() -> None:
    target = _make_target(["1.00", "2.00", "3.00", "4.00"])
    with pytest.raises(ScoreError):
        score_program("r_rnorm(42, 10)", target)
    with pytest.raises(ScoreError):
        score_program("__import__('os').system('echo hi')", target)
    # Multi-column joint program flattened row-major matches 2D Target.
    out = run_program("s = r_stream(42)\nx = round(s.rnorm(4), 2)\ny = round(2 * x + 0.5 * s.rnorm(4), 2)\ncolumns(x, y)")
    mat_target = parse_target(
        {
            "schema": "seed42-target/1",
            "id": "joint-2col",
            "version": 1,
            "source": {"kind": "synthetic", "citation": "unit test", "locator": "mat"},
            "shape": [4, 2],
            "selection": "all",
            "precision": {"kind": "fixed_decimals", "decimals": 2},
            "rounding": "half_even",
            "values": [f"{v:.2f}" for v in out.values],
        }
    )
    mat_score = score_program(
        "s = r_stream(42)\nx = round(s.rnorm(4), 2)\ny = round(2 * x + 0.5 * s.rnorm(4), 2)\ncolumns(x, y)",
        mat_target,
    )
    assert mat_score.replay.replay_kind is ReplayKind.EXACT
    assert mat_score.loss.rmse == 0.0
    assert mat_score.loss.normalized_mse == 0.0


def test_score_program_charges_lossless_correction_bits_for_unpatched_mismatches() -> None:
    target = load_target(
        Path("targets/synthetic/synthetic-r-lognormal-seed-outside-dictionary.v1.json")
    )
    exact_src = "round(exp(1.2 + 0.4 * r_rnorm(1987654321, 20)), 2)"
    dummy_src = "repeat(0.0, 20)"

    dummy_score = score_program(dummy_src, target)
    exact_score = score_program(exact_src, target)

    # Replay strictly reflects explicit patches (none), while MDL charges all 20 exact corrections.
    assert dummy_score.replay.replay_kind is ReplayKind.NONE
    assert dummy_score.replay.exact_before_patches == 0
    assert dummy_score.replay.exact_after_patches == 0
    assert dummy_score.replay.patch_indices == ()
    assert dummy_score.mdl.patch_bits > 0.0
    assert dummy_score.mdl.total_bits == dummy_score.mdl.program_bits + dummy_score.mdl.patch_bits
    assert dummy_score.mdl.bits_saved < 0.0
    assert dummy_score.mdl.total_bits > exact_score.mdl.total_bits

    # In AttemptLog, a 0/20 constant program cannot beat an exact seeded program on MDL.
    log = AttemptLog(target)
    log.append(dummy_score, stage="constant")
    log.append(exact_score, stage="seeded")
    assert log.best_by_mdl() is not None and log.best_by_mdl().attempt_index == 2
    assert [pt.improved for pt in log.mdl_frontier()] == [True, True]

    # Partial fit without explicit patches charges the exact same correction bits as patching the miss.
    altered_vals = [v.text for v in target.values]
    altered_vals[5] = "99.99"
    altered_target = _make_target(altered_vals, target_id="altered-mdl-check", rounding="half_even")
    partial_unpatched = score_program(exact_src, altered_target)
    patched_explicit = score_program(exact_src, altered_target, patches={5: 99.99})
    assert partial_unpatched.replay.replay_kind is ReplayKind.PARTIAL
    assert partial_unpatched.replay.patch_indices == ()
    assert patched_explicit.replay.replay_kind is ReplayKind.PATCHED
    assert partial_unpatched.mdl == patched_explicit.mdl


@pytest.mark.parametrize("family", [ResidualFamily.GAUSSIAN, ResidualFamily.LAPLACE])
@pytest.mark.parametrize("scale_steps", [0.125, 1.0, 16.0])
def test_residual_pmf_is_kraft_valid_across_coarse_and_wide_scales(
    family: ResidualFamily, scale_steps: float
) -> None:
    bound = int(max(200, 40 * scale_steps))
    total_mass = residual_pmf(0, family, scale_steps) + 2.0 * math.fsum(
        residual_pmf(k, family, scale_steps) for k in range(1, bound + 1)
    )
    assert 0.99 < total_mass <= 1.0 + 1e-12
    assert residual_pmf(0, family, scale_steps) <= 1.0


def test_residual_code_tracks_noise_reduction_exact_cliff_and_outliers() -> None:
    from seed42.generators import draws

    z = draws("r_mt:rnorm", 42, 40)
    truth = [round(10.0 + 2.0 * i + 0.05 * zi, 2) for i, zi in enumerate(z)]
    target = _make_target([f"{v:.2f}" for v in truth], target_id="noisy-series", decimals=2)

    mean_val = sum(truth) / len(truth)
    coarse_preds = [mean_val] * len(truth)
    trend_preds = [10.0 + 2.0 * i for i in range(len(truth))]

    rc_mean = compute_residual_code(coarse_preds, target)
    rc_trend = compute_residual_code(trend_preds, target)
    rc_exact = compute_residual_code(truth, target)

    assert rc_mean.family in (ResidualFamily.GAUSSIAN, ResidualFamily.LAPLACE)
    assert rc_trend.family in (ResidualFamily.GAUSSIAN, ResidualFamily.LAPLACE)
    assert rc_exact.family is ResidualFamily.EXACT
    assert rc_exact.scale_steps is None and rc_exact.data_bits == 0.0 and rc_exact.total_bits == 1.0
    # Better structural DGP saves real bits; exact replay collapses to 1-bit header.
    assert rc_mean.total_bits > rc_trend.total_bits + 100.0
    assert rc_trend.total_bits > rc_exact.total_bits + 50.0
    assert rc_trend.data_bits >= 0.0

    # Extreme outlier remains finite via the universal heavy-tail mix.
    outlier_preds = list(truth)
    outlier_preds[0] += 1e8
    rc_outlier = compute_residual_code(outlier_preds, target)
    assert math.isfinite(rc_outlier.total_bits) and rc_outlier.total_bits > rc_exact.total_bits

    with pytest.raises(ScoreError):
        compute_residual_code(trend_preds, target, family=ResidualFamily.EXACT)

    # EvaluationScore round-trips residual_code and remains backwards-compatible without it.
    sc = score_predictions(trend_preds, target, program_bits=64.0)
    assert sc.residual_code == rc_trend
    assert sc.two_part_mdl_bits == 64.0 + rc_trend.total_bits
    raw_dict = sc.to_dict()
    assert parse_evaluation_score(raw_dict) == sc
    raw_dict.pop("residual_code")
    legacy = parse_evaluation_score(raw_dict)
    assert legacy.residual_code is None and legacy.two_part_mdl_bits is None
