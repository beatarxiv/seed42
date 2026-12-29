"""Tests for Fit-to-Plant challenge generation, leakage isolation, and synthetic benchmarks."""

from __future__ import annotations

import csv
import json
import random
import shutil
import subprocess
from dataclasses import replace
from decimal import Decimal
from pathlib import Path

import pytest

from seed42.benchmark import (
    ATTEMPT_HISTORY_SCHEMA,
    BENCHMARK_SUMMARY_SCHEMA,
    FIT_TO_PLANT_SHOWCASE_SCHEMA,
    BaselineSolver,
    build_synthetic_panel,
    build_fit_to_plant_showcase,
    build_synthetic_seasonal_source,
    evaluate_submission,
    run_benchmark,
)
from seed42.plant import (
    PLANT_CHALLENGE_SCHEMA,
    PLANT_KEY_SCHEMA,
    ControlKind,
    PlantError,
    SearchBudgetHint,
    load_plant_challenge,
    load_plant_key,
    make_control_plant,
    make_plant_from_fit,
    make_target,
    parse_budget_hint,
    parse_plant_challenge,
    round_series,
    round_value,
    save_plant_pair,
)
from seed42.program import run_program
from seed42.score import FreezeIntegrityError, matches_target_value
from seed42.target import Precision, PrecisionKind, RoundingRule, TargetSource
from seed42.witness import SourceKind

ROOT = Path(__file__).resolve().parent.parent


# --- Rounding & formatting ---------------------------------------------------------------


def test_round_value_respects_half_even_half_up_and_trailing_zeros() -> None:
    half_even = round_value(1.25, -1, RoundingRule.HALF_EVEN, fixed_decimals=1)
    half_up = round_value(1.25, -1, RoundingRule.HALF_UP, fixed_decimals=1)
    assert half_even.text == "1.2"
    assert half_up.text == "1.3"

    neg_zero = round_value(-0.0001, -2, RoundingRule.HALF_EVEN, fixed_decimals=2)
    assert neg_zero.text == "0.00"

    trailing = round_value(12.5, -2, RoundingRule.HALF_EVEN, fixed_decimals=2)
    assert trailing.text == "12.50"


def test_round_series_printed_precision_uses_per_index_exponents() -> None:
    vals = round_series(
        [1.234, 10.56, 3.0],
        Precision(PrecisionKind.PRINTED),
        RoundingRule.HALF_EVEN,
        exponents=[-2, -1, 0],
    )
    assert [v.text for v in vals] == ["1.23", "10.6", "3"]


# --- Controls & strict challenge/key separation ------------------------------------------


def test_os_random_control_has_no_seed_and_no_challenge_leakage(tmp_path: Path) -> None:
    challenge, key = make_control_plant(
        plant_id="ctrl-os-1",
        kind=ControlKind.OS_RANDOM_NORMAL,
        total_shape=(24,),
        withheld_indices=tuple(range(20, 24)),
        loc=50.0,
        scale=5.0,
    )
    assert key.is_control is True
    assert key.control_kind is ControlKind.OS_RANDOM_NORMAL
    assert key.hidden_seed is None
    assert key.stream is None
    assert key.program_source is None
    assert key.family == "control_os_random"
    assert challenge.n_visible == 20
    assert challenge.n_withheld == 4
    assert len(key.withheld_values) == 4

    c_path, k_path = save_plant_pair(
        challenge,
        key,
        challenge_path=tmp_path / "challenge.json",
        key_path=tmp_path / "key.json",
    )
    c_raw = json.loads(c_path.read_text(encoding="utf-8"))
    k_raw = json.loads(k_path.read_text(encoding="utf-8"))

    assert c_raw["schema"] == PLANT_CHALLENGE_SCHEMA
    assert k_raw["schema"] == PLANT_KEY_SCHEMA
    for forbidden in (
        "hidden_seed",
        "stream",
        "program_source",
        "withheld_values",
        "full_target",
        "family",
        "is_control",
        "control_kind",
    ):
        assert forbidden not in c_raw
    assert "control_os_random" not in json.dumps(c_raw)

    c_loaded = load_plant_challenge(c_path)
    k_loaded = load_plant_key(k_path)
    assert c_loaded == challenge
    assert k_loaded == key
    assert k_loaded.challenge_digest == c_loaded.challenge_digest


def test_ar1_is_stationary_and_uses_unrounded_state_across_holdout() -> None:
    draws = iter((1.0, 0.0, 1.0, -1.0, 0.004))
    challenge, key = make_control_plant(
        plant_id="smooth", kind=ControlKind.AR1, total_shape=(5,),
        withheld_indices=(3, 4), loc=0, scale=1, rho=0.8, entropy_fn=draws.__next__,
    )
    assert key.control_kind is ControlKind.AR1
    assert key.hidden_seed is key.stream is key.program_source is None
    assert [v.number for v in challenge.visible_target.values] == [1.0, 0.8, 1.24]
    assert [v.number for v in key.withheld_values] == [0.39, 0.32]
    with pytest.raises(PlantError):
        make_control_plant(plant_id="nonstationary", kind=ControlKind.AR1, rho=1.0)


def test_budget_limits_candidate_pairs_and_rejects_noninteger_counts() -> None:
    hint = SearchBudgetHint(seed_range=(1, 3), max_evals=1)
    for field, value in (("max_evals", 1.5), ("max_skip_words", "1")):
        with pytest.raises(PlantError):
            parse_budget_hint({**hint.to_dict(), field: value})
    source, fit = build_synthetic_seasonal_source(target_id="budget", n=96)
    for limit in (1, 2):
        challenge, _ = make_plant_from_fit(
            source, fit, stream="r_mt:rnorm", hidden_seed=2, noise_scale=0.51,
            withheld_indices=tuple(range(72, 96)), plant_id="budget-test",
            centered=True, budget_hint=replace(hint, max_evals=limit),
        )
        assert BaselineSolver().solve(challenge).claimed_seeded is (limit == 2)


def test_repeating_control_replays_without_prng() -> None:
    challenge, key = make_control_plant(
        plant_id="ctrl-rep-1",
        kind=ControlKind.REPEATING,
        total_shape=(20,),
        withheld_indices=(16, 17, 18, 19),
        pattern=(12.34, 56.78),
    )
    assert key.is_control is True
    assert key.control_kind is ControlKind.REPEATING
    assert key.hidden_seed is None
    assert key.stream is None
    assert key.program_source is not None and "repeat(" in key.program_source
    out = run_program(key.program_source)
    assert all(
        matches_target_value(p, v, key.full_target.rounding)
        for p, v in zip(out.values, key.full_target.values)
    )
    assert [v.text for v in key.withheld_values] == ["12.34", "56.78", "12.34", "56.78"]


def test_parse_plant_challenge_rejects_leaked_answer_key_fields() -> None:
    challenge, _ = make_control_plant(
        plant_id="ctrl-leak-check",
        kind=ControlKind.REPEATING,
        total_shape=(12,),
    )
    for field, val in (("hidden_seed", 42), ("family", "plain_normal"), ("program_source", "arange(12)")):
        leaked = challenge.to_dict()
        leaked[field] = val
        with pytest.raises(PlantError, match="answer-key"):
            parse_plant_challenge(leaked)


def test_save_plant_pair_refuses_same_path(tmp_path: Path) -> None:
    challenge, key = make_control_plant(
        plant_id="ctrl-same-path",
        kind=ControlKind.OS_RANDOM_UNIFORM,
        total_shape=(10,),
    )
    same = tmp_path / "both.json"
    with pytest.raises(PlantError, match="distinct"):
        save_plant_pair(challenge, key, challenge_path=same, key_path=same)


# --- Fit-to-Plant generator --------------------------------------------------------------


@pytest.mark.parametrize("rounding", [RoundingRule.HALF_EVEN, RoundingRule.HALF_UP, RoundingRule.INTERVAL])
@pytest.mark.parametrize("centered", [True, False])
def test_make_plant_from_fit_reproduces_ground_truth_and_leaks_nothing(
    rounding: RoundingRule,
    centered: bool,
) -> None:
    src_target, fit_program = build_synthetic_seasonal_source(
        target_id="secret-source-id-999",
        n=48,
    )
    # Give source_target a distinct rounding rule & sentinel citation to check non-leakage
    precision = Precision(PrecisionKind.FIXED_DECIMALS, 2)
    sentinel_source = make_target(
        target_id="secret-source-id-999",
        source=TargetSource(
            kind=SourceKind.SYNTHETIC,
            citation="SENTINEL_PRIVATE_CITATION_DO_NOT_LEAK",
            locator="table 99",
        ),
        shape=src_target.shape,
        selection="all points",
        precision=precision,
        rounding=rounding,
        values=src_target.values,
    )
    hidden_seed = 77341
    withheld = tuple(range(36, 48))

    challenge, key = make_plant_from_fit(
        sentinel_source,
        fit_program,
        stream="r_mt:rnorm",
        hidden_seed=hidden_seed,
        noise_scale=0.55,
        withheld_indices=withheld,
        plant_id="unlabeled-fit-plant-01",
        centered=centered,
        family="trend_plus_seeded_noise",
        budget_hint=SearchBudgetHint(allowed_streams=("r_mt:rnorm",), seed_range=(1, 100000)),
    )

    # 1) Ground truth replays 100% strictly under source_target.rounding
    assert key.program_source is not None
    out = run_program(key.program_source)
    assert len(out.values) == 48
    assert all(
        matches_target_value(p, v, rounding)
        for p, v in zip(out.values, key.full_target.values)
    )
    assert key.full_target.rounding is rounding
    assert challenge.visible_target.rounding is rounding
    assert challenge.n_visible == 36
    assert challenge.n_withheld == 12

    # 2) Zero answer-key or source-citation leakage in serialized PlantChallenge JSON
    challenge_json = challenge.to_json()
    assert str(hidden_seed) not in challenge_json
    assert "SENTINEL_PRIVATE_CITATION_DO_NOT_LEAK" not in challenge_json
    assert "secret-source-id-999" not in challenge_json
    assert "trend_plus_seeded_noise" not in challenge_json
    assert "r_rnorm" not in challenge_json
    # Ensure withheld values do not appear in a hidden key of PlantChallenge
    c_dict = json.loads(challenge_json)
    assert len(c_dict["visible_target"]["values"]) == 36
    assert "withheld_values" not in c_dict
    assert "full_target" not in c_dict
    assert parse_plant_challenge(c_dict) == challenge


def test_make_plant_from_fit_ignores_observed_residuals_completely() -> None:
    """Altering observed residuals in source_target must not change a single digit of the plant."""
    src_a, fit_program = build_synthetic_seasonal_source(target_id="src-a", n=48)
    # Create src_b with wildly different observed values/residuals, same shape/precision/rounding
    perturbed_vals = round_series(
        [v.number + (987.65 if i % 2 == 0 else -432.10) for i, v in enumerate(src_a.values)],
        src_a.precision,
        src_a.rounding,
    )
    src_b = make_target(
        target_id="src-b",
        shape=src_a.shape,
        selection="perturbed observations",
        precision=src_a.precision,
        rounding=src_a.rounding,
        values=perturbed_vals,
    )

    hint = SearchBudgetHint(allowed_streams=("r_mt:rnorm",), seed_range=(1, 256))
    c_a, k_a = make_plant_from_fit(
        src_a,
        fit_program,
        stream="r_mt:rnorm",
        hidden_seed=123,
        noise_scale=0.51,
        withheld_indices=tuple(range(36, 48)),
        plant_id="same-plant-id",
        centered=True,
        budget_hint=hint,
    )
    c_b, k_b = make_plant_from_fit(
        src_b,
        fit_program,
        stream="r_mt:rnorm",
        hidden_seed=123,
        noise_scale=0.51,
        withheld_indices=tuple(range(36, 48)),
        plant_id="same-plant-id",
        centered=True,
        budget_hint=hint,
    )
    assert c_a == c_b
    assert k_a.full_target.values == k_b.full_target.values
    assert k_a.withheld_values == k_b.withheld_values
    assert k_a.program_source == k_b.program_source


def test_make_plant_from_fit_preserves_printed_precision_and_solver_abstains_out_of_range() -> None:
    exponents = [-(i % 3) for i in range(24)]
    raw_src = round_series(
        [10.0 + i for i in range(24)],
        Precision(PrecisionKind.PRINTED),
        RoundingRule.HALF_EVEN,
        exponents=exponents,
    )
    src_target = make_target(
        target_id="printed-src",
        shape=(24,),
        selection="mixed precision points",
        precision=Precision(PrecisionKind.PRINTED),
        rounding=RoundingRule.HALF_EVEN,
        values=raw_src,
    )
    challenge, key = make_plant_from_fit(
        src_target,
        "100.0 + 0.5 * arange(24)",
        stream="r_mt:rnorm",
        hidden_seed=99999,
        noise_scale=2.0,
        withheld_indices=(20, 21, 22, 23),
        plant_id="printed-out-of-range",
        centered=True,
        budget_hint=SearchBudgetHint(allowed_streams=("r_mt:rnorm",), seed_range=(1, 64)),
    )
    assert [v.exponent for v in key.full_target.values] == exponents
    assert key.program_source is not None
    out = run_program(key.program_source)
    assert all(
        matches_target_value(p, v, RoundingRule.HALF_EVEN)
        for p, v in zip(out.values, key.full_target.values)
    )
    # Seed 99999 is outside budget_hint (1..64); solver must honestly abstain
    sub = BaselineSolver().solve(challenge)
    assert sub.claimed_seeded is False
    assert sub.frozen_prediction is not None


# --- End-to-end multi-family benchmark & frozen holdout integrity ------------------------


def test_benchmark_multi_family_recovery_and_zero_false_positives() -> None:
    entropy = random.Random(731)
    report = run_benchmark(
        os_entropy_fn=lambda: entropy.gauss(0, 1),
        seed_window=(1, 256),
        instances_per_family=2,
        include_attempt_progress=True,
    )

    by_family = report.by_family()
    seeded = {
        "plain_normal", "folded_normal", "lognormal", "numpy_normal", "r_uniform",
        "filtered_normal", "sorted_normal", "clipped_integer", "strided_normal",
        "trend_plus_seeded_noise", "correlated_joint_2col",
    }
    controls = {"control_os_random", "control_ar1", "control_repeating"}
    assert set(by_family) == seeded | controls
    for fam in seeded:
        fm = by_family[fam]
        assert fm.is_control is False
        assert fm.recovered_exact == fm.instances
        assert fm.recovery_rate == 1.0
        assert fm.seed_recovered == fm.instances
        assert fm.withheld_total_cells > 0
        assert fm.withheld_exact_cells == fm.withheld_total_cells
        assert fm.withheld_exact_rate == 1.0
        assert fm.mean_bits_saved > 0.0
        assert fm.mean_normalized_mse == 0.0
        assert fm.false_positives == 0

    # Specifically verify trend_plus_seeded_noise recovered all 24 withheld suffix values per instance
    trend_fm = by_family["trend_plus_seeded_noise"]
    assert trend_fm.withheld_total_cells == 48
    assert trend_fm.withheld_exact_cells == 48

    comparison = report.comparison
    assert [(x.plant_id, x.family, x.n_withheld) for x in comparison.instances] == [
        (x.plant_id, x.family, x.n_withheld) for x in report.instances
    ]
    affine = {f.family: f for f in comparison.families}
    # Each affine family includes one dictionary seed and one outside it.
    for fam in seeded:
        expected = 1 if fam in {"plain_normal", "numpy_normal", "r_uniform"} else 0
        assert affine[fam].recovered_exact == expected
        assert affine[fam].seed_recovered == expected
    for fam in controls:
        for fm in (by_family[fam], affine[fam]):
            assert fm.is_control and fm.false_positives == 0
            assert fm.false_positive_rate == 0.0
    assert by_family["control_repeating"].withheld_exact_rate == 1.0

    # Verify serialized summary has no pooled recovery shortcut hiding family rates
    raw = report.to_dict()
    assert raw["schema"] == BENCHMARK_SUMMARY_SCHEMA
    for block, results in ((raw, report.instances), (raw["comparison"], comparison.instances)):
        for row, result in zip(block["instances"], results, strict=True):
            assert result.holdout is not None
            assert row["freeze_digest"] == result.holdout.freeze_digest
    assert len(raw["families"]) == len(seeded | controls)
    assert "attempt_progress" in raw
    ap = raw["attempt_progress"]
    assert ap["schema"] == ATTEMPT_HISTORY_SCHEMA
    assert ap["unresolved_source"]["best_loss"]["normalized_mse"] > 0.0
    assert ap["noisy_plant"]["best_loss"]["normalized_mse"] == 0.0
    assert ap["noisy_plant"]["best_mdl"]["bits_saved"] > 0.0
    assert ap["noisy_plant_holdout"]["overall"]["exact"] == 24
    assert ap["noisy_plant_holdout"]["overall"]["total"] == 24


def test_panel_shares_stream_hints_and_exercises_larger_seeds() -> None:
    panel = build_synthetic_panel(instances_per_family=2, os_entropy_fn=lambda: 0.0)
    hints = {challenge.budget_hint for challenge, _ in panel}
    assert len(hints) == 1
    hint = hints.pop()
    assert set(hint.allowed_streams) == {key.stream for _, key in panel if not key.is_control}
    assert {key.stream for _, key in panel if key.hidden_seed and key.hidden_seed > 256} == {
        "r_mt:rnorm", "r_mt:runif", "numpy_legacy:standard_normal",
    }


def test_tampered_frozen_prediction_is_rejected_during_grading() -> None:
    src_target, fit_program = build_synthetic_seasonal_source(target_id="tamper-src", n=96)
    challenge, key = make_plant_from_fit(
        src_target,
        fit_program,
        stream="r_mt:rnorm",
        hidden_seed=42,
        noise_scale=0.51,
        withheld_indices=tuple(range(72, 96)),
        plant_id="tamper-plant-1",
        centered=True,
        budget_hint=SearchBudgetHint(allowed_streams=("r_mt:rnorm",), seed_range=(1, 64)),
    )
    solver = BaselineSolver()
    sub = solver.solve(challenge)
    assert sub.frozen_prediction is not None
    # Tamper with one frozen prediction after freezing without updating freeze_digest
    bad_preds = list(sub.frozen_prediction.predictions)
    bad_preds[0] += 1.0
    tampered_frozen = replace(sub.frozen_prediction, predictions=tuple(bad_preds))
    tampered_sub = replace(sub, frozen_prediction=tampered_frozen)
    with pytest.raises(FreezeIntegrityError):
        evaluate_submission(challenge, key, tampered_sub)
    # Even a valid freeze must not grade a different post-reveal program.
    with pytest.raises(FreezeIntegrityError):
        evaluate_submission(challenge, key, replace(sub, program_source=None))


def assert_same_artifact(fresh: object, saved: object, path: str = "$") -> None:
    """Compare JSON artifacts exactly, except floats, whose last bits vary with the CPU's libm."""
    assert type(fresh) is type(saved), path
    if isinstance(fresh, dict) and isinstance(saved, dict):
        assert fresh.keys() == saved.keys(), path
        for key, value in fresh.items():
            assert_same_artifact(value, saved[key], f"{path}.{key}")
    elif isinstance(fresh, list) and isinstance(saved, list):
        assert len(fresh) == len(saved), path
        for i, (left, right) in enumerate(zip(fresh, saved)):
            assert_same_artifact(left, right, f"{path}[{i}]")
    elif isinstance(fresh, float):
        assert fresh == pytest.approx(saved, rel=1e-9, abs=1e-9), path
    else:
        assert fresh == saved, path


def test_generated_synthetic_benchmark_artifacts_are_valid() -> None:
    summary_path = ROOT / "benchmarks" / "synthetic" / "summary.json"
    history_path = ROOT / "benchmarks" / "synthetic" / "attempt_history.json"
    showcase_path = ROOT / "benchmarks" / "synthetic" / "fit_to_plant_showcase.json"
    assert summary_path.is_file()
    assert history_path.is_file()
    assert showcase_path.is_file()

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    history = json.loads(history_path.read_text(encoding="utf-8"))
    showcase = json.loads(showcase_path.read_text(encoding="utf-8"))
    assert summary["schema"] == BENCHMARK_SUMMARY_SCHEMA
    assert summary["showcase_file"] == "fit_to_plant_showcase.json"
    assert history["schema"] == ATTEMPT_HISTORY_SCHEMA
    assert showcase["schema"] == FIT_TO_PLANT_SHOWCASE_SCHEMA
    assert len(summary["families"]) == len(summary["comparison"]["families"]) == 14
    assert summary["attempt_progress"] == history
    assert history["noisy_plant_holdout"] == showcase["noisy_plant"]["holdout"]

    by_fam = {f["family"]: f for f in summary["families"]}
    assert by_fam["control_os_random"]["false_positives"] == 0
    assert by_fam["control_repeating"]["false_positives"] == 0
    assert by_fam["trend_plus_seeded_noise"]["withheld_exact_rate"] == 1.0
    assert by_fam["correlated_joint_2col"]["withheld_exact_rate"] == 1.0
    assert history["noisy_plant"]["best_loss"]["normalized_mse"] == 0.0
    assert history["unresolved_source"]["best_loss"]["normalized_mse"] > 0.0

    # Validate fit_to_plant_showcase.json structure and metrics
    assert showcase["withheld_start"] == 72
    assert showcase["withheld_indices"] == list(range(72, 96))
    assert showcase["holdout_comparison"]["unresolved_source"]["exact"] == 0
    assert showcase["holdout_comparison"]["unresolved_source"]["total"] == 24
    assert showcase["holdout_comparison"]["noisy_plant"]["exact"] == 24
    assert showcase["holdout_comparison"]["noisy_plant"]["total"] == 24

    expected_stage_keys = {
        "attempt_index",
        "stage",
        "label",
        "program_source",
        "predicted_values",
        "residuals",
        "exact_visible",
        "exact_withheld",
        "exact_total",
        "rmse",
        "normalized_mse",
        "program_bits",
        "patch_bits",
        "total_bits",
        "baseline_bits",
        "bits_saved",
        "residual_family",
        "residual_bits",
        "two_part_mdl_bits",
        "two_part_bits_saved",
        "replay_kind",
    }
    for series_key, expected_stages in (
        (
            "unresolved_source",
            [
                "constant_mean",
                "linear_trend",
                "trend_plus_1_harmonic",
                "trend_plus_2_harmonics",
            ],
        ),
        (
            "noisy_plant",
            [
                "constant_mean",
                "linear_trend",
                "trend_plus_1_harmonic",
                "trend_plus_2_harmonics",
                "recovered_seeded_noise",
            ],
        ),
    ):
        block = showcase[series_key]
        assert block["indices"] == list(range(96))
        assert len(block["target_values"]) == 96
        assert block["withheld_start"] == 72
        assert block["withheld_indices"] == list(range(72, 96))
        tgt = block["target"]
        assert len(tgt["digest"]) == 64
        assert tgt["version"] == 1
        assert tgt["rounding"] == "half_even"
        assert tgt["precision"] == {"kind": "fixed_decimals", "decimals": 2}
        assert [s["stage"] for s in block["stages"]] == expected_stages
        for attempt, st in zip(history[series_key]["attempts"], block["stages"], strict=True):
            # The two views must describe the same visible-only fits.
            assert attempt["rmse"] == pytest.approx(st["rmse"], abs=1e-6)
            assert attempt["exact_before_patches"] == st["exact_total"]
            assert expected_stage_keys.issubset(st.keys())
            assert len(st["predicted_values"]) == 96
            assert len(st["residuals"]) == 96
            assert st["exact_total"] == st["exact_visible"] + st["exact_withheld"]
            assert st["total_bits"] == st["program_bits"] + st["patch_bits"]
            assert st["bits_saved"] == st["baseline_bits"] - st["total_bits"]
            # Re-executing the recorded DSL reproduces predicted_values
            replayed = run_program(st["program_source"]).values
            assert len(replayed) == 96
            assert max(abs(a - b) for a, b in zip(replayed, st["predicted_values"])) < 1e-3

    # Final stage of noisy_plant achieves lossless exact replay + 24/24 holdout + positive MDL savings
    final_noisy = showcase["noisy_plant"]["stages"][-1]
    assert final_noisy["stage"] == "recovered_seeded_noise"
    assert final_noisy["exact_visible"] == 72
    assert final_noisy["exact_withheld"] == 24
    assert final_noisy["exact_total"] == 96
    assert final_noisy["rmse"] == 0.0
    assert final_noisy["normalized_mse"] == 0.0
    assert final_noisy["patch_bits"] == 0.0
    assert final_noisy["bits_saved"] > 0.0
    assert final_noisy["residual_family"] == "exact"
    assert final_noisy["residual_bits"] == 1.0
    assert final_noisy["two_part_bits_saved"] > 0.0
    assert final_noisy["replay_kind"] == "exact"
    # Residual bits shrink from constant mean to 2-harmonic model, then collapse to 1 bit on seed recovery.
    unres_stages = showcase["unresolved_source"]["stages"]
    assert unres_stages[0]["residual_bits"] > unres_stages[-1]["residual_bits"] + 200.0
    assert showcase["noisy_plant"]["stages"][-2]["residual_bits"] > 500.0
    assert len(showcase["noisy_plant"]["two_part_mdl_frontier"]) == 5

    # Freshly generated showcase matches saved artifact deterministically
    fresh = build_fit_to_plant_showcase()
    assert_same_artifact(fresh, showcase)


def test_empirical_mauna_loa_blind_search_abstains_while_recovering_seeded_twin() -> None:
    from seed42.benchmark import EMPIRICAL_SHOWCASE_SCHEMA, build_empirical_mauna_loa_showcase

    saved = json.loads(Path("benchmarks/empirical/mauna_loa_showcase.json").read_text(encoding="utf-8"))
    fresh = build_empirical_mauna_loa_showcase()
    assert_same_artifact(fresh, saved)
    assert saved["schema"] == EMPIRICAL_SHOWCASE_SCHEMA

    real = saved["real_empirical"]
    twin = saved["seeded_twin"]
    # Blind solver abstains on real Mauna Loa CO2 while natural structure saves >1,000 bits.
    assert real["blind_solver_claimed_seeded"] is False
    assert real["holdout"]["overall"]["exact"] == 0
    assert real["holdout"]["overall"]["total"] == 72
    assert max(s["two_part_bits_saved"] for s in real["stages"]) > 1000.0
    assert real["stages"][-1]["residual_bits"] > 3000.0

    # Exact same blind solver recovers hidden seed 271 on the planted twin + 72/72 frozen holdout.
    assert twin["blind_solver_claimed_seeded"] is True
    assert twin["blind_solver_stream"] == "r_mt:rnorm"
    assert twin["blind_solver_seed"] == 271
    assert twin["holdout"]["overall"]["exact"] == 72
    assert twin["holdout"]["overall"]["total"] == 72
    final_twin = twin["stages"][-1]
    assert final_twin["residual_family"] == "exact"
    assert final_twin["residual_bits"] == 1.0
    assert final_twin["two_part_bits_saved"] > 5000.0
    # Publishing the solver's fit as the generator would also match the printed data.
    original = run_program(twin["generating_program"]).values
    fitted = run_program(final_twin["program_source"]).values
    assert original != fitted
    for series in (original, fitted):
        readings = round_series(series, Precision(PrecisionKind.FIXED_DECIMALS, 2), RoundingRule.HALF_EVEN)
        assert [v.number for v in readings] == twin["target_values"]


@pytest.mark.skipif(shutil.which("Rscript") is None, reason="R required for the reader examples")
@pytest.mark.parametrize(("script", "record", "keys"), [
    ("mauna-loa.R", "empirical/mauna_loa_showcase.json", ("seeded_twin",)),
    ("seasonal.R", "synthetic/fit_to_plant_showcase.json", ("unresolved_source", "noisy_plant")),
])
def test_reader_generators_reproduce_published_observations(
    script: str, record: str, keys: tuple[str, ...],
) -> None:
    archive = json.loads((ROOT / "benchmarks" / record).read_text(encoding="utf-8"), parse_float=Decimal)
    output = subprocess.check_output(["Rscript", "--vanilla", ROOT / "docs/examples" / script], text=True)
    rows = [tuple(map(Decimal, line.split())) for line in output.splitlines()]
    assert rows == list(zip(*(archive[key]["target_values"] for key in keys), strict=True))
    assert all(value.as_tuple().exponent == -2 for row in rows for value in row)


@pytest.mark.skipif(shutil.which("Rscript") is None, reason="R required for the station comparison")
def test_station_refits_agree_with_r_on_the_months_after_each_cutoff() -> None:
    from scripts.front_page import StationCheck
    from seed42.target import load_target

    station = load_target(ROOT / "targets/empirical/mauna-loa-co2-1959-1997.v1.json")
    actual = StationCheck.all_years([v.number for v in station.values])
    output = subprocess.check_output(["Rscript", "--vanilla", ROOT / "docs/examples/station.R"], text=True)
    expected = tuple(StationCheck(*map(int, row)) for row in list(csv.reader(output.splitlines()))[1:])
    assert actual == expected
