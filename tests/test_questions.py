"""Can agents find useful observations without double-counting the evidence?"""

import json
import math
from dataclasses import replace
from pathlib import Path

import pytest

from seed42.attempts import AttemptLog
from seed42.disagreement import (
    ComparisonError,
    Model,
    Question,
    models_from_attempts,
    rank_questions,
)
from seed42.questions import NEW_RECORD, Observation, compare, load_study, parse_study
from seed42.score import score_program
from seed42.target import load_target, parse_target

EXAMPLES = Path(__file__).resolve().parents[1] / "benchmarks" / "synthetic"
TARGET = EXAMPLES / "decisions.target.json"
STUDY = EXAMPLES / "decisions.questions.json"


def test_indistinguishable_pairs_have_informative_followups() -> None:
    target = load_target(TARGET)
    study = load_study(STUDY, target)
    panel = compare(target, study).comparison
    assert panel.weights == pytest.approx((0.5, 0.5))
    prior = {q.name: q for q in panel.questions}
    assert prior[NEW_RECORD].gain_bits == 0
    assert [a.pooled for a in prior[NEW_RECORD].answers] == pytest.approx([0.41, 0.09, 0.09, 0.41])
    assert {q.name for q in panel.questions[:2]} == {"No, Yes", "Yes, No"}
    assert prior["Yes, Yes"].answers[1].probabilities == pytest.approx((73 / 82, 0.82))

    # Independently compute gain as the expected entropy drop, then reveal
    # each possible answer and check the new fit against the forecast.
    for row, record in enumerate(study.records, start=1):
        question = prior[record.name]
        gain = 1.0
        for answer in question.answers:
            obs = Observation(row, answer.outcome)
            updated = compare(target, study, [obs]).comparison
            assert updated.weights == pytest.approx(answer.weights_after)
            assert record.name not in {q.name for q in updated.questions}
            gain += answer.pooled * sum(w * math.log2(w) for w in updated.weights)
            with pytest.raises(ComparisonError):
                compare(target, study, [obs, obs])
        assert question.gain_bits == pytest.approx(gain)

    yes = prior["No, Yes"].answers[1]
    assert yes.probabilities == pytest.approx((0.5, 0.82))
    assert yes.pooled == pytest.approx(0.66)
    assert yes.weights_after == pytest.approx((25 / 66, 41 / 66))


def test_weighted_disagreement_distinguishes_noise_from_information() -> None:
    models = [Model("a", 100, 9000), Model("b", 101, 9000), Model("c", 100, 9001)]
    mix = (0.25, 0.5, 0.25)
    noise = Question("noise", ("a", "b", "c"), {m.name: mix for m in models})
    perfect = Question(
        "signal",
        ("a", "b", "c"),
        {
            "c": (0.0, 0.0, 1.0),
            "a": (1.0, 0.0, 0.0),
            "b": (0.0, 1.0, 0.0),
        },
    )
    result = rank_questions(models, [noise, perfect])
    assert result.weights == (0.5, 0.25, 0.25)
    signal, uninformative = result.questions
    assert signal.gain_bits == pytest.approx(1.5)
    assert [a.pooled for a in signal.answers] == list(result.weights)
    assert uninformative.gain_bits == 0
    assert all(a.weights_after == result.weights for a in uninformative.answers)

    # A previously negligible explanation can be the only surviving one.
    result = rank_questions([*models[:2], Model("c", 100, 12000)], [perfect])
    assert result.questions[0].answers[2].weights_after == (0.0, 0.0, 1.0)


def test_reject_incomparable_forecasts() -> None:
    models = [Model("a", 2, 0), Model("b", 1, 1)]
    for bad in [(0.5,), (0.2, 0.3), (1.1, -0.1), (math.nan, 0.5), (True, False)]:
        with pytest.raises(ComparisonError):
            rank_questions(models, [Question("q", ("x", "y"), {"a": (0.5, 0.5), "b": bad})])
    with pytest.raises(ComparisonError):
        rank_questions(models, [Question("q", ("x", "y"), {"a": (0.5, 0.5)})])


def test_small_real_disagreements_outrank_smaller_ones() -> None:
    models = [Model("a", 24, 1e6), Model("b", 24, 1e6)]
    questions = [
        Question(str(delta), ("x", "y"), {"a": (0.5 + delta, 0.5 - delta), "b": (0.5, 0.5)})
        for delta in (1e-10, 1e-9)
    ]
    first, second = rank_questions(models, questions).questions
    assert first.name == questions[1].name
    assert first.gain_bits / second.gain_bits == pytest.approx(100, rel=1e-5)


def test_reject_substituted_target_and_duplicate_or_invalid_programs() -> None:
    target = load_target(TARGET)
    raw = json.loads(STUDY.read_text())
    other = json.loads(TARGET.read_text())
    del other["digest"]
    other["values"][0] = "1"
    with pytest.raises(ComparisonError):
        parse_study(raw, parse_target(other))
    for source in (
        "[1, 2]",
        "repeat(0, 8)",
        "repeat(-1, 8)",
        raw["programs"][0]["source"].replace("k", "count"),
    ):
        extra = {"name": "other", "source": source}
        with pytest.raises(ComparisonError):
            study = parse_study({**raw, "programs": [*raw["programs"], extra]}, target)
            compare(target, study)

    # The entries are relative masses. Even when the sum overflows a
    # double, a uniform law must still charge two bits for each pair.
    raw["programs"] = [{"name": "uniform", "source": "repeat(1e308, 8)"}]
    uniform = compare(target, parse_study(raw, target)).comparison
    assert uniform.models[0].data_bits == 8


def test_updated_weights_count_repeated_rows_once_and_rule_out_impossible_models() -> None:
    data = json.loads(TARGET.read_text())
    del data["digest"]
    data["shape"] = [3]
    data["values"] = ["0", "1", "1"]
    target = parse_target(data)
    raw = json.loads(STUDY.read_text())
    raw["target"]["digest"] = target.digest
    raw["records"] = [{"name": "low", "values": ["0"]}, {"name": "high", "values": ["1"]}]
    raw["programs"] = [
        {"name": "a", "source": "[1, 1, 2, 0]"},
        {"name": "b", "source": "[1, 1, 0, 2]"},
    ]
    study = parse_study(raw, target)
    report = compare(target, study, [Observation(2, "Yes")])
    assert report.excluded == ("a",)
    assert report.available_rows["high"] == (3,)
    assert report.comparison.models[0].data_bits == pytest.approx(3)
    assert {q.name for q in report.comparison.questions} == {"low", "high", NEW_RECORD}
    assert all(q.gain_bits == 0 for q in report.comparison.questions)
    with pytest.raises(ComparisonError):
        compare(target, study, [Observation(2, "Yes"), Observation(3, "No")])


def test_attempts_vote_once_per_bytecode_using_replayed_scores() -> None:
    target = load_target(TARGET)
    log = AttemptLog(target)
    score = score_program("repeat(0, 8)", target)
    log.append(score)
    log.append(replace(score, mdl=replace(score.mdl, program_bits=0)), program_source="repeat(0, 8)")
    log.append(score, program_source="repeat(0,8) # resubmitted")
    (model,) = models_from_attempts(log)
    assert model.total_bits == score.two_part_mdl_bits
