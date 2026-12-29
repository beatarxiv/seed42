"""The open board: self-grading, binding, and the published files."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from seed42.challenges import (
    BOARD_SCHEMA,
    BoardEntry,
    ChallengeError,
    Rejection,
    Solution,
    best_solutions,
    grade_solution,
    load_board,
    load_solution,
    withheld_digest,
)
from seed42.plant import PlantKey, PlantSpec, SearchBudgetHint, make_plant_from_program
from seed42.seal import CommitmentError, check_reveal, seal_commitment
from seed42.target import Precision, PrecisionKind

ROOT = Path(__file__).resolve().parent.parent
PROGRAM = "100 + 15 * r_rnorm(987654, 40)"


def _write_board(directory: Path, hints: tuple[SearchBudgetHint, ...]) -> list[PlantKey]:
    directory.mkdir()
    rows, keys = [], []
    for i, hint in enumerate(hints):
        spec = PlantSpec(
            plant_id=f"open-test{i}",
            family="hidden",
            total_shape=(40,),
            precision=Precision(PrecisionKind.FIXED_DECIMALS, 2),
            withheld_indices=tuple(range(30, 40)),
            budget_hint=hint,
        )
        challenge, key = make_plant_from_program(spec, PROGRAM, stream="r_mt:rnorm", hidden_seed=987654)
        (directory / f"{key.plant_id}.json").write_text(challenge.to_json(), encoding="utf-8")
        rows.append({
            "plant_id": key.plant_id,
            "challenge_digest": key.challenge_digest,
            "withheld_sha256": withheld_digest(key.challenge_digest, key.withheld_values),
            "key_commitment": seal_commitment(key.to_dict(), "s" * 32)["commitment"],
        })
        keys.append(key)
    manifest = {"schema": BOARD_SCHEMA, "challenges": rows}
    (directory / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return keys


@pytest.fixture
def entry(tmp_path: Path) -> BoardEntry:
    _write_board(tmp_path / "open", (SearchBudgetHint(),))
    return load_board(tmp_path / "open")["open-test0"]


def test_grader_accepts_only_short_programs_that_predict_the_withheld_values(entry: BoardEntry) -> None:
    challenge = entry.challenge
    visible = ", ".join(v.text for v in challenge.visible_target.values)
    everything = ", ".join(f"{x:.2f}" for x in _run(PROGRAM))
    cases = {
        PROGRAM: None,
        "100 + 15 * r_rnorm(987655, 40)": Rejection.VISIBLE_MISMATCH,
        # Indistinguishable at the printed precision, so it is an equally good answer.
        "100.0001 + 15 * r_rnorm(987654, 40)": None,
        # Copying the visible values and guessing the rest must fail.
        f"concat(literal([{visible}]), 100 + 0 * arange(10))": Rejection.WITHHELD_MISMATCH,
        # Knowing every value without a rule for them is not a solution.
        f"literal([{everything}])": Rejection.NOT_SHORTER,
        f"patch({PROGRAM}, {{0: 1.0}})": Rejection.USES_PATCHES,
        "100 + 15 * r_rnorm(987654, 30)": Rejection.WRONG_LENGTH,
        "__import__('os')": Rejection.INVALID_PROGRAM,
    }
    got = {
        source: grade_solution(entry, Solution(challenge.plant_id, challenge.challenge_digest, "t", source)).rejection
        for source in cases
    }
    assert got == cases
    stale = Solution(challenge.plant_id, "0" * 64, "t", PROGRAM)
    assert grade_solution(entry, stale).rejection is Rejection.WRONG_CHALLENGE


def _run(source: str) -> tuple[float, ...]:
    from seed42.program import run_program

    return run_program(source).values


def test_board_rejects_a_hint_that_singles_out_one_challenge(tmp_path: Path) -> None:
    _write_board(tmp_path / "open", (SearchBudgetHint(), SearchBudgetHint(seed_range=(1, 9))))
    with pytest.raises(ChallengeError):
        load_board(tmp_path / "open")


def test_revealed_key_must_match_its_commitment(tmp_path: Path) -> None:
    key = _write_board(tmp_path / "open", (SearchBudgetHint(),))[0]
    public = load_board(tmp_path / "open")[key.plant_id].commitment_record
    record = key.to_dict()
    check_reveal(public, record, "s" * 32)
    with pytest.raises(CommitmentError):
        check_reveal(public, {**record, "is_control": True, "control_kind": "os_random_normal"}, "s" * 32)


def test_grader_rejects_mismatched_2d_shape_and_accepts_flat_or_exact_shape() -> None:
    spec = PlantSpec(
        plant_id="open-shape-2d",
        family="hidden",
        total_shape=(20, 2),
        precision=Precision(PrecisionKind.FIXED_DECIMALS, 2),
        withheld_indices=(36, 37, 38, 39),
    )
    challenge, key = make_plant_from_program(
        spec, "columns(arange(0, 40, 2) / 10, arange(1, 41, 2) / 10)"
    )
    entry = BoardEntry(
        challenge=challenge,
        withheld_sha256=withheld_digest(challenge.challenge_digest, key.withheld_values),
        key_commitment="0" * 64,
    )
    cases = {
        "columns(arange(0, 40, 2) / 10, arange(1, 41, 2) / 10)": None,
        "arange(40) / 10": None,
        "rows(arange(0, 10) / 10, arange(10, 20) / 10, arange(20, 30) / 10, arange(30, 40) / 10)": Rejection.WRONG_SHAPE,
    }
    got = {
        src: grade_solution(entry, Solution(challenge.plant_id, challenge.challenge_digest, "t", src)).rejection
        for src in cases
    }
    assert got == cases


def test_published_board_and_submissions_are_valid() -> None:
    board = load_board()
    assert board
    best_solutions(board, [load_solution(p) for p in sorted((ROOT / "challenges" / "submissions").glob("*.json"))])
