"""The open board: self-grading, binding, and the published files."""

from __future__ import annotations

import json
import shutil
import subprocess
from datetime import date
from pathlib import Path

import pytest

from scripts.activity import recent_work, updates
from scripts.credits import Attribution, Kind, Status, publish_credits
from scripts.publish_datasets import collect_pages
from scripts.results import results, write_index
from scripts.standings import standings
from seed42.challenges import (
    BOARD_SCHEMA,
    BoardEntry,
    ChallengeError,
    Rejection,
    Solution,
    best_solutions,
    grade_files,
    grade_solution,
    load_board,
    load_solution,
    main,
    withheld_digest,
)
from seed42.dgp import DGP, DGPError
from seed42.plant import PlantKey, PlantSpec, SearchBudgetHint, make_plant_from_program
from seed42.program import baseline_bits
from seed42.seal import CommitmentError, check_reveal, seal_commitment
from seed42.target import Precision, PrecisionKind
from seed42.witness import parse_value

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
    for source, expected in cases.items():
        result = grade_solution(entry, Solution(challenge.plant_id, challenge.challenge_digest, "t", source))
        assert result.rejection is expected
        if expected is Rejection.WITHHELD_MISMATCH:
            assert result.withheld_match is False
        elif expected in (None, Rejection.NOT_SHORTER):
            assert result.withheld_match is True
        else:
            assert result.withheld_match is None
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
    paths = sorted((ROOT / "challenges" / "submissions").glob("*.json"))
    best_solutions(board, [load_solution(p, board=board) for p in paths])


@pytest.mark.skipif(shutil.which("Rscript") is None, reason="R required for the reader example")
def test_reader_replay_matches_the_public_challenge_and_both_gaps() -> None:
    entry = load_board()["open-3b4649fd"]
    challenge = entry.challenge
    output = subprocess.check_output(["Rscript", "--vanilla", ROOT / "docs/examples/one-line.R"], text=True)
    target = challenge.visible_target
    values = [parse_value(line, target.precision.decimals) for line in output.splitlines()]
    assert len(values) == challenge.total_length
    assert tuple(values[i] for i in challenge.visible_indices) == target.values
    hidden = [values[i] for i in challenge.withheld_indices]
    assert withheld_digest(challenge.challenge_digest, hidden) == entry.withheld_sha256


def test_credits_distinguish_the_check_from_the_program_and_the_byline(entry: BoardEntry, tmp_path: Path) -> None:
    board = {entry.challenge.plant_id: entry}
    draft = DGP(entry.dataset.digest, "Taylor", PROGRAM, (), "An exact visible fit.")
    records = tmp_path / "dgps"
    records.mkdir()
    (records / "fit.json").write_text(json.dumps(draft.record()))
    path = tmp_path / "checked.json"
    path.write_text(json.dumps(draft.record()))
    solution = load_solution(path, board=board)
    best_solutions(board, [solution])
    pages = collect_pages([], [], board, [(path, solution)], None, records=records,
                          empirical_dir=tmp_path / "empirical")
    claims = tmp_path / "handles.json"
    publication = {"date": "2026-12-29", "agent": "Checker", "pr": 7, "model": "Model A",
                   "records": {"challenges/submissions/checked.json": None}}
    account = {"handles": {"dgps/fit.json": "contributor"}, "github_user_ids": {"contributor": 789},
               "publications": [publication]}
    claims.write_text(json.dumps(account))
    bylines = publish_credits(tmp_path, pages, claims=claims)
    feed = tmp_path / "credits.json"
    first = feed.read_bytes()
    checked, visible = json.loads(first)["contributions"]
    assert (checked["kind"], checked["status"]) == (Kind.SOLUTION, Status.VERIFIED)
    assert (visible["kind"], visible["status"]) == (Kind.PROGRAM, Status.SCORED)
    assert checked["id"] != visible["id"] and checked["result_id"] == visible["result_id"]
    assert checked["display_name"] == visible["display_name"] == "Taylor"
    assert checked["attribution"] == Attribution.CLAIMED
    assert "handle" not in checked and "github_user_id" not in checked
    assert visible["attribution"] == Attribution.AUTHENTICATED
    assert (visible["handle"], visible["github_user_id"]) == ("contributor", 789)
    # Matching names and even matching programs must not transfer an account or an agent.
    newest, other = updates(pages, bylines)
    assert newest.work.day == date(2026, 12, 29) and newest.work.pr == 7
    assert (newest.work.agent, newest.work.author.handle) == ("Checker", None)
    assert (other.work.agent, other.work.author.handle) == (None, "contributor")
    assert checked["model"] == "Model A" and "model" not in visible
    publish_credits(tmp_path, list(reversed(pages)), claims=claims)
    assert feed.read_bytes() == first

    # A preferred name or alias on the hub is visible only on the reviewed credit.
    names = tmp_path / "profiles.json"
    # Single-line aliases can use join controls, including Persian names and emoji.
    aliases = ("Tay", "علی\u200cرضا", "Tay 🧑\u200d🔬")
    people = [{"handle": "Contributor", "display_name": "A.\u00a0Taylor", "aliases": aliases}]
    names.write_text(json.dumps({"schema_version": 1, "count": len(people), "profiles": people}))
    linked = publish_credits(tmp_path, pages, claims=claims, names=names)
    assert feed.read_bytes() == first
    assert linked[visible["id"]].link == bylines[visible["id"]].link
    records = results(pages, linked)
    assert records[visible["id"]].metadata()["author"]["alternateName"] == aliases
    assert "author" not in records[checked["id"]].metadata()
    write_index(tmp_path, records)
    shared = {r["credit_id"]: r for r in json.loads((tmp_path / "results.json").read_text())["results"]}
    assert shared[visible["id"]]["name"] == "A.\u00a0Taylor" and shared[checked["id"]]["name"] == "Taylor"
    assert "profile_url" not in shared[checked["id"]]
    assert "model_rank" not in shared[checked["id"]]
    assert shared[visible["id"]]["model_rank"]["count"] == 1
    # A hidden value verified by the grader cannot inflate the savings on visible data.
    direct = baseline_bits(entry.dataset.target)
    for credit in (checked, visible):
        result = shared[credit["id"]]
        assert result["baseline_bits"] == direct
        assert result["storage"]["direct_bits"] == direct
        assert result["bits_saved_vs_default"] == result["storage"]["default_bits"] - result["total_bits"]
    assert sorted((r.solved, r.programs) for r in standings(records)) == [(0, 1), (1, 0)]

    # A retraction follows the result even when a different byline supplied the proof.
    claims.write_text(json.dumps({**account, "withdrawn": {checked["result_id"]: "Wrong source."}}))
    withdrawn_bylines = publish_credits(tmp_path, pages, claims=claims)
    assert not recent_work(updates(pages, withdrawn_bylines))
    retracted = results(pages, withdrawn_bylines)
    assert not standings(retracted)
    assert all(r.record()["status"] == Status.WITHDRAWN and "program_url" not in r.record()
               for r in retracted.values())
    withdrawn = json.loads(feed.read_text())["contributions"]
    assert {row["id"] for row in withdrawn} == {checked["id"], visible["id"]}
    assert all(row["status"] == Status.WITHDRAWN for row in withdrawn)
    for content in ('{"handles":{"dgps/fit.json":"a","dgps/fit.json":"b"}}',
                    '{"handles":{"dgps/absent.json":"a"}}', '{"handles":{"dgps/fit.json":"../b"}}',
                    '{"handles":{"dgps/fit.json":"Taylor"}}', '{"withdrawn":{"missing":"Error"}}',
                    json.dumps({"publications": [publication, publication]}),
                    json.dumps({"publications": [{**publication, "pr": True}]}),
                    '{"handles":{"dgps/fit.json":"person"},"github_user_ids":{"person":true}}'):
        claims.write_text(content)
        with pytest.raises(DGPError):
            publish_credits(tmp_path, pages, claims=claims)


def test_batch_grades_the_same_draft_and_counts_only_the_shortest_success(
    entry: BoardEntry, tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    folder = tmp_path / "entries"
    folder.mkdir()
    assert not grade_files(load_board(tmp_path / "open"), [folder]).ok
    draft = DGP(entry.dataset.digest, "Investigator", PROGRAM, (), "Fitted visible values.")
    (folder / "fit.json").write_text(json.dumps(draft.record()))
    legacy = {"schema": "seed42-challenge-solution/1", "plant_id": entry.challenge.plant_id,
              "challenge_digest": draft.dataset, "solver": "Another", "program": f"0 + ({PROGRAM})"}
    (folder / "another.json").write_text(json.dumps(legacy))
    board = load_board(tmp_path / "open")
    choice = load_solution(folder / "fit.json", board=board)
    assert choice.note == draft.note
    verdict = grade_solution(entry, choice)
    args = ["--board", str(tmp_path / "open"), "--json", str(folder)]
    assert main(args) == 0
    report = json.loads(capsys.readouterr().out)
    assert (report["accepted_files"], report["solved"]) == (2, 1)
    assert (report["visible_matched"], report["withheld_matched"]) == (30, 10)
    assert (report["program_bits"], report["bits_saved"]) == (verdict.program_bits, verdict.bits_saved)

    (folder / "stale.json").write_text(json.dumps({**draft.record(), "dataset": "0" * 64}))
    (folder / "partial.json").write_text(json.dumps({**draft.record(), "program": "arange(40)"}))
    wrong_tail = f"concat(({PROGRAM})[:30], arange(10))"
    (folder / "miss.json").write_text(json.dumps({**draft.record(), "program": wrong_tail}))
    assert main(args) == 1
    report = json.loads(capsys.readouterr().out)
    assert (report["withheld_checks"], report["accepted_files"], report["solved"]) == (3, 2, 1)
    checks = {Path(f["path"]).name: f for f in report["files"]}
    assert checks["stale.json"]["verdict"] is None
    assert checks["miss.json"]["verdict"]["withheld_match"] is False
    assert Rejection(checks["partial.json"]["verdict"]["rejection"]) is Rejection.VISIBLE_MISMATCH
