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
from seed42 import confinement
from seed42.challenges import (
    BOARD_SCHEMA,
    DGP_V2_SCHEMA,
    MAX_PROGRAM_V2_BYTES,
    PROGRAM_V2_SCHEMA,
    SOLUTION_SCHEMA,
    SOLUTION_V2_SCHEMA,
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
    parse_solution,
    withheld_digest,
)
from seed42.dgp import DGP, DGPError, MAX_V1_RECORD_BYTES
from seed42.plant import (
    PlantChallenge,
    PlantKey,
    PlantSpec,
    SearchBudgetHint,
    compute_challenge_digest,
    make_plant_from_program,
    make_target,
    round_value,
)
from seed42.program import PROGRAM_SCHEMA, baseline_bits
from seed42.py_runner import RunConfig
from seed42.py_scorer import score_python_program
from seed42.seal import CommitmentError, check_reveal, seal_commitment
from seed42.storage import describe_storage_v2
from seed42.target import Precision, PrecisionKind, RoundingRule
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
    py_program = (
        "import seed42_r\n\n"
        "def generate(n):\n"
        "    return [100 + 15 * x for x in seed42_r.RRng(987654).rnorm(n)]\n"
    )
    draft = DGP(entry.dataset.digest, "Taylor", py_program, (), "An exact visible fit.")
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
    assert shared[visible["id"]]["model_rank"]["count"] == 1 + len(entry.dataset.storage_v2.baselines)
    # A hidden value verified by the grader cannot inflate the savings on visible data.
    sv2 = entry.dataset.storage_v2
    for credit in (checked, visible):
        result = shared[credit["id"]]
        assert result["baseline_bits"] == sv2.best.bits
        assert result["storage"]["direct_bits"] == sv2.direct.bits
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
    draft = DGP(
        entry.dataset.digest,
        "Investigator",
        PROGRAM,
        (),
        "Fitted visible values.",
        program_schema=PROGRAM_SCHEMA,
    )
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


@pytest.fixture
def linux_confined() -> None:
    try:
        confinement.check_available()
    except confinement.ConfinementError as exc:
        pytest.skip(str(exc))


def _make_rrng_board(directory: Path) -> tuple[BoardEntry, PlantKey]:
    directory.mkdir()
    spec = PlantSpec(
        plant_id="open-rrng-v2",
        family="hidden",
        total_shape=(60,),
        precision=Precision(PrecisionKind.FIXED_DECIMALS, 2),
        withheld_indices=(10, 11, 12, 13, 14, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59),
    )
    challenge, key = make_plant_from_program(
        spec,
        "100 + 15 * r_rnorm(987654, 60)",
        stream="r_mt:rnorm",
        hidden_seed=987654,
    )
    (directory / f"{key.plant_id}.json").write_text(challenge.to_json(), encoding="utf-8")
    manifest = {
        "schema": BOARD_SCHEMA,
        "challenges": [
            {
                "plant_id": key.plant_id,
                "challenge_digest": key.challenge_digest,
                "withheld_sha256": withheld_digest(key.challenge_digest, key.withheld_values),
                "key_commitment": seal_commitment(key.to_dict(), "s" * 32)["commitment"],
            }
        ],
    }
    (directory / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return load_board(directory)[key.plant_id], key


def _make_recurrence_entry() -> tuple[BoardEntry, tuple[str, ...]]:
    n = 60
    precision = Precision(PrecisionKind.FIXED_DECIMALS, 2)
    rounding = RoundingRule.HALF_EVEN
    withheld = (8, 9, 10, 11, 12, 30, 31, 32, 33, 34, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59)
    withheld_set = set(withheld)
    visible = tuple(i for i in range(n) if i not in withheld_set)

    series: list[float] = []
    full_values = []
    for t in range(n):
        if t == 0:
            raw = 10.0
        elif t == 1:
            raw = 25.0
        else:
            raw = 1.35 * series[-1] - 0.92 * series[-2] + 5.0
        val = round_value(raw, -2, rounding, fixed_decimals=2)
        full_values.append(val)
        series.append(float(val.decimal))

    visible_values = tuple(full_values[i] for i in visible)
    withheld_values = tuple(full_values[i] for i in withheld)
    visible_target = make_target(
        target_id="open-ar2-seq",
        shape=(len(visible),),
        selection="visible slice of recurrence challenge",
        precision=precision,
        rounding=rounding,
        values=visible_values,
    )
    hint = SearchBudgetHint()
    digest = compute_challenge_digest(
        plant_id="open-ar2-seq",
        visible_target=visible_target,
        total_shape=(n,),
        visible_indices=visible,
        withheld_indices=withheld,
        derived_indices=(),
        grammar_version=PROGRAM_V2_SCHEMA,
        budget_hint=hint,
    )
    challenge = PlantChallenge(
        plant_id="open-ar2-seq",
        visible_target=visible_target,
        total_shape=(n,),
        visible_indices=visible,
        withheld_indices=withheld,
        derived_indices=(),
        grammar_version=PROGRAM_V2_SCHEMA,
        budget_hint=hint,
        challenge_digest=digest,
    )
    entry = BoardEntry(
        challenge=challenge,
        withheld_sha256=withheld_digest(digest, withheld_values),
        key_commitment="0" * 64,
    )
    return entry, tuple(v.text for v in full_values)


def test_v2_solution_schema_validation_and_utf8_size_cap(entry: BoardEntry, tmp_path: Path) -> None:
    c = entry.challenge
    base = {
        "schema": SOLUTION_V2_SCHEMA,
        "program_schema": PROGRAM_V2_SCHEMA,
        "plant_id": c.plant_id,
        "challenge_digest": c.challenge_digest,
        "solver": "Scout (agent)",
        "program": "def generate(n):\n    return [0.0] * n\n",
    }
    parsed = parse_solution(base)
    assert parsed.program_schema == PROGRAM_V2_SCHEMA
    assert parsed.based_on == () and parsed.note == ""

    with_credit = parse_solution({**base, "based_on": ["dgps/prior.json"], "note": "Python replay."})
    assert with_credit.based_on == ("dgps/prior.json",)
    assert with_credit.note == "Python replay."

    # Multi-byte UTF-8 comment exceeding 65,536 bytes even when char count is smaller.
    oversized_utf8 = "def generate(n):\n    return [0.0] * n\n# " + ("é" * (MAX_PROGRAM_V2_BYTES // 2))
    assert len(oversized_utf8) < MAX_PROGRAM_V2_BYTES
    assert len(oversized_utf8.encode("utf-8")) > MAX_PROGRAM_V2_BYTES

    for bad in (
        {**base, "program_schema": PROGRAM_SCHEMA},
        {k: v for k, v in base.items() if k != "program_schema"},
        {**base, "extra": 1},
        {**base, "program": "   \n"},
        {**base, "program": oversized_utf8},
        {**base, "based_on": ["dup", "dup"]},
        {**base, "note": "bad\nnewline"},
    ):
        with pytest.raises(ChallengeError):
            parse_solution(bad)

    with pytest.raises(ChallengeError):
        Solution(c.plant_id, c.challenge_digest, "t", "x", program_schema="seed42-program/99")

    # v2 files may exceed v1's 32 KiB record cap up to 65,536-byte programs, while v1 files stay capped.
    large_v2_src = "def generate(n):\n    return [0.0] * n\n# " + ("a" * 40_000)
    v2_path = tmp_path / "large-v2.json"
    v2_path.write_text(json.dumps({**base, "program": large_v2_src}), encoding="utf-8")
    assert v2_path.stat().st_size > MAX_V1_RECORD_BYTES
    loaded_v2 = load_solution(v2_path)
    assert loaded_v2.program_schema == PROGRAM_V2_SCHEMA

    v1_path = tmp_path / "large-v1.json"
    v1_path.write_text(
        json.dumps({
            "schema": SOLUTION_SCHEMA,
            "plant_id": c.plant_id,
            "challenge_digest": c.challenge_digest,
            "solver": "Scout",
            "program": "0 + " * (MAX_V1_RECORD_BYTES // 4) + "arange(40)",
        }),
        encoding="utf-8",
    )
    with pytest.raises(ChallengeError):
        load_solution(v1_path)


@pytest.mark.usefixtures("linux_confined")
def test_v2_batch_rrng_solution_and_mixed_v1_v2_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    board_dir = tmp_path / "open"
    entry, key = _make_rrng_board(board_dir)
    c = entry.challenge
    py_source = (
        "import seed42_r\n\n"
        "def generate(n):\n"
        "    return [100 + 15 * x for x in seed42_r.RRng(987654).rnorm(n)]\n"
    )
    expected_score = score_python_program(py_source)
    expected_baseline = describe_storage_v2(
        tuple(v.text for v in key.full_target.values),
        shape=c.total_shape,
    ).best.bits

    submissions = tmp_path / "subs"
    submissions.mkdir()
    v2_sol_file = submissions / "v2-rrng.json"
    v2_sol_file.write_text(
        json.dumps({
            "schema": SOLUTION_V2_SCHEMA,
            "program_schema": PROGRAM_V2_SCHEMA,
            "plant_id": c.plant_id,
            "challenge_digest": c.challenge_digest,
            "solver": "Python Solver",
            "program": py_source,
        }),
        encoding="utf-8",
    )
    v2_dgp_file = submissions / "v2-draft.json"
    v2_dgp_file.write_text(
        json.dumps({
            "schema": DGP_V2_SCHEMA,
            "program_schema": PROGRAM_V2_SCHEMA,
            "dataset": c.challenge_digest,
            "author": "Draft Author",
            "program": py_source,
            "based_on": [],
            "note": "Exact R Mersenne-Twister replay in Python.",
        }),
        encoding="utf-8",
    )
    v1_sol_file = submissions / "v1-dsl.json"
    v1_sol_file.write_text(
        json.dumps({
            "schema": SOLUTION_SCHEMA,
            "plant_id": c.plant_id,
            "challenge_digest": c.challenge_digest,
            "solver": "DSL Solver",
            "program": "100 + 15 * r_rnorm(987654, 60)",
        }),
        encoding="utf-8",
    )

    board = load_board(board_dir)
    loaded = load_solution(v2_sol_file, board=board)
    verdict = grade_solution(entry, loaded)
    assert verdict.solved is True
    assert verdict.rejection is None
    assert verdict.program_schema == PROGRAM_V2_SCHEMA
    assert verdict.mode == "batch"
    assert verdict.visible_exact == c.n_visible == verdict.visible_total
    assert verdict.withheld_match is True
    assert verdict.program_bits == expected_score.program_bits
    assert verdict.speed_bits == 0
    assert verdict.work_units is not None and verdict.work_units > 0
    assert verdict.bits_saved == expected_baseline - expected_score.program_bits
    assert verdict.bits_saved > 0

    # CLI grades mixed v1 + v2 solution files and v2 DGP drafts together seamlessly.
    assert main(["--board", str(board_dir), "--json", str(submissions)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert (report["accepted_files"], report["solved"], report["withheld_checks"]) == (3, 1, 3)
    by_name = {Path(f["path"]).name: f["verdict"] for f in report["files"]}
    assert by_name["v2-rrng.json"]["program_schema"] == PROGRAM_V2_SCHEMA
    assert by_name["v2-rrng.json"]["speed_bits"] == 0
    assert by_name["v2-rrng.json"]["mode"] == "batch"
    assert by_name["v2-draft.json"]["program_schema"] == PROGRAM_V2_SCHEMA
    assert by_name["v1-dsl.json"]["program_schema"] == PROGRAM_SCHEMA
    assert by_name["v1-dsl.json"]["speed_bits"] is None

    # Real published board challenge `open-3b4649fd` is also solved cleanly via `seed42_r.RRng`.
    real_entry = load_board()["open-3b4649fd"]
    real_py = (
        "import seed42_r\n\n"
        "def generate(n):\n"
        "    rng = seed42_r.RRng(23212383, skip_words=7)\n"
        "    return sorted(98 + 22.8 * x for x in rng.rnorm(n))\n"
    )
    real_verdict = grade_solution(
        real_entry,
        Solution(
            real_entry.challenge.plant_id,
            real_entry.challenge.challenge_digest,
            "Python Solver",
            real_py,
            program_schema=PROGRAM_V2_SCHEMA,
        ),
    )
    assert real_verdict.solved is True
    assert real_verdict.withheld_match is True
    assert real_verdict.speed_bits == 0
    assert real_verdict.mode == "batch"


@pytest.mark.usefixtures("linux_confined")
def test_v2_sequential_open_loop_recurrence_solves_across_withheld_gaps_without_leakage() -> None:
    entry, full_texts = _make_recurrence_entry()
    c = entry.challenge
    expected_baseline = describe_storage_v2(full_texts, shape=c.total_shape).best.bits

    seq_one_arg = (
        "def predict(earlier):\n"
        "    if not earlier:\n"
        "        return 10.0\n"
        "    if len(earlier) == 1:\n"
        "        return 25.0\n"
        "    return 1.35 * earlier[-1] - 0.92 * earlier[-2] + 5.0\n"
    )
    sol_one = Solution(
        c.plant_id,
        c.challenge_digest,
        "Seq Solver",
        seq_one_arg,
        program_schema=PROGRAM_V2_SCHEMA,
    )
    v1 = grade_solution(entry, sol_one)
    assert v1.solved is True
    assert v1.mode == "sequential"
    assert v1.program_schema == PROGRAM_V2_SCHEMA
    assert v1.visible_exact == c.n_visible
    assert v1.withheld_match is True
    assert v1.speed_bits == 0
    assert v1.work_units is not None and v1.work_units > 0
    assert v1.program_bits == score_python_program(seq_one_arg).program_bits
    assert v1.bits_saved == expected_baseline - v1.program_bits
    assert v1.bits_saved > 0

    # Zero-leakage proof: even if a caller passes open_loop=False, grade_solution forces
    # open_loop=True with observed_values=None so `any(observed)` is strictly False.
    seq_two_arg = (
        "def predict(earlier, observed):\n"
        "    if any(observed):\n"
        "        return -99999.0\n"
        "    if not earlier:\n"
        "        return 10.0\n"
        "    if len(earlier) == 1:\n"
        "        return 25.0\n"
        "    return 1.35 * earlier[-1] - 0.92 * earlier[-2] + 5.0\n"
    )
    sol_two = Solution(
        c.plant_id,
        c.challenge_digest,
        "Seq Solver",
        seq_two_arg,
        program_schema=PROGRAM_V2_SCHEMA,
    )
    v2 = grade_solution(entry, sol_two, run_config=RunConfig(open_loop=False))
    assert v2.solved is True
    assert v2.mode == "sequential"
    assert v2.withheld_match is True
    assert v2.speed_bits == 0


@pytest.mark.usefixtures("linux_confined")
def test_v2_rejects_disallowed_imports_wrong_withheld_memorization_and_caps(tmp_path: Path) -> None:
    entry, key = _make_rrng_board(tmp_path / "open")
    c = entry.challenge
    full_floats = [float(v.decimal) for v in key.full_target.values]
    wrong_withheld_vals = list(full_floats)
    for idx in c.withheld_indices:
        wrong_withheld_vals[idx] = 0.0

    def sol(src: str) -> Solution:
        return Solution(c.plant_id, c.challenge_digest, "Tester", src, program_schema=PROGRAM_V2_SCHEMA)

    cases: list[tuple[str, RunConfig | None, Rejection, bool | None]] = [
        (
            "import os\ndef generate(n):\n    return [0.0] * n\n",
            None,
            Rejection.DISALLOWED_IMPORT,
            None,
        ),
        (
            "import zlib\ndef generate(n):\n    return [0.0] * n\n",
            None,
            Rejection.DISALLOWED_IMPORT,
            None,
        ),
        (
            "def generate(n):\n    return [0.0] * (n - 1)\n",
            None,
            Rejection.INVALID_PROGRAM,
            None,
        ),
        (
            "def generate(n):\n    return [100.0] * n\n",
            None,
            Rejection.VISIBLE_MISMATCH,
            None,
        ),
        (
            f"def generate(n):\n    return {wrong_withheld_vals!r}[:n]\n",
            None,
            Rejection.WITHHELD_MISMATCH,
            False,
        ),
        (
            f"def generate(n):\n    return {full_floats!r}[:n]\n",
            None,
            Rejection.NOT_SHORTER,
            True,
        ),
        (
            "import seed42_r\ndef generate(n):\n    return seed42_r.RRng(42, skip_words=10_000_000).runif(n)\n",
            RunConfig(work_limit=10_000),
            Rejection.WORK_LIMIT,
            None,
        ),
        (
            "def generate(n):\n    x = 0\n    for i in range(50_000_000):\n        x ^= i\n    return [float(x)] * n\n",
            RunConfig(work_limit=10**9, cpu_limit_s=0.15),
            Rejection.TIMEOUT,
            None,
        ),
    ]
    for src, cfg, expected_rejection, expected_withheld in cases:
        verdict = grade_solution(entry, sol(src), run_config=cfg)
        assert verdict.solved is False
        assert verdict.rejection is expected_rejection
        assert verdict.withheld_match is expected_withheld
        assert verdict.program_schema == PROGRAM_V2_SCHEMA

    # Speed penalty counts against the baseline: burning work above W_0 * n can make an exact
    # short program lose on `program_bits + speed_bits` -> Rejection.NOT_SHORTER.
    slow_exact = (
        "import seed42_r\n\n"
        "def generate(n):\n"
        "    t = 0\n"
        "    for i in range(200_000):\n"
        "        t += i\n"
        "    return [100 + 15 * x + (t * 0) for x in seed42_r.RRng(987654).rnorm(n)]\n"
    )
    slow_verdict = grade_solution(
        entry,
        sol(slow_exact),
        run_config=RunConfig(w0_per_obs=1, alpha=50.0, work_limit=2_000_000),
    )
    assert slow_verdict.rejection is Rejection.NOT_SHORTER
    assert slow_verdict.withheld_match is True
    assert slow_verdict.speed_bits is not None and slow_verdict.speed_bits > 0
    assert slow_verdict.bits_saved is not None and slow_verdict.bits_saved <= 0
