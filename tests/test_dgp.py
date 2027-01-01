"""Public program contributions, including the download used outside a checkout."""

from __future__ import annotations

import json
import subprocess
import sys
from html.parser import HTMLParser
from pathlib import Path
from zipfile import ZipFile

import pytest

from scripts.activity import updates
from scripts.build_site import (
    EMPIRICAL_SHOWCASE_PATH, evaluate_certificates, load_empirical_data, load_synthetic_targets, render_challenges_section,
)
from scripts.credits import DatasetRole, Kind, Status, publish_credits
from scripts.dataset_pages import render_datasets
from scripts.profiles import SNAPSHOT
from scripts.publish_datasets import Page, challenge_page, collect_pages, export_datasets
from scripts.models import model_boards
from scripts.results import ModelRank, result_page, results, write_index
from scripts.standings import standings
from scripts.submissions import submissions
from seed42.archive import Coding
from seed42.certificate import load_certificate
from seed42.challenges import (
    SUBMISSIONS_DIR, BoardEntry, Rejection, best_solutions, grade_solution, load_board, load_solution, withheld_digest,
)
from seed42.dgp import (
    CATALOG_SCHEMA, DGP, MAX_RECORD_BYTES, NOTE_CHECK_SCHEMA, WITHHELD_CHECK_SCHEMA,
    Dataset, DGPError, Note, NoteErrorKind, load_dgp, load_note, main as dgp_main, parse_dgp, score_dgp,
)
from seed42.plant import PlantSpec, make_plant_from_program
from seed42.program import parse_program
from seed42.score import ResidualFamily
from seed42.target import Precision, PrecisionKind, TargetError, TargetStore, load_target
from seed42.verify import verify_certificate

ROOT = Path(__file__).resolve().parents[1]


def test_download_scores_visible_cells_in_place_and_charges_the_entire_program(tmp_path: Path) -> None:
    spec = PlantSpec("test-table", "hidden", (4, 2), Precision(PrecisionKind.FIXED_DECIMALS, 2),
                     withheld_indices=(2, 5))
    challenge, _ = make_plant_from_program(spec, "arange(8)")
    page = challenge_page(BoardEntry(challenge, "0" * 64, "1" * 64))
    export_datasets(tmp_path, [page])
    directory = tmp_path / "datasets" / page.slug
    observations = json.loads((directory / "observations.json").read_text())
    assert observations["values"] == ["0.00", "1.00", None, "3.00", "4.00", None, "6.00", "7.00"]
    sample, = json.loads((tmp_path / "datasets.json").read_text())["datasets"]
    assert Dataset.from_observations(sample).observations() == page.data.observations() == observations
    assert (tmp_path / sample["join"]).parent == directory
    draft = json.loads((directory / "draft.json").read_text())
    source = "patch(arange(8), {2: 99, 4: 3.90})"
    draft.update(program=source, author="Test", note="Offset at one visible cell.")
    path = tmp_path / "result.json"
    path.write_text(json.dumps(draft))
    cmd = [sys.executable, "-I", "score.pyz", path.name, "--residuals"]
    report = json.loads(subprocess.check_output(cmd, cwd=tmp_path))
    assert report["dataset"] == challenge.challenge_digest
    history = json.loads((directory / "history.json").read_text())
    assert (history["title"], history["scorer_sha256"]) == (sample["title"], report["scorer_sha256"])
    assert report["storage"] == sample["storage"] == history["storage"] == page.data.storage.report()
    score = score_dgp(page.data, source)
    assert score == score_dgp(page.data, load_dgp(path)) == score_dgp(page.data, parse_program(source))
    assert (score.total_bits, list(score.residual_steps)) == (report["total_bits"], report["residual_steps"])
    assert (report["visible"], report["exact"]) == (6, 5)
    assert report["residual_steps"] == [0, 0, None, 0, 10, None, 0, 0]
    assert report["exact_before_patches"] == 6
    assert report["program_bits"] == parse_program(source).bit_length
    assert report["inline_patch_bits"] == parse_program(source).inline_patch_bits > 0
    assert report["total_bits"] == report["program_bits"] + report["residual_bits"]
    # Recover the printed strings from only the file. The blind positions must stay blank,
    # even when the program guessed one of them correctly and explicitly patched the other.
    saved = tmp_path / "trial.s42"
    result = json.loads(subprocess.check_output([*cmd, "--pack", saved.name], cwd=tmp_path))
    assert saved.read_bytes() == score.archive.data
    assert result["total_bits"] == result["reconstruction"]["bits"] == 8 * (saved.stat().st_size - 1)
    assert result["family"] == Coding.RICE and result["legacy"]["family"] != Coding.EXACT
    reader = tmp_path / "reader.pyz"
    with ZipFile(tmp_path / "score.pyz") as full, ZipFile(reader, "w") as bare:
        for name in full.namelist():
            if not name.startswith("datasets/"):
                bare.writestr(name, full.read(name))
    recovered = subprocess.check_output([sys.executable, "-I", reader, "--unpack", saved.name], cwd=tmp_path)
    assert json.loads(recovered)["values"] == observations["values"]
    # Same directory prefix, different pin. A short output also cannot claim to predict a full array.
    for update in (
        {"dataset": page.slug + "f" * 48},
        {"program": "arange(6)"},
        {"program": "rows(arange(4), arange(4, 8))"},
    ):
        path.write_text(json.dumps({**draft, **update}))
        assert subprocess.run(cmd, cwd=tmp_path, capture_output=True, check=False).returncode != 0

    # A different guess in a hidden cell cannot be used as a tiebreaker.
    for index in (2, 5, 6):
        guess = DGP(page.data.digest, "Trial", f"patch(arange(8), {{{index}: 99}})", (), "One correction.")
        page.add(f"trial-{index}", guess)
    export_datasets(tmp_path, [page])
    programs = json.loads((directory / "history.json").read_text())["programs"]
    assert {row["id"]: row["rank"] for row in programs} == {"trial-2": 1, "trial-5": 1, "trial-6": 3}
    assert [row["score"]["exact"] for row in programs] == [6, 6, 5]

    # Two differently sized errors need the same number of bytes. The old probability
    # estimate would break the tie, as would a ranking that used the number of bits before padding.
    for size in (2, 4):
        page.add(f"miss-{size}", DGP(page.data.digest, "Test", f"patch(arange(8), {{0: 0.0{size}}})", (), "Miss."))
    export_datasets(tmp_path, [page])
    records = json.loads((directory / "history.json").read_text())["programs"]
    left, right = (row for row in records if row["id"].startswith("miss-"))
    assert left["score"]["legacy"]["total_bits"] != right["score"]["legacy"]["total_bits"]
    assert left["score"]["total_bits"] == right["score"]["total_bits"]
    assert left["rank"] == right["rank"]
    for row in records:
        cost = row["score"]
        file = directory / row["archive"]
        extras = cost["reconstruction"]
        assert 8 * (file.stat().st_size - extras["mask_bytes"]) == cost["total_bits"]
        assert sum(extras[k] for k in ("settings_bits", "spelling_bits", "correction_bits", "padding_bits")) == cost["residual_bits"]


def test_leaderboards_count_shared_leads_and_followups_once_per_person(tmp_path: Path) -> None:
    spec = PlantSpec("test-table", "hidden", (4, 2), Precision(PrecisionKind.FIXED_DECIMALS, 2),
                     withheld_indices=(2, 5))
    challenge, _ = make_plant_from_program(spec, "arange(8)")
    page = challenge_page(BoardEntry(challenge, "0" * 64, "1" * 64))
    claims = tmp_path / "review.json"
    first, second, third = ("dgps/first.json", "dgps/second.json", "dgps/third.json")
    for ref, index, author in ((first, 2, "Jo"), (second, 5, "J. Lee"), (third, 6, "Alex")):
        page.add(ref, DGP(page.data.digest, author, f"patch(arange(8), {{{index}: 99}})", (), "One change."))
    followup = "notes/check.json"
    page.notes[followup] = Note(page.data.digest, "Alex", (first, second), "Both match the same values.")
    claims.write_text(json.dumps({"handles": {first: "jo", second: "jo"}}))
    bylines = publish_credits(tmp_path, [page], claims=claims)
    work = results([page], bylines)
    # Show the rounded program after its patches, keeping withheld cells private.
    write_index(tmp_path, work)
    published = json.loads((tmp_path / "results.json").read_text())["results"]
    items = {item["credit_id"]: item for item in published}
    old = tmp_path / Path(items[first]["corrections_url"]).name
    assert old.is_file()
    download = json.loads((tmp_path / Path(items[third]["corrections_url"]).name).read_text())
    assert download["program_url"] == items[third]["program_url"]
    assert download["dataset"] == page.data.digest
    assert download["shape"] == list(page.data.shape)
    rows = download["rows"]
    assert [r and r["reported"] for r in rows] == page.data.observations()["values"]
    assert (rows[6]["model"], rows[6]["correction"]) == ("99.00", "-93.00")
    board, = model_boards(work)
    assert [m.rank.position for m in board.models] == [1, 1, 3]
    assert work[first].model_rank == work[second].model_rank == ModelRank(1, 3, True, 0)
    assert work[third].model_rank and work[third].model_rank.bits_behind > 0
    assert work[followup].model_rank is None
    assert work[first].cited_by == work[second].cited_by == (followup,)
    assert sorted((s.leading, s.programs, s.notes, s.cited_by) for s in standings(work)) == [
        (0, 1, 1, 0), (1, 2, 0, 1)]
    first_id = bylines[first].credit.result_id
    assert first_id is not None
    # A shared submission can include more than one author, surviving records,
    # and a later correction. Only active, reviewed credits belong to its page.
    claims.write_text(json.dumps({
        "withdrawn": {followup: "Incorrect comparison.", first_id: "Bad fit."},
        "publications": [{"date": "2026-12-30", "pr": 3, "records": dict.fromkeys((first, second, third))}],
    }))
    remaining = results([page], publish_credits(tmp_path, [page], claims=claims))
    write_index(tmp_path, remaining)
    assert not old.exists()
    assert remaining[first].model_rank is None
    assert remaining[second].model_rank == ModelRank(1, 2, False, 0)
    assert remaining[third].model_rank and remaining[third].model_rank.position == 2
    assert all(not s.cited_by and not s.notes for s in standings(remaining))
    shared, = submissions(remaining)
    assert shared.number == 3
    assert {r.row.credit.id for r in shared.credits} == {second, third}


def test_local_target_binds_the_draft_before_any_publication(tmp_path: Path) -> None:
    export_datasets(tmp_path, [])
    raw = json.loads((ROOT / "targets/empirical/mauna-loa-co2-1959-1997.v1.json").read_text())
    raw.pop("digest")
    raw.update(id="trial", shape=[4], selection="all", values=["100.01", "100.00", "99.98", "100.02"],
               source={"kind": "published", "citation": "Local experiment", "locator": "Table A"})
    target = tmp_path / "local.json"
    target.write_text(json.dumps(raw))
    cli = [sys.executable, "-I", "score.pyz", "--target", target.name]
    inspection = json.loads(subprocess.check_output(cli, cwd=tmp_path))
    draft = inspection["draft"]
    assert draft["dataset"] == load_target(target).digest
    draft.update(author="Scout", program="repeat([100], 4)", note="One fixed weight.")
    path = tmp_path / "trial.json"
    path.write_text(json.dumps(draft))
    scored = json.loads(subprocess.check_output([*cli, path.name, "--residuals"], cwd=tmp_path))
    assert scored["residual_steps"] == [1, 0, -2, 2]
    assert scored["storage"] == inspection["storage"]
    assert scored["dataset"] == inspection["dataset"] == draft["dataset"]
    assert not list((tmp_path / "datasets").iterdir())

    # A changed digit must prevent writing a reconstruction for the old draft.
    raw["values"][0] = "100.02"
    target.write_text(json.dumps(raw))
    saved = tmp_path / "stale.s42"
    assert subprocess.run([*cli, path.name, "--pack", saved.name], cwd=tmp_path, capture_output=True).returncode
    assert not saved.exists()


def test_empirical_publication_keeps_attribution_off_the_fresh_path(tmp_path: Path) -> None:
    empirical = tmp_path / "empirical"
    empirical.mkdir()
    fixture = ROOT / "targets/empirical/mauna-loa-co2-1959-1997.v1.json"
    raw = json.loads(fixture.read_text())
    raw.update(id="trial", shape=[3], values=["0.50"] * 3, selection="all")
    raw.pop("digest")
    raw["source"] = {"kind": "published", "citation": "Trial series", "locator": "Supplement 1"}
    private = empirical / "unreleased.json"
    private.write_text(json.dumps(raw))
    pin = load_target(private).digest

    def collect() -> list[Page]:
        return collect_pages([], [], {}, [], None, records=tmp_path / "dgps", empirical_dir=empirical)

    assert pin not in {p.data.digest for p in collect()}
    public = empirical / "approved.v1.json"
    raw["source"].update(public=True, found_by="Scout", curated_by="Curator", hypothesis="Constant signal")
    raw["unrelated"] = "Excluded notes"
    public.write_text(json.dumps(raw))
    site = tmp_path / "site"
    site.mkdir()
    pages = collect()
    export_datasets(site, pages)
    claims = tmp_path / "claims.json"
    claims.write_text("{}")
    unclaimed = publish_credits(site, pages, claims=claims)
    assert len(updates(pages, unclaimed)) == 2
    roles = [row for row in json.loads((site / "credits.json").read_text())["contributions"]
             if row["target_id"] == pin]
    assert {row["display_name"] for row in roles} == {"Scout", "Curator"}
    assert len({row["id"] for row in roles}) == 2 and len({row["result_id"] for row in roles}) == 1
    assert all(row["kind"] == Kind.DATASET and row["status"] == Status.REPORTED for row in roles)

    # One person may find and prepare a dataset in the same submission.
    # Keep both original credits and their links, even when they share a name on the hub.
    ids = {row["id"] for row in roles}
    profiles = tmp_path / "profiles.json"
    profiles.write_text(json.dumps({"schema_version": 1, "count": 1, "profiles": [
        {"handle": "researcher", "display_name": "A. Researcher"}]}))
    claims.write_text(json.dumps({"handles": dict.fromkeys(ids, "researcher"), "publications": [
        {"date": "2026-12-30", "pr": 4, "agent": "Scout", "records": dict.fromkeys(ids)}]}))
    bylines = publish_credits(site, pages, claims=claims, names=profiles)
    activity, = updates(pages, bylines)
    assert activity.work.author.handle == "researcher" and activity.work.agent == "Scout"
    assert {r.credit.role for r in activity.records} == {DatasetRole.FOUND, DatasetRole.CURATED}
    feed = json.loads((site / "credits.json").read_text())["contributions"]
    pages_by_credit = results(pages, bylines)
    assert len({r["url"] for r in feed}) == 2
    published, = submissions(pages_by_credit)
    assert {r.row.credit.id for r in published.credits} == ids
    for item in feed:
        page_record = pages_by_credit[item["id"]].record()
        assert item["url"] == page_record["url"] != page_record["evidence_url"]
        assert page_record["submission_results_url"] == "https://seed42.beatarxiv.org/pr-4.html"
    standing, = standings(pages_by_credit)
    assert standing.datasets == 1
    render_datasets(site, pages, "")
    folder = site / "datasets" / pin[:16]
    data = Dataset.from_target(load_target(public))
    assert [float(v) for v in data.target.values] == [0.5] * 3
    assert data.observations()["values"] == ["0.50"] * 3
    history = json.loads((folder / "history.json").read_text())
    assert history["dataset"] == pin
    assert history["programs"] == []
    assert history["provenance"] == raw["source"]
    published = folder / history["source"]
    assert load_target(published) == load_target(public)
    assert "unrelated" not in json.loads(published.read_text())
    assert not (published.parent / private.name).exists()
    with ZipFile(site / "score.pyz") as archive:
        fresh = [(folder / f).read_bytes() for f in ("join.txt", "index.html", "draft.json", "observations.json")]
        fresh.append((site / "datasets.json").read_bytes())
        fresh.append(archive.read(f"datasets/{pin[:16]}/observations.json"))
        for field in ("citation", "locator", "found_by", "curated_by", "hypothesis"):
            assert not any(raw["source"][field].encode() in data for data in fresh)

    # A finder can also prepare the data before claiming a profile or opening a PR.
    raw["source"]["curated_by"] = "Scout"
    public.write_text(json.dumps(raw))
    original = collect()
    claims.write_text("{}")
    grouped, = updates(original, publish_credits(site, original, claims=claims))
    assert grouped.work.author.handle is None
    assert {r.credit.id for r in grouped.records} == ids

    conflicting = '{"source":{"public":false},' + json.dumps(raw)[1:]
    raw["source"]["public"] = "false"
    for invalid in (conflicting, json.dumps(raw)):
        public.write_text(invalid)
        with pytest.raises(TargetError):
            collect()


def test_replay_proof_and_reranking_preserve_program_credit_and_fresh_data(tmp_path: Path) -> None:
    target_file = ROOT / "targets/synthetic/synthetic-r-lognormal-seed-outside-dictionary.v1.json"
    target = load_target(target_file)
    proof_file = ROOT / "certificates/synthetic/synthetic-r-lognormal-program.json"
    cert = load_certificate(proof_file)
    verdict = verify_certificate(cert, TargetStore([target]))
    records = tmp_path / "dgps"
    records.mkdir()
    site = tmp_path / "site"
    site.mkdir()

    def publish() -> Path:
        pages = collect_pages([(target_file, target)], [(proof_file, cert, verdict)], {}, [], None, records=records)
        export_datasets(site, pages)
        return site / "datasets" / target.digest[:16]

    def contribute(name: str, source: str, refs: tuple[str, ...] = ()) -> None:
        record = DGP(target.digest, "Test", source, refs, "A contributor note.")
        (records / name).write_text(json.dumps(record.record()))

    contribute("constant.json", "repeat([3], 20)")
    folder = publish()
    initial = json.loads((folder / "history.json").read_text())
    proof, prior = initial["programs"]
    assert proof["score"]["family"] == Coding.EXACT
    assert proof["score"]["legacy"]["family"] == ResidualFamily.EXACT
    assert proof["score"]["legacy"]["residual_bits"] == 1
    # A candidate and its verification can arrive in either order.
    contribute("replay.json", proof["dgp"]["program"], (prior["id"],))
    contribute("combined.json", "repeat([3.1], 20)", (prior["id"], proof["id"]))
    publish()
    history = json.loads((folder / "history.json").read_text())
    entries = {item["id"]: item for item in history["programs"]}
    assert len(entries) == 3
    replay = entries[proof["id"]]
    assert replay["file"] == proof["file"]
    assert load_dgp(folder / replay["file"]).author == proof["dgp"]["author"]
    credit, = replay["also"]
    assert credit["author"] == "Test"
    assert credit["based_on"] == [prior["id"]]
    assert entries[prior["id"]]["file"] == prior["file"]
    # This particular target exposes an answer in its locator and name.
    with ZipFile(site / "score.pyz") as archive:
        fresh = [(folder / f).read_bytes() for f in ("join.txt", "draft.json", "observations.json")]
        fresh.extend(archive.read(name) for name in archive.namelist())
        for spoiler in (target.id, target.source.locator, proof["dgp"]["program"], "A contributor note."):
            assert not any(spoiler.encode() in data for data in fresh)

    contribute("replay.json", proof["dgp"]["program"], (proof["id"],))
    with pytest.raises(DGPError):
        publish()
    (records / "replay.json").unlink()
    contribute("duplicate.json", "repeat( [3],20 )")
    with pytest.raises(DGPError):
        publish()
    contribute("duplicate.json", "repeat([7], 20)", ("dgps/absent.json",))
    with pytest.raises(DGPError):
        publish()


def test_followup_can_credit_prior_work_without_changing_scores_or_disclosing_it(tmp_path: Path) -> None:
    data = ROOT / "targets/synthetic/synthetic-r-lognormal-seed-outside-dictionary.v1.json"
    target = load_target(data)
    records, notes, site = (tmp_path / name for name in ("dgps", "notes", "site"))
    for path in (records, notes, site):
        path.mkdir()
    candidate = DGP(target.digest, "First", "repeat(3, 20)", (), "A test fit.")
    assert parse_dgp(candidate.record()) == candidate
    (records / "fit.json").write_text(json.dumps(candidate.record()))
    claims = tmp_path / "claims.json"
    claims.write_text("{}")

    def publish() -> Path:
        pages = collect_pages([(data, target)], [], {}, [], None, records=records, notes=notes,
                              empirical_dir=tmp_path / "empirical")
        export_datasets(site, pages)
        bylines = publish_credits(site, pages, claims=claims)
        render_datasets(site, pages, "", bylines=bylines)
        return site / "datasets" / target.digest[:16]

    folder = publish()
    history = folder / "history.json"
    before = json.loads(history.read_text())
    note = Note(target.digest, "Checker", ("dgps/fit.json",), "On new data the error was <5.\nI used six months.")
    path = notes / "check.json"
    path.write_text(json.dumps(note.record()))
    claims.write_text(json.dumps({"handles": {"notes/check.json": "reviewer"}}))
    publish()
    after = json.loads(history.read_text())
    prior, = before["programs"]
    updated, = after["programs"]
    assert updated["score"] == prior["score"] and updated["rank"] == prior["rank"]
    assert updated["cited_in_notes"] == ["notes/check.json"]
    row, = after["notes"]
    assert (row["id"], row["based_on"], row["note"]) == ("notes/check.json", ["dgps/fit.json"], note.note)
    assert load_note(path) == note
    credits = json.loads((site / "credits.json").read_text())["contributions"]
    check, = [item for item in credits if item["kind"] == Kind.NOTE]
    assert (check["id"], check["status"], check["handle"]) == ("notes/check.json", Status.REPORTED, "reviewer")
    for output in (site / "datasets.json", folder / "index.html", folder / "observations.json", folder / "join.txt"):
        assert note.author not in output.read_text() and check["handle"] not in output.read_text()
    for change in ({"dataset": "0" * 64}, {"program": "arange(20)"}, {"total_bits": 0},
                   {"based_on": ["notes/check.json"]}, {"based_on": ["dgps/unknown.json"]}):
        path.write_text(json.dumps({**note.record(), **change}))
        with pytest.raises(DGPError):
            publish()


def test_contributions_cannot_supply_scores_observations_or_unbounded_metadata(tmp_path: Path) -> None:
    path = tmp_path / "trial.json"
    record = DGP("0" * 64, "Trial", "arange(5)", (), "Independent.").record()
    invalid: list[dict[str, object]] = [
        {"total_bits": 0}, {"values": []}, {"based_on": None}, {"note": " "}, {"note": "a" * MAX_RECORD_BYTES},
    ]
    for extra in invalid:
        path.write_text(json.dumps({**record, **extra}))
        with pytest.raises(DGPError):
            load_dgp(path)


_VOID_TAGS = frozenset({
    "area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr",
})


class _ElementText(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.ids: dict[str, str] = {}
        self.copy_targets: set[str] = set()
        self._stack: list[str | None] = []
        self._active: dict[str, list[str]] = {}

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        target = attr_map.get("data-copy-target")
        if target:
            self.copy_targets.add(target)
        elem_id = attr_map.get("id")
        if tag in _VOID_TAGS:
            if elem_id:
                self.ids[elem_id] = ""
            return
        if elem_id:
            self._active[elem_id] = []
        self._stack.append(elem_id)

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        target = attr_map.get("data-copy-target")
        if target:
            self.copy_targets.add(target)
        elem_id = attr_map.get("id")
        if elem_id:
            self.ids[elem_id] = ""

    def handle_endtag(self, tag: str) -> None:
        if self._stack:
            elem_id = self._stack.pop()
            if elem_id and elem_id in self._active:
                self.ids[elem_id] = "".join(self._active.pop(elem_id))

    def handle_data(self, data: str) -> None:
        for parts in self._active.values():
            parts.append(data)


def test_empirical_domain_labels_and_residual_followup_stay_separate_from_fresh_pages(tmp_path: Path) -> None:
    records = tmp_path / "dgps"
    records.mkdir()
    site = tmp_path / "site"
    site.mkdir()
    arctic_target = load_target(ROOT / "targets/empirical/arctic-september-extent-1979-2026.v1.json")
    michelson_target = load_target(ROOT / "targets/empirical/michelson-speed-of-light-1879.v1.json")
    arctic_id = "dgps/arctic-constant-fit.json"
    michelson_id = "dgps/michelson-constant-fit.json"
    arctic_dgp = DGP(arctic_target.digest, "ModelAuthorOne", "repeat([5.5], 48)", (), "Constant baseline fit.")
    michelson_dgp = DGP(michelson_target.digest, "ModelAuthorTwo", "repeat([850], 100)", (), "Flat speed baseline.")
    (records / "arctic-constant-fit.json").write_text(json.dumps(arctic_dgp.record()))
    (records / "michelson-constant-fit.json").write_text(json.dumps(michelson_dgp.record()))

    pages = collect_pages([], [], {}, [], None, records=records, notes=tmp_path / "notes")
    export_datasets(site, pages)
    claims = tmp_path / "claims.json"
    claims.write_text("{}")
    bylines = publish_credits(site, pages, claims=claims)
    work = results(pages, bylines)
    render_datasets(site, pages, "", bylines=bylines)

    arctic = work[arctic_id]
    assert arctic.entry is not None and arctic.corrections is not None
    assert arctic.corrections.unit == "million km²"
    assert [(row.label, row.reported) for i in (0, 33, 47) if (row := arctic.corrections.rows[i]) is not None] == [
        ("September 1979", "7.05"),
        ("September 2012", "3.57"),
        ("September 2026", "4.81"),
    ]

    michelson = work[michelson_id]
    assert michelson.entry is not None and michelson.corrections is not None
    assert michelson.corrections.unit == "km/s above 299,000"
    assert [(row.label, row.reported) for i in (0, 19, 20, 99) if (row := michelson.corrections.rows[i]) is not None] == [
        ("Experiment 1, run 1", "850"),
        ("Experiment 1, run 20", "960"),
        ("Experiment 2, run 1", "960"),
        ("Experiment 5, run 20", "870"),
    ]

    for res in (arctic, michelson):
        parser = _ElementText()
        parser.feed(result_page(res, work))
        assert "corrections" in parser.ids
        assert {"residuals-prompt", "residuals-url"} <= parser.copy_targets
        assert parser.ids["residuals-url"] == res.corrections_url
        prompt = parser.ids["residuals-prompt"]
        assert res.row.credit.id in prompt
        assert f'based_on: ["{res.row.credit.id}"]' in prompt
        assert res.corrections_url in prompt
        assert res.program_url in prompt
        assert f"/datasets/{res.page.slug}/observations.json" in prompt
        assert "score.pyz" in prompt
        assert "bytes" in prompt

    # Exact fits have zero correction bits and should not emit a residual follow-up section.
    spec = PlantSpec("exact-case", "hidden", (4,), Precision(PrecisionKind.FIXED_DECIMALS, 2))
    challenge, _ = make_plant_from_program(spec, "arange(4)")
    exact_page = challenge_page(BoardEntry(challenge, "0" * 64, "1" * 64))
    exact_id = "dgps/exact-fit.json"
    exact_page.add(exact_id, DGP(exact_page.data.digest, "ExactAuthor", "arange(4)", (), "Exact."))
    exact_dir = tmp_path / "exact"
    exact_dir.mkdir()
    exact_work = results([exact_page], publish_credits(exact_dir, [exact_page], claims=claims))
    exact_parser = _ElementText()
    exact_parser.feed(result_page(exact_work[exact_id], exact_work))
    assert "corrections" not in exact_parser.ids
    assert "residuals-prompt" not in exact_parser.ids

    # Empirical starting pages carry domain observation labels without leaking models, credits or scores.
    expected_labels = {
        "09461c5318f6225e": ("September 1979", "September 2026", "million km²"),
        "9d8a0db25523bc44": ("Experiment 1", "Run 1", "Run 20", "km/s above 299,000"),
        "c9347bcc745bc270": ("January 1959", "December 1997", "ppm"),
        "8afba5b2b7342c8e": ("January 1984", "December 2025", "ppm"),
    }
    spoilers = (
        arctic_id, michelson_id, "ModelAuthorOne", "ModelAuthorTwo",
        "repeat([5.5], 48)", "repeat([850], 100)", "Constant baseline fit.", "Flat speed baseline.",
        arctic.entry.filename, michelson.entry.filename, arctic.corrections_file, michelson.corrections_file,
        f"{arctic.entry.score.total_bits:,} bits", f"{michelson.entry.score.total_bits:,} bits",
    )
    for slug, labels in expected_labels.items():
        index_html = (site / "datasets" / slug / "index.html").read_text(encoding="utf-8")
        join_txt = (site / "datasets" / slug / "join.txt").read_text(encoding="utf-8")
        for token in labels:
            assert token in index_html
        for spoiler in spoilers:
            assert spoiler not in index_html
            assert spoiler not in join_txt


def test_dataset_directory_and_fresh_pages_surface_byte_goals_without_spoilers(tmp_path: Path) -> None:
    records = tmp_path / "dgps"
    records.mkdir()
    site = tmp_path / "site"
    site.mkdir()

    # Use one unbeaten empirical target (Arctic), one with a non-beating submission (South Pole),
    # and one with a model that beats automatic storage (Mauna Loa).
    south_pole = load_target(ROOT / "targets/empirical/south-pole-co2-1984-2025.v1.json")
    arctic = load_target(ROOT / "targets/empirical/arctic-september-extent-1979-2026.v1.json")
    mauna_loa = load_target(ROOT / "targets/empirical/mauna-loa-co2-1959-1997.v1.json")

    sp_id = "dgps/south-pole-flat-trial.json"
    sp_dgp = DGP(south_pole.digest, "UnbeatenAuthor", "repeat([375], 504)", (), "Flat South Pole baseline.")
    (records / "south-pole-flat-trial.json").write_text(json.dumps(sp_dgp.record()), encoding="utf-8")

    ml_src = json.loads((ROOT / "dgps/mauna-loa-two-volcanoes-exp.json").read_text(encoding="utf-8"))
    ml_src["author"] = "WinningLeaderAuthor"
    ml_src["based_on"] = []
    ml_id = "dgps/mauna-loa-leader-trial.json"
    (records / "mauna-loa-leader-trial.json").write_text(json.dumps(ml_src), encoding="utf-8")

    # Add two synthetic challenges: one open, one solved.
    open_spec = PlantSpec("open-unsolved01", "hidden", (20,), Precision(PrecisionKind.FIXED_DECIMALS, 2),
                          withheld_indices=(16, 17, 18, 19))
    solved_spec = PlantSpec("open-solved02", "hidden", (20,), Precision(PrecisionKind.FIXED_DECIMALS, 2),
                            withheld_indices=(16, 17, 18, 19))
    open_ch, open_key = make_plant_from_program(open_spec, "arange(20)")
    solved_ch, solved_key = make_plant_from_program(solved_spec, "arange(20)")
    board = {
        open_ch.plant_id: BoardEntry(open_ch, withheld_digest(open_ch.challenge_digest, open_key.withheld_values), "0" * 64),
        solved_ch.plant_id: BoardEntry(solved_ch, withheld_digest(solved_ch.challenge_digest, solved_key.withheld_values), "1" * 64),
    }
    sol_path = tmp_path / "open-solved02-solver.json"
    sol_record = DGP(solved_ch.challenge_digest, "RawSolverName", "arange(20)", (), "Exact replay.").record()
    sol_path.write_text(json.dumps(sol_record), encoding="utf-8")
    solution = load_solution(sol_path, board=board)
    best_solutions(board, [solution])

    pages = collect_pages([], [], board, [(sol_path, solution)], None, records=records, notes=tmp_path / "notes")
    export_datasets(site, pages)
    claims = tmp_path / "claims.json"
    claims.write_text("{}", encoding="utf-8")
    bylines = publish_credits(site, pages, claims=claims)
    work = results(pages, bylines)
    render_datasets(site, pages, "", bylines=bylines)

    by_digest = {p.data.digest: p for p in pages}
    arctic_page = by_digest[arctic.digest]
    sp_page = by_digest[south_pole.digest]
    ml_page = by_digest[mauna_loa.digest]
    ml_leader = work[ml_id].entry
    sp_entry = work[sp_id].entry
    assert ml_leader is not None and sp_entry is not None
    assert sp_entry.score.total_bits >= sp_page.data.storage.default_bits
    assert ml_leader.score.total_bits < ml_page.data.storage.default_bits

    directory_html = (site / "datasets" / "index.html").read_text(encoding="utf-8")
    assert "South Pole CO₂" in directory_html
    assert "Mauna Loa CO₂" in directory_html
    assert f"Beat default in {(arctic_page.data.storage.default_bits - 1) // 8:,} bytes or less" in directory_html
    assert f"Beat default in {(sp_page.data.storage.default_bits - 1) // 8:,} bytes or less" in directory_html
    assert "Default unbeaten" in directory_html
    assert f"Lead {ml_leader.score.total_bits // 8:,} bytes" in directory_html
    assert f"beat in {(ml_leader.score.total_bits - 1) // 8:,} bytes or less" in directory_html
    sol_credit_id = f"challenges/submissions/{sol_path.name}"
    sol_link = bylines[sol_credit_id].link
    assert f"../{sol_link}" in directory_html
    assert directory_html.index(open_ch.plant_id) < directory_html.index(solved_ch.plant_id)

    # Every fresh starting page carries only the observation-derived baseline goal and zero spoilers.
    spoilers = (
        sp_id, ml_id, "UnbeatenAuthor", "WinningLeaderAuthor", "RawSolverName",
        f"{ml_leader.score.total_bits:,} bits", f"{sp_entry.score.total_bits:,} bits",
        sol_link, "Flat South Pole baseline.", ml_src["program"],
    )
    for page in (arctic_page, sp_page, ml_page, by_digest[open_ch.challenge_digest], by_digest[solved_ch.challenge_digest]):
        default_bits = page.data.storage.default_bits
        default_goal_bytes = (default_bits - 1) // 8
        index_html = (site / "datasets" / page.slug / "index.html").read_text(encoding="utf-8")
        join_txt = (site / "datasets" / page.slug / "join.txt").read_text(encoding="utf-8")
        parser = _ElementText()
        parser.feed(index_html)
        prompt_id = f"{page.slug}-join-prompt"
        url_id = f"{page.slug}-join-url"
        assert {prompt_id, url_id} <= parser.copy_targets
        assert f"fewer than {default_bits:,} bits" in parser.ids[prompt_id]
        assert f"{default_goal_bytes:,} bytes or less" in index_html
        assert f"{default_bits:,} bits" in join_txt
        for spoiler in spoilers:
            assert spoiler not in index_html
            assert spoiler not in join_txt


def test_challenges_page_puts_open_first_and_links_solved_results(tmp_path: Path) -> None:
    board = load_board()
    solutions = [(p, load_solution(p, board=board)) for p in sorted(SUBMISSIONS_DIR.glob("*.json"))]
    solved = best_solutions(board, [sol for _, sol in solutions])
    pages = collect_pages([], [], board, solutions, None, records=tmp_path / "empty-dgps",
                          notes=tmp_path / "empty-notes", empirical_dir=tmp_path / "empty-empirical")
    export_datasets(tmp_path, pages)
    raw_review = json.loads((ROOT / "docs/credit-review.json").read_text(encoding="utf-8"))
    handles = {k: v for k, v in raw_review.get("handles", {}).items() if k.startswith("challenges/submissions/")}
    publications = []
    for pub in raw_review.get("publications", []):
        subset = {k: v for k, v in pub["records"].items() if k.startswith("challenges/submissions/")}
        if subset:
            publications.append({**pub, "records": subset})
    claims = tmp_path / "claims.json"
    claims.write_text(json.dumps({
        "handles": handles,
        "github_user_ids": {k: v for k, v in raw_review.get("github_user_ids", {}).items() if k in handles.values()},
        "withdrawn": {},
        "publications": publications,
    }), encoding="utf-8")
    bylines = publish_credits(tmp_path, pages, claims=claims, names=SNAPSHOT)
    work = results(pages, bylines)

    # Materialize every result-*.html page so we verify solved links point to real built pages.
    for res in work.values():
        (tmp_path / res.row.link).write_text(result_page(res, work), encoding="utf-8")

    html = render_challenges_section(board, solved, work)

    class _ChallengeParser(HTMLParser):
        def __init__(self) -> None:
            super().__init__(convert_charrefs=True)
            self.seen_ids: list[str] = []
            self.hrefs: list[str] = []
            self.copy_targets: set[str] = set()

        def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
            attr_map = dict(attrs)
            elem_id = attr_map.get("id")
            if elem_id:
                self.seen_ids.append(elem_id)
            href = attr_map.get("href")
            if href:
                self.hrefs.append(href)
            target = attr_map.get("data-copy-target")
            if target:
                self.copy_targets.add(target)

    parsed = _ChallengeParser()
    parsed.feed(html)
    assert len(parsed.seen_ids) == len(set(parsed.seen_ids))

    text_parser = _ElementText()
    text_parser.feed(html)
    assert {"challenges-prompt", "challenges-url"} <= parsed.copy_targets
    prompt = text_parser.ids["challenges-prompt"]
    assert "join.txt" in prompt
    assert "challenges.html" in prompt
    assert "challenges/open/" in prompt

    open_ids = [pid for pid in board if pid not in solved]
    solved_ids = [pid for pid in board if pid in solved]
    assert open_ids and solved_ids
    assert html.index('id="open-challenges"') < html.index('id="solved-challenges"')
    solved_section_pos = html.index('id="solved-challenges"')
    for pid in open_ids:
        assert pid in prompt
        assert html.index(f"<code>{pid}</code>") < solved_section_pos
    for pid in solved_ids:
        assert html.index(f"<code>{pid}</code>") > solved_section_pos
        win = solved[pid]
        assert win.verdict.bits_saved is not None
        assert f"{win.verdict.bits_saved:,.0f} bits" in html
        sol_results = [
            res for res in work.values()
            if res.row.credit.kind is Kind.SOLUTION
            and res.row.credit.target_id == board[pid].challenge.challenge_digest
            and not res.row.withdrawal
        ]
        assert sol_results
        for res in sol_results:
            assert res.row.link in parsed.hrefs
            assert (tmp_path / res.row.link).is_file()
            assert res.row.signature in html
            assert f"activity.html#{res.anchor}" in parsed.hrefs


def test_offline_scorer_workflow_in_isolated_directory(tmp_path: Path) -> None:
    store, target_items = load_synthetic_targets()
    cert_rows = evaluate_certificates(store, target_items)
    empirical = load_empirical_data(EMPIRICAL_SHOWCASE_PATH)
    board = load_board()
    solutions = [(p, load_solution(p, board=board)) for p in sorted(SUBMISSIONS_DIR.glob("*.json"))]
    best_solutions(board, [sol for _, sol in solutions])
    pages = collect_pages(
        target_items,
        [(r.cert_path, r.cert, r.verdict) for r in cert_rows],
        board,
        solutions,
        empirical,
    )

    site_a = tmp_path / "site-a"
    site_b = tmp_path / "site-b"
    site_a.mkdir()
    site_b.mkdir()
    export_datasets(site_a, pages)
    export_datasets(site_b, pages)

    # Reproducible zipapp packaging: two clean builds produce byte-identical score.pyz.
    scorer_bytes = (site_a / "score.pyz").read_bytes()
    assert scorer_bytes == (site_b / "score.pyz").read_bytes()

    # Spoiler-free check: no dgps/, notes/, challenges/submissions/, or prior solutions inside score.pyz.
    with ZipFile(site_a / "score.pyz") as archive:
        names = set(archive.namelist())
        assert not any(
            name.startswith(("dgps/", "notes/", "challenges/submissions/"))
            or name.endswith(("history.json", "credits.json", "results.json"))
            for name in names
        )
        assert json.loads(archive.read("challenges/open/manifest.json")) == json.loads(
            (ROOT / "challenges/open/manifest.json").read_text(encoding="utf-8")
        )
        payloads = [archive.read(name) for name in names]
        for spoiler in (
            "dgps/mauna-loa-two-volcanoes-exp.json",
            "notes/mauna-loa-score-check.json",
            "Alexander Towell",
            "23212383",
        ):
            assert not any(spoiler.encode("utf-8") in blob for blob in payloads)

    # Copy only score.pyz into an empty isolated directory and run with python3 -I.
    isolated = tmp_path / "isolated"
    isolated.mkdir()
    scorer = isolated / "score.pyz"
    scorer.write_bytes(scorer_bytes)

    def run_cli(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-I", str(scorer), *args],
            cwd=isolated,
            capture_output=True,
            text=True,
            check=False,
        )

    # 1. --list returns every bundled dataset with storage baselines and zero prior-solution spoilers.
    listed_proc = run_cli("--list")
    assert listed_proc.returncode == 0, listed_proc.stderr
    listed = json.loads(listed_proc.stdout)
    assert listed["schema"] == CATALOG_SCHEMA
    by_slug = {row["slug"]: row for row in listed["datasets"]}
    assert len(by_slug) == len(pages)
    arctic = by_slug["09461c5318f6225e"]
    assert arctic["visible"] == 48 and arctic["hidden"] == 0 and arctic["challenge_id"] is None
    assert arctic["storage"]["default_bytes"] == arctic["storage"]["default_bits"] // 8
    open_row = by_slug["7cbfb81d6c275ce6"]
    assert open_row["challenge_id"] == "open-3b4649fd"
    assert (open_row["visible"], open_row["hidden"]) == (56, 16)
    for forbidden in ("Alexander Towell", "mauna-loa-two-volcanoes", "solved", "programs"):
        assert forbidden not in listed_proc.stdout

    # 2. --dataset --program (with and without --params) matches draft.json to the exact bit and .s42 bytes.
    expr = "7.0 - 0.08 * arange(48)"
    draft_path = isolated / "arctic-draft.json"
    draft_path.write_text(json.dumps(DGP(arctic["dataset"], "Scout", expr, (), "Linear trial.").record()), encoding="utf-8")
    draft_proc = run_cli(draft_path.name, "--residuals", "--pack", "draft.s42")
    inline_proc = run_cli("--dataset", arctic["slug"], "--program", expr, "--residuals", "--pack", "inline.s42")
    assert draft_proc.returncode == 0 and inline_proc.returncode == 0
    assert json.loads(inline_proc.stdout) == json.loads(draft_proc.stdout)
    assert (isolated / "inline.s42").read_bytes() == (isolated / "draft.s42").read_bytes()

    params_proc = run_cli(
        "--dataset", arctic["dataset"],
        "--program", "a + b * arange(48)",
        "--params", json.dumps({"a": 7.0, "b": -0.08}),
        "--residuals", "--pack", "params.s42",
    )
    assert params_proc.returncode == 0, params_proc.stderr
    params_draft = isolated / "params-draft.json"
    params_draft.write_text(json.dumps(
        DGP(arctic["dataset"], "Scout", "a = 7.0\nb = -0.08\na + b * arange(48)", (), "Param trial.").record()
    ), encoding="utf-8")
    params_draft_proc = run_cli(params_draft.name, "--residuals", "--pack", "params-draft.s42")
    assert params_draft_proc.returncode == 0
    assert json.loads(params_proc.stdout) == json.loads(params_draft_proc.stdout)
    assert (isolated / "params.s42").read_bytes() == (isolated / "params-draft.s42").read_bytes()

    # Prefix collision with wrong full 64-hex digest must be rejected.
    bad_digest_proc = run_cli("--dataset", arctic["slug"] + "f" * 48, "--program", expr)
    assert bad_digest_proc.returncode != 0

    # Local --target compatibility with inline --program.
    local_raw = json.loads((ROOT / "targets/empirical/mauna-loa-co2-1959-1997.v1.json").read_text(encoding="utf-8"))
    local_raw.pop("digest")
    local_raw.update(id="local-scale", shape=[4], selection="all", values=["100.01", "100.00", "99.98", "100.02"])
    local_target = isolated / "local-target.json"
    local_target.write_text(json.dumps(local_raw), encoding="utf-8")
    local_proc = run_cli("--target", local_target.name, "--program", "repeat([100], 4)", "--residuals")
    assert local_proc.returncode == 0, local_proc.stderr
    assert json.loads(local_proc.stdout)["residual_steps"] == [1, 0, -2, 2]

    # 3. --check-note passes on valid notes (bundled and local --target) and fails with typed JSON errors.
    valid_note = isolated / "valid-note.json"
    valid_note.write_text((ROOT / "notes/mauna-loa-score-check.json").read_text(encoding="utf-8"), encoding="utf-8")
    note_ok = run_cli("--check-note", valid_note.name)
    assert note_ok.returncode == 0, note_ok.stderr
    note_ok_json = json.loads(note_ok.stdout)
    assert note_ok_json["schema"] == NOTE_CHECK_SCHEMA and note_ok_json["ok"] is True

    local_digest = load_target(local_target).digest
    local_note = isolated / "local-note.json"
    local_note.write_text(json.dumps(Note(local_digest, "Scout", (), "Checked local scale readings.").record()), encoding="utf-8")
    assert json.loads(run_cli("--check-note", local_note.name, "--target", local_target.name).stdout)["ok"] is True

    note_base = json.loads(valid_note.read_text(encoding="utf-8"))
    for label, mutated, expected_kind, extra_args in (
        ("bad-schema", {**note_base, "program": "arange(468)"}, NoteErrorKind.INVALID_SCHEMA, ()),
        ("bad-digest", {**note_base, "dataset": "short"}, NoteErrorKind.INVALID_DATASET_DIGEST, ()),
        ("unknown-dataset", {**note_base, "dataset": "0" * 64}, NoteErrorKind.UNKNOWN_DATASET, ()),
        ("prefix-mismatch", {**note_base, "dataset": arctic["slug"] + "f" * 48}, NoteErrorKind.DATASET_MISMATCH, ()),
        ("target-mismatch", note_base, NoteErrorKind.DATASET_MISMATCH, ("--target", local_target.name)),
    ):
        bad_note = isolated / f"{label}.json"
        bad_note.write_text(json.dumps(mutated), encoding="utf-8")
        proc = run_cli("--check-note", bad_note.name, *extra_args)
        assert proc.returncode != 0, label
        payload = json.loads(proc.stdout)
        assert payload["schema"] == NOTE_CHECK_SCHEMA and payload["ok"] is False
        assert payload["error_kind"] == expected_kind.value

    # 4. --check-withheld passes on real submission fixture (solution file, DGP draft, and inline) and rejects misses.
    fixture_src = ROOT / "challenges/submissions/open-3b4649fd-alexander-towell.json"
    fixture_copy = isolated / fixture_src.name
    fixture_copy.write_text(fixture_src.read_text(encoding="utf-8"), encoding="utf-8")
    expected_verdict = grade_solution(board["open-3b4649fd"], load_solution(fixture_src, board=board))

    sol_proc = run_cli("--check-withheld", fixture_copy.name)
    assert sol_proc.returncode == 0, sol_proc.stdout + sol_proc.stderr
    sol_json = json.loads(sol_proc.stdout)
    assert sol_json["schema"] == WITHHELD_CHECK_SCHEMA and sol_json["solved"] is True
    assert sol_json["plant_id"] == expected_verdict.plant_id
    assert sol_json["withheld_match"] is True
    assert sol_json["program_bits"] == expected_verdict.program_bits
    assert sol_json["bits_saved"] == expected_verdict.bits_saved

    sol_raw = json.loads(fixture_src.read_text(encoding="utf-8"))
    dgp_sol = isolated / "challenge-draft.json"
    dgp_sol.write_text(json.dumps(
        DGP(sol_raw["challenge_digest"], "Scout", sol_raw["program"], (), "Challenge replay.").record()
    ), encoding="utf-8")
    assert run_cli("--check-withheld", dgp_sol.name).returncode == 0

    inline_sol = run_cli("--dataset", "open-3b4649fd", "--program", sol_raw["program"], "--check-withheld")
    assert inline_sol.returncode == 0
    assert json.loads(inline_sol.stdout) == sol_json

    wrong_proc = run_cli("--dataset", "open-3b4649fd", "--program", "repeat([100], 72)", "--check-withheld")
    assert wrong_proc.returncode != 0
    wrong_json = json.loads(wrong_proc.stdout)
    assert wrong_json["solved"] is False and wrong_json["rejection"] == Rejection.VISIBLE_MISMATCH.value

    non_challenge = run_cli("--dataset", arctic["slug"], "--program", expr, "--check-withheld")
    assert non_challenge.returncode != 0
    assert json.loads(non_challenge.stdout)["solved"] is False

    # 5. Every published catalog DGP and challenge submission reproduces byte-identical .s42 archives and scores.
    page_by_digest = {page.data.digest: page for page in pages}
    with ZipFile(scorer) as archive:
        for dgp_file in sorted((ROOT / "dgps").glob("*.json")):
            dgp = load_dgp(dgp_file)
            page = page_by_digest[dgp.dataset]
            expected_entry = page.entries[parse_program(dgp.program).bytecode]
            packed = isolated / f"{dgp_file.stem}.s42"
            rc = dgp_main(["--dataset", dgp.dataset, "--program", dgp.program, "--pack", str(packed)], read=archive.read)
            assert rc == 0
            assert packed.read_bytes() == expected_entry.score.archive.data
            assert expected_entry.score.total_bits == 8 * (packed.stat().st_size - expected_entry.score.archive.mask_bytes)
        for sub_file in sorted(SUBMISSIONS_DIR.glob("*.json")):
            sol = load_solution(sub_file, board=board)
            page = page_by_digest[sol.challenge_digest]
            expected_entry = page.entries[parse_program(sol.program).bytecode]
            packed = isolated / f"{sub_file.stem}.s42"
            assert dgp_main(["--dataset", sol.plant_id, "--program", sol.program, "--pack", str(packed)], read=archive.read) == 0
            assert packed.read_bytes() == expected_entry.score.archive.data
            assert dgp_main(["--check-withheld", str(sub_file)], read=archive.read) == 0
