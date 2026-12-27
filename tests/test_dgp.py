"""Public program contributions, including the download used outside a checkout."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

import pytest

from scripts.publish_datasets import challenge_page, collect_pages, export_datasets
from seed42.certificate import load_certificate
from seed42.challenges import BoardEntry
from seed42.dgp import DGP, MAX_RECORD_BYTES, DGPError, load_dgp
from seed42.plant import PlantSpec, make_plant_from_program
from seed42.program import parse_program
from seed42.score import ResidualFamily
from seed42.target import Precision, PrecisionKind, TargetStore, load_target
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
    draft = json.loads((directory / "draft.json").read_text())
    source = "patch(arange(8), {2: 99, 4: 3.90})"
    draft.update(program=source, author="Test", note="Offset at one visible cell.")
    path = tmp_path / "result.json"
    path.write_text(json.dumps(draft))
    cmd = [sys.executable, "-I", "score.pyz", path.name, "--residuals"]
    report = json.loads(subprocess.check_output(cmd, cwd=tmp_path))
    assert report["dataset"] == challenge.challenge_digest
    assert (report["visible"], report["exact"]) == (6, 5)
    assert report["residual_steps"] == [0, 0, None, 0, 10, None, 0, 0]
    assert report["exact_before_patches"] == 6
    assert report["program_bits"] == parse_program(source).bit_length
    assert report["inline_patch_bits"] == parse_program(source).inline_patch_bits > 0
    assert report["total_bits"] == report["program_bits"] + report["residual_bits"]
    # Same directory prefix, different pin. A short output also cannot claim to predict a full array.
    for update in (
        {"dataset": page.slug + "f" * 48},
        {"program": "arange(6)"},
        {"program": "rows(arange(4), arange(4, 8))"},
    ):
        path.write_text(json.dumps({**draft, **update}))
        assert subprocess.run(cmd, cwd=tmp_path, capture_output=True, check=False).returncode != 0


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
    assert proof["score"]["family"] == ResidualFamily.EXACT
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
