"""Tests for the replay, the witness parser, the verifier and the exhaustive scanner."""

from __future__ import annotations

import copy
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from seed42.generators import STREAMS, draws
from seed42.verify import Outcome, main, search_bits, verify
from seed42.witness import WitnessError, load_witness, parse_witness

ROOT = Path(__file__).resolve().parent.parent
SYNTHETIC = sorted((ROOT / "witnesses" / "synthetic").glob("*.json"))
RSCRIPT = shutil.which("Rscript")
needs_r = pytest.mark.skipif(RSCRIPT is None, reason="Rscript not installed")


def raw(name: str) -> dict:
    return json.loads((ROOT / "witnesses" / "synthetic" / f"{name}.json").read_text())


def r_values(expr: str) -> list[float]:
    code = f"cat(sprintf('%.17g', {{{expr}}}), sep='\\n')"
    out = subprocess.run([RSCRIPT, "-e", code], capture_output=True, text=True, check=True)
    return [float(v) for v in out.stdout.split()]


# --- generators -----------------------------------------------------------------------------


@needs_r
@pytest.mark.parametrize("seed", [1, 42, 1987654321, -7])
@pytest.mark.parametrize("stream,call", [("r_mt:runif", "runif(40)"), ("r_mt:rnorm", "rnorm(40)")])
def test_r_streams_are_bit_exact(seed: int, stream: str, call: str) -> None:
    assert draws(stream, seed, 40) == r_values(f"set.seed({seed}); {call}")


@needs_r
def test_r_block_after_an_odd_number_of_words() -> None:
    expected = r_values("set.seed(42); invisible(runif(3)); rnorm(10)")
    assert draws("r_mt:rnorm", 42, 10, skip_words=3) == expected


def test_numpy_legacy_matches_the_well_known_seed_42_values() -> None:
    uniform = draws("numpy_legacy:random_sample", 42, 4)
    normal = draws("numpy_legacy:standard_normal", 42, 4)
    assert uniform == pytest.approx([0.3745401188, 0.9507143064, 0.7319939418, 0.5986584842], abs=1e-9)
    assert normal == pytest.approx([0.4967141530, -0.1382643012, 0.6476885381, 1.5230298564], abs=1e-9)


def test_every_stream_is_reproducible_and_seed_dependent() -> None:
    for name in STREAMS:
        assert draws(name, 7, 8) == draws(name, 7, 8)
        assert draws(name, 7, 8) != draws(name, 8, 8)
        assert draws(name, 7, 8, skip_words=2) != draws(name, 7, 8)


def test_r_uniform_never_returns_zero_or_one() -> None:
    from seed42.generators import _r_unif

    assert 0.0 < _r_unif(lambda: 0) < 1e-9
    assert 1.0 - 1e-9 < _r_unif(lambda: 0xFFFFFFFF) < 1.0


# --- verifier -------------------------------------------------------------------------------


@pytest.mark.parametrize("path", SYNTHETIC, ids=lambda p: p.stem)
def test_synthetic_witnesses_verify(path: Path) -> None:
    assert verify(load_witness(path)).ok


def test_recipe_claims_are_strong_and_rank_claims_of_twenty_values_are_not() -> None:
    recipe = verify(parse_witness(raw("synthetic-r-unseeded-session")))
    rank = verify(parse_witness(raw("synthetic-r-unseeded-session-rank-only")))
    assert recipe.outcome is Outcome.STRONG and recipe.excess_bits > 100
    assert rank.outcome is Outcome.MATCH and 10 <= rank.excess_bits < 30


def test_wrong_seed_does_not_replay() -> None:
    for name in ("synthetic-r-unseeded-session", "synthetic-r-unseeded-session-rank-only"):
        record = raw(name)
        record["claim"]["seed"] += 1
        verdict = verify(parse_witness(record))
        assert verdict.outcome is Outcome.MISMATCH and verdict.mismatches and not verdict.ok


def test_one_altered_value_is_located() -> None:
    record = raw("synthetic-r-unseeded-session")
    record["values"][5] = "250.0"
    assert verify(parse_witness(record)).mismatches == (5,)


def test_decreasing_transform_and_wrong_transform() -> None:
    record = raw("synthetic-r-unseeded-session")
    z = draws("r_mt:rnorm", record["claim"]["seed"], 20)
    record["values"] = [f"{50 - 3 * v:.2f}" for v in z]
    record["claim"]["transform"] = {"kind": "affine", "a": 50, "b": -3}
    assert verify(parse_witness(record)).outcome is Outcome.STRONG
    rank = copy.deepcopy(record)
    rank["claim"] = {k: v for k, v in record["claim"].items() if k != "transform"} | {"kind": "rank"}
    assert verify(parse_witness(rank)).ok
    record["claim"]["transform"]["kind"] = "exp_affine"
    assert verify(parse_witness(record)).outcome is Outcome.MISMATCH


def test_short_or_coarse_sequences_replay_but_are_weak() -> None:
    record = raw("synthetic-r-unseeded-session")
    record["values"] = record["values"][:5]
    assert verify(parse_witness(record)).outcome is Outcome.WEAK
    coarse = raw("synthetic-r-unseeded-session")
    z = draws("r_mt:rnorm", coarse["claim"]["seed"], 20)
    coarse["values"] = [f"{round(3 + 1 * v):d}" for v in z]  # a 7-point scale
    coarse["claim"]["transform"] = {"kind": "affine", "a": 3, "b": 1}
    verdict = verify(parse_witness(coarse))
    assert verdict.outcome is Outcome.WEAK and not verdict.mismatches


def test_ties_cost_evidence_and_are_checked_across_groups() -> None:
    record = raw("synthetic-r-unseeded-session-rank-only")
    full = verify(parse_witness(record)).evidence_bits
    z = draws("r_mt:rnorm", record["claim"]["seed"], 20)
    record["values"] = [f"{round(100 + 15 * v):d}" for v in z]  # whole numbers: ties appear
    assert len(set(record["values"])) < 20
    tied = verify(parse_witness(record))
    assert not tied.mismatches and tied.evidence_bits < full
    # Swap two values from different tie groups that are not adjacent in time.
    lo, hi = min(range(20), key=z.__getitem__), max(range(20), key=z.__getitem__)
    record["values"][lo], record["values"][hi] = record["values"][hi], record["values"][lo]
    assert verify(parse_witness(record)).outcome is Outcome.MISMATCH


def test_non_positive_values_under_a_log_transform_count_no_evidence() -> None:
    record = raw("synthetic-r-lognormal-seed-outside-dictionary")
    z = draws("r_mt:rnorm", record["claim"]["seed"], 20)
    record["values"] = [f"{round(2.718281828 ** (-9 + 0.4 * v), 2):.2f}" for v in z]  # all 0.00
    record["claim"]["transform"]["a"] = -9
    verdict = verify(parse_witness(record))
    assert verdict.outcome is Outcome.WEAK and verdict.evidence_bits == 0.0


def test_search_charge_covers_the_whole_seed_space_and_grows_with_position() -> None:
    near = parse_witness(raw("synthetic-r-lognormal-seed-outside-dictionary")).claim
    far = parse_witness(raw("synthetic-r-lognormal-offset-37")).claim
    assert search_bits(near) >= 32
    assert search_bits(far) > search_bits(near)


# --- witness parsing ------------------------------------------------------------------------


def _broken(mutate) -> dict:
    record = raw("synthetic-r-unseeded-session")
    mutate(record)
    return record


@pytest.mark.parametrize(
    "mutate",
    [
        lambda r: r.update(schema="other/1"),
        lambda r: r.pop("claim"),
        lambda r: r.update(values=[1.0, 2.0, 3.0]),
        lambda r: r.update(values=["1.0", "x", "3.0"]),
        lambda r: r.update(values=["1.0", "NaN", "3.0"]),
        lambda r: r.update(values=["1.0", "2.0"]),
        lambda r: r["claim"].update(stream="nope"),
        lambda r: r["claim"].update(kind="guess"),
        lambda r: r["claim"].update(seed=2**40),
        lambda r: r["claim"].update(seed=True),
        lambda r: r["claim"].update(skip_words=-1),
        lambda r: r["claim"].update(kind="rank"),
        lambda r: r["claim"]["transform"].update(kind="sqrt"),
        lambda r: r["claim"]["transform"].update(b=0),
        lambda r: r["source"].update(kind="rumour"),
        lambda r: r.update(disclosure="unreviewed"),
        lambda r: r.update(notification={"channel": "email", "date": "2026-12-14", "link": 5}),
    ],
)
def test_malformed_records_are_rejected(mutate) -> None:
    with pytest.raises(WitnessError):
        parse_witness(_broken(mutate))


def test_undisclosed_finding_needs_a_notification() -> None:
    record = raw("synthetic-r-unseeded-session")
    record["source"]["kind"] = "published"
    record["disclosure"] = "undisclosed"
    with pytest.raises(WitnessError, match="notification"):
        parse_witness(record)
    record["notification"] = {"channel": "email to corresponding author", "date": "2026-12-14"}
    witness = parse_witness(record)
    assert witness.notification is not None and witness.notification.link is None
    record["disclosure"] = "unreviewed"
    del record["notification"]
    assert parse_witness(record).notification is None


def test_load_witness_reports_bad_files(tmp_path: Path) -> None:
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    with pytest.raises(WitnessError, match="not valid JSON"):
        load_witness(bad)
    bad.write_text("[1, 2]")
    with pytest.raises(WitnessError, match="object"):
        load_witness(bad)


# --- command line ---------------------------------------------------------------------------


def test_cli_exit_codes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main([str(p) for p in SYNTHETIC]) == 0
    assert "STRONG" in capsys.readouterr().out
    wrong = raw("synthetic-r-unseeded-session")
    wrong["claim"]["seed"] = 1
    (tmp_path / "wrong.json").write_text(json.dumps(wrong))
    (tmp_path / "invalid.json").write_text("{}")
    assert main([str(tmp_path / "wrong.json")]) == 1
    assert main([str(tmp_path / "invalid.json")]) == 1
    out = capsys.readouterr().out
    assert "MISMATCH" in out and "INVALID" in out
    assert main([]) == 2


# --- exhaustive scanner (C) -----------------------------------------------------------------

SCANNER = ROOT / "tools" / "rseed_scan"


@pytest.fixture(scope="module")
def scanner() -> Path:
    if shutil.which("gcc") is None:
        pytest.skip("gcc not installed")
    subprocess.run(
        ["gcc", "-O3", "-fopenmp", "-o", str(SCANNER), str(ROOT / "tools" / "rseed_scan.c")],
        check=True,
    )
    return SCANNER


@pytest.mark.parametrize(
    "name,dpv,max_offset",
    [("synthetic-r-unseeded-session", 2, 0), ("synthetic-r-lognormal-offset-37", 2, 40)],
)
def test_scanner_recovers_the_seed_in_a_window(scanner: Path, tmp_path: Path, name: str, dpv: int, max_offset: int) -> None:
    """Scan 2^20 seeds around the true one; the full 2^32 sweep is the same loop."""
    record = raw(name)
    seed = record["claim"]["seed"]
    values = tmp_path / "values.txt"
    values.write_text("\n".join(record["values"]) + "\n")
    lo = seed - 2**19
    out = subprocess.run(
        [str(scanner), str(values), str(dpv), str(max_offset), str(lo), str(lo + 2**20)],
        capture_output=True, text=True,
    )
    hits = [line for line in out.stdout.splitlines() if line.startswith("HIT")]
    assert out.returncode == 0 and len(hits) == 1
    assert f"seed={seed} " in hits[0]
    assert f"offset={record['claim']['skip_words'] // dpv} " in hits[0]


def test_scanner_finds_nothing_in_values_that_are_not_r_output(scanner: Path, tmp_path: Path) -> None:
    values = tmp_path / "values.txt"
    values.write_text("\n".join(str((i * 7919) % 104729) for i in range(1, 25)) + "\n")
    out = subprocess.run([str(scanner), str(values), "2", "0", "0", str(2**20)], capture_output=True, text=True)
    assert out.returncode == 1 and "hits=0" in out.stdout


def test_scanner_rejects_bad_arguments(scanner: Path, tmp_path: Path) -> None:
    values = tmp_path / "values.txt"
    values.write_text("1\n2\n3\n4\n")
    assert subprocess.run([str(scanner)], capture_output=True).returncode == 2
    assert subprocess.run([str(scanner), str(values), "3"], capture_output=True).returncode == 2
    assert subprocess.run([str(scanner), str(values), "2", "0", "9", "5"], capture_output=True).returncode == 2


# --- pattern catalogue ----------------------------------------------------------------------


def test_pattern_catalogue_refers_only_to_things_that_exist() -> None:
    from seed42.transforms import TRANSFORMS
    from seed42.witness import ClaimKind

    catalog = json.loads((ROOT / "patterns" / "catalog.json").read_text())
    patterns = catalog["patterns"]
    ids = [p["id"] for p in patterns]
    assert catalog["schema"] == "seed42-patterns/1" and len(ids) == len(set(ids))
    for pattern in patterns:
        assert pattern["recipe"] and pattern["invariant"] and pattern["open_part"], pattern["id"]
        prove = pattern["prove_with"]
        if prove["claim"] == "none yet":
            assert prove["transform"] is None
            continue
        kind = ClaimKind(prove["claim"])
        assert (prove["transform"] in TRANSFORMS) == (kind is ClaimKind.RECIPE), pattern["id"]


# --- program shapes -------------------------------------------------------------------------


def test_shapes_ignore_seed_parameters_sample_size_and_group_count() -> None:
    from seed42.shapes import shape_of

    def group(seed: int, skip: int, a: float, b: float, n: int) -> object:
        record = raw("synthetic-r-unseeded-session")
        record["claim"].update(seed=seed, skip_words=skip, transform={"kind": "affine", "a": a, "b": b})
        record["values"] = record["values"][:n]
        return parse_witness(record)

    one = shape_of([group(1, 0, 5, 2, 10)])
    two = shape_of([group(7, 40, 0, 1, 20), group(7, 0, 9, 3, 20)])
    five = shape_of([group(3, 30 * k, k, 1, 15) for k in range(5)])
    assert one.text() == "normal>affine"
    assert two.text() == five.text() == "normal>affine+"
    assert shape_of([group(3, 0, k, 1, 15) for k in range(4)]).text() == "reseeded:normal>affine+"


def test_shape_text_round_trips_and_rejects_non_canonical_text() -> None:
    from seed42.shapes import parse_shape

    for text in ("normal>affine", "normal>affine+ | uniform>affine+", "reseeded:normal>affine+", "uniform>monotone"):
        assert parse_shape(text).text() == text
    for bad in ("gamma>affine", "normal", "normal>sqrt", "normal>affine | normal>affine", "Normal>affine"):
        with pytest.raises(ValueError):
            parse_shape(bad)


def test_tally_counts_programs_not_witnesses(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    from seed42 import shapes

    counts = shapes.tally(load_witness(p) for p in SYNTHETIC)
    assert counts == {"normal>exp_affine+": 1, "normal>affine": 1, "normal>monotone": 1}
    (tmp_path / "broken.json").write_text("{}")
    assert shapes.main([str(ROOT / "witnesses"), str(tmp_path / "broken.json")]) == 0
    captured = capsys.readouterr()
    assert "normal>exp_affine+" in captured.out and "skipped" in captured.err
    assert shapes.main([]) == 2


def test_catalogue_shapes_are_canonical() -> None:
    from seed42.shapes import parse_shape

    catalog = json.loads((ROOT / "patterns" / "catalog.json").read_text())
    for pattern in catalog["patterns"]:
        if pattern["shape"] is None:
            assert pattern["prove_with"]["claim"] == "none yet", pattern["id"]
        else:
            assert parse_shape(pattern["shape"]).text() == pattern["shape"], pattern["id"]


def test_program_field_must_be_a_non_empty_string() -> None:
    record = raw("synthetic-r-unseeded-session")
    assert parse_witness(record).program == record["id"]
    record["program"] = ""
    with pytest.raises(WitnessError, match="program"):
        parse_witness(record)


# --- equivalent origins ---------------------------------------------------------------------


def test_stepping_the_seed_shifts_the_early_r_stream_by_one_word() -> None:
    from seed42.origins import step

    assert step(42, 1) == 2900899 and step(2900899, -1) == 42
    assert draws("r_mt:runif", 2900899, 226) == draws("r_mt:runif", 42, 227)[1:]
    assert draws("r_mt:runif", 2900899, 227) != draws("r_mt:runif", 42, 228)[1:]  # ends at word 227


@needs_r
def test_the_shift_holds_in_r_itself() -> None:
    assert r_values("set.seed(2900899); runif(226)") == r_values("set.seed(42); runif(227)[-1]")


def test_equivalent_origins_all_replay_and_the_typed_seed_ranks_first() -> None:
    from seed42.origins import as_set_seed, equivalent_origins, main, step

    block = draws("r_mt:rnorm", 123, 20, skip_words=60)  # 40 words, starting 60 words in
    found_at_zero = step(123, 60)  # what an offset-0 sweep would report
    assert draws("r_mt:rnorm", found_at_zero, 20) == block
    family = equivalent_origins(found_at_zero, words=40)
    assert len(family) == 227 - 40 + 1
    assert family[0] == (123, 60)
    assert all(draws("r_mt:rnorm", s, 20, skip_words=k) == block for s, k in family)
    assert equivalent_origins(5, words=40, skip_words=200) == [(5, 200)]  # leaves the first block
    assert as_set_seed(2**32 - 1) == -1 and as_set_seed(7) == 7
    assert main([str(found_at_zero), "40"]) == 0 and main([]) == 2


# --- sealed witnesses -----------------------------------------------------------------------


def _published() -> dict:
    record = raw("synthetic-r-unseeded-session")
    record["source"] = {"kind": "published", "citation": "A. Author (2026). A paper. J. Res. 1:1.", "locator": "Table 2, column 3"}
    record["disclosure"] = "unreviewed"
    return record


def test_sealed_witness_verifies_in_public_and_names_nothing() -> None:
    from seed42.seal import seal

    full = _published()
    sealed = seal(full, salt="s3cret")
    text = json.dumps(sealed)
    assert "Author" not in text and "Table" not in text and "transform" not in text
    decimals = [v for v in full["values"] if "." in v]  # whole numbers can occur in a hash by chance
    assert len(decimals) >= 15 and not any(v in text for v in decimals)
    witness = parse_witness(sealed)
    assert witness.commitment == sealed["source"]["commitment"] and witness.citation == ""
    assert verify(witness).ok
    assert verify(witness).evidence_bits == verify(parse_witness(raw("synthetic-r-unseeded-session-rank-only"))).evidence_bits
    sealed["claim"]["seed"] += 1
    assert verify(parse_witness(sealed)).outcome is Outcome.MISMATCH


def test_reveal_must_match_the_commitment() -> None:
    from seed42.seal import check_reveal, commitment, seal

    full = _published()
    sealed = seal(full, salt="s3cret")
    check_reveal(sealed, full, "s3cret")
    assert commitment(full, "s3cret") != commitment(full, "other")
    with pytest.raises(WitnessError, match="committed"):
        check_reveal(sealed, full, "other")
    swapped = _published()
    swapped["source"]["citation"] = "Someone Else (2026)."
    with pytest.raises(WitnessError, match="committed"):
        check_reveal(sealed, swapped, "s3cret")


def test_dense_ranks_keep_ties() -> None:
    from seed42.seal import dense_ranks

    assert dense_ranks([3.5, 1.0, 3.5, 9.0]) == [2, 1, 2, 3]


@pytest.mark.parametrize(
    "mutate",
    [
        lambda r: r["source"].update(citation="A paper"),
        lambda r: r.update(values=["1.0", "2.0", "3.0"]),
        lambda r: r["claim"].update(kind="recipe", transform={"kind": "affine", "a": 1, "b": 2}),
        lambda r: r["source"].update(commitment="abc"),
        lambda r: r.update(ranks=[1, 2, 0]),
        lambda r: r.update(ranks=[1, 2]),
        lambda r: r.update(disclosure="unreviewed"),
    ],
)
def test_sealed_witness_cannot_leak_or_be_malformed(mutate) -> None:
    from seed42.seal import seal

    sealed = seal(_published(), salt="s3cret")
    mutate(sealed)
    with pytest.raises(WitnessError):
        parse_witness(sealed)


def test_ranks_are_refused_outside_a_sealed_witness() -> None:
    record = raw("synthetic-r-unseeded-session-rank-only")
    record["ranks"] = [1, 2, 3]
    with pytest.raises(WitnessError, match="sealed"):
        parse_witness(record)


def test_seal_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from seed42 import seal as seal_module

    path = tmp_path / "full.json"
    path.write_text(json.dumps(_published()))
    assert seal_module.main([str(path)]) == 0
    captured = capsys.readouterr()
    sealed = json.loads(captured.out)
    salt = captured.err.split(": ")[-1].strip()
    seal_module.check_reveal(sealed, _published(), salt)
    path.write_text("{}")
    assert seal_module.main([str(path)]) == 1 and seal_module.main([]) == 2
