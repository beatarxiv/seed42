"""Tests for the replay, the witness parser, the verifier and the exhaustive scanner."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import shutil
import subprocess
from pathlib import Path

import pytest

from seed42.certificate import CertificateError, load_certificate, parse_certificate
from seed42.generators import STREAMS, draws
from seed42.score import matches_target_value
from seed42.target import RoundingRule, TargetError, TargetStore, load_target, parse_target
from seed42.verify import FailureReason, Outcome, ReplayKind, main, search_bits, verify, verify_certificate
from seed42.witness import WitnessError, load_witness, parse_value, parse_witness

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
def test_qnorm_agrees_with_native_r() -> None:
    from seed42.program import run_program

    expected = r_values(
        "set.seed(71); c(qnorm(runif(40, 0.2, 0.8), -1.25, 2.5), "
        "qnorm(c(1e-10, 0.5, 1 - 1e-10)), qnorm(0.7, 4, 0))"
    )
    actual = run_program(
        "s = r_stream(71)\n"
        "concat(qnorm(0.2 + (0.8 - 0.2) * s.runif(40), -1.25, 2.5), "
        "qnorm(concat(1e-10, 0.5, 1 - 1e-10)), qnorm(0.7, 4, 0))"
    )
    assert list(actual.values) == expected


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


def test_evidence_and_search_charges_agree_with_a_hand_calculation() -> None:
    """Work the published constants out again, so that editing one cannot pass unnoticed."""
    recipe = parse_witness(raw("synthetic-r-unseeded-session"))
    # The values print one decimal or fewer. Two of them pay for the fitted a and b.
    per_value = sorted(
        -math.log2(2 * v.half_width / math.sqrt(2 * math.pi) / abs(recipe.claim.b)) for v in recipe.values
    )
    assert verify(recipe).evidence_bits == pytest.approx(sum(per_value[:-2]))
    assert verify(recipe).search_bits == 32 + 2  # seeds, then four streams
    offset = parse_witness(raw("synthetic-r-lognormal-offset-37"))
    assert verify(offset).search_bits == pytest.approx(32 + 2 + math.log2(74 + 1))

    # Twenty distinct values in either direction.
    order = verify(parse_witness(raw("synthetic-r-unseeded-session-rank-only")))
    assert order.evidence_bits == pytest.approx(math.log2(math.factorial(20)) - 1)


@pytest.mark.parametrize("n, outcome", [(16, Outcome.WEAK), (17, Outcome.MATCH), (20, Outcome.MATCH), (21, Outcome.STRONG)])
def test_an_order_match_needs_ten_bits_beyond_the_search(n: int, outcome: Outcome) -> None:
    z = draws("r_mt:rnorm", 7, n)
    record = raw("synthetic-r-unseeded-session-rank-only")
    record["values"] = [str(sorted(z).index(x) + 1) for x in z]
    record["claim"].update(seed=7)
    assert verify(parse_witness(record)).outcome is outcome


def test_interval_rounding_stops_at_half_a_printed_unit() -> None:
    value = parse_value("12.5")
    assert matches_target_value(12.549, value, RoundingRule.INTERVAL)
    assert not matches_target_value(12.551, value, RoundingRule.INTERVAL)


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
        lambda r: r.update(values=["1e400", "1.0", "2.0"]),
        lambda r: r.update(values=["1.0", "2.0"]),
        lambda r: r["claim"].update(stream="nope"),
        lambda r: r["claim"].update(kind="guess"),
        lambda r: r["claim"].update(seed=2**40),
        lambda r: r["claim"].update(seed=True),
        lambda r: r["claim"].update(skip_words=-1),
        lambda r: r["claim"].update(skip_words=10**12),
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


def test_repeated_json_fields_are_refused(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """With two seeds in one claim, a person and the verifier could each read a different one."""
    certificate = ROOT / "certificates/synthetic/synthetic-r-lognormal-seed-outside-dictionary.json"
    for source, load, error in ((certificate, load_certificate, CertificateError),
                                (SYNTHETIC[0], load_witness, WitnessError)):
        text = source.read_text()
        repeated = tmp_path / source.name
        repeated.write_text(text.replace('"seed":', '"seed": 42, "seed":', 1))
        assert repeated.read_text() != text
        with pytest.raises(error):
            load(repeated)
        assert main(["--targets", str(ROOT / "targets/synthetic"), str(repeated)]) == 1
        assert "INVALID" in capsys.readouterr().out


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
    from seed42.certificate import ProgramClaimKind
    from seed42.shapes import PROGRAM_TRANSFORMS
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
        if prove["claim"] == ProgramClaimKind.PROGRAM.value:
            assert prove["transform"] in PROGRAM_TRANSFORMS, pattern["id"]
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
    from seed42.certificate import load_certificate

    counts = shapes.tally(load_witness(p) for p in SYNTHETIC)
    assert counts == {"normal>exp_affine+": 1, "normal>affine": 1, "normal>monotone": 1}
    cert_paths = sorted((ROOT / "certificates" / "synthetic").glob("*.json"))
    cert_counts = shapes.tally(load_certificate(p) for p in cert_paths)
    assert cert_counts == {
        "normal>exp_affine": 2,
        "normal>monotone": 1,
        "normal>trend": 1,
        "normal>joint+": 1,
    }
    (tmp_path / "broken.json").write_text("{}")
    assert shapes.main([str(ROOT / "witnesses" / "synthetic"), str(ROOT / "certificates" / "synthetic"), str(tmp_path / "broken.json")]) == 0
    captured = capsys.readouterr()
    assert "normal>exp_affine+" in captured.out and "normal>trend" in captured.out and "skipped" in captured.err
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


# --- versioned targets and target-bound certificates ----------------------------------------

SYNTHETIC_TARGETS = ROOT / "targets" / "synthetic"
SYNTHETIC_CERTS = ROOT / "certificates" / "synthetic"


def _raw_target() -> dict:
    return json.loads(
        (SYNTHETIC_TARGETS / "synthetic-r-lognormal-seed-outside-dictionary.v1.json").read_text()
    )


def _raw_cert(name: str = "synthetic-r-lognormal-seed-outside-dictionary") -> dict:
    return json.loads((SYNTHETIC_CERTS / f"{name}.json").read_text())


@pytest.mark.parametrize("record", [_published, _raw_target, _raw_cert])
def test_commitment_only_binds_full_record_without_identifiers(record) -> None:
    from seed42.seal import COMMITMENT_SCHEMA, CommitmentError, check_reveal, commitment, seal_commitment

    full = record()
    salt = "synthetic test secret"
    public = seal_commitment(full, salt)
    assert public == {"schema": COMMITMENT_SCHEMA, "commitment": commitment(full, salt)}
    check_reveal(public, dict(reversed(full.items())), salt)
    changed = copy.deepcopy(full)
    if "source" in changed:
        changed["source"]["locator"] += " changed"
    else:
        changed["program"] = "different"
    with pytest.raises(CommitmentError):
        check_reveal(public, changed, salt)
    with pytest.raises(CommitmentError):
        check_reveal(public, full, salt + "x")
    with pytest.raises(CommitmentError):
        check_reveal(dict(public, seed=0), full, salt)
    with pytest.raises(CommitmentError):
        seal_commitment({"schema": full["schema"]}, salt)


def test_commitment_cli_keeps_salt_private_and_refuses_overwrite(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from seed42 import seal

    target = next(SYNTHETIC_TARGETS.glob("*.json"))
    salt_path, public = tmp_path / "secret", tmp_path / "public.json"
    args = ["--salt-file", str(salt_path), str(target)]
    assert seal.main(["--commitment-only", *args]) == 0
    captured = capsys.readouterr()
    secret = salt_path.read_bytes()
    assert salt_path.stat().st_mode & 0o077 == 0
    assert len(bytes.fromhex(secret.decode())) == 32
    assert secret.decode().strip() not in captured.out + captured.err
    public.write_text(captured.out)
    assert seal.main(["--commitment-only", *args]) == 1
    assert salt_path.read_bytes() == secret
    assert seal.main(["--check-reveal", str(public), *args]) == 0
    salt_path.write_text("different")
    assert seal.main(["--check-reveal", str(public), *args]) == 1


def test_target_bound_certificate_passes_and_distinguishes_replay_kind() -> None:
    store = TargetStore.from_paths([SYNTHETIC_TARGETS])
    recipe = verify_certificate(
        load_certificate(SYNTHETIC_CERTS / "synthetic-r-lognormal-seed-outside-dictionary.json"),
        store,
    )
    rank = verify_certificate(
        load_certificate(SYNTHETIC_CERTS / "synthetic-r-lognormal-seed-outside-dictionary-rank-only.json"),
        store,
    )
    assert recipe.outcome is Outcome.STRONG
    assert recipe.replay_kind is ReplayKind.EXACT_VALUES
    assert recipe.failure_reason is None
    assert rank.outcome is Outcome.MATCH
    assert rank.replay_kind is ReplayKind.ORDER_ONLY
    assert rank.replay_kind is not ReplayKind.EXACT_VALUES
    assert rank.failure_reason is None


def test_legacy_rank_witness_reports_order_only_never_exact_values() -> None:
    recipe = verify(parse_witness(raw("synthetic-r-unseeded-session")))
    rank = verify(parse_witness(raw("synthetic-r-unseeded-session-rank-only")))
    assert recipe.replay_kind is ReplayKind.EXACT_VALUES
    assert rank.replay_kind is ReplayKind.ORDER_ONLY


def test_substituted_target_fails_even_when_new_recipe_fits() -> None:
    store = TargetStore.from_paths([SYNTHETIC_TARGETS])
    z = draws("r_mt:rnorm", 42, 20)
    alt_values = [f"{round(100.0 + 15.0 * v, 2):.2f}" for v in z]

    # Build a self-consistent substituted target under the same (id, version).
    alt_raw = _raw_target()
    alt_raw.pop("digest")
    alt_raw["values"] = alt_values
    alt_target = parse_target(alt_raw)
    alt_claim = {
        "kind": "recipe",
        "stream": "r_mt:rnorm",
        "seed": 42,
        "skip_words": 0,
        "transform": {"kind": "affine", "a": 100.0, "b": 15.0},
    }
    # Sanity check: the alternative recipe genuinely fits the substituted target.
    alt_cert = parse_certificate(
        {
            "schema": "seed42-certificate/1",
            "id": "cert-substituted",
            "target": {"id": alt_target.id, "version": alt_target.version, "digest": alt_target.digest},
            "claim": alt_claim,
        }
    )
    assert verify_certificate(alt_cert, TargetStore([alt_target])).outcome is Outcome.STRONG

    # 1. Against the independently pinned target store, the substituted digest fails.
    against_real = verify_certificate(alt_cert, store)
    assert against_real.outcome is Outcome.MISMATCH
    assert against_real.replay_kind is ReplayKind.NONE
    assert against_real.failure_reason is FailureReason.TARGET_DIGEST_MISMATCH

    # 2. Keeping the real digest with the alternative recipe also fails replay.
    spoofed = _raw_cert()
    spoofed["claim"] = alt_claim
    replay_fail = verify_certificate(parse_certificate(spoofed), store)
    assert replay_fail.outcome is Outcome.MISMATCH
    assert replay_fail.replay_kind is ReplayKind.NONE
    assert replay_fail.failure_reason is FailureReason.VALUE_MISMATCH

    # 3. Even a shifted target that preserves rank order fails digest binding on a rank claim.
    shifted_raw = _raw_target()
    shifted_raw.pop("digest")
    shifted_raw["values"] = [f"{float(v) + 1000.0:.2f}" for v in shifted_raw["values"]]
    shifted_store = TargetStore([parse_target(shifted_raw)])
    rank_cert = load_certificate(
        SYNTHETIC_CERTS / "synthetic-r-lognormal-seed-outside-dictionary-rank-only.json"
    )
    shifted_verdict = verify_certificate(rank_cert, shifted_store)
    assert shifted_verdict.outcome is Outcome.MISMATCH
    assert shifted_verdict.failure_reason is FailureReason.TARGET_DIGEST_MISMATCH


def test_missing_target_and_embedded_certificate_values_are_rejected() -> None:
    cert = load_certificate(SYNTHETIC_CERTS / "synthetic-r-lognormal-seed-outside-dictionary.json")
    missing = verify_certificate(cert, TargetStore())
    assert missing.outcome is Outcome.MISMATCH
    assert missing.failure_reason is FailureReason.TARGET_NOT_FOUND

    embedded = _raw_cert()
    embedded["values"] = _raw_target()["values"]
    with pytest.raises(CertificateError):
        parse_certificate(embedded)


def test_target_validation_and_store_conflict_detection() -> None:
    good = load_target(SYNTHETIC_TARGETS / "synthetic-r-lognormal-seed-outside-dictionary.v1.json")
    bad_shape = _raw_target()
    bad_shape.pop("digest")
    bad_shape["shape"] = [4, 4]
    with pytest.raises(TargetError):
        parse_target(bad_shape)

    too_precise = _raw_target()
    too_precise.pop("digest")
    too_precise["values"][0] = "4.688"
    with pytest.raises(TargetError):
        parse_target(too_precise)

    conflicting_raw = _raw_target()
    conflicting_raw.pop("digest")
    conflicting_raw["values"][0] = "4.70"
    with pytest.raises(TargetError):
        TargetStore([good, parse_target(conflicting_raw)])


@pytest.mark.parametrize("text", ["1E-200000000", "0E-500", "1_000", " 12.5\n", "\u0663", "Infinity", "9" * 65])
def test_targets_accept_only_plain_bounded_decimal_text(text: str) -> None:
    target = json.loads((ROOT / "targets/synthetic/synthetic-seasonal-trend-noise.v1.json").read_text())
    del target["digest"]
    target.update(values=["1", "2", text], shape=[3], precision={"kind": "printed"})
    with pytest.raises(TargetError):
        parse_target(target)


def test_a_target_is_no_longer_than_a_program_can_print() -> None:
    target = json.loads((ROOT / "targets/synthetic/synthetic-seasonal-trend-noise.v1.json").read_text())
    del target["digest"]
    target.update(values=["1.0"] * 65_537, shape=[65_537])
    with pytest.raises(TargetError):
        parse_target(target)


def test_scientific_notation_exponent_and_non_finite_parameters() -> None:
    from seed42.witness import parse_value

    val = parse_value("1.2e5")
    assert val.exponent == 4 and val.half_width == 5000.0

    bad = raw("synthetic-r-unseeded-session")
    bad["claim"]["transform"]["a"] = float("inf")
    with pytest.raises(WitnessError):
        parse_witness(bad)


def test_cli_verifies_target_bound_certificates(capsys: pytest.CaptureFixture[str]) -> None:
    rc = main(
        [
            "--targets",
            str(SYNTHETIC_TARGETS),
            str(SYNTHETIC_CERTS / "synthetic-r-lognormal-seed-outside-dictionary.json"),
            str(SYNTHETIC_CERTS / "synthetic-r-lognormal-seed-outside-dictionary-rank-only.json"),
        ]
    )
    out = capsys.readouterr().out
    assert rc == 0
    assert ReplayKind.EXACT_VALUES.value in out
    assert ReplayKind.ORDER_ONLY.value in out

    # Without --targets, a target-bound certificate fails instead of passing unverified.
    rc_missing = main([str(SYNTHETIC_CERTS / "synthetic-r-lognormal-seed-outside-dictionary.json")])
    assert rc_missing == 1


def test_a_constant_cannot_replay_coin_flips_through_interval_rounding() -> None:
    """0.5 lies within half a unit of both 0 and 1, so it once "matched" every coin flip."""
    flips = list(f"{int(hashlib.sha512(b'coin flips').hexdigest(), 16):0512b}")
    target = parse_target({
        "schema": "seed42-target/1", "id": "coin-flips", "version": 1,
        "source": {"kind": "synthetic", "citation": "coin flips", "locator": "none"},
        "shape": [512], "selection": "all", "precision": {"kind": "fixed_decimals", "decimals": 0},
        "rounding": "interval", "values": flips,
    })
    cert = parse_certificate({
        "schema": "seed42-certificate/1", "id": "half",
        "target": {"id": target.id, "version": 1, "digest": target.digest},
        "claim": {"kind": "program", "source": "repeat(0.5, 512)"},
    })
    assert not verify_certificate(cert, TargetStore([target])).ok


def test_verify_certificate_rejects_2d_output_for_1d_target() -> None:
    target = parse_target({
        "schema": "seed42-target/1", "id": "shape-1d", "version": 1,
        "source": {"kind": "synthetic", "citation": "shape test", "locator": "none"},
        "shape": [20], "selection": "all",
        "precision": {"kind": "fixed_decimals", "decimals": 2},
        "rounding": "half_even",
        "values": [f"{i / 10:.2f}" for i in range(20)],
    })
    cert = parse_certificate({
        "schema": "seed42-certificate/1", "id": "shape-2d-on-1d",
        "target": {"id": target.id, "version": 1, "digest": target.digest},
        "claim": {"kind": "program", "source": "rows(arange(0, 10) / 10, arange(10, 20) / 10)"},
    })
    verdict = verify_certificate(cert, TargetStore([target]))
    assert verdict.outcome is Outcome.MISMATCH
    assert verdict.replay_kind is ReplayKind.NONE
    assert verdict.failure_reason is FailureReason.SHAPE_MISMATCH


def test_verify_recipe_handles_large_magnitude_values_without_domain_error() -> None:
    record = raw("synthetic-r-unseeded-session")
    record["values"] = ["100000000000000000"] * 5
    record["claim"]["transform"] = {"kind": "affine", "a": 1e17, "b": 1e-5}
    verdict = verify(parse_witness(record))
    assert verdict.outcome is Outcome.WEAK
    assert verdict.replay_kind is ReplayKind.EXACT_VALUES
    assert verdict.mismatches == ()
    assert verdict.evidence_bits == 0.0


def test_verify_and_score_agree_beyond_default_decimal_precision() -> None:
    from seed42.score import ReplayKind as ScoreReplayKind, compute_replay

    big = 2**90
    target = parse_target({
        "schema": "seed42-target/1", "id": "big-decimal", "version": 1,
        "source": {"kind": "synthetic", "citation": "precision test", "locator": "none"},
        "shape": [4], "selection": "all",
        "precision": {"kind": "fixed_decimals", "decimals": 2},
        "rounding": "half_even",
        "values": [f"{big}.00"] * 4,
    })
    cert = parse_certificate({
        "schema": "seed42-certificate/1", "id": "big-decimal-cert",
        "target": {"id": target.id, "version": 1, "digest": target.digest},
        "claim": {"kind": "program", "source": "repeat(2 ** 90, 4)"},
    })
    verdict = verify_certificate(cert, TargetStore([target]))
    assert verdict.replay_kind is ReplayKind.EXACT_VALUES
    assert verdict.mismatches == ()
    assert compute_replay([float(big)] * 4, target).replay_kind is ScoreReplayKind.EXACT


def test_rank_claim_rejects_constant_target() -> None:
    record = raw("synthetic-r-unseeded-session-rank-only")
    record["values"] = ["5.0"] * 5
    verdict = verify(parse_witness(record))
    assert verdict.outcome is Outcome.MISMATCH
    assert verdict.replay_kind is ReplayKind.NONE
    assert verdict.failure_reason is FailureReason.ORDER_MISMATCH
    assert verdict.evidence_bits == 0.0
    assert verdict.mismatches == (0, 1, 2, 3, 4)
