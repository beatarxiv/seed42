"""Certificate inspector display, text escaping, and empirical source provenance."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from scripts.build_site import (
    build_record_index,
    evaluate_certificates,
    evaluate_witnesses,
    load_synthetic_targets,
    margin_badge,
    outcome_cell,
    render_inspector_section,
    safe_json_for_script,
    verdict_margin_label,
    verification_records,
)
from scripts.dataset_pages import history, start
from scripts.publish_datasets import target_page
from seed42.certificate import CertificateError, parse_certificate
from seed42.program import MdlBreakdown
from seed42.target import TargetError, load_target, parse_target
from seed42.verify import Outcome, ReplayKind, Verdict

ROOT = Path(__file__).resolve().parent.parent
TAG = '<img src=x onerror="alert(1)">'
SOUTH_POLE_TARGET = ROOT / "targets/empirical/south-pole-co2-1984-2025.v1.json"
SOUTH_POLE_DIGEST = "8afba5b2b7342c8ee23570401516924f5e124a9aea23e7010b585e3d176a81bd"
NOAA_DATA_URL = (
    "https://gml.noaa.gov/aftp/data/trace_gases/co2/in-situ/surface/txt/"
    "co2_spo_surface-insitu_1_ccgg_MonthlyData.txt"
)
NOAA_README_URL = (
    "https://gml.noaa.gov/aftp/data/trace_gases/co2/in-situ/surface/"
    "README_co2_surface-insitu_ccgg.html"
)


def _visible_text(html_text: str) -> str:
    without_scripts = re.sub(r"<script\b[^>]*>.*?</script>", "", html_text, flags=re.S)
    return re.sub(r"<[^>]+>", " ", without_scripts)


def _run_inspector_js(payloads: list[dict[str, object]]) -> dict[str, object]:
    source = (ROOT / "scripts/examples.js").read_text(encoding="utf-8")
    out = subprocess.run(
        ["node", str(ROOT / "tests/inspector_page.js")],
        text=True,
        capture_output=True,
        check=True,
        input=json.dumps([source, safe_json_for_script(payloads)]),
    )
    return json.loads(out.stdout)


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not installed")
def test_inspector_shows_certificate_and_target_names_as_text() -> None:
    store, targets = load_synthetic_targets()
    payloads = [row.inspector_payload for row in evaluate_certificates(store, targets)]
    for payload in payloads:
        payload["id"] = payload["target"]["id"] = TAG
    # An unexpected outcome string must also stay plain text in #insp-badges.
    payloads.append({**payloads[0], "id": "injected-outcome", "outcome": TAG})
    result = _run_inspector_js(payloads)
    assert result["clicked"] == len(payloads)
    assert result["found"] == []
    assert result["badges"][-1][1] == {"className": "badge b-mut", "text": TAG}


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not installed")
def test_inspector_and_records_show_explicit_bit_margins_not_strong() -> None:
    store, targets = load_synthetic_targets()
    cert_rows = evaluate_certificates(store, targets)
    witness_rows = evaluate_witnesses()

    # Machine verdict enums and embedded payload outcome strings stay intact.
    assert any(row.verdict.outcome is Outcome.STRONG for row in cert_rows)
    assert all(row.inspector_payload["outcome"] == row.verdict.outcome.value for row in cert_rows)

    expected_labels = [verdict_margin_label(row.verdict) for row in cert_rows]
    assert expected_labels == [
        "+64.0 bits saved",
        "+88.0 bits saved",
        "+32.0 bits saved",
        "+116.5 excess bits",
        "+26.1 excess bits",
    ]

    inspector_html = render_inspector_section(cert_rows, targets) + verification_records(witness_rows)
    visible = _visible_text(inspector_html)
    assert not re.search(r"\bstrong\b", visible, re.I)
    for label in expected_labels:
        assert label in visible
    for w_row in witness_rows:
        assert verdict_margin_label(w_row.verdict) in visible

    records_txt = build_record_index(targets, cert_rows, has_summary=False, has_showcase=False)
    assert not re.search(r"\bstrong\b", records_txt, re.I)
    for label in expected_labels:
        assert label in records_txt

    # Client-side tab switching renders the exact same bit-margin badges plus non-passing controls.
    payloads = [row.inspector_payload for row in cert_rows]
    weak_mdl = {
        **payloads[0],
        "outcome": Outcome.WEAK.value,
        "score_mode": "mdl",
        "score_metrics": {**payloads[0]["score_metrics"], "bits_saved": -12.0},
    }
    weak_zero = {
        **payloads[3],
        "outcome": Outcome.WEAK.value,
        "score_mode": "excess",
        "score_metrics": {**payloads[3]["score_metrics"], "excess_bits": 0.0},
    }
    mismatch = {
        **payloads[0],
        "outcome": Outcome.MISMATCH.value,
        "replay_kind": ReplayKind.NONE.value,
    }
    result = _run_inspector_js([*payloads, weak_mdl, weak_zero, mismatch])
    assert result["found"] == []
    rendered_margin_badges = [pair[1] for pair in result["badges"]]
    assert rendered_margin_badges == [
        {"className": "badge b-info", "text": "+64.0 bits saved"},
        {"className": "badge b-info", "text": "+88.0 bits saved"},
        {"className": "badge b-info", "text": "+32.0 bits saved"},
        {"className": "badge b-info", "text": "+116.5 excess bits"},
        {"className": "badge b-info", "text": "+26.1 excess bits"},
        {"className": "badge b-order", "text": "weak (-12.0 bits)"},
        {"className": "badge b-order", "text": "weak (+0.0 bits)"},
        {"className": "badge b-none", "text": "mismatch"},
    ]


def test_non_passing_verdict_margin_formatting() -> None:
    weak_mdl = Verdict(
        outcome=Outcome.WEAK,
        evidence_bits=100.0,
        search_bits=112.0,
        mismatches=(),
        detail="literal copy",
        replay_kind=ReplayKind.EXACT_VALUES,
        mdl=MdlBreakdown(
            program_bits=112.0,
            patch_bits=0.0,
            total_bits=112.0,
            baseline_bits=100.0,
            bits_saved=-12.0,
        ),
    )
    weak_zero = Verdict(
        outcome=Outcome.WEAK,
        evidence_bits=34.0,
        search_bits=34.0,
        mismatches=(),
        detail="short",
        replay_kind=ReplayKind.EXACT_VALUES,
    )
    mismatch = Verdict(
        outcome=Outcome.MISMATCH,
        evidence_bits=0.0,
        search_bits=34.0,
        mismatches=(0,),
        detail="failed",
        replay_kind=ReplayKind.NONE,
    )
    assert verdict_margin_label(weak_mdl) == "weak (-12.0 bits)"
    assert verdict_margin_label(weak_zero) == "weak (+0.0 bits)"
    assert verdict_margin_label(mismatch) == "mismatch"
    assert "b-order" in margin_badge(weak_mdl) and "weak (-12.0 bits)" in outcome_cell(weak_mdl)
    assert "b-none" in margin_badge(mismatch) and "mismatch" in outcome_cell(mismatch)


def test_south_pole_target_keeps_digest_and_links_noaa_readme() -> None:
    target = load_target(SOUTH_POLE_TARGET)
    assert target.digest == SOUTH_POLE_DIGEST
    assert len(target.values) == 504
    assert NOAA_DATA_URL in target.source.locator
    assert NOAA_README_URL in target.source.locator

    page = target_page(SOUTH_POLE_TARGET, target)
    history_html = history(page, {}, {})
    assert f'<a href="{NOAA_DATA_URL}">{NOAA_DATA_URL}</a>' in history_html
    assert f'<a href="{NOAA_README_URL}">{NOAA_README_URL}</a>' in history_html
    # The independent starting path stays free of source provenance.
    start_html = start(page)
    assert NOAA_DATA_URL not in start_html
    assert NOAA_README_URL not in start_html


def test_embedded_json_cannot_open_or_close_a_tag() -> None:
    value = {"id": "<!--<script></script>" + TAG}
    text = safe_json_for_script(value)
    assert "<" not in text and json.loads(text) == value


@pytest.mark.parametrize("name", ["", "two\nlines", "a\u2028b"])
def test_record_names_are_one_line(name: str) -> None:
    """The site lists these names in plain text for agents, one record to a line."""
    target = next((ROOT / "targets/synthetic").glob("*.json"))
    raw = json.loads(target.read_text())
    del raw["digest"]
    with pytest.raises(TargetError):
        parse_target({**raw, "id": name})
    certificate = next((ROOT / "certificates/synthetic").glob("*.json"))
    with pytest.raises(CertificateError):
        parse_certificate({**json.loads(certificate.read_text()), "id": name})
