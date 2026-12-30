"""Names chosen by contributors must stay text on the certificate inspector page."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from scripts.build_site import evaluate_certificates, load_synthetic_targets, safe_json_for_script
from seed42.certificate import CertificateError, parse_certificate
from seed42.target import TargetError, parse_target

ROOT = Path(__file__).resolve().parent.parent
TAG = '<img src=x onerror="alert(1)">'


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not installed")
def test_inspector_shows_certificate_and_target_names_as_text() -> None:
    store, targets = load_synthetic_targets()
    payloads = [row.inspector_payload for row in evaluate_certificates(store, targets)]
    for payload in payloads:
        payload["id"] = payload["target"]["id"] = TAG
    source = (ROOT / "scripts/examples.js").read_text(encoding="utf-8")
    out = subprocess.run(
        ["node", str(ROOT / "tests/inspector_page.js")], text=True, capture_output=True, check=True,
        input=json.dumps([source, safe_json_for_script(payloads)]),
    )
    assert json.loads(out.stdout) == {"clicked": len(payloads), "found": []}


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
