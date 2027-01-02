"""Tests for scripts/check_public.py, package metadata, and release workflows."""

from __future__ import annotations

import importlib
import importlib.util
import inspect
import json
import subprocess
import sys
from datetime import date
from pathlib import Path
from typing import Any

import pytest

from scripts.credits import record_dates
from seed42.dgp import MAX_RECORD_BYTES

REPO_ROOT = Path(__file__).resolve().parent.parent
CHECK_PUBLIC_SCRIPT = REPO_ROOT / "scripts" / "check_public.py"
CHECK_PR_GUARD_SCRIPT = REPO_ROOT / "scripts" / "check_pr_guard.py"


def _load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


check_public = _load_module("seed42_check_public", CHECK_PUBLIC_SCRIPT)
check_pr_guard = _load_module("seed42_check_pr_guard", CHECK_PR_GUARD_SCRIPT)
FindingKind = check_public.FindingKind
ViolationKind = check_pr_guard.ViolationKind


def _make_clean_repo(tmp_path: Path, *, with_site: bool = True) -> Path:
    """Create a minimal clean synthetic repo tree for isolated check_public tests."""
    (tmp_path / "README.md").write_text("# Synthetic repo\n", encoding="utf-8")
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "notes.md").write_text("Synthetic notes only.\n", encoding="utf-8")
    (tmp_path / "witnesses" / "sealed").mkdir(parents=True)
    sealed_record = {
        "schema": "seed42/1",
        "id": "sealed-deadbeef1234",
        "source": {
            "kind": "sealed",
            "commitment": "a" * 64,
        },
        "disclosure": "sealed",
        "ranks": [1, 2, 3],
        "claim": {"kind": "rank", "stream": "r_mt:rnorm", "seed": 42, "skip_words": 0},
    }
    (tmp_path / "witnesses" / "sealed" / "sealed-deadbeef1234.json").write_text(
        json.dumps(sealed_record), encoding="utf-8"
    )

    if with_site:
        site = tmp_path / "site"
        (site / "data").mkdir(parents=True)
        (site / "data" / "summary.json").write_text('{"ok": true}\n', encoding="utf-8")
        (site / "join.txt").write_text(
            "It does not prove fraud or intent.\n"
            'Never write "fake", "fraud" or "fabricated" about a named paper.\n',
            encoding="utf-8",
        )
        (site / "datasets").mkdir()
        for name in ("activity.html", "activity.js", "corrections.js", "programs.txt", "datasets.txt", "datasets.json",
                     "datasets/index.html", "score.pyz",
                     "reference.txt", "DESIGN.md", "records.txt", "challenges.md", "credits.json"):
            (site / name).write_text("public fixture\n", encoding="utf-8")
        (site / "llms.txt").write_text("Seed42 synthetic index\n", encoding="utf-8")
        (site / "404.html").write_text(
            '<!doctype html><a href="index.html">Home</a>\n', encoding="utf-8"
        )
        (site / ".nojekyll").write_text("", encoding="utf-8")
        (site / "index.html").write_text(
            "<!doctype html>\n"
            "<html><head>"
            '<link rel="icon" href="data:image/svg+xml,<svg></svg>">'
            "</head><body>\n"
            "<p>A replay shows what a program can print. It does not prove fraud.</p>\n"
            '<a href="#top">Top</a>\n'
            '<a href="join.txt">Join</a>\n'
            '<a href="/llms.txt">LLMs</a>\n'
            '<a href="data/summary.json?v=1">Summary</a>\n'
            '<a href="https://example.org/docs">External</a>\n'
            "</body></html>\n",
            encoding="utf-8",
        )
    return tmp_path


def test_real_repo_passes_public_leak_check() -> None:
    report = check_public.check_public_repo(REPO_ROOT, check_site=False)
    assert report.scanned_files > 0
    assert report.ok, "\n".join(f.format() for f in report.findings)

    proc = subprocess.run(
        [sys.executable, str(CHECK_PUBLIC_SCRIPT)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


@pytest.mark.parametrize(
    ("rel_path", "planted_line", "expected_kind"),
    [
        ("docs/leak.md", f"See PMC{'9876543'} for details.", FindingKind.PMC_ID),
        ("docs/leak.md", f"DOI: 10.{'1371'}/journal.pone.0123456", FindingKind.DOI),
        (
            "docs/leak.md",
            "Check " + "leads" + "/round-zero/notes.txt",
            FindingKind.LEADS_REFERENCE,
        ),
        (
            "docs/leak.md",
            f"salt (keep private, needed for the reveal): {'0123456789abcdef' * 2}",
            FindingKind.REVEAL_SALT,
        ),
        (
            "docs/leak.json",
            '{"salt": "' + "fedcba9876543210" * 2 + '"}',
            FindingKind.REVEAL_SALT,
        ),
        (
            "docs/leak.md",
            "Reference to " + "sealed-" + "deadbeef1234",
            FindingKind.SEALED_WITNESS_LEAK,
        ),
        (
            "docs/leak.md",
            "Commitment " + ("a" * 64),
            FindingKind.SEALED_WITNESS_LEAK,
        ),
        (
            "site/index.html",
            "<p>This dataset proves fraud by the authors.</p>",
            FindingKind.FORBIDDEN_WORDING,
        ),
        (
            "site/index.html",
            "<p>The table contains fabricated numbers.</p>",
            FindingKind.FORBIDDEN_WORDING,
        ),
    ],
)
def test_planted_leaks_are_detected(
    tmp_path: Path, rel_path: str, planted_line: str, expected_kind: Any
) -> None:
    repo = _make_clean_repo(tmp_path)
    target = repo / rel_path
    existing = target.read_text(encoding="utf-8") if target.exists() else ""
    target.write_text(existing + "\n" + planted_line + "\n", encoding="utf-8")

    report = check_public.check_public_repo(repo, check_site=False)
    assert not report.ok
    matching = [f for f in report.findings if f.kind == expected_kind and f.path == rel_path]
    assert matching, f"expected {expected_kind} in {rel_path}, got {report.findings}"
    assert matching[0].line is not None


@pytest.mark.parametrize("article", ["PMID" + ": 12345678", "arXiv" + ":2101.00001"])
def test_synthetic_records_cannot_point_to_an_article(tmp_path: Path, article: str) -> None:
    root = _make_clean_repo(tmp_path, with_site=False)
    (root / "README.md").write_text(f"Method from {article}\n", encoding="utf-8")
    folder = root / "targets" / "synthetic"
    folder.mkdir(parents=True)
    (folder / "case.v1.json").write_text(json.dumps({"source": {"citation": article}}), encoding="utf-8")
    report = check_public.check_public_repo(root, check_site=False)
    assert [(f.kind, f.path) for f in report.findings] == [
        (FindingKind.ARTICLE_ID, "targets/synthetic/case.v1.json")
    ]


def test_cli_exits_nonzero_on_planted_leak(tmp_path: Path) -> None:
    repo = _make_clean_repo(tmp_path)
    (repo / "README.md").write_text(f"Leaked PMC{'1234567'}\n", encoding="utf-8")

    proc = subprocess.run(
        [sys.executable, str(CHECK_PUBLIC_SCRIPT), "--root", str(repo)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1
    assert "pmc_id" in proc.stderr


@pytest.mark.parametrize(
    ("rel_path", "planted_line", "expected_kind"),
    [
        ("AGENTS.md", f"Leaked PMC{'7654321'} in agent guide", FindingKind.PMC_ID),
        ("targets/published/case.v1.json", f'{{"citation": "PMC{"8765432"}"}}', FindingKind.PMC_ID),
        ("witnesses/real/case.json", "Commitment " + ("a" * 64), FindingKind.SEALED_WITNESS_LEAK),
    ],
)
def test_widened_public_scan_catches_non_synthetic_dirs_and_agents_md(
    tmp_path: Path, rel_path: str, planted_line: str, expected_kind: Any
) -> None:
    repo = _make_clean_repo(tmp_path)
    target = repo / rel_path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(planted_line + "\n", encoding="utf-8")

    report = check_public.check_public_repo(repo, check_site=False)
    assert not report.ok
    assert any(f.kind == expected_kind and f.path == rel_path for f in report.findings)
    # witnesses/sealed/ itself remains excluded from scanning while still supplying blocklist tokens.
    assert not any(f.path.startswith("witnesses/sealed/") for f in report.findings)


def test_site_integrity_checks(tmp_path: Path) -> None:
    repo = _make_clean_repo(tmp_path, with_site=True)

    clean_report = check_public.check_public_repo(repo, check_site=True)
    assert clean_report.ok, "\n".join(f.format() for f in clean_report.findings)

    # Missing required site file
    (repo / "site" / "llms.txt").unlink()
    missing_report = check_public.check_public_repo(repo, check_site=True)
    assert any(
        f.kind == FindingKind.MISSING_SITE_FILE and f.path == "site/llms.txt"
        for f in missing_report.findings
    )
    (repo / "site" / "llms.txt").write_text("Restored\n", encoding="utf-8")

    # Broken local link + path traversal link in site/index.html
    index_path = repo / "site" / "index.html"
    index_path.write_text(
        index_path.read_text(encoding="utf-8")
        + '<a href="data/missing.json">Broken</a>\n'
        + '<script src="../README.md"></script>\n',
        encoding="utf-8",
    )
    broken_report = check_public.check_public_repo(repo, check_site=True)
    broken_links = [f for f in broken_report.findings if f.kind == FindingKind.BROKEN_SITE_LINK]
    assert len(broken_links) == 2


def test_links_follow_moved_sections_across_pages(tmp_path: Path) -> None:
    repo = _make_clean_repo(tmp_path)
    site = repo / "site"
    directory = site / "examples"
    directory.mkdir()
    (directory / "index.html").write_text(
        '<a href="../index.html#questions">Old location</a>\n'
        '<a href="survey.html?day=3#third%2Danswer">New location</a>\n'
        '<a id="list" href="#list">Index</a>\n'
    )
    (directory / "survey.html").write_text(
        '<a id="third-answer" href="./#list">Back</a>\n'
        '<a href="#missing">More</a>\n'
    )
    report = check_public.check_public_repo(repo, check_site=True)
    assert {(issue.path, issue.line) for issue in report.findings
            if issue.kind is FindingKind.BROKEN_SITE_LINK} == {
        ("site/examples/index.html", 1),
        ("site/examples/survey.html", 2),
    }


def test_site_og_card_and_binary_png_handling(tmp_path: Path) -> None:
    repo = _make_clean_repo(tmp_path, with_site=True)
    # Minimal valid binary PNG header + non-UTF-8 bytes in docs/assets/ and site/
    png_bytes = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\xff\xfe\x80\x81"
    (repo / "docs" / "assets").mkdir(parents=True)
    (repo / "docs" / "assets" / "og-card.png").write_bytes(png_bytes)

    index_path = repo / "site" / "index.html"
    base_html = index_path.read_text(encoding="utf-8")
    og_meta = (
        '<meta property="og:image" content="https://seed42.beatarxiv.org/og-card.png">\n'
        '<meta name="twitter:image" content="https://seed42.beatarxiv.org/og-card.png">\n'
    )
    index_path.write_text(base_html.replace("</head>", og_meta + "</head>"), encoding="utf-8")

    # Missing site/og-card.png must fail --check-site
    missing = check_public.check_public_repo(repo, check_site=True)
    assert any(
        f.kind == FindingKind.MISSING_SITE_FILE and f.path == "site/og-card.png"
        for f in missing.findings
    )

    # Empty site/og-card.png must also fail --check-site
    (repo / "site" / "og-card.png").write_bytes(b"")
    empty = check_public.check_public_repo(repo, check_site=True)
    assert any(
        f.kind == FindingKind.MISSING_SITE_FILE and f.path == "site/og-card.png"
        for f in empty.findings
    )

    # Non-empty binary PNG in both docs/assets/ and site/ passes cleanly
    (repo / "site" / "og-card.png").write_bytes(png_bytes)
    ok_report = check_public.check_public_repo(repo, check_site=True)
    assert ok_report.ok, "\n".join(f.format() for f in ok_report.findings)

    # A valid default card must not hide a broken preview for a specific example.
    example = '<meta name="twitter:image" content="https://seed42.beatarxiv.org/og-one-line.png">'
    index_path.write_text(base_html.replace("</head>", og_meta + example + "</head>"), encoding="utf-8")
    result = check_public.check_public_repo(repo, check_site=True)
    assert {(f.kind, f.path) for f in result.findings} == {
        (FindingKind.MISSING_SITE_FILE, "site/og-one-line.png"),
    }

    # Relative og:image escaping site/ must be rejected
    index_path.write_text(
        base_html.replace("</head>", '<meta property="og:image" content="../og-card.png"></head>'),
        encoding="utf-8",
    )
    escaped = check_public.check_public_repo(repo, check_site=True)
    assert any(f.kind == FindingKind.BROKEN_SITE_LINK for f in escaped.findings)


def test_license_and_pyproject_metadata_and_console_scripts() -> None:
    license_path = REPO_ROOT / "LICENSE"
    assert license_path.is_file()
    license_text = license_path.read_text(encoding="utf-8")
    assert "Apache License" in license_text
    assert "Version 2.0, January 2004" in license_text
    assert "Copyright 2026 Alexander Richard Towell <lex@metafunctor.com>" in license_text

    pyproject_path = REPO_ROOT / "pyproject.toml"
    assert pyproject_path.is_file()

    if sys.version_info >= (3, 11):
        import tomllib

        data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
        project = data["project"]
        assert project["name"] == "seed42"
        assert project["license"] == {"text": "Apache-2.0"}
        assert project["dependencies"] == []
        assert project["urls"]["Homepage"] == "https://seed42.beatarxiv.org/"
        assert project["urls"]["Repository"] == "https://github.com/beatarxiv/seed42"
        assert any(a["email"] == "lex@metafunctor.com" for a in project["authors"])
        assert data["tool"]["pytest"]["ini_options"]["testpaths"] == ["tests"]

        for script_name, target in project.get("scripts", {}).items():
            module_name, attr_name = target.split(":", 1)
            mod = importlib.import_module(module_name)
            fn = getattr(mod, attr_name)
            sig = inspect.signature(fn)
            required = [
                p
                for p in sig.parameters.values()
                if p.default is inspect.Parameter.empty
                and p.kind
                in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            ]
            assert not required, f"console script {script_name!r} ({target}) requires args: {required}"


def test_github_workflows_invoke_site_and_public_checks() -> None:
    ci_text = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    pages_text = (REPO_ROOT / ".github" / "workflows" / "pages.yml").read_text(encoding="utf-8")

    for required_cmd in (
        "make -C tools",
        "pytest",
        "seed42.verify witnesses/synthetic/*.json",
        "seed42.verify --targets targets/synthetic certificates/synthetic/*.json",
        "seed42.shapes witnesses/synthetic certificates/synthetic",
        "scripts/build_site.py",
        "scripts/check_public.py --check-site",
        "scripts/check_pr_guard.py",
        "persist-credentials: false",
    ):
        assert required_cmd in ci_text

    for required_step in (
        "scripts/build_site.py",
        "scripts/check_public.py --check-site",
        "actions/upload-pages-artifact",
        "actions/deploy-pages",
    ):
        assert required_step in pages_text

    # The job that builds contributed records must not hold the credentials that publish the site.
    before_deploy, deploy = pages_text.split("\n  deploy:\n")
    for grant in ("pages: write", "id-token: write"):
        assert grant in deploy and grant not in before_deploy


def _git_run(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=repo,
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def test_activity_dates_follow_publication_not_edits_or_shallow_checkout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = tmp_path / "repo"
    (repo / "dgps").mkdir(parents=True)
    _git_run(repo, "init", "-b", "main")
    _git_run(repo, "config", "user.email", "test@example.com")
    _git_run(repo, "config", "user.name", "Test User")
    record = repo / "dgps" / "example.json"
    for stamp in ("2026-12-01", "2026-12-03"):
        record.write_text(json.dumps({"date": stamp}))
        monkeypatch.setenv("GIT_COMMITTER_DATE", stamp + "T12:00:00Z")
        _git_run(repo, "add", "dgps")
        _git_run(repo, "commit", "-m", "Record example")
    assert record_dates(repo) == {"dgps/example.json": date(2026, 12, 1)}
    _git_run(tmp_path, "clone", "--depth=1", repo.as_uri(), "shallow")
    assert not record_dates(tmp_path / "shallow")


def test_pr_guard_enforces_protected_paths_immutability_and_private_boundaries(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git_run(repo, "init", "-b", "main")
    _git_run(repo, "config", "user.email", "test@example.com")
    _git_run(repo, "config", "user.name", "Test User")

    (repo / "scripts").mkdir()
    (repo / "scripts" / "check_public.py").write_text("# guard\n", encoding="utf-8")
    (repo / "targets" / "synthetic").mkdir(parents=True)
    (repo / "targets" / "synthetic" / "existing-case.v1.json").write_text("{}\n", encoding="utf-8")
    (repo / "dgps").mkdir()
    (repo / "dgps" / "prior.json").write_text("{}\n", encoding="utf-8")
    _git_run(repo, "add", ".")
    _git_run(repo, "commit", "-m", "base")
    base_sha = _git_run(repo, "rev-parse", "HEAD")

    # 1. Outside PRs can add independent contributions.
    _git_run(repo, "checkout", "-b", "ok-synthetic", base_sha)
    (repo / "certificates" / "synthetic").mkdir(parents=True)
    (repo / "certificates" / "synthetic" / "new-synthetic-cert.json").write_text("{}\n", encoding="utf-8")
    (repo / "challenges" / "submissions").mkdir(parents=True)
    (repo / "challenges" / "submissions" / "open-1234-solver.json").write_text("{}\n", encoding="utf-8")
    (repo / "dgps" / "new-fit.json").write_text("{}\n", encoding="utf-8")
    (repo / "notes").mkdir()
    (repo / "notes" / "follow-up.json").write_text("{}\n", encoding="utf-8")
    _git_run(repo, "add", ".")
    _git_run(repo, "commit", "-m", "add synthetic cert")
    ok_sha = _git_run(repo, "rev-parse", "HEAD")
    ok_report = check_pr_guard.check_pr_guard(repo, base_sha, ok_sha, is_maintainer=False)
    assert ok_report.ok

    for i in range(check_pr_guard.MAX_NEW_DGPS):
        (repo / "dgps" / f"more-{i}.json").write_text("{}\n", encoding="utf-8")
    _git_run(repo, "add", ".")
    _git_run(repo, "commit", "-m", "oversized batch")
    batch = check_pr_guard.check_pr_guard(repo, base_sha, "HEAD")
    assert any(v.kind is ViolationKind.TOO_MANY_DGPS for v in batch.violations)

    # 2. Outside PR touching protected infra + modifying existing target fails with typed kinds.
    _git_run(repo, "checkout", "-b", "bad-outside", base_sha)
    (repo / "dgps" / "prior.json").write_text("{} {}\n", encoding="utf-8")
    (repo / "dgps" / "oversized.json").write_bytes(b" " * (MAX_RECORD_BYTES + 1))
    (repo / "scripts" / "check_public.py").write_text("# weakened\n", encoding="utf-8")
    (repo / "targets" / "synthetic" / "existing-case.v1.json").write_text('{"tampered": true}\n', encoding="utf-8")
    (repo / "challenges" / "open").mkdir(parents=True)
    (repo / "challenges" / "open" / "manifest.json").write_text("{}\n", encoding="utf-8")
    (repo / "targets" / "empirical").mkdir(parents=True)
    (repo / "targets" / "empirical" / "new-series.v1.json").write_text("{}\n", encoding="utf-8")
    _git_run(repo, "add", ".")
    _git_run(repo, "commit", "-m", "tamper")
    bad_sha = _git_run(repo, "rev-parse", "HEAD")
    bad_report = check_pr_guard.check_pr_guard(repo, base_sha, bad_sha, is_maintainer=False)
    assert not bad_report.ok
    kinds = {(v.path, v.kind) for v in bad_report.violations}
    assert ("dgps/prior.json", ViolationKind.IMMUTABLE_RECORD) in kinds
    assert ("dgps/oversized.json", ViolationKind.OVERSIZE_DGP) in kinds
    assert ("scripts/check_public.py", ViolationKind.PROTECTED_PATH) in kinds
    assert ("targets/synthetic/existing-case.v1.json", ViolationKind.IMMUTABLE_RECORD) in kinds
    assert ("challenges/open/manifest.json", ViolationKind.OUTSIDE_ALLOWLIST) in kinds
    assert ("targets/empirical/new-series.v1.json", ViolationKind.OUTSIDE_ALLOWLIST) in kinds

    # A record about a published source cannot enter through a synthetic folder.
    _git_run(repo, "checkout", "-b", "bad-source", base_sha)
    (repo / "witnesses" / "synthetic").mkdir(parents=True)
    for name, record in (
        ("targets/synthetic/made-up.v1.json", {"source": {"kind": "synthetic"}}),
        ("targets/synthetic/named.v1.json", {"source": {"kind": "published"}}),
        ("witnesses/synthetic/named.json", {"source": {"kind": "published"}}),
        ("witnesses/synthetic/unstated.json", {}),
    ):
        (repo / name).write_text(json.dumps(record), encoding="utf-8")
    (repo / "targets/synthetic/large.v1.json").write_bytes(b" " * (check_pr_guard.MAX_RECORD_BYTES + 1))
    _git_run(repo, "add", ".")
    _git_run(repo, "commit", "-m", "named source")
    report = check_pr_guard.check_pr_guard(repo, base_sha, "HEAD")
    assert {(v.path, v.kind) for v in report.violations} == {
        ("targets/synthetic/named.v1.json", ViolationKind.SOURCE_NOT_SYNTHETIC),
        ("witnesses/synthetic/named.json", ViolationKind.SOURCE_NOT_SYNTHETIC),
        ("witnesses/synthetic/unstated.json", ViolationKind.SOURCE_NOT_SYNTHETIC),
        ("targets/synthetic/large.v1.json", ViolationKind.OVERSIZE_RECORD),
    }

    # 3. Committing under witnesses/sealed/ is rejected even for maintainers.
    _git_run(repo, "checkout", "-b", "bad-sealed", base_sha)
    (repo / "witnesses" / "sealed").mkdir(parents=True)
    (repo / "witnesses" / "sealed" / "sealed-0123456789ab.json").write_text("{}\n", encoding="utf-8")
    _git_run(repo, "add", "-f", ".")
    _git_run(repo, "commit", "-m", "accidental sealed commit")
    sealed_sha = _git_run(repo, "rev-parse", "HEAD")
    sealed_report = check_pr_guard.check_pr_guard(repo, base_sha, sealed_sha, is_maintainer=True)
    assert not sealed_report.ok
    assert sealed_report.violations[0].kind is ViolationKind.FORBIDDEN_PRIVATE_PATH
