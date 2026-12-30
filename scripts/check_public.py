#!/usr/bin/env python3
"""Automated pre-publish privacy, leak, and static-site integrity check for Seed42.

Scans public repository paths for accidental private leaks (PMC IDs, DOIs, private
workspace path references, reveal salts, sealed witness identifiers/commitments, and
forbidden attribution/accusation wording in public site output) and, when `--check-site`
is passed, verifies required GitHub Pages files and local relative links in `site/`.

Standard library only. Exits 0 when clean, 1 on any finding, 2 on CLI usage errors.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from enum import Enum
from html.parser import HTMLParser
from pathlib import Path
from typing import Sequence
from urllib.parse import unquote, urlsplit

PUBLIC_SCAN_PATHS: tuple[str, ...] = (
    "AGENTS.md",
    "LICENSE",
    "seed42",
    "tools",
    "scripts",
    "docs",
    "README.md",
    "patterns",
    "targets",
    "certificates",
    "dgps",
    "notes",
    "witnesses",
    "benchmarks",
    "challenges",
    "tests",
    ".github",
    "pyproject.toml",
    "site",
)

REQUIRED_SITE_FILES: tuple[tuple[str, bool], ...] = (
    # (relative path under site/, require non-empty)
    ("index.html", True),
    ("activity.html", True),
    ("activity.js", True),
    ("join.txt", True),
    ("llms.txt", True),
    ("programs.txt", True),
    ("datasets.txt", True),
    ("datasets.json", True),
    ("credits.json", True),
    ("datasets/index.html", True),
    ("score.pyz", True),
    ("reference.txt", True),
    ("records.txt", True),
    ("challenges.md", True),
    ("404.html", True),
    (".nojekyll", False),
)

SKIP_DIR_NAMES: frozenset[str] = frozenset(
    {
        "__pycache__",
        ".pytest_cache",
        ".git",
        ".mypy_cache",
        ".ruff_cache",
        "node_modules",
    }
)

BINARY_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".pyc",
        ".pyo",
        ".o",
        ".so",
        ".a",
        ".dylib",
        ".dll",
        ".exe",
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".webp",
        ".ico",
        ".pdf",
        ".zip",
        ".pyz",
        ".gz",
        ".tar",
        ".woff",
        ".woff2",
    }
)

PMC_RE = re.compile(r"\bPMC\d{6,}\b", re.IGNORECASE)
DOI_RE = re.compile(r"(?<![0-9.])10\.\d{4,}/[^\s\"'<>)\]]*")
# A synthetic record describes made-up data, so it has no article to identify.
SYNTHETIC_RECORD_RE = re.compile(r"(?:targets|certificates|witnesses)/synthetic/[^/]+\.json\Z")
ARTICLE_ID_RE = re.compile(r"\bPMID\s*:?\s*\d{4,}\b|\barXiv\s*:?\s*\d{4}\.\d{4,5}\b|\barxiv\.org/abs/", re.IGNORECASE)
LEADS_RE = re.compile(r"(?<![A-Za-z0-9_-])leads[/\\]")

REVEAL_SALT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"salt\s*\(keep private[^)]*\)\s*:\s*[A-Za-z0-9_-]{8,}", re.IGNORECASE),
    re.compile(
        r"(?:reveal[_-]?)?salt[\"'`]?\s*[:=]\s*[\"'`]?[0-9a-fA-F]{16,}[\"'`]?",
        re.IGNORECASE,
    ),
    re.compile(r"[\"']reveal_salt[\"']\s*:\s*[\"'][^\"']+[\"']", re.IGNORECASE),
)

FORBIDDEN_UNCONDITIONAL_RE = re.compile(
    r"\b(?:"
    r"(?:committed|guilty\s+of)\s+(?:fraud|misconduct|fabrication)"
    r"|(?:fraudulent|fabricated|faked|fake|forged)\s+"
    r"(?:paper|study|data|dataset|table|numbers|results|authors?)"
    r"|(?:data|scientific|academic)\s+fraud"
    r"|paper\s+mill"
    r")\b",
    re.IGNORECASE,
)

FORBIDDEN_CONTEXTUAL_RE = re.compile(
    r"\b(?:"
    r"proves?\s+(?:fraud|intent|misconduct|fabrication)"
    r"|fraud|fraudulent|fabricated|faked|fake|cheating|cheated|hoax|scam"
    r")\b",
    re.IGNORECASE,
)

NEGATION_PREFIX_RE = re.compile(
    r"(?:"
    r"(?:does\s+not|doesn't|do\s+not|don't|cannot|can't|never|not)\s+"
    r"(?:prove|proves|claim|imply|allege|infer|write|call|accuse|mean|establish)?\s*$"
    r"|(?:does\s+not|doesn't|do\s+not|don't|cannot|can't|never)\s+"
    r"(?:prove|proves|claim|imply|allege|infer|write|call|accuse|mean|establish)"
    r"[^.!?;:\n]{0,30}$"
    r"|not\s+(?:a\s+)?(?:proof\s+of|claim\s+of|calibrated\s+probabilit)[^.!?;:\n]{0,30}$"
    r")",
    re.IGNORECASE,
)

JOIN_POLICY_QUOTE_RE = re.compile(
    r'(?:never\s+write\s+"fake"|"fabricated"\s+about\s+a\s+named\s+paper)',
    re.IGNORECASE,
)


class FindingKind(Enum):
    PMC_ID = "pmc_id"
    DOI = "doi"
    ARTICLE_ID = "article_id"
    LEADS_REFERENCE = "leads_reference"
    REVEAL_SALT = "reveal_salt"
    SEALED_WITNESS_LEAK = "sealed_witness_leak"
    FORBIDDEN_WORDING = "forbidden_wording"
    MISSING_SITE_FILE = "missing_site_file"
    BROKEN_SITE_LINK = "broken_site_link"


@dataclass(frozen=True)
class Finding:
    kind: FindingKind
    path: str
    line: int | None
    detail: str

    def format(self) -> str:
        loc = f"{self.path}:{self.line}" if self.line is not None else self.path
        return f"[{self.kind.value}] {loc}: {self.detail}"


@dataclass(frozen=True)
class CheckReport:
    scanned_files: int
    findings: tuple[Finding, ...]

    @property
    def ok(self) -> bool:
        return not self.findings


_SOCIAL_IMAGE_META_KEYS: frozenset[str] = frozenset(
    {
        "og:image",
        "og:image:url",
        "og:image:secure_url",
        "twitter:image",
    }
)


class _LinkExtractor(HTMLParser):
    """Extract link targets, href/src links and social-card image URLs from HTML."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.links: list[tuple[int, str, str]] = []
        self.meta_images: list[tuple[int, str, str]] = []
        self.anchors: set[str] = set()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self._collect(tag, attrs)

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self._collect(tag, attrs)

    def _collect(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        line, _ = self.getpos()
        attr_map: dict[str, str] = {}
        for name, value in attrs:
            if value is None:
                continue
            cleaned = value.strip()
            attr_map[name.lower()] = cleaned
            if name in ("href", "src"):
                self.links.append((line, name, cleaned))
            if name == "id" or (tag == "a" and name == "name"):
                self.anchors.add(value)
        if tag.lower() == "meta":
            meta_key = (attr_map.get("property") or attr_map.get("name") or "").lower()
            content = attr_map.get("content", "")
            if meta_key in _SOCIAL_IMAGE_META_KEYS and content:
                self.meta_images.append((line, meta_key, content))


def _rel_display(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def _is_text_file(path: Path) -> bool:
    if path.suffix.lower() in BINARY_EXTENSIONS:
        return False
    try:
        with path.open("rb") as fh:
            sample = fh.read(8192)
    except OSError:
        return False
    if b"\x00" in sample:
        return False
    return True


def _iter_public_files(
    root: Path,
    site_dir: Path | None,
    *,
    excluded_dirs: Sequence[Path] = (),
) -> list[Path]:
    files: list[Path] = []
    seen: set[Path] = set()
    root_resolved = root.resolve()
    resolved_excluded = {d.resolve() for d in excluded_dirs if d.exists()}

    def _add_path(target: Path, boundary: Path) -> None:
        if target.name in SKIP_DIR_NAMES or not target.exists():
            return
        resolved = target.resolve()
        if not resolved.is_relative_to(boundary):
            return
        # Prune the entire subtree before listing any of its entries. Only
        # load_sealed_tokens should open the legacy private blocklist.
        if any(resolved.is_relative_to(exc) for exc in resolved_excluded):
            return
        if target.is_file():
            if resolved not in seen and _is_text_file(target):
                seen.add(resolved)
                files.append(target)
        elif not target.is_symlink() and target.is_dir():
            for entry in sorted(target.iterdir()):
                _add_path(entry, boundary)

    for rel in PUBLIC_SCAN_PATHS:
        if rel == "site" and site_dir is not None:
            _add_path(site_dir, site_dir.resolve())
        else:
            _add_path(root / rel, root_resolved)

    return files


def load_sealed_tokens(sealed_dir: Path) -> tuple[str, ...]:
    """Collect filenames, stems, JSON IDs, and commitments from `witnesses/sealed/`."""
    if not sealed_dir.is_dir():
        return ()

    tokens: set[str] = set()
    for entry in sorted(sealed_dir.iterdir()):
        if not entry.is_file():
            continue
        if entry.name:
            tokens.add(entry.name)
        if entry.stem:
            tokens.add(entry.stem)
        if entry.suffix.lower() == ".json":
            try:
                raw = json.loads(entry.read_text(encoding="utf-8"))
            except (OSError, UnicodeDecodeError, json.JSONDecodeError):
                continue
            if isinstance(raw, dict):
                wid = raw.get("id")
                if isinstance(wid, str) and wid.strip():
                    tokens.add(wid.strip())
                top_commit = raw.get("commitment")
                if isinstance(top_commit, str) and top_commit.strip():
                    tokens.add(top_commit.strip())
                source = raw.get("source")
                if isinstance(source, dict):
                    src_commit = source.get("commitment")
                    if isinstance(src_commit, str) and src_commit.strip():
                        tokens.add(src_commit.strip())

    return tuple(sorted(tokens, key=lambda item: (-len(item), item)))


def _compile_sealed_pattern(tokens: Sequence[str]) -> re.Pattern[str] | None:
    if not tokens:
        return None
    parts: list[str] = []
    for tok in tokens:
        escaped = re.escape(tok)
        if len(tok) < 6:
            parts.append(rf"\b{escaped}\b")
        else:
            parts.append(escaped)
    return re.compile("|".join(parts), re.IGNORECASE)


_HEX64_RE = re.compile(r"\b[0-9a-fA-F]{64}\b")
_SEALED_PREFIX_RE = re.compile(r"sealed-[0-9a-zA-Z_-]+(?:\.[0-9a-zA-Z_-]+)?", re.IGNORECASE)
_HEX_CHARS = frozenset("0123456789abcdef")


@dataclass(frozen=True)
class _SealedMatcher:
    """Fast matcher for sealed witness filenames, IDs, and SHA-256 commitments."""

    hex64_tokens: frozenset[str]
    sealed_prefix_tokens: frozenset[str]
    fallback_re: re.Pattern[str] | None

    @classmethod
    def from_tokens(cls, tokens: Sequence[str]) -> _SealedMatcher:
        hex64: set[str] = set()
        sealed_prefix: set[str] = set()
        other: list[str] = []
        for tok in tokens:
            low = tok.lower()
            if len(low) == 64 and all(ch in _HEX_CHARS for ch in low):
                hex64.add(low)
            elif low.startswith("sealed-") and _SEALED_PREFIX_RE.fullmatch(low):
                sealed_prefix.add(low)
            else:
                other.append(tok)
        return cls(
            hex64_tokens=frozenset(hex64),
            sealed_prefix_tokens=frozenset(sealed_prefix),
            fallback_re=_compile_sealed_pattern(other),
        )

    @property
    def is_empty(self) -> bool:
        return not (self.hex64_tokens or self.sealed_prefix_tokens or self.fallback_re)

    def search(self, line: str) -> str | None:
        if self.sealed_prefix_tokens and "sealed-" in line.lower():
            for match in _SEALED_PREFIX_RE.finditer(line):
                cand = match.group(0)
                low = cand.lower()
                if low in self.sealed_prefix_tokens:
                    return cand
                stem = low.split(".", 1)[0]
                if stem in self.sealed_prefix_tokens:
                    return cand.split(".", 1)[0]
        if self.hex64_tokens:
            for match in _HEX64_RE.finditer(line):
                cand = match.group(0)
                if cand.lower() in self.hex64_tokens:
                    return cand
        if self.fallback_re is not None:
            fallback = self.fallback_re.search(line)
            if fallback is not None:
                return fallback.group(0)
        return None


def _summarize_secret_token(token: str) -> str:
    if len(token) > 20:
        return f"{token[:16]}... (len {len(token)})"
    return token


def _scan_text_lines(
    path: Path,
    rel_path: str,
    text: str,
    *,
    sealed_matcher: _SealedMatcher,
    is_site_file: bool,
) -> list[Finding]:
    findings: list[Finding] = []
    lines = text.splitlines()
    is_join_policy = path.name == "join.txt"
    is_synthetic_record = SYNTHETIC_RECORD_RE.fullmatch(rel_path) is not None

    for lineno, line in enumerate(lines, start=1):
        for match in PMC_RE.finditer(line):
            findings.append(
                Finding(
                    kind=FindingKind.PMC_ID,
                    path=rel_path,
                    line=lineno,
                    detail=f"PMC identifier found: {match.group(0)}",
                )
            )

        for match in DOI_RE.finditer(line):
            findings.append(
                Finding(
                    kind=FindingKind.DOI,
                    path=rel_path,
                    line=lineno,
                    detail=f"DOI string found: {match.group(0)}",
                )
            )

        if is_synthetic_record:
            for match in ARTICLE_ID_RE.finditer(line):
                findings.append(
                    Finding(
                        kind=FindingKind.ARTICLE_ID,
                        path=rel_path,
                        line=lineno,
                        detail=f"article identifier in a synthetic record: {match.group(0)}",
                    )
                )

        if LEADS_RE.search(line):
            findings.append(
                Finding(
                    kind=FindingKind.LEADS_REFERENCE,
                    path=rel_path,
                    line=lineno,
                    detail="private workspace path reference found",
                )
            )

        for salt_re in REVEAL_SALT_PATTERNS:
            if salt_re.search(line):
                findings.append(
                    Finding(
                        kind=FindingKind.REVEAL_SALT,
                        path=rel_path,
                        line=lineno,
                        detail="reveal salt pattern found",
                    )
                )
                break

        if not sealed_matcher.is_empty:
            sealed_hit = sealed_matcher.search(line)
            if sealed_hit is not None:
                findings.append(
                    Finding(
                        kind=FindingKind.SEALED_WITNESS_LEAK,
                        path=rel_path,
                        line=lineno,
                        detail=(
                            "sealed witness filename/ID/commitment leaked: "
                            f"{_summarize_secret_token(sealed_hit)}"
                        ),
                    )
                )

        if is_site_file:
            uncond = FORBIDDEN_UNCONDITIONAL_RE.search(line)
            if uncond is not None:
                findings.append(
                    Finding(
                        kind=FindingKind.FORBIDDEN_WORDING,
                        path=rel_path,
                        line=lineno,
                        detail=f"forbidden attribution/accusation wording: {uncond.group(0)!r}",
                    )
                )
            else:
                for ctx_match in FORBIDDEN_CONTEXTUAL_RE.finditer(line):
                    prefix = line[max(0, ctx_match.start() - 80) : ctx_match.start()]
                    allowed_disclaimer = NEGATION_PREFIX_RE.search(prefix) is not None
                    allowed_policy = is_join_policy and JOIN_POLICY_QUOTE_RE.search(line) is not None
                    if not (allowed_disclaimer or allowed_policy):
                        findings.append(
                            Finding(
                                kind=FindingKind.FORBIDDEN_WORDING,
                                path=rel_path,
                                line=lineno,
                                detail=(
                                    "forbidden attribution/accusation wording: "
                                    f"{ctx_match.group(0)!r}"
                                ),
                            )
                        )
                        break

    return findings


def _check_site_integrity(site_dir: Path, root: Path) -> list[Finding]:
    findings: list[Finding] = []
    site_resolved = site_dir.resolve()
    anchors: dict[Path, set[str]] = {}
    fragment_links: list[tuple[Path, str, Finding]] = []

    for rel_name, require_non_empty in REQUIRED_SITE_FILES:
        target = site_dir / rel_name
        display = _rel_display(target, root)
        if not target.is_file():
            findings.append(
                Finding(
                    kind=FindingKind.MISSING_SITE_FILE,
                    path=display,
                    line=None,
                    detail="required static site file is missing",
                )
            )
            continue
        if require_non_empty and target.stat().st_size == 0:
            findings.append(
                Finding(
                    kind=FindingKind.MISSING_SITE_FILE,
                    path=display,
                    line=None,
                    detail="required static site file is empty",
                )
            )

    for html_path in sorted(site_dir.rglob("*.html")):
        if not html_path.is_file():
            continue
        try:
            content = html_path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            findings.append(
                Finding(
                    kind=FindingKind.BROKEN_SITE_LINK,
                    path=_rel_display(html_path, root),
                    line=None,
                    detail=f"could not read HTML file: {exc}",
                )
            )
            continue

        parser = _LinkExtractor()
        parser.feed(content)
        parser.close()
        anchors[html_path.resolve()] = parser.anchors

        html_display = _rel_display(html_path, root)
        for line, attr, raw_url in parser.links:
            if not raw_url:
                continue
            parsed = urlsplit(raw_url)
            if parsed.scheme or parsed.netloc:
                continue
            decoded_path = unquote(parsed.path)
            if not decoded_path:
                candidate = html_path
            elif decoded_path.startswith("/"):
                stripped = decoded_path.lstrip("/")
                candidate = (
                    site_dir / "index.html" if not stripped else site_dir / stripped
                )
            else:
                candidate = html_path.parent / decoded_path

            try:
                resolved_candidate = candidate.resolve()
            except OSError:
                findings.append(
                    Finding(
                        kind=FindingKind.BROKEN_SITE_LINK,
                        path=html_display,
                        line=line,
                        detail=f"unresolvable local {attr}={raw_url!r}",
                    )
                )
                continue

            try:
                resolved_candidate.relative_to(site_resolved)
            except ValueError:
                findings.append(
                    Finding(
                        kind=FindingKind.BROKEN_SITE_LINK,
                        path=html_display,
                        line=line,
                        detail=f"local {attr}={raw_url!r} escapes site directory",
                    )
                )
                continue

            if resolved_candidate.is_dir():
                resolved_candidate = resolved_candidate / "index.html"
                if not resolved_candidate.is_file():
                    findings.append(
                        Finding(
                            kind=FindingKind.BROKEN_SITE_LINK,
                            path=html_display,
                            line=line,
                            detail=(
                                f"local {attr}={raw_url!r} points to directory "
                                "without index.html"
                            ),
                        )
                    )
                    continue
            elif not resolved_candidate.is_file():
                findings.append(
                    Finding(
                        kind=FindingKind.BROKEN_SITE_LINK,
                        path=html_display,
                        line=line,
                        detail=f"broken local {attr}={raw_url!r} (target does not exist)",
                    )
                )
                continue
            elif resolved_candidate.name == "og-card.png" and resolved_candidate.stat().st_size == 0:
                findings.append(
                    Finding(
                        kind=FindingKind.MISSING_SITE_FILE,
                        path=_rel_display(resolved_candidate, root),
                        line=line,
                        detail=f"referenced {attr}={raw_url!r} is empty",
                    )
                )

            fragment = unquote(parsed.fragment)
            if fragment and fragment.casefold() != "top" and resolved_candidate.suffix == ".html":
                fragment_links.append((resolved_candidate, fragment, Finding(
                    kind=FindingKind.BROKEN_SITE_LINK,
                    path=html_display,
                    line=line,
                    detail=f"missing HTML anchor for {attr}={raw_url!r}",
                )))

        og_card_checked = False
        for line, meta_key, raw_url in parser.meta_images:
            parsed = urlsplit(raw_url)
            decoded_path = unquote(parsed.path)
            if not parsed.scheme and not parsed.netloc:
                if not decoded_path:
                    continue
                if decoded_path.startswith("/"):
                    candidate = site_dir / decoded_path.lstrip("/")
                else:
                    candidate = html_path.parent / decoded_path
                try:
                    resolved_candidate = candidate.resolve()
                    resolved_candidate.relative_to(site_resolved)
                except (OSError, ValueError):
                    findings.append(
                        Finding(
                            kind=FindingKind.BROKEN_SITE_LINK,
                            path=html_display,
                            line=line,
                            detail=f"meta {meta_key}={raw_url!r} escapes site directory",
                        )
                    )
                    continue
                if not resolved_candidate.is_file():
                    findings.append(
                        Finding(
                            kind=FindingKind.MISSING_SITE_FILE,
                            path=_rel_display(resolved_candidate, root),
                            line=line,
                            detail=f"referenced by meta {meta_key}={raw_url!r} in {html_display} but missing",
                        )
                    )
                elif resolved_candidate.stat().st_size == 0:
                    findings.append(
                        Finding(
                            kind=FindingKind.MISSING_SITE_FILE,
                            path=_rel_display(resolved_candidate, root),
                            line=line,
                            detail=f"referenced by meta {meta_key}={raw_url!r} in {html_display} but empty",
                        )
                    )
            elif decoded_path.endswith("/og-card.png") or decoded_path == "og-card.png":
                if og_card_checked:
                    continue
                og_card_checked = True
                og_target = site_dir / "og-card.png"
                og_display = _rel_display(og_target, root)
                if not og_target.is_file():
                    findings.append(
                        Finding(
                            kind=FindingKind.MISSING_SITE_FILE,
                            path=og_display,
                            line=line,
                            detail=f"referenced by meta {meta_key}={raw_url!r} in {html_display} but missing",
                        )
                    )
                elif og_target.stat().st_size == 0:
                    findings.append(
                        Finding(
                            kind=FindingKind.MISSING_SITE_FILE,
                            path=og_display,
                            line=line,
                            detail=f"referenced by meta {meta_key}={raw_url!r} in {html_display} but empty",
                        )
                    )

    # Check forward references only after every page has been parsed.
    for target_page, fragment, failure in fragment_links:
        if fragment not in anchors.get(target_page, set()):
            findings.append(failure)
    return findings


def check_public_repo(
    root: Path,
    *,
    check_site: bool = False,
    site_dir: Path | None = None,
    sealed_dir: Path | None = None,
) -> CheckReport:
    """Run all public leak checks and optional site integrity checks."""
    resolved_root = root.resolve()
    resolved_site = (site_dir if site_dir is not None else resolved_root / "site").resolve()
    resolved_sealed = (
        sealed_dir if sealed_dir is not None else resolved_root / "witnesses" / "sealed"
    )

    sealed_tokens = load_sealed_tokens(resolved_sealed)
    sealed_matcher = _SealedMatcher.from_tokens(sealed_tokens)

    excluded = (resolved_root / "witnesses" / "sealed", resolved_sealed)
    public_files = _iter_public_files(resolved_root, resolved_site, excluded_dirs=excluded)
    findings: list[Finding] = []

    for path in public_files:
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue

        try:
            path.resolve().relative_to(resolved_site)
            is_site_file = True
        except ValueError:
            is_site_file = False

        rel_path = _rel_display(path, resolved_root)
        findings.extend(
            _scan_text_lines(
                path,
                rel_path,
                text,
                sealed_matcher=sealed_matcher,
                is_site_file=is_site_file,
            )
        )

    if check_site:
        findings.extend(_check_site_integrity(resolved_site, resolved_root))

    return CheckReport(scanned_files=len(public_files), findings=tuple(findings))


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Check public Seed42 files for private leaks and optionally verify "
            "static site integrity."
        )
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Repository root directory (defaults to parent of scripts/).",
    )
    parser.add_argument(
        "--check-site",
        action="store_true",
        help="Also verify the required site files and local links and anchors on every page.",
    )
    parser.add_argument(
        "--site-dir",
        type=Path,
        default=None,
        help="Optional override for the static site directory (default: <root>/site).",
    )
    parser.add_argument(
        "--sealed-dir",
        type=Path,
        default=None,
        help=(
            "Optional override for the sealed witness directory "
            "(default: <root>/witnesses/sealed)."
        ),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    report = check_public_repo(
        args.root,
        check_site=args.check_site,
        site_dir=args.site_dir,
        sealed_dir=args.sealed_dir,
    )
    if report.ok:
        mode = "public + site" if args.check_site else "public"
        print(f"OK ({mode}): scanned {report.scanned_files} files, 0 findings.")
        return 0

    for finding in report.findings:
        print(finding.format(), file=sys.stderr)
    print(
        f"FAILED: {len(report.findings)} finding(s) across {report.scanned_files} scanned files.",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
