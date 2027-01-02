#!/usr/bin/env python3
"""Trusted-base PR guard for Seed42.

CI executes this script from the protected base commit, never from the PR head.
It rejects private/sealed path commits for every PR and restricts outside PRs to
append-only public records so untrusted PRs cannot
modify the verifier, leak scanner, CI workflows, or existing pinned targets.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

# Stable GitHub account IDs for the maintainers queelius and mf-chait[bot], respectively.
MAINTAINER_IDS: frozenset[str] = frozenset({"1896674", "376172434"})
REGULAR_FILE_MODE = "100644"
MAX_NEW_DGPS = 16
# Mirror the scorer without importing the package in the trusted-base guard.
MAX_DGP_BYTES = 128 * 1024
MAX_RECORD_BYTES = 1024 * 1024

_SLUG = r"[a-z0-9][a-z0-9-]{2,80}"

# Append-only public records that outside PRs may add (status A).
ALLOW_NEW_RECORDS: tuple[re.Pattern[str], ...] = (
    re.compile(rf"^targets/synthetic/{_SLUG}\.v[1-9][0-9]*\.json\Z"),
    re.compile(rf"^certificates/synthetic/{_SLUG}\.json\Z"),
    re.compile(rf"^witnesses/synthetic/{_SLUG}\.json\Z"),
    re.compile(rf"^dgps/{_SLUG}\.json\Z"),
    re.compile(rf"^notes/{_SLUG}\.json\Z"),
    re.compile(rf"^challenges/submissions/{_SLUG}\.json\Z"),
)

# Records here name their source. Until named sources open, they must say it is synthetic.
SYNTHETIC_SOURCE_PREFIXES: tuple[str, ...] = ("targets/synthetic/", "witnesses/synthetic/")

# Paths forbidden for EVERY PR (including maintainers).
FORBIDDEN_TOP_DIRS: frozenset[str] = frozenset({"leads"})
FORBIDDEN_EXACT_PATHS: frozenset[str] = frozenset({"HANDOFF.local.md"})
FORBIDDEN_PREFIX_PARTS: tuple[tuple[str, ...], ...] = (("witnesses", "sealed"),)

# Protected infrastructure paths that outside PRs must never touch.
PROTECTED_PREFIXES: tuple[str, ...] = (
    ".github/",
    "scripts/",
    "seed42/",
    "tools/",
    "docs/",
    "patterns/",
    "tests/",
)
PROTECTED_EXACT: frozenset[str] = frozenset(
    {
        ".gitignore",
        "AGENTS.md",
        "LICENSE",
        "README.md",
        "pyproject.toml",
    }
)


class ViolationKind(str, Enum):
    FORBIDDEN_PRIVATE_PATH = "forbidden_private_path"
    PROTECTED_PATH = "protected_path"
    IMMUTABLE_RECORD = "immutable_record"
    DISALLOWED_STATUS = "disallowed_status"
    DISALLOWED_FILE_MODE = "disallowed_file_mode"
    OUTSIDE_ALLOWLIST = "outside_allowlist"
    TOO_MANY_DGPS = "too_many_dgps"
    OVERSIZE_DGP = "oversize_dgp"
    OVERSIZE_RECORD = "oversize_record"
    SOURCE_NOT_SYNTHETIC = "source_not_synthetic"


@dataclass(frozen=True)
class GuardViolation:
    kind: ViolationKind
    path: str
    detail: str

    def format(self) -> str:
        return f"[{self.kind.value}] {self.path}: {self.detail}"


@dataclass(frozen=True)
class GuardReport:
    violations: tuple[GuardViolation, ...]

    @property
    def ok(self) -> bool:
        return not self.violations


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=repo,
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout


def changed_files(repo: Path, base_sha: str, head_sha: str) -> list[tuple[str, str]]:
    """Return (status, path) pairs from merge-base(base_sha, head_sha) to head_sha."""
    out = _git(repo, "diff", "--name-status", "--no-renames", "-z", f"{base_sha}...{head_sha}")
    fields = out.split("\0")
    if fields and fields[-1] == "":
        fields.pop()
    return list(zip(fields[0::2], fields[1::2]))


def _file_mode(repo: Path, rev: str, path: str) -> str:
    out = _git(repo, "ls-tree", rev, "--", path).split()
    return out[0] if out else ""


def _says_synthetic(text: str) -> bool:
    try:
        return json.loads(text)["source"]["kind"] == "synthetic"
    except (ValueError, KeyError, TypeError, RecursionError):
        return False


def _is_forbidden_private_path(path: str) -> bool:
    parts = tuple(p for p in path.split("/") if p)
    if not parts:
        return False
    if path in FORBIDDEN_EXACT_PATHS:
        return True
    if parts[0] in FORBIDDEN_TOP_DIRS:
        return True
    for prefix in FORBIDDEN_PREFIX_PARTS:
        if parts[: len(prefix)] == prefix:
            return True
    return False


def _is_protected_path(path: str) -> bool:
    if path in PROTECTED_EXACT:
        return True
    return any(path.startswith(prefix) for prefix in PROTECTED_PREFIXES)


def _matches_record_allowlist(path: str) -> bool:
    return any(pattern.fullmatch(path) for pattern in ALLOW_NEW_RECORDS)


def check_pr_guard(
    repo: Path,
    base_sha: str,
    head_sha: str,
    *,
    is_maintainer: bool = False,
) -> GuardReport:
    """Validate all paths changed between base_sha and head_sha."""
    changes = changed_files(repo, base_sha, head_sha)
    violations: list[GuardViolation] = []
    # Bound new replay work before checking out an outside contribution.
    if not is_maintainer and sum(path.startswith("dgps/") for _, path in changes) > MAX_NEW_DGPS:
        return GuardReport((GuardViolation(
            ViolationKind.TOO_MANY_DGPS, "dgps/", f"at most {MAX_NEW_DGPS} new DGPs per outside PR",
        ),))

    for status, path in changes:
        if _is_forbidden_private_path(path):
            violations.append(
                GuardViolation(
                    kind=ViolationKind.FORBIDDEN_PRIVATE_PATH,
                    path=path,
                    detail="private or sealed workspace paths must never be committed in a PR",
                )
            )
            continue

        if is_maintainer:
            continue

        if status not in ("A", "M"):
            violations.append(
                GuardViolation(
                    kind=ViolationKind.DISALLOWED_STATUS,
                    path=path,
                    detail=f"outside PRs may only add files (got git status {status!r})",
                )
            )
            continue

        mode = _file_mode(repo, head_sha, path)
        if mode != REGULAR_FILE_MODE:
            violations.append(
                GuardViolation(
                    kind=ViolationKind.DISALLOWED_FILE_MODE,
                    path=path,
                    detail=f"only regular non-executable files ({REGULAR_FILE_MODE}) are allowed (got {mode or 'missing'})",
                )
            )
            continue

        if _is_protected_path(path):
            violations.append(
                GuardViolation(
                    kind=ViolationKind.PROTECTED_PATH,
                    path=path,
                    detail="protected infrastructure or policy path cannot be changed by an outside PR",
                )
            )
            continue

        if _matches_record_allowlist(path):
            if status == "A":
                size = int(_git(repo, "cat-file", "-s", f"{head_sha}:{path}"))
                small = path.startswith(("dgps/", "notes/", "challenges/submissions/"))
                limit = MAX_DGP_BYTES if small else MAX_RECORD_BYTES
                if size > limit:
                    violations.append(GuardViolation(
                        ViolationKind.OVERSIZE_DGP if small else ViolationKind.OVERSIZE_RECORD,
                        path, f"{size} bytes exceeds {limit}",
                    ))
                elif path.startswith(SYNTHETIC_SOURCE_PREFIXES) and not _says_synthetic(
                    _git(repo, "cat-file", "blob", f"{head_sha}:{path}")
                ):
                    violations.append(GuardViolation(
                        ViolationKind.SOURCE_NOT_SYNTHETIC, path,
                        "a record in this folder needs source.kind 'synthetic'",
                    ))
            if status != "A":
                violations.append(
                    GuardViolation(
                        kind=ViolationKind.IMMUTABLE_RECORD,
                        path=path,
                        detail="existing public records are immutable",
                    )
                )
            continue

        detail = (
            "empirical targets are added by maintainers; suggest a public archive "
            "via the suggest-dataset issue (see docs/programs.txt)"
            if path.startswith("targets/empirical/")
            else "path is outside the public record allowlist for outside PRs"
        )
        violations.append(
            GuardViolation(
                kind=ViolationKind.OUTSIDE_ALLOWLIST,
                path=path,
                detail=detail,
            )
        )

    return GuardReport(violations=tuple(violations))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-sha", required=True)
    parser.add_argument("--head-sha", required=True)
    parser.add_argument("--head-repo", default="")
    parser.add_argument("--base-repo", default="")
    args = parser.parse_args(argv)

    author_id = os.environ.get("PR_AUTHOR_ID", "")
    is_maintainer = bool(
        author_id in MAINTAINER_IDS
        and args.head_repo
        and args.base_repo
        and (
            args.head_repo == args.base_repo
            or os.environ.get("HEAD_OWNER_ID", "") == author_id
        )
    )
    report = check_pr_guard(
        Path.cwd(),
        args.base_sha,
        args.head_sha,
        is_maintainer=is_maintainer,
    )
    if not report.ok:
        for violation in report.violations:
            print(f"::error::{violation.format()}", file=sys.stderr)
        return 1
    if is_maintainer:
        print("OK: maintainer PR; no forbidden private or sealed paths touched.")
    else:
        print("OK: outside PR touches only new allowlisted public records.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
