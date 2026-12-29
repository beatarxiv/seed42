"""Publish the BeatArXiv v1 feed from the same records as the optional histories."""

from __future__ import annotations

import re
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass
from enum import Enum
from hashlib import sha256
from pathlib import Path, PurePosixPath
from textwrap import shorten

from scripts.layout import PAGES_URL
from scripts.publish_datasets import Page, write_json
from seed42.dgp import DGPError, read_record
from seed42.program import decode_program


class Kind(str, Enum):
    DATASET = "dataset"
    PROGRAM = "program"
    SOLUTION = "solution"
    NOTE = "note"


class Status(str, Enum):
    REPORTED = "reported"
    SCORED = "scored"
    VERIFIED = "verified"
    WITHDRAWN = "withdrawn"


class Attribution(str, Enum):
    CLAIMED = "claimed"
    AUTHENTICATED = "authenticated"


@dataclass(frozen=True)
class Byline:
    handle: str | None
    withdrawal: str | None


@dataclass(frozen=True)
class Contribution:
    id: str
    kind: Kind
    status: Status
    display_name: str
    title: str
    summary: str
    url: str
    target_id: str
    result_id: str | None = None


def dataset_credits(page: Page) -> Iterator[tuple[str, str, str]]:
    source = page.data.target.source
    for role, label, name in (("found_by", "Found by", source.found_by),
                              ("curated_by", "Curated by", source.curated_by)):
        if name:
            yield f"datasets/{page.data.digest}#{role}", label, name


def contributions(page: Page) -> Iterator[Contribution]:
    target = page.data.digest
    history = f"{PAGES_URL}datasets/{page.slug}/history.html#"
    for ref, label, name in dataset_credits(page):
        yield Contribution(ref, Kind.DATASET, Status.REPORTED, name, page.title,
                           f"{label} {name}", history + "source", target, f"datasets/{target}")
    for ref, note in page.notes.items():
        summary = shorten(note.note.strip().splitlines()[0], width=180, placeholder="…")
        yield Contribution(ref, Kind.NOTE, Status.REPORTED, note.author, page.title,
                           summary, history + "note-" + Path(ref).stem, target)
    for bytecode, entry in page.entries.items():
        # Use canonical source so repricing the bytecode leaves the result ID alone.
        source = decode_program(bytecode).source
        result = "program/" + sha256(f"{target}\0{source}".encode()).hexdigest()
        score = entry.score
        credits = [(entry.id, entry.dgp.author), *((c.id, c.author) for c in entry.also)]
        for ref, author in credits:
            folder = PurePosixPath(ref).parent
            if folder == PurePosixPath("challenges/submissions"):
                # best_solutions checks every submission, including those sharing a program.
                if not entry.withheld_verified or score.exact != score.visible:
                    raise DGPError(f"unverified submission {ref}")
                kind, status = Kind.SOLUTION, Status.VERIFIED
                summary = f"Matched {score.visible} visible and {entry.withheld_verified} withheld values."
            elif folder == PurePosixPath("dgps"):
                kind, status = Kind.PROGRAM, Status.SCORED
                summary = f"{score.total_bits:,.2f} bits for {score.visible} visible values."
            else:
                continue  # Imported examples and proof fixtures have no contributor byline.
            yield Contribution(ref, kind, status, author, page.title, summary,
                               history + Path(entry.filename).stem, target, result)


@dataclass(frozen=True)
class Review:
    handles: dict[str, str]
    github_user_ids: dict[str, int]
    withdrawn: dict[str, str]

    @classmethod
    def load(cls, path: Path) -> Review:
        data = read_record(path)
        if data.keys() - {"handles", "github_user_ids", "withdrawn"}:
            raise DGPError("unknown credit review field")
        handles = data.get("handles", {})
        ids = data.get("github_user_ids", {})
        withdrawn = data.get("withdrawn", {})
        if not isinstance(handles, dict) or not isinstance(ids, dict) or not isinstance(withdrawn, dict):
            raise DGPError("expected credit review mappings")
        for ref, handle in handles.items():
            if not isinstance(handle, str) or not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,38}", handle):
                raise DGPError(f"invalid contributor handle for {ref}")
        for account, number in ids.items():
            if account not in handles.values() or type(number) is not int or number <= 0:
                raise DGPError(f"invalid GitHub account ID for {account}")
        if len(set(ids.values())) != len(ids):
            raise DGPError("multiple handles for one GitHub account")
        for ref, reason in withdrawn.items():
            if not isinstance(reason, str) or not reason.strip() or not reason.isprintable():
                raise DGPError(f"invalid withdrawal reason for {ref}")
        return cls(handles, ids, withdrawn)


def publish_credits(site: Path, pages: Sequence[Page], *, claims: Path) -> dict[str, Byline]:
    """Only an explicit, reviewed credit ID can link a byline to a hub profile."""
    review = Review.load(claims)
    bylines: dict[str, Byline] = {}
    rows: dict[str, dict[str, object]] = {}
    results: set[str] = set()
    for page in pages:
        for credit in contributions(page):
            if credit.id in rows:
                raise DGPError(f"duplicate credit {credit.id}")
            if credit.status in (Status.VERIFIED, Status.SCORED) and not credit.result_id:
                raise DGPError(f"missing result ID for {credit.id}")
            result = credit.result_id or credit.id
            results.add(result)
            handle = review.handles.get(credit.id)
            reason = review.withdrawn.get(result)
            bylines[credit.id] = Byline(handle, reason)
            row = {k: v for k, v in asdict(credit).items() if v is not None}
            row["attribution"] = Attribution.CLAIMED
            if handle:
                row.update(handle=handle, attribution=Attribution.AUTHENTICATED)
                if handle in review.github_user_ids:
                    row["github_user_id"] = review.github_user_ids[handle]
            if reason:
                row.update(status=Status.WITHDRAWN, summary=reason)
            rows[credit.id] = row
    unknown = (review.handles.keys() - rows.keys()) | (review.withdrawn.keys() - results)
    if unknown:
        raise DGPError(f"unknown credit or result IDs {sorted(unknown)}")
    write_json(site / "credits.json", {
        "schema_version": 1, "project": "seed42", "project_name": "Seed42", "project_url": PAGES_URL,
        "contributions": [rows[ref] for ref in sorted(rows)],
    })
    return bylines
