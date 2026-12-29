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


def publish_credits(site: Path, pages: Sequence[Page], *, claims: Path) -> dict[str, str]:
    """Only an explicit, reviewed credit ID can link a byline to a hub profile."""
    handles: dict[str, str] = {}
    for ref, handle in read_record(claims).items():
        if not isinstance(handle, str) or not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,38}", handle):
            raise DGPError(f"invalid contributor handle for {ref}")
        handles[ref] = handle
    rows: dict[str, dict[str, object]] = {}
    for page in pages:
        for credit in contributions(page):
            if credit.id in rows:
                raise DGPError(f"duplicate credit {credit.id}")
            row = {k: v for k, v in asdict(credit).items() if v is not None}
            if credit.id in handles:
                row["handle"] = handles[credit.id]
            rows[credit.id] = row
    unknown = handles.keys() - rows.keys()
    if unknown:
        raise DGPError(f"unknown credit IDs {sorted(unknown)}")
    write_json(site / "credits.json", {
        "schema_version": 1, "project": "seed42", "project_name": "Seed42", "project_url": PAGES_URL,
        "contributions": [rows[ref] for ref in sorted(rows)],
    })
    return handles
