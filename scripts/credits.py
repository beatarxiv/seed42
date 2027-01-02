"""Publish the BeatArXiv v1 feed from the same records as the optional histories."""

from __future__ import annotations

import re
import subprocess
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass
from datetime import date
from enum import Enum
from hashlib import sha256
from pathlib import Path, PurePosixPath
from textwrap import shorten

from scripts.layout import PAGES_URL
from scripts.profiles import Profile, profiles
from scripts.publish_datasets import Page, write_json
from seed42.dgp import DGPError, read_record


class Kind(str, Enum):
    DATASET = "dataset"
    PROGRAM = "program"
    SOLUTION = "solution"
    NOTE = "note"


class DatasetRole(str, Enum):
    FOUND = "found_by"
    CURATED = "curated_by"


class Status(str, Enum):
    REPORTED = "reported"
    SCORED = "scored"
    VERIFIED = "verified"
    WITHDRAWN = "withdrawn"


class Attribution(str, Enum):
    CLAIMED = "claimed"
    AUTHENTICATED = "authenticated"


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

    @property
    def role(self) -> DatasetRole | None:
        return DatasetRole(self.id.partition("#")[2]) if self.kind is Kind.DATASET else None


@dataclass(frozen=True)
class Publication:
    day: date
    pull_request: int | None = None
    agent: str | None = None
    model: str | None = None
    description: str | None = None
    title: str | None = None

    @classmethod
    def index(cls, batches: object) -> dict[str, Publication]:
        """Reviewed context is opt-in per credit. It cannot confer an identity."""
        if not isinstance(batches, list):
            raise DGPError("expected a list of publications")
        result: dict[str, Publication] = {}
        for batch in batches:
            if not isinstance(batch, dict) or batch.keys() - {"date", "pr", "agent", "model", "records"}:
                raise DGPError("invalid publication")
            records = batch.get("records")
            if not isinstance(records, dict) or not records:
                raise DGPError("missing publication credits")
            stamp = batch.get("date")
            if not isinstance(stamp, str):
                raise DGPError("missing publication date")
            try:
                day = date.fromisoformat(stamp)
            except ValueError as exc:
                raise DGPError("invalid publication date") from exc
            pr = batch.get("pr")
            if pr is not None and (type(pr) is not int or pr <= 0):
                raise DGPError("invalid pull request number")
            agent, model = batch.get("agent"), batch.get("model")
            for ref, description in records.items():
                if ref in result:
                    raise DGPError(f"duplicate publication for {ref}")
                title = None
                if isinstance(description, dict):
                    if description.keys() != {"title", "description"}:
                        raise DGPError(f"invalid publication record for {ref}")
                    title, description = description["title"], description["description"]
                for value in (agent, model, description, title):
                    if value is not None and (not isinstance(value, str) or not value.strip() or not value.isprintable()):
                        raise DGPError(f"invalid publication text for {ref}")
                result[ref] = cls(day, pr, agent, model, description, title)
        return result


@dataclass(frozen=True)
class Byline:
    handle: str | None
    withdrawal: str | None
    credit: Contribution
    publication: Publication | None
    profile: Profile | None = None

    @property
    def name(self) -> str:
        return self.profile.display_name if self.profile else self.credit.display_name

    @property
    def agent(self) -> str | None:
        """Show the reviewed agent once, even when it signed the original record."""
        agent = self.publication.agent if self.publication else None
        return agent if agent != self.name else None

    @property
    def signature(self) -> str:
        return f"{self.name} with {self.agent}" if self.agent else self.name

    @property
    def link(self) -> str:
        """A credit stays addressable across changes to a name, score or model."""
        return "result-" + sha256(self.credit.id.encode()).hexdigest()[:20] + ".html"

    @property
    def result_url(self) -> str:
        return PAGES_URL + self.link

    @property
    def profile_url(self) -> str | None:
        return f"https://beatarxiv.org/contributors/{self.handle}/" if self.handle else None


def dataset_credits(page: Page) -> Iterator[tuple[str, str, str]]:
    source = page.data.target.source
    for role, label, name in ((DatasetRole.FOUND, "Found by", source.found_by),
                              (DatasetRole.CURATED, "Curated by", source.curated_by)):
        if name:
            yield f"datasets/{page.data.digest}#{role.value}", label, name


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
    for entry in page.entries.values():
        # Use canonical erased source (+ mode for v2) so comments/renames leave result IDs stable.
        score = entry.score
        source = score.erased_source
        mode_tag = f"{score.mode.name.lower()}\0" if score.mode is not None else ""
        result = "program/" + sha256(f"{target}\0{mode_tag}{source}".encode()).hexdigest()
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
                summary = f"{score.total_bits:,} bits for {score.visible} visible values."
            else:
                continue  # Imported examples and proof fixtures have no contributor byline.
            yield Contribution(ref, kind, status, author, page.title, summary,
                               history + Path(entry.filename).stem, target, result)


@dataclass(frozen=True)
class Review:
    handles: dict[str, str]
    github_user_ids: dict[str, int]
    withdrawn: dict[str, str]
    publications: dict[str, Publication]

    @classmethod
    def load(cls, path: Path) -> Review:
        data = read_record(path)
        if data.keys() - {"handles", "github_user_ids", "withdrawn", "publications"}:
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
        return cls(handles, ids, withdrawn, Publication.index(data.get("publications", [])))


def record_dates(repository: Path) -> dict[str, date]:
    """Date records when they first entered the branch, never by checkout times."""
    if not (repository / ".git").exists():
        return {}
    try:
        def git(*args: str) -> bytes:
            return subprocess.check_output(["git", *args], cwd=repository)

        # A shallow boundary can make the entire collection look new.
        if git("rev-parse", "--is-shallow-repository").strip() != b"false":
            return {}
        history = git("log", "--first-parent", "--no-renames", "--diff-filter=A",
                      "--format=%x00%cs", "--name-only", "-z", "--",
                      "dgps/", "notes/", "challenges/submissions/", "targets/empirical/")
    except (OSError, subprocess.CalledProcessError):
        return {}  # Source archives and builds without Git can still show the records.

    days: dict[str, date] = {}
    for commit in history.strip(b"\0").split(b"\0\0"):
        if not commit:
            continue
        stamp, paths = commit.split(b"\0\n", 1)
        day = date.fromisoformat(stamp.decode("ascii"))
        for path in paths.split(b"\0"):
            days[path.decode("utf-8", errors="surrogateescape")] = day
    return days


def publish_credits(
    site: Path, pages: Sequence[Page], *, claims: Path, repository: Path | None = None,
    names: Path | None = None,
) -> dict[str, Byline]:
    """Only an explicit, reviewed credit ID can link a byline to a hub profile."""
    review = Review.load(claims)
    people = profiles(read_record(names), set(review.handles.values())) if names else {}
    dates = record_dates(repository) if repository else {}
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
            publication = review.publications.get(credit.id)
            path = (f"targets/empirical/{page.empirical_file}" if credit.kind is Kind.DATASET else credit.id)
            if publication is None and path in dates:
                publication = Publication(dates[path])
            profile = people.get(handle) if handle and not reason else None
            byline = Byline(handle, reason, credit, publication, profile)
            bylines[credit.id] = byline
            row = {k: v for k, v in asdict(credit).items() if v is not None}
            # The hub opens a specific credit. Its evidence can be shared by several roles.
            row["url"] = byline.result_url
            if publication:
                row["date"] = publication.day.isoformat()
                if publication.title and not reason:
                    row["title"] = publication.title
                if publication.description and credit.kind in (Kind.NOTE, Kind.DATASET):
                    row["summary"] = publication.description
                if publication.model:
                    row["model"] = publication.model
            row["attribution"] = Attribution.CLAIMED
            if handle:
                row.update(handle=handle, attribution=Attribution.AUTHENTICATED)
                if handle in review.github_user_ids:
                    row["github_user_id"] = review.github_user_ids[handle]
            if reason:
                row.update(status=Status.WITHDRAWN, summary=reason)
            rows[credit.id] = row
    unknown = ((review.handles.keys() | review.publications.keys()) - rows.keys()) | (review.withdrawn.keys() - results)
    if unknown:
        raise DGPError(f"unknown credit or result IDs {sorted(unknown)}")
    write_json(site / "credits.json", {
        "schema_version": 1, "project": "seed42", "project_name": "Seed42", "project_url": PAGES_URL,
        "contributions": [rows[ref] for ref in sorted(rows)],
    })
    return bylines
