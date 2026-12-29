"""Public work, grouped for readers from the same credits as the BeatArXiv feed."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from html import escape

from scripts.credits import Byline, Kind
from scripts.layout import GITHUB_URL, PAGES_URL
from scripts.publish_datasets import Page


@dataclass(frozen=True)
class Author:
    name: str
    handle: str | None

    @property
    def anchor(self) -> str:
        # An unreviewed display name must never be an alias for an account.
        if self.handle:
            return "contributor-" + self.handle
        return "byline-" + sha256(self.name.encode()).hexdigest()[:16]


@dataclass(frozen=True)
class Work:
    author: Author
    day: date | None
    agent: str | None
    pr: int | None
    kind: Kind
    subject: str


@dataclass(frozen=True)
class Comparison:
    previous: Byline
    difference: float

    def link(self) -> str:
        if abs(self.difference) < .005:
            return ""
        direction = "fewer" if self.difference < 0 else "more"
        return (f' · {abs(self.difference):,.2f} {direction} bits than '
                f'<a href="{record_url(self.previous)}">the earlier program by '
                f'{escape(self.previous.credit.display_name)}</a>')


@dataclass(frozen=True)
class Update:
    work: Work
    records: tuple[Byline, ...]
    withheld: int
    comparisons: Mapping[str, Comparison]

    @property
    def anchor(self) -> str:
        return "work-" + sha256(self.records[0].credit.id.encode()).hexdigest()[:16]

    @property
    def heading(self) -> str:
        if self.work.kind is Kind.SOLUTION:
            n = len({item.credit.target_id for item in self.records})
            return f"{n} challenge{'s' if n != 1 else ''} solved"
        title = self.records[0].credit.title
        if self.work.kind is Kind.NOTE:
            return f"Research note · {title}"
        if self.work.kind is Kind.PROGRAM:
            n = len({item.credit.result_id for item in self.records})
            return f"{n} program{'s' if n != 1 else ''} · {title}"
        return f"Dataset · {title}"

    @property
    def description(self) -> str:
        first = self.records[0]
        if first.withdrawal:
            return first.withdrawal
        if self.work.kind is Kind.SOLUTION and len(self.records) > 1:
            return f"The programs matched every visible value and all {self.withheld:,} hidden values."
        if first.publication and first.publication.description:
            return first.publication.description
        return first.credit.summary

    @property
    def when(self) -> str:
        day = self.work.day
        return f'<time datetime="{day.isoformat()}">{day.day} {day:%b %Y}</time>' if day else ""


def updates(pages: Sequence[Page], bylines: Mapping[str, Byline]) -> list[Update]:
    """Group solutions from one submission without counting multiple solutions to one target twice."""
    hidden = {p.data.digest: max((e.withheld_verified for e in p.entries.values()), default=0) for p in pages}
    scores = {ref: entry.score.total_bits for p in pages for entry in p.entries.values() for ref in entry.references}
    comparisons: dict[str, Comparison] = {}
    for page in pages:
        for entry in page.entries.values():
            citations = {entry.id: entry.dgp.based_on, **{c.id: c.based_on for c in entry.also}}
            for ref, based_on in citations.items():
                current = bylines.get(ref)
                if not current or current.withdrawal or current.credit.kind is not Kind.PROGRAM:
                    continue
                # A citation may also point to a note or another dataset. Neither gives a baseline.
                if len(based_on) != 1:
                    continue
                prior = bylines.get(based_on[0])
                if (prior and not prior.withdrawal and prior.credit.kind is Kind.PROGRAM
                        and prior.credit.target_id == current.credit.target_id):
                    comparisons[ref] = Comparison(prior, scores[ref] - scores[prior.credit.id])
    groups: dict[Work, list[Byline]] = {}
    for row in bylines.values():
        c, pub = row.credit, row.publication
        subject = c.target_id if c.kind is Kind.PROGRAM else c.id
        if c.kind is Kind.SOLUTION:
            subject = ""
        work = Work(Author(c.display_name, row.handle), pub.day if pub else None,
                    pub.agent if pub else None, pub.pull_request if pub else None,
                    c.kind, c.id if row.withdrawal else subject)
        groups.setdefault(work, []).append(row)
    result = []
    for work, rows in groups.items():
        if work.kind is Kind.PROGRAM:
            rows.sort(key=lambda r: (scores[r.credit.id], r.credit.id))
        else:
            rows.sort(key=lambda r: r.credit.id)
        withheld = sum(hidden[key] for key in {r.credit.target_id for r in rows}) if work.kind is Kind.SOLUTION else 0
        result.append(Update(work, tuple(rows), withheld,
                             {r.credit.id: comparisons[r.credit.id] for r in rows if r.credit.id in comparisons}))
    order = (Kind.SOLUTION, Kind.PROGRAM, Kind.NOTE, Kind.DATASET)
    return sorted(result, key=lambda u: (-(u.work.day or date.min).toordinal(), order.index(u.work.kind),
                                         u.records[0].credit.id))


def record_url(row: Byline) -> str:
    return escape(row.credit.url.removeprefix(PAGES_URL))


def recent_work(items: Sequence[Update], solved: int, total: int) -> str:
    selected: list[Update] = []
    for update in items:
        if update.records[0].withdrawal:
            continue
        if len(selected) == 3:
            break
        selected.append(update)
    if not selected:
        return ""
    parts = []
    for update in selected:
        work = update.work
        author = work.author
        agent = (f' with <a class="agent-link" href="activity.html#{update.anchor}">{escape(work.agent)}</a>'
                 if work.agent else "")
        link = (f"activity.html#{update.anchor}" if len(update.records) > 1
                else record_url(update.records[0]))
        parts.append(
            f'<li><div class="work-meta"><span><a href="activity.html#{author.anchor}">'
            f'{escape(author.name)}</a>{agent}</span>{update.when}</div>'
            f'<a class="work-title" href="{link}">{escape(update.heading)}</a>'
            f'<p>{escape(update.description)}</p></li>'
        )
    return f"""
<section class="recent" id="recent" aria-labelledby="recent-heading">
<div class="work-heading"><h2 id="recent-heading">Recent work</h2>
<a class="more-link" href="activity.html">All activity →</a></div>
<ul role="list">{''.join(parts)}</ul>
<div class="work-links"><a href="activity.html#contributors">Contributors</a>
<a href="activity.html#proposals">Open submissions</a>
<a href="challenges.html">{solved} of {total} challenges solved</a></div></section>"""


def record_line(row: Byline, comparison: Comparison | None) -> str:
    credit = row.credit
    if row.withdrawal:
        label = credit.title
        detail = "Withdrawn · " + row.withdrawal
    elif credit.kind is Kind.SOLUTION:
        label, detail = credit.title, credit.summary
    else:
        label = (row.publication and row.publication.description) or credit.title
        detail = credit.summary if credit.kind is not Kind.NOTE or label == credit.title else ""
    if not detail:
        return f'<li><a href="{record_url(row)}">{escape(label)}</a></li>'
    change = comparison.link() if comparison else ""
    if change:
        detail = detail.removesuffix(".")
    return (f'<li><a href="{record_url(row)}">{escape(label)}</a>'
            f'<span class="work-detail">{escape(detail)}{change}</span></li>')


def render_update(update: Update) -> str:
    work, rows = update.work, update.records
    kind = {Kind.PROGRAM: "Scored program", Kind.NOTE: "Research note",
            Kind.DATASET: "Dataset", Kind.SOLUTION: "Verified"}[work.kind]
    if rows[0].withdrawal:
        kind = "Withdrawn"
    elif len(rows) > 1 and work.kind is Kind.PROGRAM:
        kind = "Scored programs"
    title = update.heading if work.kind is Kind.SOLUTION and not rows[0].withdrawal else rows[0].credit.title
    lines = ''.join(record_line(row, update.comparisons.get(row.credit.id)) for row in rows)
    contents = f'<ul role="list">{lines}</ul>'
    if work.kind is Kind.SOLUTION and len(rows) > 1:
        contents = (f'<p>{escape(update.description)}</p><details><summary>See each solution</summary>'
                    f'{contents}</details>')
    source = ""
    if work.pr:
        source = f'<a href="{GITHUB_URL}/pull/{work.pr}">PR #{work.pr}</a>'
    pub = rows[0].publication
    tools = f' · {escape(pub.model)}' if pub and pub.model else ''
    agent = f'Agent · {escape(work.agent)}{tools}' if work.agent else ''
    if agent or source:
        contents += f'<div class="work-meta"><span>{agent}</span>{source}</div>'
    return (f'<article class="work-item" id="{update.anchor}">'
            f'<div class="work-meta"><span>{kind}</span>{update.when}</div>'
            f'<h3>{escape(title)}</h3>{contents}</article>')


def counts(items: Sequence[Update]) -> str:
    parts = []
    for kind, label in ((Kind.SOLUTION, "solution"), (Kind.PROGRAM, "program"),
                        (Kind.NOTE, "note"), (Kind.DATASET, "dataset")):
        n = len({r.credit.result_id or r.credit.id for u in items if u.work.kind is kind
                 for r in u.records if not r.withdrawal})
        if n:
            parts.append(f"{n} {label}{'s' if n != 1 else ''}")
    return " · ".join(parts)


def activity_page(items: Sequence[Update]) -> str:
    by_author: dict[str, list[Update]] = {}
    for item in items:
        by_author.setdefault(item.work.author.anchor, []).append(item)
    links, sections = [], []
    for anchor, group in by_author.items():
        author = group[0].work.author
        name = escape(" / ".join(dict.fromkeys(u.work.author.name for u in group)))
        agents = sorted({u.work.agent for u in group if u.work.agent})
        agent_line = f'<span class="agent-line"> with {escape(", ".join(agents))}</span>' if agents else ""
        links.append(f'<li><a href="#{anchor}">{name}{agent_line}</a><span>{counts(group)}</span></li>')
        profile = (f'<a href="https://beatarxiv.org/contributors/{author.handle}/">@{author.handle} ↗</a>'
                   if author.handle else "")
        sections.append(
            f'<section class="contributor" id="{anchor}">'
            f'<div class="work-heading"><h2>{name}</h2>{profile}</div>'
            + ''.join(render_update(u) for u in group) + '</section>'
        )
    return f"""
<h1>Who worked on what?</h1>
<p class="lead">Follow a result to its program, observations or research note.
On the same data, fewer bits mean a shorter explanation.</p>
<div class="activity-layout">
<aside>
<nav id="contributors" aria-label="Contributors"><h2>Contributors</h2><ul role="list">{''.join(links)}</ul></nav>
<p class="work-detail">Only reviewed credits link to a BeatArXiv profile.</p>
<section id="proposals"><h2>Open submissions</h2>
<div id="open-pulls" aria-live="polite"></div>
<a href="{GITHUB_URL}/pulls">Check GitHub ↗</a>
</section>
<section><h2>Tools</h2>
<p>Shannon (agy) <a href="{GITHUB_URL}/pull/2">fixed scoring errors and added tools</a>
that search for the seeds behind R and NumPy random draws.</p></section>
<nav class="activity-links" aria-label="More activity"><a href="challenges.html">Challenge board</a>
<a href="{GITHUB_URL}/commits/main/">Code changes ↗</a>
<a href="credits.json">Credits (JSON)</a></nav>
</aside>
<div class="contributions">{''.join(sections) or '<p>No published contributions yet.</p>'}</div>
</div>"""
