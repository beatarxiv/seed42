"""Find a published credit or share the work from one reviewed pull request."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from html import escape

from scripts.activity import record_url
from scripts.credits import DatasetRole, Kind
from scripts.layout import GITHUB_URL, PAGES_URL, submission_file
from scripts.results import LABELS, Result, bibtex
from scripts.storage import bits


def author_link(result: Result) -> str:
    row = result.row
    account = (f' <a class="account" href="{row.profile_url}">@{row.handle} ↗</a>'
               if row.profile_url else "")
    return (f'<a class="credit-author" href="activity.html#{result.anchor}">'
            f'{escape(row.signature)}</a>{account}')


def listed_credit(result: Result, *, searchable: bool, show_author: bool = True) -> str:
    row = result.row
    credit, pub = row.credit, row.publication
    pr = pub.pull_request if pub else None
    attrs = ""
    group = ""
    if searchable:
        # Search the chosen public names, including aliases that aren't in the byline.
        terms = [credit.id, credit.title, credit.display_name, credit.target_id,
                 row.signature, result.title, row.result_url]
        if row.handle:
            terms.append("@" + row.handle)
        if row.profile:
            terms.extend(row.profile.aliases)
        if pub and pub.model:
            terms.append(pub.model)
        attrs = (f' data-terms="{escape(" ".join(terms))}" data-kind="{credit.kind.value}"'
                 f' data-handle="{row.handle or ""}" data-pr="{pr or ""}"')
        if pr:
            group = f'<a class="pr-results" href="{submission_file(pr)}">PR #{pr}</a>'
    kind = LABELS[credit.kind]
    if credit.role:
        kind = "Found the dataset" if credit.role is DatasetRole.FOUND else "Prepared the data"
    if result.model_rank and result.entry:
        kind += f" · {result.model_rank.label} · {bits(result.entry.score.total_bits)}"
    posted = f'<time datetime="{pub.day}">{pub.day.day} {pub.day:%b %Y}</time>' if pub else ""
    return f"""
<li{attrs}>
<div><div class="work-meta"><span>{escape(kind)}</span>{posted}</div>
<a class="credit-title" href="{row.link}">{escape(result.title)}</a>
{author_link(result) if show_author else ""}</div>
<div class="credit-links"><a href="{record_url(row)}">Evidence</a>
<a href="{row.link}#cite">Cite</a>{group}</div></li>"""


def ordered(records: Sequence[Result]) -> list[Result]:
    kinds = (Kind.PROGRAM, Kind.SOLUTION, Kind.NOTE, Kind.DATASET)

    def key(r: Result) -> tuple[int, int, str, bool, str]:
        day = r.row.publication.day if r.row.publication else date.min
        c = r.row.credit
        return -day.toordinal(), kinds.index(c.kind), c.title.casefold(), c.role is DatasetRole.CURATED, c.id

    return sorted(records, key=key)


def finder(records: Mapping[str, Result]) -> str:
    active = ordered([r for r in records.values() if not r.row.withdrawal])
    if not active:
        return ""
    rows = "".join(listed_credit(r, searchable=True) for r in active)
    categories = {Kind.PROGRAM: "Models", Kind.DATASET: "Dataset credits",
                  Kind.SOLUTION: "Challenge solutions", Kind.NOTE: "Research notes"}
    choices = "".join(f'<option value="{kind.value}">{label}</option>' for kind, label in categories.items())
    return f"""
<div class="credit-finder" hidden>
<div class="lookup-controls" role="search" aria-label="Published results">
<label>Find a person, agent or dataset
<input type="search" autocomplete="off" placeholder="Type a name or paste a PR link"></label>
<label>Show<select><option value="">All work</option>{choices}</select></label>
<button type="button" class="btn btn-sm">Clear</button>
</div>
<section class="matches" hidden aria-label="Matching results">
<div class="work-heading"><h2 aria-live="polite"></h2><a class="more-link" hidden></a></div>
<ul class="credit-list" role="list">{rows}</ul>
<p class="no-matches" hidden>Try a different name or dataset. For work still under review,
<a href="#proposals">check open submissions</a>.</p>
</section></div>"""


@dataclass(frozen=True)
class Submission:
    number: int
    credits: tuple[Result, ...]

    @property
    def link(self) -> str:
        return submission_file(self.number)

    @property
    def title(self) -> str:
        count = len(self.credits)
        return f"{count} published credit{'s' if count != 1 else ''} from PR #{self.number}"

    def render(self) -> str:
        same = len({(r.anchor, r.row.signature) for r in self.credits}) == 1
        author = author_link(self.credits[0]) if same else ""
        rows = "".join(listed_credit(r, searchable=False, show_author=not same) for r in self.credits)
        citations = "\n\n".join(bibtex(r) for r in self.credits)
        describe = []
        for kind, label in ((Kind.PROGRAM, "model"), (Kind.DATASET, "dataset"),
                            (Kind.SOLUTION, "challenge solution"), (Kind.NOTE, "research note")):
            n = len({r.row.credit.result_id or r.row.credit.id
                     for r in self.credits if r.row.credit.kind is kind})
            if n:
                describe.append(f"{n} {label}{'s' if n != 1 else ''}")
        explanation = ""
        if any(r.row.credit.role for r in self.credits):
            explanation = "<p>Finding a dataset and preparing its values earn separate credits.</p>"
        return f"""
<article class="submission">
<a class="back" href="activity.html">← All activity</a>
<h1>{self.title}</h1>
{author}
<p class="lead">{" · ".join(describe)}</p>
{explanation}
<div class="work-links"><span class="invite-actions" hidden>
<button type="button" class="btn btn-primary btn-sm" data-copy-target="submission-link" aria-live="polite">Copy page link</button>
<button type="button" class="btn btn-sm" data-copy-target="all-citations" aria-live="polite">Copy all BibTeX</button>
</span><a href="{GITHUB_URL}/pull/{self.number}">View pull request on GitHub ↗</a></div>
<code class="hidden" id="submission-link">{PAGES_URL}{self.link}</code>
<details><summary>Read the citations</summary><pre><code id="all-citations">{escape(citations)}</code></pre></details>
<ul class="credit-list" role="list">{rows}</ul>
</article>"""


def submissions(records: Mapping[str, Result]) -> list[Submission]:
    """Only an explicit publication association puts a credit on a PR page."""
    groups: dict[int, list[Result]] = defaultdict(list)
    for result in records.values():
        pub = result.row.publication
        if pub and pub.pull_request and not result.row.withdrawal:
            groups[pub.pull_request].append(result)
    return [Submission(pr, tuple(ordered(group))) for pr, group in sorted(groups.items())]
