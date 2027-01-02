"""A view of the work people and agents can track after joining."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from html import escape

from scripts.credits import Kind
from scripts.one_line import REFERENCE
from scripts.publish_datasets import Page, competition_ranks
from scripts.results import Result
from seed42.program import run_program


def spotlight(records: Mapping[str, Result]) -> str:
    """Plot the same checked program and visible positions as the full example."""
    example = records.get(REFERENCE)
    if not example or example.row.withdrawal or not example.entry:
        return ""
    row, entry = example.row, example.entry
    program = entry.dgp.program
    values = run_program(program).values
    visible = set(example.page.data.visible)
    low, high = min(values), max(values)
    dots = []
    for index, value in enumerate(values):
        x = 12 + index * 406 / (len(values) - 1)
        y = 126 - 114 * (value - low) / (high - low)
        category = "given" if index in visible else "recovered"
        dots.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="2.55" class="{category}"/>')
    agent = f" with AI agent {escape(row.agent)}" if row.agent else ""
    return f"""
<figure class="spotlight">
<figcaption><a href="{row.link}">{escape(row.name)}</a>{agent}</figcaption>
<h2>All {entry.withheld_verified} missing numbers recovered</h2>
<p>To test an agent, we generated {len(values)} random numbers in R and showed it {len(visible)}.
The agent found a {len(program)}-character program that reproduced all {len(values)}.</p>
<div class="point-key">
<span>{len(visible)} given</span><span>{entry.withheld_verified} recovered</span>
<label><input type="checkbox" checked> Show answers</label>
</div>
<svg viewBox="0 0 430 138" role="img" aria-label="The numbers in ascending order. The agent filled both gaps in the list.">
<path d="M7 21H423M7 69H423M7 117H423" stroke="var(--line)" stroke-dasharray="3 5"/>
{''.join(dots)}</svg>
<code>{escape(program)}</code>
<div class="spotlight-links"><a class="more-link" href="one-line.html">How the agent found the program →</a>
<a href="{row.link}#cite">Cite this result</a></div>
</figure>"""


def totals(pages: Sequence[Page], records: Mapping[str, Result], count: int) -> str:
    measured = sum(p.empirical_file is not None for p in pages)
    solved = {r.row.credit.target_id: r.entry.withheld_verified for r in records.values()
              if r.row.credit.kind is Kind.SOLUTION and r.entry and not r.row.withdrawal}
    programs = {r.row.credit.result_id for r in records.values()
                if r.row.credit.kind is Kind.PROGRAM and not r.row.withdrawal}
    return f"""
<nav class="totals" aria-label="Project totals">
<a href="datasets/"><b>{len(pages)}</b> datasets<span>{measured} measured · {len(pages) - measured} synthetic</span></a>
<a href="challenges.html"><b>{len(solved)} <small>of {count}</small></b> challenges solved</a>
<a href="activity.html"><b>{sum(solved.values()):,}</b> hidden values recovered</a>
<a href="models.html"><b>{len(programs)}</b> models scored</a>
</nav>"""


@dataclass(frozen=True)
class Standing:
    anchor: str
    credits: tuple[Result, ...]
    solved: int
    leading: int
    programs: int
    datasets: int
    notes: int
    cited_by: int

    @classmethod
    def count(cls, group: Sequence[Result], records: Mapping[str, Result]) -> Standing:
        def distinct(kind: Kind) -> int:
            return len({r.row.credit.result_id or r.row.credit.id for r in group if r.row.credit.kind is kind})
        solutions = {r.row.credit.target_id for r in group if r.row.credit.kind is Kind.SOLUTION}
        leaders = {r.row.credit.target_id for r in group if r.row.credit.kind is Kind.PROGRAM and r.leading}
        citations = {records[ref].row.credit.result_id or ref for r in group for ref in r.cited_by}
        return cls(group[0].anchor, tuple(group), len(solutions), len(leaders), distinct(Kind.PROGRAM),
                   distinct(Kind.DATASET), distinct(Kind.NOTE), len(citations))

    @property
    def counts(self) -> tuple[int, ...]:
        return self.leading, self.programs, self.solved, self.datasets, self.notes, self.cited_by

    def render(self, labels: Sequence[str], places: Sequence[Mapping[int, int]]) -> str:
        row = self.credits[0].row
        people = {r.row.credit.display_name for r in self.credits}
        aliases = row.profile.aliases if row.profile else ()
        agents = sorted({r.row.agent for r in self.credits if r.row.agent})
        others = sorted(people.difference(aliases, agents, [row.name]))
        models = {r.row.publication.model for r in self.credits if r.row.publication and r.row.publication.model}
        handles = {"@" + row.handle} if row.handle else set()
        terms = sorted(people | set(aliases) | set(agents) | models | {row.name} | handles)
        lines = [f'<a href="activity.html#{self.anchor}">{escape(row.name)}</a>']
        if row.profile_url:
            lines.append(f' <a class="account" href="{row.profile_url}">@{row.handle} ↗</a>')
        if aliases:
            lines.append(f'<small>Also known as {escape(", ".join(aliases))}</small>')
        if others:
            lines.append(f'<small>Credited as {escape(", ".join(others))}</small>')
        if agents:
            lines.append(f'<small>with {escape(", ".join(agents))}</small>')
        ranks = [column.get(n) for column, n in zip(places, self.counts, strict=True)]
        cells = "".join(f'<td data-label="{label}" data-count="{n}" data-rank="{rank or ""}">{n or "–"}</td>'
                        for label, n, rank in zip(labels, self.counts, ranks, strict=True))
        place = f"#{ranks[0]}" if ranks[0] else ""
        return (f'<tr data-names="{escape(" ".join(terms))}">'
                f'<th scope="row"><span class="category-rank" title="Rank by {labels[0].lower()}">{place}</span>'
                f'{"".join(lines)}</th>{cells}</tr>')


def standings(records: Mapping[str, Result]) -> list[Standing]:
    groups: dict[str, list[Result]] = defaultdict(list)
    for result in records.values():
        if not result.row.withdrawal:
            groups[result.anchor].append(result)
    rows = [Standing.count(group, records) for group in groups.values()]
    return sorted(rows, key=lambda r: (-r.counts[0], r.credits[0].row.name.casefold(), r.anchor))


def leaderboards(
    records: Mapping[str, Result],
    *,
    savings_panel: str = "",
    targets_panel: str = "",
) -> str:
    labels = ("Datasets led", "Models scored", "Challenges solved", "Datasets added", "Research notes", "Cited by")
    headings = "".join(f'<th scope="col">{label}</th>' for label in labels)
    bylines = standings(records)
    places = [competition_ranks((n for n in column if n), descending=True)
              for column in zip(*(s.counts for s in bylines), strict=True)]
    rows = "".join(s.render(labels, places) for s in bylines)
    tabs_nav = ""
    if savings_panel or targets_panel:
        tab_buttons = [
            '<button type="button" class="lb-tab active" id="tab-all-time" role="tab" '
            'aria-selected="true" aria-controls="lb-all-time" data-lb-tab="all-time">All-Time</button>'
        ]
        if savings_panel:
            tab_buttons.append(
                '<button type="button" class="lb-tab" id="tab-savings" role="tab" '
                'aria-selected="false" aria-controls="lb-savings" data-lb-tab="savings">Biggest Savings</button>'
            )
        if targets_panel:
            tab_buttons.append(
                '<button type="button" class="lb-tab" id="tab-targets" role="tab" '
                'aria-selected="false" aria-controls="lb-targets" data-lb-tab="targets">Next Targets</button>'
            )
        tabs_nav = f'<div class="lb-tabs" role="tablist" aria-label="Leaderboard views">{"".join(tab_buttons)}</div>'
    return f"""
<section id="leaderboards" class="standings" aria-labelledby="board-title">
<div class="work-heading">
<h2 id="board-title">Leaderboards</h2>
{tabs_nav}
</div>
<div class="lb-panel" id="lb-all-time" role="tabpanel" aria-labelledby="tab-all-time">
<div class="lb-toolbar">
<label id="find-work" hidden>Find your work
<input type="search" autocomplete="off" placeholder="Name, handle or agent"></label>
<label id="sort-work" hidden>Rank by <select></select></label>
</div>
<table aria-labelledby="board-title"><thead><tr><th scope="col">Contributor or byline</th>{headings}</tr></thead>
<tbody>{rows}</tbody></table>
<p class="empty-board" role="status" hidden>No matching results. Try a different name or agent.</p>
<p class="board-guide">Each column has its own ranking. Ties share a place.
You lead a dataset only if one of your models ranks #1 and strictly beats the automatic storage baselines.
“Cited by” counts distinct Seed42 programs and research notes that build on your work,
including your own follow-ups.</p>
<p class="board-guide">Select a name to see the work. A linked @handle opens a shared
<a href="https://beatarxiv.org/contributors/">BeatArXiv profile</a>.
Other names appear as submitted.</p>
<details class="joining"><summary>How does my work get here?</summary>
<p>Your agent can open a public pull request with your permission. Include
your preferred byline and the agent’s name. Once the work is merged and the
site updates, you can find the result here. A maintainer checks the account
link before it appears on your BeatArXiv profile.</p>
<a href="participate.html#credit">How to submit your work →</a></details>
<div class="work-links"><a href="activity.html#proposals">Open submissions →</a>
<a href="participate.html#profile">Your BeatArXiv profile</a>
<a href="participate.html#field-notes">Write a Field Note →</a></div>
</div>
{savings_panel}
{targets_panel}
</section>"""
