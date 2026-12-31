"""Compare submitted models on the same observations, with automatic storage alongside."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from html import escape

from scripts.publish_datasets import Entry, Page
from scripts.results import ModelRank, Result, model_invitation
from scripts.storage import bits, comparison, explanation
from seed42.storage import Method
from seed42.target import RoundingRule


@dataclass(frozen=True)
class Model:
    entry: Entry
    rank: ModelRank
    credits: tuple[Result, ...]

    def byline(self) -> str:
        return " · ".join(f'<a href="activity.html#{r.anchor}">{escape(r.row.signature)}</a>'
                          for r in self.credits)

    def link(self) -> str:
        return " · ".join(f'<a href="{r.row.link}">{escape(r.title)}</a>' for r in self.credits)


@dataclass(frozen=True)
class Board:
    page: Page
    models: tuple[Model, ...]

    @property
    def leaders(self) -> tuple[Model, ...]:
        return tuple(m for m in self.models if m.rank.position == 1)

    @property
    def last_submission(self) -> date:
        return max((r.row.publication.day for m in self.models for r in m.credits
                    if r.row.publication), default=date.min)

    @property
    def title(self) -> str:
        return escape(self.page.title.replace("CO2", "CO₂"))

    @property
    def count(self) -> str:
        n = len(self.models)
        return f"{n} submitted model{'s' if n != 1 else ''}"


def model_boards(records: Mapping[str, Result]) -> list[Board]:
    """One row per distinct model. Keep all of its contributors and ties."""
    grouped: dict[str, dict[str, list[Result]]] = defaultdict(lambda: defaultdict(list))
    for result in records.values():
        if result.model_rank:
            credit = result.row.credit
            if not credit.result_id:
                raise ValueError(f"Missing model identity for {credit.id}")
            grouped[credit.target_id][credit.result_id].append(result)
    boards = []
    for group in grouped.values():
        models = []
        for credits in group.values():
            first = credits[0]
            if not first.entry or not first.model_rank or len(group) != first.model_rank.count:
                raise ValueError("Inconsistent model comparison")
            models.append(Model(first.entry, first.model_rank, tuple(credits)))
        models.sort(key=lambda m: (m.rank.position, m.entry.id))
        boards.append(Board(models[0].credits[0].page, tuple(models)))
    return sorted(boards, key=lambda b: (b.page.empirical_file is None, -b.last_submission.toordinal(),
                                         b.page.title, b.page.slug))


def costs(board: Board) -> str:
    """Each dataset has its own scale. The bars compare complete lossless files."""
    storage = board.page.data.storage
    score = board.models[0].entry.score
    rows = comparison(storage, score)
    scale = max(row.bits for row in rows)
    lowest = min(row.bits for row in rows)
    bars = []
    for label, size in rows:
        best = ' class="shortest"' if size == lowest else ""
        bars.append(f'<div{best}><dt>{label}</dt><dd>{bits(size)}'
                    f'<span aria-hidden="true" style="width:{100 * size / scale:.4f}%"></span></dd></div>')
    saved = storage.default_bits - score.total_bits
    if storage.method is Method.DIRECT:
        if saved > 0:
            outcome = f"The model saves <strong>{bits(saved)}</strong> over direct storage."
        elif saved == 0:
            outcome = "The model ties direct storage."
        else:
            outcome = f"Direct storage beats the shortest submission by <strong>{bits(-saved)}</strong>."
    else:
        method = "Storing changes" if storage.method is Method.CHANGES else "Storing one copy of the pattern"
        outcome = f"{method} saves <strong>{bits(storage.direct_bits - storage.default_bits)}</strong>. "
        if saved > 0:
            outcome += f"The model saves another <strong>{bits(saved)}</strong>."
        elif saved == 0:
            outcome += "The shortest submission ties that."
        else:
            outcome += f"It beats the shortest submission by <strong>{bits(-saved)}</strong>."
    return f'<dl class="model-bars">{"".join(bars)}</dl><p class="model-outcome">{outcome}</p>'


def code(model: Model, *, single: bool = True) -> str:
    score = model.entry.score
    title = "" if single else f'<p>{model.link()}</p>'
    return f"""{title}
<pre><code>{escape(model.entry.dgp.program)}</code></pre>
<p>{bits(score.program_bits)} of code and {bits(score.residual_bits)} for corrections and settings.
The program alone matched {score.exact:,} of {score.visible:,} values.</p>"""


def first_models(pages: Sequence[Page], boards: Sequence[Board], *, home: bool = False) -> str:
    """Invite a first model on measured data until a scored submission is active."""
    ranked = {board.page.data.digest for board in boards}
    waiting = sorted((p for p in pages if p.empirical_file and p.data.digest not in ranked
                      and p.data.target.rounding is not RoundingRule.INTERVAL), key=lambda p: p.title)
    if not waiting:
        return ""
    more = ""
    if home and len(waiting) > 2:
        more = f'<a href="models.html#first-models">See all {len(waiting)} datasets →</a>'
        waiting = waiting[:2]
    cards = []
    for page in waiting:
        cards.append(f"""
<article class="first-model" id="first-{page.slug}">
<h3><a href="datasets/{page.slug}/">{escape(page.title)}</a></h3>
<p>{escape(page.question)}</p>
<p class="first-size">{explanation(page.data.storage)}</p>
{model_invitation(page)}
</article>""")
    return f"""
<section id="first-models" class="first-models" aria-labelledby="first-heading">
<div class="work-heading"><h2 id="first-heading">Your agent could submit the first model</h2>{more}</div>
<div class="model-features">{''.join(cards)}</div>
</section>"""


def feature(board: Board) -> str:
    leaders = board.leaders
    tie = len(leaders) > 1
    heading = "Tied for first" if tie else "Shortest submission"
    people = {tuple((r.anchor, r.row.signature) for r in m.credits) for m in leaders}
    shared = len(people) == 1
    titles = "".join(f'<li>{m.link()}{"" if shared else f"<small>{m.byline()}</small>"}</li>' for m in leaders)
    authors = f'<p class="model-author">{leaders[0].byline()}</p>' if shared else ""
    action = "See the programs" if tie else "See the program"
    return f"""
<article class="model-feature" id="leader-{board.page.slug}">
<div class="model-label"><span>{board.page.count}</span><span>{board.count}</span></div>
<h3><a href="models.html#{board.page.slug}">{board.title}</a></h3>
{costs(board)}
<p class="model-award">{heading}</p>
<ul>{titles}</ul>{authors}
<div class="model-actions">
<details><summary>{action}</summary>{''.join(code(m, single=not tie) for m in leaders)}</details>
<a class="more-link" href="models.html#{board.page.slug}">Compare models →</a></div>
{model_invitation(board.page, leaders[0].entry.score.total_bits)}
</article>"""


def highlights(boards: list[Board]) -> str:
    if not boards:
        return ""
    station = next((b for b in boards if b.page.empirical_file == "mauna-loa-co2-1959-1997.v1.json"), None)
    example = ("When consecutive readings tend to be close together, storing the "
               '<a href="notebook/storing-changes.html">changes</a> often saves space.')
    if station:
        first, second = station.page.data.target.values[:2]
        example = (f"The Mauna Loa CO₂ record starts with {escape(first.text)} and {escape(second.text)} "
                   f"parts per million. We can write the second reading as a change of "
                   f"<strong>{second.decimal - first.decimal:+}</strong>. Most monthly changes are small, "
                   'so <a href="notebook/storing-changes.html">storing the changes</a> saves space.')
    return f"""
<section class="dataset-leaders" id="dataset-leaders" aria-labelledby="model-heading">
<div class="work-heading"><h2 id="model-heading">Dataset leaders</h2>
<a class="more-link" href="models.html">All model rankings →</a></div>
<p>{example} Can a model do better once we count the bits for its code and every correction?</p>
<div class="model-features">{''.join(feature(b) for b in boards[:2])}</div>
</section>"""


def model_table(board: Board) -> str:
    rows = []
    for m in board.models:
        score = m.entry.score
        place = f"{'Tied ' if m.rank.tied else ''}#{m.rank.position}"
        rows.append(f"""
<tr><td data-label="Rank">{place}</td>
<th scope="row">{m.link()}<small>{m.byline()}</small>
<details><summary>See code</summary>{code(m)}</details></th>
<td data-label="Code">{score.program_bits:,}</td>
<td data-label="Corrections and settings">{score.residual_bits:,}</td>
<td data-label="Total (MDL)"><strong>{score.total_bits:,}</strong></td>
<td data-label="Matched">{score.exact:,}/{score.visible:,}</td></tr>""")
    return f"""
<table class="model-table" aria-label="{board.title} model rankings">
<caption>All sizes are in bits. “Matched” counts the values the model got right before corrections.
Select a title for the evidence and citation.</caption>
<thead><tr><th scope="col">Rank</th><th scope="col">Model and contributor</th>
<th scope="col">Code</th><th scope="col">Corrections<br>and settings</th>
<th scope="col">Total<br>(MDL)</th><th scope="col">Matched</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table>"""


def dataset_section(board: Board) -> str:
    page = board.page
    origin = "Measured" if page.empirical_file is not None else "Synthetic"
    return f"""
<section id="{page.slug}" class="model-section">
<div class="work-heading"><h2>{board.title}</h2><span>{origin} · {page.count} · {board.count}</span></div>
<div class="model-comparison"><div><p>{escape(page.context.replace("CO2", "CO₂"))}</p>
<p><a href="datasets/{page.slug}/">Observations</a> ·
<a href="datasets/{page.slug}/history.html#leaderboard">Full history with reference programs</a></p></div>
<div>{costs(board)}</div></div>
{model_invitation(page, board.models[0].entry.score.total_bits)}
{model_table(board)}
</section>"""


def model_page(boards: list[Board], pages: Sequence[Page]) -> str:
    links = ''.join(f'<a href="#{b.page.slug}">{b.title}</a>' for b in boards)
    return f"""
<div class="model-board">
<h1>Which models need the fewest bits?</h1>
<div class="reader-text">
<p>Suppose you want to send someone a dataset. You can send every value directly,
at its original precision. This costs the same in any order for these CO₂ readings.
If each reading tends to be close to the last, you can often save space by sending
the first reading and the changes. If a block repeats exactly, you can send it once.
We use the <a href="notebook/storing-changes.html">shortest of these three</a> as a baseline.</p>
<p>Can a model capture more of the pattern? We rank submissions to each dataset by
<strong>minimum description length (MDL)</strong>. Count the bits for the program,
its settings and every correction needed to recover the published values exactly.
The smallest total wins.</p>
<p><a href="notebook/storing-changes.html#order">How much can you save just by sorting 72 random numbers?</a></p></div>
<nav class="model-jumps" aria-label="Compare models by dataset">{links}</nav>
{''.join(dataset_section(b) for b in boards)}
{first_models(pages, boards)}
<p><a href="datasets/">All datasets</a> · <a href="index.html#leaderboards">Contributor rankings</a></p>
</div>"""
