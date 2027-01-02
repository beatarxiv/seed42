"""Compare submitted models directly against automatic storage baselines on the same observations."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from html import escape

from scripts.publish_datasets import BASELINE_AUTHOR, Entry, Page, competition_ranks
from scripts.results import ModelRank, Result, model_invitation
from scripts.storage import bits, comparison, explanation
from seed42.storage import BaselineDGP, Method
from seed42.target import RoundingRule


@dataclass(frozen=True)
class Model:
    entry: Entry
    rank: ModelRank
    credits: tuple[Result, ...]

    @property
    def total_bits(self) -> int:
        return self.entry.score.total_bits

    def byline(self) -> str:
        return " · ".join(
            f'<a href="activity.html#{r.anchor}">{escape(r.row.signature)}</a>'
            for r in self.credits
        )

    def link(self) -> str:
        return " · ".join(f'<a href="{r.row.link}">{escape(r.title)}</a>' for r in self.credits)


@dataclass(frozen=True)
class BaselineBoardRow:
    """First-class automatic baseline row competing directly in a dataset's model table."""

    baseline: BaselineDGP
    archive_name: str
    rank: ModelRank
    author: str = BASELINE_AUTHOR

    @property
    def total_bits(self) -> int:
        return self.baseline.bits


@dataclass(frozen=True)
class Board:
    page: Page
    models: tuple[Model, ...]
    rows: tuple[Model | BaselineBoardRow, ...]

    @property
    def leaders(self) -> tuple[Model | BaselineBoardRow, ...]:
        return tuple(row for row in self.rows if row.rank.position == 1)

    @property
    def submitted_leaders(self) -> tuple[Model, ...]:
        return tuple(m for m in self.models if m.rank.position == 1 and m.rank.beats_baseline)

    @property
    def best_bits(self) -> int:
        return min(row.total_bits for row in self.rows)

    @property
    def last_submission(self) -> date:
        return max(
            (r.row.publication.day for m in self.models for r in m.credits if r.row.publication),
            default=date.min,
        )

    @property
    def title(self) -> str:
        return escape(self.page.title.replace("CO2", "CO₂"))

    @property
    def count(self) -> str:
        n = len(self.models)
        b = len(self.rows) - n
        return f"{n} submitted model{'s' if n != 1 else ''} · {b} baseline{'s' if b != 1 else ''}"


def model_boards(records: Mapping[str, Result]) -> list[Board]:
    """One row per distinct submitted model plus every automatic baseline on that dataset."""
    grouped: dict[str, dict[str, list[Result]]] = defaultdict(lambda: defaultdict(list))
    for result in records.values():
        if result.model_rank:
            credit = result.row.credit
            if not credit.result_id:
                raise ValueError(f"Missing model identity for {credit.id}")
            grouped[credit.target_id][credit.result_id].append(result)
    boards = []
    for group in grouped.values():
        models: list[Model] = []
        for credits in group.values():
            first = credits[0]
            sv2 = first.page.data.storage_v2
            expected_count = len(group) + len(sv2.baselines)
            if not first.entry or not first.model_rank or expected_count != first.model_rank.count:
                raise ValueError("Inconsistent model comparison")
            models.append(Model(first.entry, first.model_rank, tuple(credits)))
        models.sort(key=lambda m: (m.rank.position, m.entry.id))
        page = models[0].credits[0].page
        sv2 = page.data.storage_v2
        all_sizes = [b.bits for b in sv2.baselines] + [m.total_bits for m in models]
        counts = Counter(all_sizes)
        positions = competition_ranks(all_sizes)
        best_bits = min(all_sizes)
        best_baseline = sv2.best.bits
        baseline_rows = [
            BaselineBoardRow(
                baseline=b,
                archive_name=b.id.replace("/", "-") + ".s42",
                rank=ModelRank(
                    position=positions[b.bits],
                    count=len(all_sizes),
                    tied=counts[b.bits] > 1,
                    bits_behind=b.bits - best_bits,
                    beats_baseline=False,
                    baseline_bits=best_baseline,
                ),
            )
            for b in sv2.baselines
        ]
        all_rows: list[Model | BaselineBoardRow] = [*baseline_rows, *models]
        all_rows.sort(
            key=lambda row: (
                row.rank.position,
                0 if isinstance(row, BaselineBoardRow) else 1,
                row.baseline.id if isinstance(row, BaselineBoardRow) else row.entry.id,
            )
        )
        boards.append(Board(page, tuple(models), tuple(all_rows)))
    return sorted(
        boards,
        key=lambda b: (
            b.page.empirical_file is None,
            not bool(b.submitted_leaders),
            -b.last_submission.toordinal(),
            b.page.title,
            b.page.slug,
        ),
    )


def costs(board: Board) -> str:
    """Each dataset has its own scale. The bars compare complete lossless files."""
    storage = board.page.data.storage_v2
    score = board.models[0].entry.score
    rows = comparison(storage, score)
    scale = max(row.bits for row in rows)
    lowest = min(row.bits for row in rows)
    bars = []
    for label, size in rows:
        best = ' class="shortest"' if size == lowest else ""
        bars.append(
            f'<div{best}><dt>{label}</dt><dd>{bits(size)}'
            f'<span aria-hidden="true" style="width:{100 * size / scale:.4f}%"></span></dd></div>'
        )
    best_method = Method(storage.best.id.removeprefix("baseline/"))
    saved = storage.best.bits - score.total_bits
    if best_method is Method.DIRECT:
        if saved > 0:
            outcome = f"The model saves <strong>{bits(saved)}</strong> over direct storage."
        elif saved == 0:
            outcome = "The model ties direct storage."
        else:
            outcome = f"Direct storage leads the shortest submission by <strong>{bits(-saved)}</strong>."
    else:
        method = "Storing changes" if best_method is Method.CHANGES else "Storing one copy of the pattern"
        outcome = f"{method} saves <strong>{bits(storage.direct.bits - storage.best.bits)}</strong>. "
        if saved > 0:
            outcome += f"The leading model saves another <strong>{bits(saved)}</strong>."
        elif saved == 0:
            outcome += "The shortest submission ties that baseline."
        else:
            outcome += f"The automatic baseline leads the shortest submission by <strong>{bits(-saved)}</strong>."
    return f'<dl class="model-bars">{"".join(bars)}</dl><p class="model-outcome">{outcome}</p>'


def code(model: Model, *, single: bool = True) -> str:
    score = model.entry.score
    title = "" if single else f'<p>{model.link()}</p>'
    speed_note = f" + {bits(score.speed_bits)} speed" if score.speed_bits else ""
    mode_note = (
        f" Mode: {score.mode.name.lower()} · {score.work_units:,} work units."
        if score.mode is not None
        else ""
    )
    return f"""{title}
<pre><code>{escape(model.entry.dgp.program)}</code></pre>
<p>{bits(score.program_bits)} of code + {bits(score.residual_bits)} for corrections and settings{speed_note}.
The program alone matched {score.exact:,} of {score.visible:,} values.{mode_note}</p>"""


def first_models(pages: Sequence[Page], boards: Sequence[Board], *, home: bool = False) -> str:
    """Invite a first model on measured data until a scored submission is active."""
    ranked = {board.page.data.digest for board in boards}
    waiting = sorted(
        (
            p
            for p in pages
            if p.empirical_file
            and p.data.digest not in ranked
            and p.data.target.rounding is not RoundingRule.INTERVAL
        ),
        key=lambda p: p.title,
    )
    if not waiting:
        return ""
    more = ""
    if home and len(waiting) > 2:
        more = f'<a href="models.html#first-models">See all {len(waiting)} datasets →</a>'
        waiting = waiting[:2]
    cards = []
    for page in waiting:
        best = page.data.storage_v2.best
        cards.append(f"""
<article class="first-model" id="first-{page.slug}">
<h3><a href="datasets/{page.slug}/">{escape(page.title)}</a></h3>
<p>{escape(page.question)}</p>
<p class="first-size">{explanation(page.data.storage_v2)} <strong>{escape(best.id)}</strong> leads at {bits(best.bits)}.</p>
{model_invitation(page)}
</article>""")
    return f"""
<section id="first-models" class="first-models" aria-labelledby="first-heading">
<div class="work-heading"><h2 id="first-heading">Your agent could submit the first model</h2>{more}</div>
<div class="model-features">{''.join(cards)}</div>
</section>"""


def feature(board: Board) -> str:
    submitted_leaders = board.submitted_leaders
    if submitted_leaders:
        tie = len(submitted_leaders) > 1
        heading = "Tied for #1" if tie else "Rank #1 model"
        people = {tuple((r.anchor, r.row.signature) for r in m.credits) for m in submitted_leaders}
        shared = len(people) == 1
        titles = "".join(
            f'<li>{m.link()}{"" if shared else f"<small>{m.byline()}</small>"}</li>'
            for m in submitted_leaders
        )
        authors = f'<p class="model-author">{submitted_leaders[0].byline()}</p>' if shared else ""
        action = "See the programs" if tie else "See the program"
        details = f'<details><summary>{action}</summary>{"".join(code(m, single=not tie) for m in submitted_leaders)}</details>'
    else:
        best_base = board.page.data.storage_v2.best
        archive_name = best_base.id.replace("/", "-") + ".s42"
        shortest = board.models[0]
        heading = "Rank #1 automatic baseline"
        titles = (
            f'<li><strong>{escape(best_base.label)}</strong> '
            f'<small>{BASELINE_AUTHOR} · <code>{escape(best_base.id)}</code> · '
            f'<a href="datasets/{board.page.slug}/{archive_name}" download>.s42</a></small></li>'
        )
        authors = f'<p class="model-author">Best submission: #{shortest.rank.position} ({bits(shortest.total_bits)}) · {shortest.byline()}</p>'
        details = f'<details><summary>See best submission</summary>{code(shortest)}</details>'
    return f"""
<article class="model-feature" id="leader-{board.page.slug}">
<div class="model-label"><span>{board.page.count}</span><span>{board.count}</span></div>
<h3><a href="models.html#{board.page.slug}">{board.title}</a></h3>
{costs(board)}
<p class="model-award">{heading}</p>
<ul>{titles}</ul>{authors}
<div class="model-actions">
{details}
<a class="more-link" href="models.html#{board.page.slug}">Compare models →</a></div>
{model_invitation(board.page, board.best_bits)}
</article>"""


def highlights(boards: list[Board]) -> str:
    if not boards:
        return ""
    station = next((b for b in boards if b.page.empirical_file == "mauna-loa-co2-1959-1997.v1.json"), None)
    example = (
        "When consecutive readings tend to be close together, storing the "
        '<a href="notebook/storing-changes.html">changes</a> often saves space.'
    )
    if station:
        first, second = station.page.data.target.values[:2]
        example = (
            f"The Mauna Loa CO₂ record starts with {escape(first.text)} and {escape(second.text)} "
            f"parts per million. We can write the second reading as a change of "
            f"<strong>{second.decimal - first.decimal:+}</strong>. Most monthly changes are small, "
            'so <a href="notebook/storing-changes.html">storing the changes</a> sets a tight automatic baseline.'
        )
    return f"""
<section class="dataset-leaders" id="dataset-leaders" aria-labelledby="model-heading">
<div class="work-heading"><h2 id="model-heading">Dataset leaders</h2>
<a class="more-link" href="models.html">All model rankings →</a></div>
<p>{example} Automatic baselines compete directly on every dataset leaderboard. Can a Python model beat them once we count code, corrections, and speed?</p>
<div class="model-features">{''.join(feature(b) for b in boards[:2])}</div>
</section>"""


def model_table(board: Board) -> str:
    show_speed = any(isinstance(row, Model) and row.entry.score.speed_bits > 0 for row in board.rows)
    rows_html = []
    for row in board.rows:
        place = f"{'Tied ' if row.rank.tied else ''}#{row.rank.position}"
        if isinstance(row, BaselineBoardRow):
            b = row.baseline
            speed_td = '<td data-label="Speed">0</td>' if show_speed else ""
            rows_html.append(f"""
<tr class="baseline-row"><td data-label="Rank">{place}</td>
<th scope="row"><strong>{escape(b.label)}</strong> <span class="badge b-mut">baseline</span>
<small>{escape(row.author)} · <code>{escape(b.id)}</code> · <a href="datasets/{board.page.slug}/{escape(row.archive_name)}" download>Reconstruction ({len(b.archive):,} B)</a></small></th>
<td data-label="Code">0</td>
<td data-label="Corrections and settings">{b.bits:,}</td>
{speed_td}<td data-label="Total"><strong>{b.bits:,}</strong></td>
<td data-label="Matched">—</td></tr>""")
        else:
            score = row.entry.score
            mode_badge = (
                f' <span class="badge b-info">{escape(score.mode.name.lower())}</span>'
                if score.mode is not None
                else ""
            )
            speed_td = f'<td data-label="Speed">{score.speed_bits:,}</td>' if show_speed else ""
            rows_html.append(f"""
<tr><td data-label="Rank">{place}</td>
<th scope="row">{row.link()}{mode_badge}<small>{row.byline()}</small>
<details><summary>See code</summary>{code(row)}</details></th>
<td data-label="Code">{score.program_bits:,}</td>
<td data-label="Corrections and settings">{score.residual_bits:,}</td>
{speed_td}<td data-label="Total"><strong>{score.total_bits:,}</strong></td>
<td data-label="Matched">{score.exact:,}/{score.visible:,}</td></tr>""")
    speed_th = '<th scope="col">Speed</th>' if show_speed else ""
    return f"""
<table class="model-table" aria-label="{board.title} model rankings">
<caption>All sizes are in bits (total = code + corrections/settings + speed prior). Automatic storage baselines compete directly alongside submitted Python models. “Matched” counts visible values reproduced before corrections.</caption>
<thead><tr><th scope="col">Rank</th><th scope="col">Model or baseline</th>
<th scope="col">Code</th><th scope="col">Corrections<br>and settings</th>
{speed_th}<th scope="col">Total</th><th scope="col">Matched</th></tr></thead>
<tbody>{''.join(rows_html)}</tbody></table>"""


def dataset_section(board: Board) -> str:
    page = board.page
    origin = "Measured" if page.empirical_file is not None else "Synthetic"
    return f"""
<section id="{page.slug}" class="model-section">
<div class="work-heading"><h2>{board.title}</h2><span>{origin} · {page.count} · {board.count}</span></div>
<div class="model-comparison"><div><p>{escape(page.context.replace("CO2", "CO₂"))}</p>
<p><a href="datasets/{page.slug}/">Observations</a> ·
<a href="datasets/{page.slug}/history.html#leaderboard">Full history with automatic baselines and reference programs</a></p></div>
<div>{costs(board)}</div></div>
{model_invitation(page, board.best_bits)}
{model_table(board)}
</section>"""


def model_page(boards: list[Board], pages: Sequence[Page]) -> str:
    links = "".join(f'<a href="#{b.page.slug}">{b.title}</a>' for b in boards)
    return f"""
<div class="model-board">
<h1>Which models need the fewest bits?</h1>
<div class="reader-text">
<p>Suppose you want to send someone a dataset. You can send every value directly,
at its original precision. If each reading tends to be close to the last, you can
often save space by sending the first reading and the changes. If a block repeats
exactly, you can send it once. Each of these <a href="notebook/storing-changes.html">automatic baselines</a>
appears directly on every dataset leaderboard as a ranked entry with a downloadable reconstruction.</p>
<p>Can a Python model capture more of the pattern? We rank submissions alongside the
automatic baselines by <strong>minimum description length plus Levin speed prior</strong>:
code bits + settings, spelling, and correction bits + speed bits for heavy computation.
To lead a dataset, a model must strictly beat the best automatic baseline.</p>
<p><a href="notebook/storing-changes.html#order">How much can you save just by sorting 72 random numbers?</a></p></div>
<nav class="model-jumps" aria-label="Compare models by dataset">{links}</nav>
{''.join(dataset_section(b) for b in boards)}
{first_models(pages, boards)}
<p><a href="datasets/">All datasets</a> · <a href="index.html#leaderboards">Contributor rankings</a></p>
</div>"""
