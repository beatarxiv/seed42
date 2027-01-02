"""Static dataset pages. An independent visit never loads a program or its results."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from html import escape
from pathlib import Path

from scripts.corrections import series_meta
from scripts.credits import Byline, Kind, dataset_credits, is_beats_baseline
from scripts.layout import GITHUB_URL, THEME_INIT_JS, Area, agent_invitation, footer, header
from scripts.publish_datasets import BaselineRow, Entry, Page
from scripts.storage import bits, difference, explanation
from seed42.dgp import PROGRAM_V1_SCHEMA
from seed42.target import RoundingRule

STYLES = """
main, .topbar-inner { max-width: 63rem; }
.nav { gap: .65rem; }
h1 { font-size: clamp(2rem, 5vw, 2.65rem); }
h2 { margin-top: 1.7rem; }
h3 { margin: 1.35rem 0 .45rem; font-size: 1.06rem; }
.sample { display: grid; grid-template-columns: minmax(0, 2.6fr) minmax(0, 1fr) minmax(0, .9fr) auto;
  align-items: center; gap: 1rem; padding: .84rem 0; border-bottom: 1px solid var(--line); }
.sample-head { min-width: 0; overflow-wrap: anywhere; }
.sample-head > a { color: var(--fg); font-weight: 670; text-decoration: none; }
.sample-head > a:hover { color: var(--acc); text-decoration: underline; }
.sample-status { display: flex; align-items: baseline; flex-wrap: wrap; gap: .32rem .55rem;
  margin-top: .24rem; font-size: .85rem; color: var(--mut); font-variant-numeric: tabular-nums; }
.sample-status a { font-weight: 560; }
.sample svg { display: block; width: 100%; max-width: 12rem; height: 2.9rem; }
.actions, .scoreline { display: flex; align-items: center; gap: .45rem 1rem; flex-wrap: wrap; }
.sample .actions { gap: .85rem; }
.actions, .meta { font-size: .88rem; color: var(--mut); }
.meta, .scoreline { font-variant-numeric: tabular-nums; }
.dir-summary { margin: 1rem 0 0; font-size: .95rem; color: var(--mut); }
.preview { width: 100%; display: block; margin: .55rem 0; }
.values { max-height:20rem; margin:.9rem 0; overflow:auto; font-variant-numeric:tabular-nums; }
.values thead { position:sticky; top:0; background:var(--surface-2); }
.values th { text-transform:none; letter-spacing:normal; }
.values tbody th { font:inherit; color:var(--mut); background:none; }
.values .gap { color:var(--mut); font-style:italic; }
.plot { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: .5rem; }
.source, .record pre { overflow-wrap: anywhere; }
.record pre { white-space: pre-wrap; }
.record { margin: 1rem 0; overflow-wrap: anywhere; scroll-margin-top: 5rem; }
.record .meta { margin: .75rem 0 0; }
.track { display: flex; height: .6rem; border-radius: 4px; overflow: hidden;
  background: var(--surface-2); margin: .75rem 0; }
.track span { background: var(--acc); }
.track i { background: var(--series-1); }
.track em { background: var(--info); font-style: normal; }
.key b { color: var(--acc); }
.key em { color: var(--series-1); font-weight: 600; font-style: normal; }
.scoreline strong { font-size: 1.12rem; }
.scoreline a { margin-left: auto; }
.source, .leaderboard td { overflow-wrap: anywhere; }
.source { margin: 1rem 0; }
.source p { margin: .45rem 0; }
#leaderboard { scroll-margin-top: 5rem; }
.leaderboard td a { font-weight: 600; }
.leaderboard td:nth-child(2) { min-width: 7rem; }
.leaderboard .sub { display: block; }
@media (max-width: 760px) {
  .sample { grid-template-columns: minmax(0, 1.25fr) minmax(0, 1fr); gap: .45rem .65rem; }
  .sample > .meta { grid-row: 2; }
  .sample .actions { gap: .6rem; justify-self: end; }
  .sample .btn-sm { padding: .35rem .45rem; }
  .sample svg { height: 2.4rem; }
  .panel { padding: 1rem; }
  .nav { gap: 0; }
  .nav a { padding: .25rem; }
}
@media (max-width: 560px) {
  .leaderboard td:nth-child(2) { min-width: 0; }
  .leaderboard td, .leaderboard th { padding: .4rem .22rem; }
  .leaderboard th { font-size: .65rem; white-space: normal; }
  .leaderboard td { font-size: .8rem; }
}
@media (max-width: 440px) {
  .sample { grid-template-columns: minmax(0, 1fr); }
  .sample > .meta { grid-row: auto; }
  .sample .actions { justify-self: start; }
}
"""


_URL_RE = re.compile(r"https?://[^\s<>\"']+")


def _co2(text: str) -> str:
    return text.replace("CO2", "CO₂")


def _linkify_urls(text: str) -> str:
    """Escape plain text while turning http(s) URLs into clickable links."""
    parts: list[str] = []
    pos = 0
    for match in _URL_RE.finditer(text):
        url = match.group(0).rstrip(".,;:)")
        parts.append(escape(text[pos : match.start()]))
        escaped = escape(url, quote=True)
        parts.append(f'<a href="{escaped}">{escaped}</a>')
        pos = match.start() + len(url)
    parts.append(escape(text[pos:]))
    return "".join(parts)


def _target_bytes(bits_threshold: int) -> int:
    return max(0, (bits_threshold - 1) // 8)


def _active_models(page: Page, bylines: Mapping[str, Byline] | None) -> list[Entry]:
    """Distinct active submitted models on a dataset, matching the model leaderboards."""
    if bylines is None:
        return [entry for entry in page.ranked if entry.submitted]
    return [
        entry
        for entry in page.ranked
        if any(
            ref in bylines
            and not bylines[ref].withdrawal
            and bylines[ref].credit.kind is Kind.PROGRAM
            for ref in entry.references
        )
    ]


def _verified_solution(page: Page, bylines: Mapping[str, Byline] | None) -> tuple[Entry, Byline | None] | None:
    """Shortest active verified challenge solution on a dataset, if any."""
    for entry in page.ranked:
        if not entry.withheld_verified:
            continue
        if bylines is None:
            return entry, None
        for ref in entry.references:
            row = bylines.get(ref)
            if row and not row.withdrawal and row.credit.kind is Kind.SOLUTION:
                return entry, row
    return None


def document(title: str, body: str, *, index: bool = False) -> str:
    up = "" if index else "../"
    root = up + "../"
    return f"""<!doctype html>
<html lang="en"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escape(title)} · Seed42</title>
{THEME_INIT_JS}
<link rel="stylesheet" href="{up}style.css">
<script defer src="{root}common.js"></script>
<script defer src="{root}observatory.js"></script></head>
<body>{header(Area.DATA, root)}<main id="content">{body}</main>{footer(root)}</body></html>
"""


def plot(page: Page, *, small: bool = False) -> str:
    """Dot plot in recorded order. Gaps stay blank and columns never get joined."""
    data = page.data
    n = math.prod(data.shape)
    if n > 2500:
        return '<span class="meta">See observations.json</span>'
    w, h = (180, 44) if small else (880, 180)
    low, high = min(v.number for v in data.target.values), max(v.number for v in data.target.values)
    radius = (1.4 if small else 3.2) if n < 250 else (0.75 if small else 1.8)
    points = []
    for i, value in zip(data.visible, data.target.values, strict=True):
        x = 4 + i * (w - 8) / (n - 1) if n > 1 else w / 2
        y = 4 + (high - value.number) / (high - low) * (h - 8) if high > low else h / 2
        points.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{radius}"/>')
    return (
        f'<svg class="preview" viewBox="0 0 {w} {h}" role="img" fill="var(--acc)" '
        f'aria-label="Values in recorded order from {low:g} to {high:g}">'
        f'<path d="M0 {h-1}H{w}" stroke="var(--line)"/>{"".join(points)}</svg>'
    )


def _complete_status(page: Page, models: Sequence[Entry]) -> str:
    if page.data.target.rounding is RoundingRule.INTERVAL:
        return '<span>Recipe or order claims only</span>'
    best_base = page.data.storage_v2.best
    default_bits = best_base.bits
    if not models:
        goal = _target_bytes(default_bits)
        if page.empirical_file:
            return (
                '<span class="badge b-order">First model</span>'
                f'<span>Beat {escape(best_base.id)} ({default_bits:,} bits / {goal:,} B)</span>'
            )
        return f'<span>Beat {escape(best_base.id)} ({default_bits:,} bits / {goal:,} B)</span>'
    leader_bits = models[0].score.total_bits
    model_count = f"{len(models)} model{'s' if len(models) != 1 else ''}"
    board_link = f'<a href="../models.html#{page.slug}">{model_count}</a>'
    if not is_beats_baseline(leader_bits, default_bits):
        goal = _target_bytes(default_bits)
        return (
            '<span class="badge b-order">Baseline leads</span>'
            f'<span>Beat {escape(best_base.id)} ({default_bits:,} bits / {goal:,} B) · {board_link}</span>'
        )
    return (
        f'<span class="badge b-exact">{model_count}</span>'
        f'<span>Lead {leader_bits:,} bits · beat {leader_bits:,} bits · '
        f'<a href="../models.html#{page.slug}">Rankings</a></span>'
    )


def _challenge_status(page: Page, solved: tuple[Entry, Byline | None] | None) -> str:
    if solved is None:
        goal = _target_bytes(page.data.storage_v2.best.bits)
        return (
            '<span class="badge b-order">Open</span>'
            f'<span>No exact solution yet · {goal:,} bytes or less (visible)</span>'
        )
    entry, row = solved
    program_bits = f"{entry.score.program_bits:,} bits"
    if row is not None:
        return (
            '<span class="badge b-exact">Solved</span>'
            f'<a href="../{escape(row.link)}">Verified solution</a>'
            f'<span>· {program_bits}</span>'
        )
    return f'<span class="badge b-exact">Solved</span><span>Verified solution · {program_bits}</span>'


def _sample_row(page: Page, status_html: str) -> str:
    source = "Measured" if page.empirical_file else "Synthetic"
    return (
        f'<div class="sample">'
        f'<div class="sample-head"><a href="{page.slug}/">{escape(_co2(page.title))}</a>'
        f'<div class="sample-status">{status_html}</div></div>'
        f'<span class="meta">{source} · {page.count}</span>{plot(page, small=True)}'
        f'<div class="actions"><a class="btn btn-sm" href="{page.slug}/join.txt">join.txt</a>'
        f'<a href="{page.slug}/history.html">History</a></div></div>'
    )


def directory(pages: Sequence[Page], *, bylines: Mapping[str, Byline] | None = None) -> str:
    complete = [p for p in pages if len(p.data.visible) == math.prod(p.data.shape)]
    withheld = [p for p in pages if len(p.data.visible) < math.prod(p.data.shape)]
    models_by_slug = {p.slug: _active_models(p, bylines) for p in complete}
    solved_by_slug = {p.slug: _verified_solution(p, bylines) for p in withheld}

    measured = [p for p in complete if p.empirical_file]
    synthetic_complete = [p for p in complete if not p.empirical_file]

    def _complete_order(page: Page) -> tuple[int, str]:
        if page.data.target.rounding is RoundingRule.INTERVAL:
            return (3, page.title)
        models = models_by_slug[page.slug]
        if not models:
            return (0 if page.empirical_file else 2, page.title)
        if not is_beats_baseline(models[0].score.total_bits, page.data.storage_v2.best.bits):
            return (1, page.title)
        return (2, page.title)

    measured.sort(key=_complete_order)
    synthetic_complete.sort(key=_complete_order)

    open_challenges = [p for p in withheld if solved_by_slug[p.slug] is None]
    solved_challenges = [p for p in withheld if solved_by_slug[p.slug] is not None]

    unbeaten_measured = [
        p
        for p in measured
        if p.data.target.rounding is not RoundingRule.INTERVAL
        and (
            not models_by_slug[p.slug]
            or not is_beats_baseline(models_by_slug[p.slug][0].score.total_bits, p.data.storage_v2.best.bits)
        )
    ]
    summary_parts: list[str] = []
    if unbeaten_measured:
        n = len(unbeaten_measured)
        summary_parts.append(
            f"{n} of {len(measured)} measured dataset{'s' if len(measured) != 1 else ''} "
            f"still {'have' if n != 1 else 'has'} no model beating automatic storage"
        )
    if open_challenges:
        n_open = len(open_challenges)
        summary_parts.append(
            f"{n_open} of {len(withheld)} withheld-value challenge{'s' if len(withheld) != 1 else ''} "
            f"{'are' if n_open != 1 else 'is'} still open"
        )
    summary = (
        f'<p class="dir-summary">{" and ".join(summary_parts)}.</p>'
        if summary_parts
        else ""
    )

    body = [
        f'<span class="eyebrow">{len(pages)} datasets</span><h1>Choose a dataset</h1>',
        (
            '<p class="lead">Open a dataset to see the numbers and try your own explanation. '
            'History includes automatic baselines, earlier attempts, scores and credits. It may give away an answer.</p>'
        ),
        '<div class="actions"><a href="../models.html">Model rankings by dataset</a>'
        '<a href="../challenges.html">Open challenges</a>'
        '<a href="../datasets.txt">Plain text index</a>'
        '<a href="../datasets.json" download>All observations (JSON)</a>'
        '<a href="../participate.html#suggest">Suggest a public dataset</a></div>',
        summary,
    ]
    if complete:
        body.append('<h2 id="complete-observations">Complete observations</h2>')
        body.append(
            '<p class="section-sub">Each target shows the current mark (program bits + corrections/settings + speed prior) '
            'that a model must beat to take Rank #1.</p>'
        )
        if measured and synthetic_complete:
            body.append('<h3 id="measured-datasets">Measured datasets</h3>')
            body.extend(_sample_row(p, _complete_status(p, models_by_slug[p.slug])) for p in measured)
            body.append('<h3 id="synthetic-datasets">Synthetic datasets</h3>')
            body.extend(_sample_row(p, _complete_status(p, models_by_slug[p.slug])) for p in synthetic_complete)
        else:
            body.extend(
                _sample_row(p, _complete_status(p, models_by_slug[p.slug]))
                for p in (*measured, *synthetic_complete)
            )
    if withheld:
        body.append('<h2 id="withheld-observations">Withheld observations</h2>')
        body.append(
            '<p class="section-sub">We gave these synthetic datasets neutral names so you can '
            'try to work out how we made them. Choose a plot that interests you. You can explain '
            'part of the pattern or <a href="../challenges.html">try to predict the missing numbers</a>.</p>'
        )
        if open_challenges:
            body.append(
                f'<h3 id="open-challenges">Open challenges ({len(open_challenges)})</h3>'
            )
            body.extend(_sample_row(p, _challenge_status(p, None)) for p in open_challenges)
        if solved_challenges:
            body.append(
                f'<h3 id="solved-challenges">Solved challenges ({len(solved_challenges)})</h3>'
            )
            body.extend(
                _sample_row(p, _challenge_status(p, solved_by_slug[p.slug]))
                for p in solved_challenges
            )
    return document("Datasets", "".join(body), index=True)


def observation_table(page: Page) -> str:
    """Preserve printed precision and positions, including every gap in a challenge."""
    data = page.data
    count = math.prod(data.shape)
    if count > 2500 or len(data.shape) > 2:
        return ""
    width = data.shape[1] if len(data.shape) == 2 else 1
    labels = page.labels
    meta = None if labels else series_meta(page)
    if labels:
        if len(labels.columns) != width:
            raise ValueError("Column labels do not match the observations")
        headings = (labels.row, *labels.columns)
    elif meta is not None:
        headings = meta.column_headings(width)
    elif width == 1:
        headings = ("Position", "Value")
    else:
        headings = ("Row", *(f"Column {i+1}" for i in range(width)))
    head = "".join(f'<th scope="col">{escape(name)}</th>' for name in headings)
    cells = ['<td class="gap">Hidden</td>'] * count
    for index, value in zip(data.visible, data.target.values, strict=True):
        text = labels.values[value.text] if labels else value.text
        cells[index] = f"<td>{escape(text)}</td>"
    rows = "".join(
        f'<tr><th scope="row">{escape(meta.row_label(i // width) if meta else str(i // width + 1))}</th>'
        f'{"".join(cells[i:i+width])}</tr>'
        for i in range(0, count, width)
    )
    aria = f"Observations ({meta.unit})" if meta and meta.unit else "Observations"
    table = (
        f'<div class="wrap values" role="region" tabindex="0" aria-label="{escape(aria)}">'
        f'<table><thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table></div>'
    )
    return table if labels else f"<details><summary>See the values in order</summary>{table}</details>"


def automatic(page: Page, *, show_goal: bool = False) -> str:
    sv2 = page.data.storage_v2
    goal = ""
    if show_goal and page.data.target.rounding is not RoundingRule.INTERVAL:
        best = sv2.best
        target = _target_bytes(best.bits)
        hidden = math.prod(page.data.shape) > len(page.data.visible)
        gaps = " The shared map of hidden positions is free." if hidden else ""
        goal = (
            f" To beat the automatic baseline (<code>{escape(best.id)}</code>), "
            f"keep total bits below <strong>{best.bits:,} bits</strong> ({target:,} bytes or less).{gaps}"
        )
    return (
        f'<h2>How much space do the numbers take?</h2><p>{explanation(sv2)}{goal} '
        '<a href="../../notebook/storing-changes.html">How Seed42 builds automatic baselines</a></p>'
    )


def start(page: Page) -> str:
    shape = " × ".join(map(str, page.data.shape))
    summary = f"{shape} · {page.count}" if len(page.data.shape) > 1 else page.count
    order = "In recorded order, row by row." if len(page.data.shape) > 1 else "In recorded order."
    if math.prod(page.data.shape) > len(page.data.visible):
        order += " Gaps indicate withheld values."
    numbers = [v.number for v in page.data.target.values]
    meta = series_meta(page)
    unit = f" {escape(meta.unit)}" if meta and meta.unit else ""
    is_interval = page.data.target.rounding is RoundingRule.INTERVAL
    draft = "" if is_interval else '<a class="btn" download href="draft.json">Get draft</a>'
    # Keep the fresh starting path observation-only: use the built-in storage baseline, never history.
    beat_bits = None if is_interval else page.data.storage_v2.best.bits
    title = _co2(page.title)
    return document(title, f"""
<span class="eyebrow">Observations</span><h1>{escape(title)}</h1>
<p class="lead">{escape(_co2(page.context))}</p>
<p>{escape(_co2(page.question))}</p>
{agent_invitation(dataset=page.slug, beat_bits=beat_bits)}
<div class="panel">
<div class="plot"><strong>{summary}</strong>
<a href="observations.json">Observations (JSON)</a></div>
{plot(page) if page.labels is None else ""}
{observation_table(page)}
<div class="plot meta"><span>{order}</span>
<span>Range {min(numbers):g} to {max(numbers):g}{unit}</span></div>
</div>
{automatic(page, show_goal=True)}
<div class="cta-row">
<a class="btn btn-primary" href="join.txt">Read join.txt</a>
{draft}<a class="btn" download href="../../score.pyz">Get scorer</a>
<a class="btn" href="../../programs.txt">How to contribute</a>
</div>
<p>Ready to see earlier work? <a href="history.html">Open history</a> for sources and credits
or <a href="history.html#leaderboard">compare programs and baselines on the leaderboard</a>.</p>
""")


def citations(refs: Sequence[str], links: dict[str, str], label: str = "Based on") -> str:
    if not refs:
        return ""
    names = ", ".join(f'<a href="{links[ref]}">{escape(ref)}</a>' for ref in refs)
    return f'<p class="meta">{escape(label)} {names}</p>'


def leaderboard(page: Page, bylines: Mapping[str, Byline]) -> str:
    ranked_rows = list(page.leaderboard())
    show_speed = any(
        isinstance(item, Entry) and item.score.speed_bits > 0 for _, item in ranked_rows
    )
    rows = []
    for rank, item in ranked_rows:
        if isinstance(item, BaselineRow):
            speed_td = '<td class="num">0</td>' if show_speed else ""
            rows.append(
                f'<tr class="baseline-row"><td class="num">{rank}</td>'
                f'<td><strong>{escape(item.label)}</strong> <span class="badge b-mut">baseline</span>'
                f'<span class="sub">{escape(item.author)} · <code>{escape(item.id)}</code> · '
                f'<a href="{escape(item.archive_name)}" download>.s42 ({len(item.baseline.archive):,} B)</a></span></td>'
                f'<td class="num">0</td>'
                f'<td class="num">{item.total_bits:,}</td>'
                f'{speed_td}<td class="num"><strong>{item.total_bits:,}</strong></td>'
                f'<td class="num">—</td></tr>'
            )
            continue
        sources = [(item.id, item.dgp.author), *((c.id, c.author) for c in item.also)]
        authors = dict.fromkeys(
            bylines[ref].signature if ref in bylines else author for ref, author in sources
        )
        label = escape(", ".join(authors))
        if any(bylines[ref].withdrawal for ref in item.references if ref in bylines):
            label += " · Withdrawn"
        score = item.score
        if score.program_schema == PROGRAM_V1_SCHEMA:
            tag = ' <span class="badge b-mut">v1 DSL</span>'
        elif score.mode is not None:
            tag = f' <span class="badge b-info">{escape(score.mode.name.lower())}</span>'
        else:
            tag = ""
        speed_td = f'<td class="num">{score.speed_bits:,}</td>' if show_speed else ""
        rows.append(
            f'<tr><td class="num">{rank}</td><td><a href="#{item.filename[:-5]}">{label}</a>{tag}'
            f'<span class="sub">{escape(item.id)}</span></td>'
            f'<td class="num">{score.program_bits:,}</td>'
            f'<td class="num">{score.residual_bits:,}</td>'
            f'{speed_td}<td class="num"><strong>{score.total_bits:,}</strong></td>'
            f'<td class="num">{score.exact}/{score.visible}</td></tr>'
        )
    speed_th = '<th class="num">Speed</th>' if show_speed else ""
    return (
        '<div class="wrap"><table class="leaderboard" aria-labelledby="leaderboard">'
        '<thead><tr><th class="num">Rank</th><th>Program or baseline</th>'
        '<th class="num">Code</th><th class="num">Residuals</th>'
        f'{speed_th}<th class="num">Total bits</th><th class="num">Matches</th></tr></thead>'
        f'<tbody>{"".join(rows)}</tbody></table></div>'
    )


def history(page: Page, links: dict[str, str], bylines: Mapping[str, Byline]) -> str:
    def byline(ref: str, name: str) -> str:
        credit = bylines.get(ref)
        label = escape(credit.name if credit else name)
        if credit and credit.handle:
            label = f'<a href="https://beatarxiv.org/contributors/{escape(credit.handle)}/">{label}</a>'
        if credit and credit.agent:
            label += f' with {escape(credit.agent)}'
        if credit and credit.publication and credit.publication.pull_request:
            pr = credit.publication.pull_request
            label += f' · <a href="{GITHUB_URL}/pull/{pr}">PR #{pr}</a>'
        if credit and credit.withdrawal:
            label += f' · Withdrawn · {escape(credit.withdrawal)}'
        elif credit:
            label += f' · <a href="../../{credit.link}">Share or cite this result</a>'
        return label

    entries = page.ranked
    sv2 = page.data.storage_v2
    source = page.data.target.source
    title = _co2(page.title)
    body = [
        f'<span class="eyebrow">History</span><h1>{escape(title)}</h1>',
        f'<p class="lead">{escape(_co2(page.question))}</p>',
        (
            '<div class="cta-row"><a class="btn" href="index.html">Observations</a>'
            '<a class="btn" href="history.json">History (JSON)</a>'
            f'<a class="btn" href="{escape(page.source)}">Source record</a></div>'
        ),
    ]
    body.append('<div class="source" id="source">')
    for label, detail in (
        ("Source", source.citation),
        ("Location", source.locator),
        ("Starting hypothesis", source.hypothesis),
    ):
        if detail:
            rendered = _linkify_urls(detail) if label in ("Source", "Location") else escape(detail)
            body.append(f'<p><strong>{label}</strong> · {rendered}</p>')
    for ref, label, name in dataset_credits(page):
        body.append(f'<p><strong>{label}</strong> · {byline(ref, name)}</p>')
    body.append('</div>')
    if page.notes:
        body.append(
            '<h2 id="notes">Research notes</h2>'
            '<p>Contributors describe their own checks and open questions. These notes carry no score.</p>'
        )
        for name, note in page.notes.items():
            paragraphs = "".join(f"<p>{escape(line)}</p>" for line in note.note.splitlines() if line.strip())
            row = bylines.get(name)
            publication = row.publication if row and not row.withdrawal else None
            heading = f"<h3>{escape(publication.title)}</h3>" if publication and publication.title else ""
            if publication and publication.description:
                paragraphs = (
                    f"<p>{escape(publication.description)}</p>"
                    "<details><summary>Read the submitted research note</summary>"
                    f"{paragraphs}</details>"
                )
            body.append(
                f'<article class="record panel" id="note-{Path(name).stem}">'
                f'{heading}<strong>{byline(name, note.author)}</strong>{paragraphs}'
                f'{citations(note.based_on, links)}'
                f'<p class="meta">Credit this as <code>{escape(name)}</code></p></article>'
            )
    body.append(automatic(page))
    body.append('<h2 id="leaderboard">Leaderboard</h2>')
    body.append(
        '<p class="key">Lower totals rank first. Equal totals share a rank. '
        'Automatic storage baselines compete directly alongside submitted models. '
        'Each bar adds the <b>program</b> to its <em>corrections and settings</em> (plus speed prior when nonzero). '
        'Matches count visible values before corrections. Every file recovers all visible values. '
        '<a href="../../notebook/storing-changes.html">How scoring works</a>.</p>'
    )
    body.append(leaderboard(page, bylines))
    if entries:
        scale = max(sv2.direct.bits, entries[-1].score.total_bits)
        body.append("<h2>Programs and notes</h2>")
        for entry in entries:
            score, dgp = entry.score, entry.dgp
            match = f"{score.exact} of {score.visible} visible values matched"
            check_history = ""
            if entry.withheld_verified:
                match += f" · {entry.withheld_verified} withheld values matched in a repeatable public check"
                row = bylines.get(entry.id)
                if row and not row.withdrawal and row.publication and row.publication.description:
                    check_history = f"<p>{escape(row.publication.description)}</p>"
            if score.inline_patch_bits:
                before = score.exact_before_patches
                count = f"{before} before" if before is not None else "before count unavailable"
                match += f" after corrections ({count}, {score.inline_patch_bits:.0f} bits charged)"
            also = "".join(
                f'<p>Same program recorded by {byline(c.id, c.author)} in <code>{escape(c.id)}</code></p>'
                f'<p>{escape(c.note)}</p>{citations(c.based_on, links)}'
                for c in entry.also
            )
            speed_span = f" + <b>{score.speed_bits:,} speed</b>" if score.speed_bits else ""
            if score.mode is not None:
                details_parts = [
                    f"Mode: {score.mode.name.lower()}",
                    f"Work: {score.work_units:,} units ({bits(score.speed_bits)} speed)",
                    f"RMSE: {score.rmse:.4g}",
                ]
                if score.residual_mode is not None:
                    details_parts.append(f"Residuals: {score.residual_mode.name.lower()}")
                if score.quantum.q > 1:
                    details_parts.append(f"Quantum: {score.quantum.q}")
                detail_line = f'<p class="meta">{" · ".join(details_parts)}</p>'
            elif score.legacy is not None:
                detail_line = (
                    f'<p class="meta">Legacy v1 DSL · Previous probability-based score · '
                    f'{score.legacy.total_bits:,.2f} bits</p>'
                )
            else:
                detail_line = ""
            speed_seg = (
                f'<em style="width:{100*score.speed_bits/scale:.4f}%"></em>'
                if score.speed_bits > 0
                else ""
            )
            body.append(f"""
<article class="record panel" id="{entry.filename[:-5]}">
<div class="scoreline"><strong>{score.total_bits:,} bits</strong>
<span class="key"><b>{score.program_bits:,} program</b> + <em>{score.residual_bits:,} corrections and settings</em>{speed_span}</span>
<a href="{entry.filename}" download>Get program</a>
<a href="{entry.archive_name}" download>Reconstruction ({len(score.archive.data):,} bytes)</a></div>
<div class="track" aria-hidden="true"><span style="width:{100*score.program_bits/scale:.4f}%"></span>
<i style="width:{100*score.residual_bits/scale:.4f}%"></i>{speed_seg}</div>
<p class="meta">{match} · {byline(entry.id, dgp.author)}</p>
{check_history}
{citations(entry.cited_in_notes, links, "Cited in")}
<p>{difference(score, sv2)}</p>
{detail_line}
<p class="meta">Original submission · Scores in this note may predate changes to the scorer.</p>
<p>{escape(dgp.note)}</p>
<pre><code>{escape(dgp.program)}</code></pre>
<p class="meta">Credit this as <code>{escape(entry.id)}</code></p>
{citations(dgp.based_on, links)}{also}
</article>""")
    else:
        body.append(
            f'<p>No model has been submitted for this dataset yet. '
            f'Automatic baseline <code>{escape(sv2.best.id)}</code> currently leads at {sv2.best.bits:,} bits.</p>'
        )
    if page.evidence:
        body.append("<h2>Other records and checks</h2><ul>")
        body.extend(f'<li><a href="{escape(e.path)}">{escape(e.label)}</a></li>' for e in page.evidence)
        body.append("</ul>")
    body.append('<a class="btn btn-primary" href="join.txt">Contribute a program</a>')
    return document(f"{title} history", "".join(body))


def render_datasets(site: Path, pages: Sequence[Page], css: str, *, bylines: Mapping[str, Byline] | None = None) -> None:
    index = site / "datasets"
    links = {
        ref: f"../{p.slug}/history.html#{e.filename[:-5]}"
        for p in pages for e in p.ranked for ref in e.references
    }
    links.update({
        ref: f"../{p.slug}/history.html#note-{Path(ref).stem}"
        for p in pages for ref in p.notes
    })
    (index / "style.css").write_text(css + STYLES, encoding="utf-8")
    (index / "index.html").write_text(directory(pages, bylines=bylines), encoding="utf-8")
    for page in pages:
        folder = index / page.slug
        (folder / "index.html").write_text(start(page), encoding="utf-8")
        (folder / "history.html").write_text(history(page, links, bylines or {}), encoding="utf-8")
