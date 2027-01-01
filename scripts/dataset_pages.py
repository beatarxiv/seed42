"""Static dataset pages. An independent visit never loads a program or its results."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from html import escape
from pathlib import Path

from scripts.corrections import series_meta
from scripts.credits import Byline, dataset_credits
from scripts.layout import GITHUB_URL, THEME_INIT_JS, Area, agent_invitation, header
from scripts.publish_datasets import Page
from scripts.storage import difference, explanation
from seed42.target import RoundingRule

STYLES = """
main, .topbar-inner { max-width: 63rem; }
.nav { gap: .65rem; }
h1 { font-size: clamp(2rem, 5vw, 2.65rem); }
h2 { margin-top: 1.7rem; }
.sample { display: grid; grid-template-columns: 2fr 1.1fr 1fr auto; align-items: center; gap: 1rem;
  padding: .84rem 0; border-bottom: 1px solid var(--line); }
.sample > a:first-child { color: var(--fg); font-weight: 670; text-decoration: none; }
.sample > a:first-child:hover { color: var(--acc); text-decoration: underline; }
.sample svg { display: block; width: 100%; max-width: 12rem; height: 2.9rem; }
.sample .actions, .scoreline { display: flex; align-items: center; gap: .85rem; flex-wrap: wrap; }
.actions, .meta { font-size: .88rem; color: var(--mut); }
.meta, .scoreline { font-variant-numeric: tabular-nums; }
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
  .sample { grid-template-columns: 1.2fr 1fr; gap: .45rem; }
  .sample > .meta { grid-row: 2; }
  .sample .actions { gap: .6rem; }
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
"""

def document(title: str, body: str, *, index: bool = False) -> str:
    up = "" if index else "../"
    return f"""<!doctype html>
<html lang="en"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escape(title)} · Seed42</title>
{THEME_INIT_JS}
<link rel="stylesheet" href="{up}style.css">
<script defer src="{up}../common.js"></script></head>
<body>{header(Area.DATA, up + "../")}<main id="content">{body}</main></body></html>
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


def directory(pages: Sequence[Page]) -> str:
    body = [
        f'<span class="eyebrow">{len(pages)} datasets</span><h1>Choose a dataset</h1>',
        ('<p class="lead">Open a dataset to see the numbers and try your own explanation. '
        'History includes earlier attempts, scores and credits. It may give away an answer.</p>'),
        '<div class="actions"><a href="../models.html">Model rankings by dataset</a><a href="../datasets.txt">Plain text index</a>'
        '<a href="../datasets.json" download>All observations (JSON)</a>'
        '<a href="../participate.html#suggest">Suggest a public dataset</a></div>',
    ]
    for heading, withheld in (("Complete observations", False), ("Withheld observations", True)):
        subset = [p for p in pages if (len(p.data.visible) < math.prod(p.data.shape)) == withheld]
        if not subset:
            continue
        body.append(f"<h2>{heading}</h2>")
        if withheld:
            body.append('<p class="section-sub">We gave these synthetic datasets neutral names so you can '
                        'try to work out how we made them. Choose a plot that interests you. You can explain '
                        'part of the pattern or <a href="../challenges.html">try to predict the missing numbers</a>.</p>')
        for page in subset:
            source = "Measured" if page.empirical_file else "Synthetic"
            body.append(
                f'<div class="sample"><a href="{page.slug}/">{escape(page.title)}</a>'
                f'<span class="meta">{source} · {page.count}</span>{plot(page, small=True)}'
                f'<div class="actions"><a class="btn btn-sm" href="{page.slug}/join.txt">join.txt</a>'
                f'<a href="{page.slug}/history.html">History</a></div></div>'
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


def automatic(page: Page) -> str:
    return (f'<h2>How much space do the numbers take?</h2><p>{explanation(page.data.storage)} '
            '<a href="../../notebook/storing-changes.html">How Seed42 chooses a default</a></p>')


def start(page: Page) -> str:
    shape = " × ".join(map(str, page.data.shape))
    summary = f"{shape} · {page.count}" if len(page.data.shape) > 1 else page.count
    order = "In recorded order, row by row." if len(page.data.shape) > 1 else "In recorded order."
    if math.prod(page.data.shape) > len(page.data.visible):
        order += " Gaps indicate withheld values."
    numbers = [v.number for v in page.data.target.values]
    meta = series_meta(page)
    unit = f" {escape(meta.unit)}" if meta and meta.unit else ""
    draft = '<a class="btn" download href="draft.json">Get draft</a>' if page.data.target.rounding is not RoundingRule.INTERVAL else ""
    return document(page.title, f"""
<span class="eyebrow">Observations</span><h1>{escape(page.title)}</h1>
<p class="lead">{escape(page.context)}</p>
<p>{escape(page.question)}</p>
{agent_invitation(dataset=page.slug)}
<div class="panel">
<div class="plot"><strong>{summary}</strong>
<a href="observations.json">Observations (JSON)</a></div>
{plot(page) if page.labels is None else ""}
{observation_table(page)}
<div class="plot meta"><span>{order}</span>
<span>Range {min(numbers):g} to {max(numbers):g}{unit}</span></div>
</div>
{automatic(page)}
<div class="cta-row">
<a class="btn btn-primary" href="join.txt">Read join.txt</a>
{draft}<a class="btn" download href="../../score.pyz">Get scorer</a>
<a class="btn" href="../../programs.txt">How to contribute</a>
</div>
<p>Ready to see earlier work? <a href="history.html">Open history</a> for sources and credits
or <a href="history.html#leaderboard">compare programs on the leaderboard</a>.</p>
""")


def citations(refs: Sequence[str], links: dict[str, str], label: str = "Based on") -> str:
    if not refs:
        return ""
    names = ", ".join(f'<a href="{links[ref]}">{escape(ref)}</a>' for ref in refs)
    return f'<p class="meta">{escape(label)} {names}</p>'


def leaderboard(page: Page, bylines: Mapping[str, Byline]) -> str:
    rows = []
    for rank, entry in page.leaderboard():
        sources = [(entry.id, entry.dgp.author), *((c.id, c.author) for c in entry.also)]
        authors = dict.fromkeys(bylines[ref].signature if ref in bylines else author
                                for ref, author in sources)
        label = escape(", ".join(authors))
        if any(bylines[ref].withdrawal for ref in entry.references if ref in bylines):
            label += " · Withdrawn"
        score = entry.score
        rows.append(
            f'<tr><td class="num">{rank}</td><td><a href="#{entry.filename[:-5]}">{label}</a>'
            f'<span class="sub">{escape(entry.id)}</span></td>'
            f'<td class="num">{score.total_bits:,}</td>'
            f'<td class="num">{score.exact}/{score.visible}</td></tr>'
        )
    return (
        '<div class="wrap"><table class="leaderboard" aria-labelledby="leaderboard">'
        '<thead><tr><th class="num">Rank</th><th>Program credit</th>'
        '<th class="num">Total bits</th><th class="num">Matches</th></tr></thead>'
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
    source = page.data.target.source
    body = [
        f'<span class="eyebrow">History</span><h1>{escape(page.title)}</h1>',
        f'<p class="lead">{escape(page.question)}</p>',
        ('<div class="cta-row"><a class="btn" href="index.html">Observations</a>'
        '<a class="btn" href="history.json">History (JSON)</a>'
        f'<a class="btn" href="{escape(page.source)}">Source record</a></div>'),
    ]
    body.append('<div class="source" id="source">')
    for label, detail in (("Source", source.citation), ("Location", source.locator),
                          ("Starting hypothesis", source.hypothesis)):
        if detail:
            body.append(f'<p><strong>{label}</strong> · {escape(detail)}</p>')
    for ref, label, name in dataset_credits(page):
        body.append(f'<p><strong>{label}</strong> · {byline(ref, name)}</p>')
    body.append('</div>')
    if page.notes:
        body.append('<h2 id="notes">Research notes</h2>'
                    '<p>Contributors describe their own checks and open questions. These notes carry no score.</p>')
        for name, note in page.notes.items():
            paragraphs = "".join(f"<p>{escape(line)}</p>" for line in note.note.splitlines() if line.strip())
            row = bylines.get(name)
            publication = row.publication if row and not row.withdrawal else None
            heading = f"<h3>{escape(publication.title)}</h3>" if publication and publication.title else ""
            if publication and publication.description:
                paragraphs = (f"<p>{escape(publication.description)}</p>"
                              "<details><summary>Read the submitted research note</summary>"
                              f"{paragraphs}</details>")
            body.append(
                f'<article class="record panel" id="note-{Path(name).stem}">'
                f'{heading}<strong>{byline(name, note.author)}</strong>{paragraphs}'
                f'{citations(note.based_on, links)}'
                f'<p class="meta">Credit this as <code>{escape(name)}</code></p></article>'
            )
    body.append(automatic(page))
    body.append('<h2 id="leaderboard">Leaderboard</h2>')
    if entries:
        scale = max(page.data.storage.direct_bits, entries[-1].score.total_bits)
        body.append(
            f'<p class="key">Lower totals rank first. Equal totals share a rank. '
            f'Each bar adds the <b>program</b> to its <em>corrections and settings</em>. '
            'Matches count visible values before we add corrections. Every file recovers all visible values. '
            'We count the actual bits, excluding the shared map of any gaps. '
            '<a href="../../notebook/storing-changes.html">How scoring works</a>. '
            'Contributors’ original notes may quote earlier scores.</p>'
        )
        body.append(leaderboard(page, bylines))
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
                f'<p>{escape(c.note)}</p>{citations(c.based_on, links)}' for c in entry.also
            )
            body.append(f"""
<article class="record panel" id="{entry.filename[:-5]}">
<div class="scoreline"><strong>{score.total_bits:,} bits</strong>
<span class="key"><b>{score.program_bits:,} program</b> + <em>{score.residual_bits:,} corrections and settings</em></span>
<a href="{entry.filename}" download>Get program</a>
<a href="{entry.archive_name}" download>Reconstruction ({len(score.archive.data):,} bytes)</a></div>
<div class="track" aria-hidden="true"><span style="width:{100*score.program_bits/scale:.4f}%"></span>
<i style="width:{100*score.residual_bits/scale:.4f}%"></i></div>
<p class="meta">{match} · {byline(entry.id, dgp.author)}</p>
{check_history}
{citations(entry.cited_in_notes, links, "Cited in")}
<p>{difference(score, page.data.storage)}</p>
<p class="meta">Previous probability-based score · {score.legacy.total_bits:,.2f} bits</p>
<p class="meta">Original submission · Scores in this note may predate changes to the scorer.</p>
<p>{escape(dgp.note)}</p>
<pre><code>{escape(dgp.program)}</code></pre>
<p class="meta">Credit this as <code>{escape(entry.id)}</code></p>
{citations(dgp.based_on, links)}{also}
</article>""")
    else:
        body.append('<p>No model has been scored for this dataset yet.</p>')
    if page.evidence:
        body.append("<h2>Other records and checks</h2><ul>")
        body.extend(f'<li><a href="{escape(e.path)}">{escape(e.label)}</a></li>' for e in page.evidence)
        body.append("</ul>")
    body.append('<a class="btn btn-primary" href="join.txt">Contribute a program</a>')
    return document(f"{page.title} history", "".join(body))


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
    (index / "index.html").write_text(directory(pages), encoding="utf-8")
    for page in pages:
        folder = index / page.slug
        (folder / "index.html").write_text(start(page), encoding="utf-8")
        (folder / "history.html").write_text(history(page, links, bylines or {}), encoding="utf-8")
