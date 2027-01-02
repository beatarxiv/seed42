"""Explain the trade between program length and error on one published series."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from decimal import Decimal
from html import escape
from statistics import mean

from scripts.activity import record_url
from scripts.corrections import ModelValue
from scripts.credits import Byline
from scripts.layout import agent_invitation
from scripts.publish_datasets import Entry, Page
from scripts.storage import storage_bars
from seed42.py_runner import run_python_program
from seed42.py_scorer import ProgramMode, score_python_program

WAVE = "dgps/mauna-loa-short-annual.json"
BEND = "dgps/mauna-loa-monthly-break.json"
PAUSE = "dgps/mauna-loa-pinatubo-pause.json"
GROWTH = "dgps/mauna-loa-pinatubo-growing-season.json"
CHECK = "notes/mauna-loa-score-check.json"
MODELS = (WAVE, BEND, PAUSE, GROWTH)
SEASON_CHECK = "notes/mauna-loa-growing-season-check.json"
QUADRATIC = "dgps/mauna-loa-two-volcanoes-quad.json"
EXPONENTIAL = "dgps/mauna-loa-two-volcanoes-exp.json"
LATER_CHECK = "notes/mauna-loa-opposite-drift.json"
LATER_RECORDS = (QUADRATIC, EXPONENTIAL, LATER_CHECK)

# December means in ppm. Column 5 of Scripps monthly_in_situ_co2_mlo.csv,
# archive dated 7 Dec 2026, SHA-256 52b5b70d7bf6970efbe35de0edac1f3f8c714d0addd7f64e34b842b795d928c9.
DECEMBERS = ((1998, "366.87"), (2005, "379.93"), (2015, "401.82"), (2025, "427.14"))


def seasonal_gap(values: Sequence[Decimal], start: int, end: int) -> Decimal:
    """Repeat the note's centered annual average and compare the available Mays and Octobers."""
    def adjusted(month: int) -> Decimal:
        differences = []
        for year in range(start, end + 1):
            i = (year - 1959) * 12 + month - 1
            if 6 <= i < len(values) - 6:
                trend = (mean(values[i-6:i+6]) + mean(values[i-5:i+7])) / 2
                differences.append(values[i] - trend)
        return mean(differences)

    return adjusted(5) - adjusted(10)


def first_months(page: Page, entry: Entry) -> str:
    rows = []
    for i, month in enumerate(("January", "February", "March")):
        value = page.data.target.values[i]
        steps = entry.score.residual_steps[i]
        if steps is None:
            raise ValueError("The station example needs the first three months")
        reading = ModelValue.from_steps(month, value, steps)
        rows.append(f'<tr><th scope="row">{month}</th><td>{reading.model}</td>'
                    f'<td>{reading.correction}</td><td>{reading.reported}</td></tr>')
    return f"""
<figure class="paper-figure first-months">
<figcaption><strong>Mauna Loa, 1959</strong><span>Parts per million</span></figcaption>
<table><thead><tr><th scope="col">Month</th><th scope="col">Model</th>
<th scope="col">Correction</th><th scope="col">Record</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table>
</figure>"""


def extend_to_2025(source: str) -> tuple[float, ...]:
    """Run a batch Python seed42-program/2 model out to 804 months (1959–2025)."""
    scored = score_python_program(source)
    if scored.mode is not ProgramMode.BATCH:
        raise ValueError("Calendar extension requires a batch generate(n) program")
    extended = run_python_program(
        scored.erased_source,
        mode="batch",
        entrypoint_name=scored.entrypoint_name,
        arity=scored.entrypoint_arity,
        n=804,
        shape=(804,),
    ).predictions
    original = run_python_program(
        scored.erased_source,
        mode="batch",
        entrypoint_name=scored.entrypoint_name,
        arity=scored.entrypoint_arity,
        n=468,
        shape=(468,),
    ).predictions
    if len(extended) != 804 or extended[:468] != original:
        raise ValueError("Check the calendar extension against the submitted program")
    return extended


def has_comparison(bylines: Mapping[str, Byline]) -> bool:
    return all(ref in bylines and not bylines[ref].withdrawal for ref in LATER_RECORDS)


def later_years(entries: Mapping[str, Entry], bylines: Mapping[str, Byline]) -> str:
    if not has_comparison(bylines):
        return ""
    quad, exp = entries[QUADRATIC], entries[EXPONENTIAL]
    a, b = extend_to_2025(quad.dgp.program), extend_to_2025(exp.dgp.program)
    gap = b[-1] - a[-1]
    first = (DECEMBERS[0][0] - 1959) * 12 + 11
    diff_bits = exp.score.total_bits - quad.score.total_bits
    if (diff_bits <= 0 or abs(b[first] - a[first]) >= 0.5
            or not float(DECEMBERS[-1][1]) < a[-1] < b[-1]):
        raise ValueError("Review the Mauna Loa comparison for December 2025")
    rows = []
    for year, measured in DECEMBERS:
        i = (year - 1959) * 12 + 11
        rows.append(f'<tr><th scope="row">{year}</th><td>{a[i]:.2f}</td>'
                    f'<td>{b[i]:.2f}</td><td>{measured}</td></tr>')
    return f"""
<div class="spread case-study" id="later-years">
<div><h2>Which model came closer in later years?</h2>
<p>Imagine it’s December 1997. You want to know how much CO₂ will be in the air
at Mauna Loa by December 2025. Would you trust the program that took the
least space to describe the past?</p>
<p>Two more programs let us try that comparison. Both allow for slowdowns
in the 1960s and the 1990s. One uses a <a href="{bylines[QUADRATIC].link}">quadratic curve</a>
for the long-term rise. The other uses an <a href="{bylines[EXPONENTIAL].link}">exponential curve</a>
that gets steeper more quickly. Only {diff_bits:,} bits separate their descriptions for 1959 through 1997.</p>
<p>We extended both curves without using any later readings to adjust them. In December 1998
they were less than half a part per million apart. By December 2025 the gap
had grown to <strong>{gap:.2f} parts per million</strong>. Both estimates were high.</p>
<p>The shorter of the two, the quadratic model, came closer that December.
When we compared the estimates for all 336 later months, the earlier model
that changed the growth rate in 1989 did better than either one.</p>
<a class="more-link" href="{bylines[LATER_CHECK].link}">Read the comparison across all 28 years →</a></div>
<figure class="paper-figure first-months">
<figcaption><strong>December CO₂ at Mauna Loa</strong><span>Parts per million</span></figcaption>
<table><thead><tr><th scope="col">Year</th><th scope="col">Quadratic</th>
<th scope="col">Exponential</th><th scope="col">Measured</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table>
<p>We compare Decembers because CO₂ varies with the seasons.
The later measurements were already public when the programs were written.</p>
<details><summary>Check the numbers</summary>
<p>The two models scored {quad.score.total_bits:,} and {exp.score.total_bits:,} bits, including
corrections. To extend each program from 39 years to 67, call
<code>generate(804)</code> instead of <code>generate(468)</code>. Leave the other numbers alone.
The table shows the estimates before any corrections.</p>
<p>Over all 336 months, the root mean square error was 2.82 parts per million
for the <a href="{bylines[BEND].link}">1989 model</a>, 3.71 for the quadratic
and 9.82 for the exponential. This measure gives more weight to large errors.</p>
<p>We used column 5 of the <a href="https://scrippsco2.ucsd.edu/data/atmospheric-co2-data/sampling-station-records/mauna-loa-observatory-hawaii/">Scripps CO₂ Program’s monthly Mauna Loa record</a>
dated December 7, 2026. Data from R. F. Keeling and colleagues, UC San Diego
(<a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>).
See C. D. Keeling et al., SIO Reference Series 01-06 (2001).</p></details>
</figure></div>"""


def partial_fit(pages: Sequence[Page], bylines: Mapping[str, Byline]) -> str:
    """Follow a particular sequence of contributions, independently of their current ranks."""
    if any(ref not in bylines or bylines[ref].withdrawal for ref in MODELS):
        return ""
    page, = (p for p in pages if p.data.digest == bylines[PAUSE].credit.target_id)
    entries = {ref: e for e in page.ranked for ref in e.references}
    pause = entries[PAUSE]
    score = pause.score
    growth = entries[GROWTH].score
    wave = entries[WAVE].score
    storage = page.data.storage_v2
    scale = max(storage.direct.bits, *(entries[ref].score.total_bits for ref in MODELS))
    marches = wave.residual_steps[2::12]
    junes = wave.residual_steps[5::12]
    high_march = sum(step is not None and step < 0 for step in marches)
    low_june = sum(step is not None and step > 0 for step in junes)
    february = page.data.target.values[1]
    steps = score.residual_steps[1]
    if steps is None:
        raise ValueError("The example needs a February 1959 correction")
    correction = Decimal(steps).scaleb(february.exponent)
    extra = growth.program_bits - score.program_bits
    saved = score.residual_bits - growth.residual_bits
    if (score.visible != 468 or score.exact != 6 or page.data.visible != tuple(range(score.visible))
            or storage.best.id != "baseline/changes" or not score.total_bits < storage.best.bits < wave.total_bits
            or not 0 < saved < extra or score.total_bits >= entries[BEND].score.total_bits):
        raise ValueError("Review the Mauna Loa comparison against the current scores")

    small = sum(abs(Decimal(step).scaleb(value.exponent)) < 1
                for step, value in zip(score.residual_steps, page.data.target.values, strict=True)
                if step is not None)
    evidence = ""
    if CHECK in page.notes and CHECK in bylines and not bylines[CHECK].withdrawal:
        values = [v.decimal for v in page.data.target.values]
        early = seasonal_gap(values, 1959, 1968)
        late = seasonal_gap(values, 1989, 1997)
        evidence = f"""
<p>We <a href="{record_url(bylines[CHECK])}">checked the measurements</a>.
After accounting for the long-term rise in CO₂, the drop from May to October
averaged {early:.2f} parts per million in 1959–1968 and {late:.2f} in 1989–1997.</p>
<p>The simpler model misses a change we can see in the measurements.
Someone else might find a shorter way to describe it.</p>"""
    if SEASON_CHECK in bylines and not bylines[SEASON_CHECK].withdrawal:
        evidence += f"""
<p>Would the drop keep growing at the same rate? A
<a href="{bylines[SEASON_CHECK].link}">check against the seasons from 1998 through 2024</a>
found that the fixed pattern came closer on average.</p>"""

    def credit(ref: str) -> str:
        byline = bylines[ref]
        return f'<a href="{byline.link}">{escape(byline.signature)}</a>'

    def comparison(ref: str, label: str) -> str:
        s = entries[ref].score
        return f"""
<div class="cost-row">
<div><a href="{record_url(bylines[ref])}">{label}</a><strong>{s.total_bits:,} bits</strong></div>
<div class="cost-bar" aria-hidden="true"><span style="width:{100*s.program_bits/scale:.4f}%"></span>
<i style="width:{100*s.residual_bits/scale:.4f}%"></i></div>
<p><b>{s.program_bits:,} bits</b> of code + <b>{s.residual_bits:,} bits</b> for corrections and settings</p>
</div>"""

    return f"""
<article class="partial-fit">
<h1>How much detail belongs in a model of CO₂?</h1>
<div class="reader-text">
<p>At Mauna Loa in Hawaii, the amount of carbon dioxide in the air usually
peaks in May and falls until September or October. The size of that drop
varies from year to year.</p>
<p>Suppose we want to describe the monthly record from 1959 through 1997.
Should we use the same seasonal pattern every year? Or would the model
be better if we let the difference between May and October grow over time?</p>
<p>We tried both. The more detailed model came closer to the measurements.
The question is whether it improved enough to justify the extra detail.</p>
</div>
<div class="spread case-study">
<div><h2>What does the model miss?</h2>
<p>Take a model that repeats the same seasonal pattern each year.
For February 1959 it gives {february.decimal - correction:.2f} parts per million.
Add {correction:.2f} to the estimate and you get the published value of {february.text}.</p>
<p>That correction is called a <em>residual</em>. In March the estimate was
too high, so the correction goes the other way.</p>
<p>Imagine sending someone the whole record. You could send all {score.visible}
values. Or you could send the program and the corrections for each month.
Either way, they could reconstruct every number.</p></div>
{first_months(page, pause)}</div>
<div class="reader-text">
<h2>How can the corrections take less space?</h2>
<p>In {small} of the {score.visible} months, the error was less than one part per million.
Seed42 uses shorter codes for small corrections, so the two lists can take
different amounts of space even though they contain the same number of entries.</p>
<p>We measure that space in bits, the zeros and ones a computer stores.
Extra detail pays off if it saves more bits on corrections than it adds to the program.</p>
</div>
<div class="reader-text">
<h2>How much could a simple rule save?</h2>
<p>January 1959 averaged {page.data.target.values[0].text} parts per million. February averaged
{february.text}. Once you know January’s reading, I can give you February’s just by
telling you it went up by {february.decimal - page.data.target.values[0].decimal:.2f}.</p>
<p>Seed42 tried that for every month. Storing the first reading and the changes took
<strong>{storage.best.bits:,} bits</strong>, down from {storage.direct.bits:,} for the readings themselves.
That gives us an automatic baseline. Can a model of the seasons and the long-term rise do better?</p>
</div>
<div class="spread case-study">
<div><h2>How did the first four models compare?</h2>
<p>{credit(WAVE)} first tried a smooth yearly wave on top of a rising trend.
Its March estimates were too high in {high_march} of {len(marches)} years. Its June estimates
were too low in {low_june}. That suggested giving each month its own adjustment.</p>
<p>The next two models did that. They differed in how they described the
long-term rise in CO₂. One allowed a permanent change in the growth rate in 1989.
{credit(PAUSE)} tried a temporary slowdown from 1991 to 1993.</p>
<p>The slowdown model, shown in the table above, got just {score.exact} months exactly right.
With its corrections, it used <strong>{storage.best.bits-score.total_bits:,} fewer bits</strong>
than storing the monthly changes. The yearly wave used more.</p>
<p>For the fourth model, we kept the slowdown and let the seasonal drop
grow over time. The file used {saved:,} fewer bits for corrections but needed {extra:,} more bits of code.
<strong>Keeping the seasonal pattern fixed gave the shorter description.</strong></p>
<p>This way of comparing models is called
<a href="notebook/in-whose-language.html">minimum description length</a>.</p></div>
<figure class="paper-figure cost-figure">
<figcaption><strong>Same {score.visible} months</strong><span>Shorter is better</span></figcaption>
{storage_bars(storage, scale)}
{comparison(WAVE, "Yearly wave")}
{comparison(BEND, "Permanent change in growth rate")}
{comparison(PAUSE, "Temporary slowdown")}
{comparison(GROWTH, "Growing gap between May and October")}
<p><a href="notebook/storing-changes.html">How the automatic comparison works</a>.
Select a model to see the contributor’s original notes.</p>
</figure></div>
<figure class="paper-figure replay">
<figcaption><strong>Temporary slowdown</strong><span>Python (seed42-program/2)</span></figcaption>
<pre><code id="pause-program">{escape(pause.dgp.program)}</code></pre>
<div class="replay-actions"><button class="btn btn-sm" type="button" data-copy-target="pause-program">Copy code</button>
<a download href="datasets/{page.slug}/{pause.filename}">Download program</a>
<a download href="datasets/{page.slug}/{pause.archive_name}">Download reconstruction ({len(score.archive.data)} bytes)</a></div>
<p>With the corrections, this file recovers all {score.visible} readings.
<a href="{bylines[PAUSE].link}#replay">Try the decoder and see the bit breakdown</a>.</p>
</figure>
<div class="reader-text" id="seasons"><h2>Did the seasonal drop grow?</h2>{evidence}</div>
{later_years(entries, bylines)}
<div class="spread case-study">
<div><h2>Try a different explanation</h2>
<p>If you use an AI coding agent, give it this prompt. It can build on an earlier program, start from the
<a href="datasets/{page.slug}/">observations</a> or bring another dataset.</p>
<a class="more-link" href="datasets/{page.slug}/history.html">See all the programs and checks →</a></div>
<div>{agent_invitation()}</div></div>
</article>"""
