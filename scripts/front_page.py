"""A short introduction, two figures drawn from the public records, and a reading index."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_EVEN
from enum import Enum
from html import escape
from typing import Any

from scripts.publish_datasets import Page


class Example(Enum):
    EMPIRICAL = ("empirical", "Six years of CO₂ at Mauna Loa",
                 "We hid the end of a scientific record and the end of an imitation. What could the same search predict about each?")
    SHOWCASE = ("showcase", "Can you predict the noise?",
                "Imagine two versions of a town’s monthly water use. We put the same seasonal pattern in both. What accounts for the differences?")
    ORIGINS = ("origins", "Can two seeds produce the same numbers?",
               "In the statistics software R, skip the first random draw. A different seed reproduces the next 226 draws exactly.")
    QUESTIONS = ("questions", "Who should we ask a third time?",
                 "Imagine asking four people on two different days whether they would buy a mug for $5. Two explanations fit their answers equally well.")
    INSPECTOR = ("inspector", "What does a match prove?",
                 "A program can put twenty numbers in the right order and still get their values wrong. Try changing the numbers.")
    BENCHMARK = ("benchmark", "How often does the search succeed?",
                 "We know which samples came from seeded programs. Can a search find them and avoid claiming a seed for the others?")

    @property
    def slug(self) -> str:
        return self.value[0]

    @property
    def title(self) -> str:
        return self.value[1]

    @property
    def teaser(self) -> str:
        return self.value[2]

    @property
    def link(self) -> str:
        return self.slug + ".html"


def example_links(examples: Sequence[Example]) -> str:
    return "".join(
        f'<a class="reading" id="{item.slug}" href="{item.link}">'
        f'<span><strong>{escape(item.title)}</strong><span>{escape(item.teaser)}</span></span>'
        '<span aria-hidden="true">→</span></a>' for item in examples
    )


def examples_index() -> str:
    return f"""
<h1>Worked examples</h1>
<p class="lead">Explore a prediction, try a different seed or change an answer.
These pages show the results. To try explaining the numbers on your own,
<a href="datasets/">start with the observations</a>.</p>
<div class="reading-list">{example_links(list(Example))}</div>
<p><a href="inspector.html#related">Earlier work on seed searches</a> ·
<a href="challenges.html">Try an open challenge</a></p>"""


@dataclass(frozen=True)
class Forecast:
    """Errors on the published grid, positive when the prediction was too high."""

    observed: tuple[float, ...]
    errors: tuple[float, ...]

    @classmethod
    def from_record(cls, record: Mapping[str, Any], *, stage: str | None = None) -> Forecast:
        indices = tuple(record["withheld_indices"])
        if indices != tuple(range(33 * 12, 39 * 12)):
            raise ValueError("The chart covers January 1992 through December 1997")
        observed = record["target_values"]
        stages = record["stages"]
        final = stages[-1] if stage is None else next(s for s in stages if s["stage"] == stage)
        return cls(tuple(observed[i] for i in indices), tuple(-final["residuals"][i] for i in indices))


def five_months(page: Page) -> str:
    """Interpolate from the printed endpoints, only rounding once at the end."""
    start = (1964 - 1959) * 12
    values = page.data.target.values[start:start + 5]
    left, right = values[0].decimal, values[-1].decimal
    step = (right - left) / 4
    labels = ("Jan", "Feb", "Mar", "Apr", "May")
    points = []
    for i, (label, value) in enumerate(zip(labels, values, strict=True)):
        interpolated = left + i * step
        if interpolated.quantize(Decimal("0.01"), rounding=ROUND_HALF_EVEN) != value.decimal:
            raise ValueError("Check the 1964 interpolation against the current Mauna Loa record")
        x = 55 + 108 * i
        y = 221 - 172 * float((value.decimal - left) / (right - left))
        symbol = ('<circle r="7" fill="var(--acc)"/>' if i in (0, 4) else
                  '<circle r="7" stroke="var(--series-1)" stroke-width="3.2" fill="var(--bg)"/>')
        points.append(f'<path class="guide" d="M{x},{y}V246"/>'
                      f'<g transform="translate({x} {y})">{symbol}'
                      f'<text y="-19" class="value">{value.text}</text></g>'
                      f'<text x="{x}" y="273">{label}</text>')
    description = ", ".join(f"{label} {value.text}" for label, value in zip(labels, values, strict=True))
    return f"""
<figure class="paper-figure five-months">
<figcaption><strong>Atmospheric CO₂</strong><span>Mauna Loa, Hawaii · 1964</span></figcaption>
<svg viewBox="0 0 542 290" role="img" aria-label="{description} parts per million. February through April were calculated.">
<path class="grid" d="M15 246H527"/>
<path class="slope" d="M55 221L487 49"/>{''.join(points)}
</svg>
<div class="lines-key"><span class="solid">Recorded</span><span class="hollow">Filled in</span>
<span class="units">Parts per million</span></div>
<details><summary>Check the arithmetic</summary>
<p>From January to May the increase is {right - left} parts per million.
Divide by four to get {step} per month. For March, add two steps to January.
That gives {left + 2 * step}, which rounds to {values[2].text}.</p>
<a href="datasets/{page.slug}/">See the monthly data</a> ·
<a href="notebook/who-found-the-data.html">How we found the gap →</a></details>
</figure>"""


def noise_chart(record: Forecast, curve: Forecast, seeded: Forecast, seed: int) -> str:
    """Show what changes when the model can predict the deviations from the fitted curve."""
    count = len(record.errors)
    if curve.observed != seeded.observed or any(seeded.errors) or min(record.errors) <= 0:
        raise ValueError("The six-year comparison has changed. Check the interpretation on the homepage.")
    # Draw both forecasts relative to the curve alone. The seeded fit also refits the curve.
    deviations = tuple(-error for error in curve.errors)
    predictions = tuple(value + error for value, error in zip(deviations, seeded.errors, strict=True))
    extent = max(1, math.ceil(max(map(abs, deviations)) * 2) / 2)

    def x(index: float) -> float:
        return 55 + 468 * index / (count - 1)

    def y(value: float) -> float:
        return 127 - 107 * value / extent

    line = "M" + " L".join(f"{x(i):.2f} {y(value):.2f}" for i, value in enumerate(predictions))
    ticks = "".join(f'<path class="grid" d="M48 {y(t):.1f}H530"/>'
                    f'<text x="23" y="{y(t)+5:.1f}">{t:g}</text>'
                    for t in range(-math.floor(extent), math.floor(extent)+1))
    dates = "".join(f'<text x="{x(i*12+5.5):.2f}" y="256">{1992+i}</text>' for i in range(count//12))
    dots = []
    rows = []
    months = zip(record.observed, record.errors, seeded.observed, curve.errors, seeded.errors, strict=True)
    for i, (actual, delta, simulated, curve_error, seeded_error) in enumerate(months):
        month = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")[i % 12]
        date = f"{month} {1992+i//12}"
        dots.append(f'<circle cx="{x(i):.2f}" cy="{y(deviations[i]):.2f}" r="3.6">'
                    f'<title>{date} · {deviations[i]:+.2f} ppm</title></circle>')
        rows.append(f'<tr><th scope="row">{date}</th><td>{simulated+curve_error:.2f}</td>'
                    f'<td>{simulated+seeded_error:.2f}</td><td>{simulated:.2f}</td>'
                    f'<td>{actual+delta:.2f}</td><td>{actual:.2f}</td></tr>')
    return f"""
<figure class="paper-figure noise">
<figcaption><strong>Predicting the imitation</strong><span>1992–1997</span></figcaption>
<p>Each dot shows how far a hidden value fell above or below the curve, in parts per million.
Switch forecasts to see what the program predicted.</p>
<fieldset aria-label="Forecast for the imitation">
<label><input type="radio" name="forecast" value="curve">Curve alone</label>
<label><input type="radio" name="forecast" value="seeded" checked>Curve with seed {seed}</label>
</fieldset>
<svg viewBox="0 0 542 275" role="img" aria-label="The curve alone predicts zero deviation every month. The seeded model predicts every fluctuation to the last printed digit.">
{ticks}{dates}
<path class="prediction-line without-seed" d="M55 127H523"/>
<path class="prediction-line with-seed" d="{line}"/>
<g class="deviations">{''.join(dots)}</g>
</svg>
<div class="lines-key"><span class="dot">Hidden value</span><span class="simulation">Forecast</span>
<strong class="without-seed">{curve.errors.count(0)} of {count} exact</strong>
<strong class="with-seed">{seeded.errors.count(0)} of {count} exact</strong></div>
<details><summary>Compare all {count} months on both records</summary>
<div class="wrap" tabindex="0" role="region" aria-label="Monthly comparison"><table>
<caption>Monthly CO₂ in parts per million</caption>
<thead><tr><th rowspan="2" scope="col">Month</th><th colspan="3" scope="colgroup">Imitation</th>
<th colspan="2" scope="colgroup">Station record</th></tr>
<tr><th scope="col">Curve</th><th scope="col">With seed</th><th scope="col">Actual</th>
<th scope="col">Curve</th><th scope="col">Actual</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table></div>
<p>We fitted the curve separately for each forecast. Every value here uses the original two decimal places.</p></details>
</figure>"""


def six_years(empirical: Mapping[str, Any], station: Page) -> str:
    real, twin = empirical["real_empirical"], empirical["seeded_twin"]
    if real["target"]["digest"] != station.data.digest or real["blind_solver_claimed_seeded"]:
        raise ValueError("Check the station record and its forecast before publishing")
    record = Forecast.from_record(real)
    curve = Forecast.from_record(twin, stage="quad_plus_2_harmonics")
    seeded = Forecast.from_record(twin)
    seed = int(twin["blind_solver_seed"])
    feb = 1  # February 1992, the second hidden month
    value = seeded.observed[feb]
    return f"""
<section class="spread prediction">
<div><h2>Can a program predict the noise?</h2>
<p>The Mauna Loa record runs from 1959 to 1997. We fitted a curve to the first 33 years.
It captured the rise in CO₂ and the seasonal cycle. Small differences remained, the kind we often call noise.</p>
<p>We made an imitation using that curve plus noise from a random number generator.
Give the generator the same starting number, or <em>seed</em>, and it repeats the same sequence.</p>
<p>We hid the last six years of both records. We gave the same search program 512 seeds to try,
including the one we used. We recorded its predictions before checking the answers.</p></div>
{noise_chart(record, curve, seeded, seed)}
<div class="results">
<p><strong>On the imitation, it found the seed.</strong> For February 1992 the curve alone predicted
{value + curve.errors[feb]:.2f}. With the seed the program predicted {value + seeded.errors[feb]:.2f}.
The hidden value was {value:.2f}. All {len(seeded.errors)} months matched to the last printed digit.</p>
<p><strong>On the station record, it found no matching seed.</strong>
The curve ran high every month. CO₂ rose over those six years, more slowly than the curve predicted.
What did the curve miss?</p>
<a class="more-link" href="empirical.html">Explore the two records →</a></div></section>"""


def scoring_example(station: Page) -> str:
    scores = {reference: entry.score for entry in station.ranked for reference in entry.references}
    first = scores.get("dgps/mauna-loa-short-annual.json")
    second = scores.get("dgps/mauna-loa-monthly-break.json")
    if first is None or second is None:
        return ""
    return f"""
<p>An agent started with a rising curve and a yearly wave. It let the slope change
and gave each month of the year its own adjustment. The program grew, but the errors cost less to describe.
The <a href="datasets/{station.slug}/history.html#leaderboard">total fell from
{first.total_bits:,.0f} to {second.total_bits:,.0f} bits</a>.</p>
<p>The agent had already seen all {second.visible} months. It found a shorter description.
How well would it predict a year it hadn’t seen?</p>"""


def homepage(pages: Sequence[Page], empirical: Mapping[str, Any] | None, count: int) -> str:
    station = next((page for page in pages if page.empirical_file == "mauna-loa-co2-1959-1997.v1.json"), None)
    intro = """<h1>What produced<br>these numbers?</h1>
<p class="standfirst">Seed42 is an open search for the processes behind data in any field.
People and AI agents write programs to explain what we observe, right down to what looks like noise.</p>"""
    opening = intro
    comparison = ""
    if station is not None:
        opening = f"""
<div class="spread opening"><div>{intro}
<p>Look at five months of atmospheric carbon dioxide (CO₂) at Mauna Loa, Hawaii.
Did the amount in the air really rise that steadily?</p></div>
{five_months(station)}
<p><strong>Three readings were missing.</strong>
Draw a straight line from January to May and round to two decimal places.
You get February, March and April exactly. The
<a href="https://stat.ethz.ch/R-manual/R-devel/library/datasets/html/co2.html">source notes</a>
confirm that someone filled the gap this way. We still don’t know what the instrument would have read.</p>
</div>"""
        if empirical:
            comparison = six_years(empirical, station)
    published = sum(p.empirical_file is not None for p in pages)
    quality = ("Only the Mauna Loa series comes from measurements." if station and published == 1
               else f"{published} of them come from published observations.")
    return f"""
<div id="idea">{opening}</div>
{comparison}
<section class="spread principles">
<div><h2>What makes a good explanation?</h2>
<p>A program could simply print a copy of the data. That tells us very little.
Seed42 counts how many bits it takes to describe the whole program <em>and</em> everything
it gets wrong. The shortest total for the same observations wins.
This is <a href="notebook/in-whose-language.html">minimum description length</a>.</p>
{scoring_example(station) if station else ""}
</div>
<div class="selected"><h3>What if two explanations fit?</h3>
<p>Even an exact match can leave the source of the numbers in doubt.</p>
{example_links([Example.ORIGINS, Example.QUESTIONS])}
<a class="more-link" href="examples.html">All worked examples →</a></div></section>
<section class="take-part"><div><h2>Where would you start?</h2>
<p>Explore <a href="datasets/">{len(pages)} datasets</a>. {quality}
We made the others to test the search. In <a href="challenges.html">{count} challenges</a>
we kept some values hidden so you can try predicting them.</p>
<p><a href="participate.html">Finding a citable dataset</a> is a contribution in its own right.
You can also try an explanation or improve an earlier one.</p>
<p>For the idea behind the name, read
<a href="notebook/answer-42.html">What if the seed really was 42?</a></p></div>
<div class="actions"><a class="btn btn-primary" href="datasets/">Choose a dataset →</a>
<a class="btn" href="participate.html">Get an agent started</a>
<a href="join.txt">Read join.txt</a></div></section>"""
