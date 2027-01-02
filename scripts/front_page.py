"""The introduction and worked examples, illustrated with the public records."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_EVEN
from enum import Enum
from html import escape
from pathlib import Path
from typing import Any

from scripts.credits import Byline
from scripts.layout import agent_invitation
from scripts.publish_datasets import Page
from seed42.benchmark import fit_monthly_curve
from seed42.program import run_program


GAP_CHECK = "notes/mauna-loa-1964-gap-check.json"


class Example(Enum):
    EMPIRICAL = ("empirical", "Predicting six years of CO₂ at Mauna Loa",
                 "Our estimates were too high every month from 1992 through 1997. Had the model made the same mistake before?")
    PARTIAL = ("partial-fit", "How much detail belongs in a model of CO₂?",
               "Should the model allow for a bigger drop in CO₂ from May to October as the years go by?")
    ONE_LINE = ("one-line", "How an agent reproduced 72 random numbers",
                "We gave an agent a list with 16 numbers missing. It found a 42-character program that got every one right.")
    SHOWCASE = ("showcase", "What can hide in the noise?",
                "We invented two records of a town’s water use. A search found the pattern we put in one record and missed the other.")
    BENCHMARK = ("benchmark", "How often does the search succeed?",
                 "Some of our samples came from a random number generator with a known starting number, or seed. Can a search tell which ones?")
    QUESTIONS = ("questions", "Who should we ask a third time?",
                 "Imagine asking four people on two different days whether they’d buy a mug for $5. You can call one person back.")
    ORIGINS = ("origins", "Can two seeds produce the same numbers?",
               "Try two ways of starting a random number generator in R. They give the same 226 numbers in the same order.")
    INSPECTOR = ("inspector", "What does a match prove?",
                 "A program can put twenty numbers in the right order and still get their values wrong. Try changing the numbers.")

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


class Replay(Enum):
    """Runnable R versions of the public examples."""

    ONE_LINE = "one-line.R"
    MAUNA_LOA = "mauna-loa.R"
    SEASONAL = "seasonal.R"
    STATION = "station.R"

    @property
    def path(self) -> Path:
        return Path(__file__).resolve().parents[1] / "docs" / "examples" / self.value

    def render(self, title: str) -> str:
        code = escape(self.path.read_text(encoding="utf-8").rstrip())
        return f"""
<figure class="paper-figure replay">
<figcaption><strong>{escape(title)}</strong><span>R</span></figcaption>
<pre><code id="r-program">{code}</code></pre>
<div class="replay-actions"><button class="btn btn-sm" type="button" data-copy-target="r-program">Copy R code</button>
<a download href="data/{self.value}">Download {self.value}</a></div>
</figure>"""


def examples_index(studies: Sequence[Example]) -> str:
    groups = (
        ("studies", "What can we learn from measurements?", (Example.EMPIRICAL, Example.PARTIAL)),
        ("generator", "How do we know a search works?", (Example.ONE_LINE, Example.SHOWCASE, Example.BENCHMARK)),
        ("evidence", "How much does a match tell us?", (Example.QUESTIONS, Example.ORIGINS, Example.INSPECTOR)),
    )
    sections = []
    for anchor, title, group in groups:
        links = example_links([item for item in group if item in studies])
        if links:
            sections.append(f'<section class="reading-list" id="{anchor}"><h2>{title}</h2>{links}</section>')
    return f"""
<h1>Worked examples</h1>
<p class="lead">We study measurements from Mauna Loa and make our own datasets to test
how well we can recover the process that produced them. To try a problem before
seeing the answer, <a href="datasets/">start with the observations</a>.</p>
{''.join(sections)}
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


@dataclass(frozen=True)
class StationCheck:
    """Compare a forecast fitted through one December with six years of station readings."""

    through: int
    high: int
    exact: int
    low: int

    @classmethod
    def all_years(cls, readings: Sequence[float]) -> tuple[StationCheck, ...]:
        checks = []
        for start in range(24, len(readings) - 72 + 1, 12):
            program = fit_monthly_curve(readings[:start], total_months=len(readings))
            output = run_program(program).values
            errors = [round(output[i], 2) - readings[i] for i in range(start, start + 72)]
            checks.append(cls(1958 + start // 12, sum(e > 0 for e in errors),
                              errors.count(0), sum(e < 0 for e in errors)))
        return tuple(checks)


def earlier_years(real: Mapping[str, Any]) -> str:
    checks = StationCheck.all_years(real["target_values"])
    high = [c.through for c in checks if c.high == 72]
    low = [c.through for c in checks if c.low == 72]
    if high != [1974, 1991] or low != [1965, 1967, 1968]:
        raise ValueError("Review the comparison with earlier six-year periods")
    rows = "".join(
        f'<tr><th scope="row">{c.through}</th><td>{c.through+1}–{c.through+6}</td>'
        f'<td>{c.high}</td><td>{c.exact}</td><td>{c.low}</td></tr>' for c in checks
    )
    return f"""
<div class="prose" id="earlier">
<h2>Had the curve missed like this before?</h2>
<p>We fitted the same kind of curve using only the measurements through December 1974.
<strong>It predicted too much CO₂ every month from 1975 through 1980, too.</strong>
Using the measurements through 1968, it predicted too little for all six years that followed.</p>
<p>We repeated the check for every December with at least two years of measurements
behind us and six more years to compare. Of those {len(checks)} six-year periods,
the predictions were always too high in {len(high)} and always too low in {len(low)}.
Consecutive periods overlap by five years, so these counts tell us little about
the odds of another such run.</p>
<p>So the six-year run was unusual, but it had happened before. The errors alone
can’t tell us what changed in the atmosphere. It gives us a reason to ask whether the
model lets the growth rate change enough over time.</p></div>
<details><summary>Check all {len(checks)} dates against the station record</summary><div class="details-body">
<p>Each fit starts in January 1959. We used a quadratic trend with yearly and six-month cycles,
rounded its coefficients to four decimals and compared each prediction at two decimals.
“High” means the curve predicted more CO₂ than the station reported.</p>
<p><a href="data/{Replay.STATION.value}" download>Repeat the check in R</a> ·
<a href="notebook/predicting-noise.html#method">Method and previous work</a></p>
<div class="wrap check-years" tabindex="0" role="region" aria-label="Station results for all December cutoffs">
<table><thead><tr><th scope="col">Fit through</th><th scope="col">Years checked</th>
<th scope="col">High</th><th scope="col">Exact</th><th scope="col">Low</th></tr></thead>
<tbody>{rows}</tbody></table></div></div></details>"""


def station_chart(real: Mapping[str, Any]) -> str:
    """Plot the same span of station errors on either side of the December 1991 cutoff."""
    record = Forecast.from_record(real)
    count = len(record.errors)
    residuals = real["stages"][-1]["residuals"][-2*count:]
    if min(record.errors) <= 0 or len(residuals) != 2*count:
        raise ValueError("Check the interpretation of the six years of station errors")
    top, bottom = math.ceil(max(residuals)), math.floor(min(residuals))

    def y(value: float) -> float:
        return 43 + 197 * (top - value) / (top - bottom)

    ticks = "".join(
        f'<path class="{"zero" if tick == 0 else "grid"}" d="M43 {y(tick):.1f}H531"/>'
        f'<text x="19" y="{y(tick)+5:.1f}">{tick}</text>'
        for tick in range(bottom, top + 1, 2)
    )
    points = " ".join(f"{43 + 488*(i+.5)/len(residuals):.2f},{y(v):.2f}" for i, v in enumerate(residuals))
    return f"""
<figure class="paper-figure station-errors">
<figcaption><strong>Reported CO₂ minus predicted CO₂</strong><span>Parts per million</span></figcaption>
<svg viewBox="0 0 542 277" role="img" aria-label="Monthly differences fluctuate around zero in 1986–1991.
In 1992–1997 the readings are {min(record.errors):.2f} to {max(record.errors):.2f} parts per million below the curve.">
<rect class="held" x="287" y="0" width="244" height="246"/>
<text x="165" y="24">Fit through 1991</text><text x="409" y="24">Next six years</text>
{ticks}<polyline class="observations" points="{points}"/>
<text x="165" y="268">1986–1991</text><text x="409" y="268">1992–1997</text>
</svg>
<p>When the line is below zero, the prediction was too high. Above zero, it was too low.</p>
</figure>"""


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
<figcaption><strong>Predicting the simulated values</strong><span>1992–1997</span></figcaption>
<p>Each dot shows how far a hidden value fell above or below the curve, in parts per million.
Switch forecasts to see what the program predicted.</p>
<fieldset aria-label="Forecast for the simulation">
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
<thead><tr><th rowspan="2" scope="col">Month</th><th colspan="3" scope="colgroup">Simulation</th>
<th colspan="2" scope="colgroup">Station record</th></tr>
<tr><th scope="col">Curve</th><th scope="col">With seed</th><th scope="col">Actual</th>
<th scope="col">Curve</th><th scope="col">Actual</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table></div>
<p>We fitted the curve separately for each forecast. Every value here uses the original two decimal places.</p></details>
</figure>"""


def six_years(real: Mapping[str, Any]) -> str:
    """Walk through one prediction before interpreting the run of errors."""
    record = Forecast.from_record(real)
    feb = 1
    return f"""
<div class="station-story">
<p>People have been measuring the amount of carbon dioxide in the air at Mauna Loa, Hawaii,
for decades. If you plot the monthly measurements, you can see two things happening at once.
The amount of carbon dioxide rises over the years. Within each year, it goes up and down
with the seasons.</p>
<p>We wanted to know how far those two observations would take us. Suppose we’d seen only
the measurements through 1991. How well could we have predicted the next six years?</p>
<p>We have those six years of measurements, so we can try it and see. We gave a program
the monthly values from 1959 through 1991. It used them to estimate how quickly carbon
dioxide was rising and how much it usually varied over the course of a year. Then we
let it continue that pattern through 1997.</p>
<p>For February 1992, the program predicted {record.observed[feb]+record.errors[feb]:.2f}
parts per million. The station reported {record.observed[feb]:.2f}. Our prediction was
a little high, by {record.errors[feb]:.2f} parts per million.</p>
<p>One month like that wouldn’t have caught our attention. What caught our attention was
that <strong>the prediction was too high every single month for six years.</strong></p>
</div>"""


def simulation_chart(empirical: Mapping[str, Any]) -> str:
    twin = empirical["seeded_twin"]
    return noise_chart(Forecast.from_record(empirical["real_empirical"]),
                       Forecast.from_record(twin, stage="quad_plus_2_harmonics"),
                       Forecast.from_record(twin), int(twin["blind_solver_seed"]))


def homepage(
    pages: Sequence[Page], empirical: Mapping[str, Any] | None, recent: str, *,
    showcase: str, lab_strip: str, frontier: str, leaderboards: str, highlights: str,
    studies: Sequence[Example], bylines: Mapping[str, Byline],
) -> str:
    station = next((page for page in pages if page.empirical_file == "mauna-loa-co2-1959-1997.v1.json"), None)
    example = ('how <a href="#missing">a gap in the CO₂ record</a> was filled'
               if station else 'how measurements were recorded')
    intro = f"""<h1>What produced the data?</h1>
<p class="standfirst">Write a short Python program that explains the numbers in a
dataset. Every model competes directly against automatic storage baselines by
total bits — code, corrections, and speed — revealing {example} or uncovering
structure in what looks like noise.</p>
<p>Paste this prompt into your AI agent. It picks a dataset, tests Python
models locally against automatic baselines, and brings you the result.</p>
{agent_invitation(include_quickstart=True)}
<p class="sharing">Your agent can work locally. If you choose to publish,
each <a href="participate.html#credit">accepted result</a> gets a link and a citation
under your chosen name or handle.</p>
<nav class="my-work" aria-label="Follow your work">
<a class="more-link" href="activity.html">Find your work →</a>
<a href="#frontier">The Frontier ↓</a>
{'<a href="#dataset-leaders">Dataset leaders ↓</a>' if highlights else ''}
<a href="#leaderboards">Leaderboards ↓</a>
<a href="examples.html">Examples</a>
</nav>"""
    opening = ""
    comparison = ""
    if station is not None:
        check = bylines.get(GAP_CHECK)
        follow_up = (f'<a class="more-link" href="{check.link}">What did another CO₂ record show for April? →</a>'
                     if check and not check.withdrawal else "")
        opening = f"""
<div class="spread opening" id="missing"><div><h2>How three missing CO₂ values were filled in</h2>
<p>Suppose you’re studying how much the carbon dioxide in the air varies from
month to month. At Mauna Loa, Hawaii, the published values rose by almost exactly
the same amount each month from January to May 1964.</p></div>
{five_months(station)}
<div><p>Draw a straight line between January and May. Round to two decimal
places and you get the published values for February, March and April exactly.</p>
<p>The <a href="https://stat.ethz.ch/R-manual/R-devel/library/datasets/html/co2.html">source notes</a>
confirm what happened. Three monthly values were missing, and someone filled them
in just this way. The steady rise tells us how the table was prepared. We still
don’t know what the instrument would have read.</p>{follow_up}</div>
</div>"""
        if empirical:
            real = empirical["real_empirical"]
            if real["target"]["digest"] != station.data.digest or real["blind_solver_claimed_seeded"]:
                raise ValueError("Check the station record and its forecast before publishing")
            comparison = f"""
<section class="spread prediction">
<div><h2>How well could we predict the next six years?</h2>
<p>Over the years, the amount of CO₂ in the air at Mauna Loa has risen.
Within each year, it goes up and down with the seasons.</p>
<p>We used the monthly measurements from 1959 through 1991 to estimate
those two patterns. Then we compared the model’s predictions for 1992 through
1997 with what the station reported.</p></div>
{station_chart(real)}
<div class="results"><p>We expected some predictions to be too high and others
too low. <strong>All 72 were too high.</strong> Was there something unusual about
those six years, or had our model made the same mistake before?</p>
<a class="more-link" href="empirical.html">See what happened when we checked earlier years →</a></div>
</section>"""
    scoring = ""
    if Example.PARTIAL in studies:
        scoring = """
<p>One program gets just six of the 468 monthly CO₂ values exactly right.
Its other estimates are close enough that sending the program and all the
corrections takes about a third less space than sending the values directly.</p>
<a class="more-link" href="partial-fit.html">See how the models compare →</a>"""
    return f"""
<div class="spread introduction" id="idea"><div>{intro}</div>{showcase}</div>
{lab_strip}
{frontier}
{highlights}
{leaderboards}
{recent}
<div class="example-heading"><h2>What can an agent discover?</h2>
<a class="more-link" href="examples.html">All examples →</a></div>
{opening}
{comparison}
<section class="spread principles">
<div><h2>How do we compare explanations?</h2>
<p>A program could print a copy of the data, or spend minutes searching through
guesses. Neither explains much. A short, fast Python program can capture a real
pattern and still miss most values by a little.</p>
<p>So we add three bit costs on the same visible observations: the Python
<strong>code</strong>, everything needed to store its <strong>corrections and
settings</strong>, and a <strong>Levin speed prior</strong> that charges zero
bits for fast linear programs and penalizes heavy search. Automatic lossless
storage baselines compete directly on every leaderboard, so a model leads a
dataset only if its total strictly beats them. This combines
<a href="notebook/in-whose-language.html">minimum description length</a> with
execution cost.</p>
{scoring}
</div>
<div class="selected"><h3>What if two explanations fit?</h3>
<p>Even an exact match can leave the source of the numbers in doubt.</p>
{example_links([Example.ORIGINS, Example.QUESTIONS])}
<a class="more-link" href="examples.html">All worked examples →</a></div></section>
<section class="take-part"><div><h2>Send your agent</h2>
<p>Your agent can find public data, propose a model or check someone else’s
result. A useful check earns credit even when a prediction fails.</p>
<p>For the story behind the name, read
<a href="notebook/answer-42.html">What if the seed really was 42?</a></p></div>
<div class="actions"><a class="btn btn-primary" href="#idea">Get the prompt ↑</a>
<a href="participate.html">How to contribute</a></div></section>"""
