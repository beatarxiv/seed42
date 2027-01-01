"""Show the differences already encoded in a scored program's reconstruction."""

from __future__ import annotations

from calendar import month_name
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from decimal import Decimal, localcontext
from html import escape

from scripts.publish_datasets import Entry, Page
from seed42.witness import Value


@dataclass(frozen=True)
class SeriesMeta:
    """Observation-only labels and unit for a pinned dataset."""

    unit: str
    row_heading: str
    row_label: Callable[[int], str]
    column_prefix: str | None = None

    def label(self, shape: tuple[int, ...], index: int) -> str:
        if len(shape) == 2 and self.column_prefix:
            row, col = divmod(index, shape[1])
            return f"{self.row_label(row)}, {self.column_prefix.lower()} {col + 1}"
        return self.row_label(index)

    def column_headings(self, width: int) -> tuple[str, ...]:
        if width == 1:
            value = f"Value ({self.unit})" if self.unit else "Value"
            return (self.row_heading, value)
        prefix = self.column_prefix or "Column"
        return (self.row_heading, *(f"{prefix} {i + 1}" for i in range(width)))


def _monthly(start: int) -> Callable[[int], str]:
    def _label(index: int) -> str:
        years, month = divmod(index, 12)
        return f"{month_name[month + 1]} {start + years}"

    return _label


# Observation-only labels and units belong to particular pinned series. The order
# of an arbitrary vector need not be temporal, and a new selection may start elsewhere.
SERIES: Mapping[str, SeriesMeta] = {
    "c9347bcc745bc270": SeriesMeta("ppm", "Month", _monthly(1959)),
    "8afba5b2b7342c8e": SeriesMeta("ppm", "Month", _monthly(1984)),
    "09461c5318f6225e": SeriesMeta("million km²", "Month", lambda i: f"September {1979 + i}"),
    "9d8a0db25523bc44": SeriesMeta("km/s above 299,000", "Experiment", lambda i: f"Experiment {i + 1}", "Run"),
    "29ec3a5ecccf9f04": SeriesMeta("", "Month", lambda i: f"Month {i + 1}"),
}


def series_meta(page: Page) -> SeriesMeta | None:
    return SERIES.get(page.slug)


def label(page: Page, i: int) -> str:
    meta = series_meta(page)
    if meta is not None:
        return meta.label(page.data.shape, i)
    if len(page.data.shape) == 2:
        row, col = divmod(i, page.data.shape[1])
        return f"Row {row + 1}, column {col + 1}"
    return f"Value {i + 1}"


def unit(page: Page) -> str:
    meta = series_meta(page)
    return meta.unit if meta is not None else ""


@dataclass(frozen=True)
class ModelValue:
    label: str
    model: str
    correction: str
    reported: str

    @classmethod
    def from_steps(cls, name: str, value: Value, steps: int) -> ModelValue:
        """Use the scorer's integer difference on this cell's printed grid."""
        with localcontext() as ctx:
            ctx.prec = max(abs(value.exponent) + 340, abs(steps).bit_length() + 2)
            change = Decimal(steps).scaleb(value.exponent)
            model = value.decimal - change
            signed = f"{change:+f}" if steps else f"{change:f}"
            return cls(name, f"{model:f}", signed, value.text)


@dataclass(frozen=True)
class Corrections:
    unit: str
    rows: tuple[ModelValue | None, ...]

    @classmethod
    def for_entry(cls, page: Page, entry: Entry) -> Corrections:
        data = page.data
        steps = entry.score.residual_steps
        rows: list[ModelValue | None] = [None] * len(steps)
        for i, value in zip(data.visible, data.target.values, strict=True):
            change = steps[i]
            if change is None:
                raise ValueError("missing correction for a visible value")
            rows[i] = ModelValue.from_steps(label(page, i), value, change)
        return cls(unit(page), tuple(rows))

    def record(self, page: Page, program_url: str) -> dict[str, object]:
        return {
            "dataset": page.data.digest, "program_url": program_url, "shape": page.data.shape,
            "unit": self.unit, "rows": [asdict(r) if r else None for r in self.rows],
        }

    def render(self, filename: str, cost: int, *, followup: str = "") -> str:
        download = f'<a class="correction-file" href="{escape(filename)}" download>Download the values and corrections (JSON)</a>'
        if not cost:
            return f'<p>{download}</p>'
        changes = {i: Decimal(r.correction) for i, r in enumerate(self.rows) if r}
        largest = max(changes, key=lambda i: changes[i].copy_abs())
        limit = changes[largest].copy_abs()
        first = next(i for i, change in changes.items() if change)
        row = self.rows[first]
        assert row
        n = len(self.rows)
        unit_text = f" · {escape(self.unit)}" if self.unit else ""
        # Keep both extremes per column when more values than pixels are available.
        width = min(800, n)
        marks: dict[tuple[int, bool], Decimal] = {}
        for i, change in changes.items():
            if change:
                key = (i * width // n, change > 0)
                if key not in marks or change.copy_abs() > marks[key].copy_abs():
                    marks[key] = change
        bars: dict[bool, list[str]] = {True: [], False: []}
        for (col, positive), change in marks.items():
            x = 800 * (col + .5) / width
            bars[positive].append(f"M{x:.2f},0v{-98 * change / limit:.2f}")
        notes = []
        if len(changes) != n:
            notes.append("Withheld values stay blank.")
        if width != n:
            notes.append("Each column shows the largest corrections in each direction.")
        explanation = " ".join(notes)
        return f"""
<h2 id="corrections">How close did the program get?</h2>
<p>The file uses {cost:,} bits to store the differences between the program’s rounded values
and the recorded ones. If an agent finds a pattern in those differences, it may be able to
describe the same data in fewer bits.</p>
<figure class="corrections" data-largest="{largest}" data-first="{first}">
<figcaption><strong class="reading-label">{escape(row.label)}</strong>{unit_text}</figcaption>
<dl class="reading-values" aria-live="polite" aria-atomic="true">
<div><dt>Program</dt><dd>{escape(row.model)}</dd></div>
<div><dt>Correction</dt><dd>{escape(row.correction)}</dd></div>
<div><dt>Recorded</dt><dd>{escape(row.reported)}</dd></div>
</dl>
<p class="plot-note">Bars above zero show how much to add to the program’s value. Bars below zero show how much to subtract. {explanation}</p>
<div class="plot">
<div class="plot-axis" aria-hidden="true"><span>+{limit:f}</span><span>0</span><span>−{limit:f}</span></div>
<div class="plot-area">
<svg viewBox="0 -100 800 200" preserveAspectRatio="none" role="img"
aria-label="Corrections in recorded order. Largest magnitude {limit:f} at {escape(label_at(self.rows, largest))}.">
<path stroke-width="{min(16, 720 / width):.2f}" stroke="var(--acc)" d="{' '.join(bars[True])}"/>
<path stroke-width="{min(16, 720 / width):.2f}" stroke="var(--warn)" d="{' '.join(bars[False])}"/>
<path stroke="var(--fg)" stroke-width="1" d="M0,0h800"/>
</svg>
<div class="plot-cursor" hidden></div>
</div>
<div class="plot-ends"><span>{escape(label_at(self.rows, 0))}</span><span>{escape(label_at(self.rows, n - 1))}</span></div>
<input type="range" min="1" max="{n}" value="{first + 1}" aria-label="Select a value in recorded order" hidden>
</div>
<div class="plot-controls" hidden>
<button type="button" class="btn btn-sm" data-move="-1" aria-label="Previous value">←</button>
<button type="button" class="btn btn-sm" data-move="1" aria-label="Next value">→</button>
<button type="button" class="btn btn-sm" data-largest>Largest correction</button>
</div>
{download}
</figure>
{followup}
<script defer src="corrections.js"></script>"""


def label_at(rows: tuple[ModelValue | None, ...], index: int) -> str:
    row = rows[index]
    return row.label if row else f"Value {index + 1}"
