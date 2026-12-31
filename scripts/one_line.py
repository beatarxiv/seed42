"""One published synthetic solution, with variations checked against its public replay."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from html import escape

from scripts.credits import Byline
from scripts.layout import GITHUB_URL, agent_invitation
from scripts.publish_datasets import Page
from seed42.origins import FIRST_BLOCK_WORDS, as_set_seed, equivalent_origins
from seed42.plant import round_series
from seed42.program import parse_program, run_program

REFERENCE = "challenges/submissions/open-3b4649fd-alexander-towell.json"


@dataclass(frozen=True)
class Start:
    seed: int
    skip: int = 0

    @property
    def program(self) -> str:
        offset = f", {self.skip}" if self.skip else ""
        return f"sort(98 + 22.8 * r_rnorm({self.seed}, 72{offset}))"


SUBMITTED = Start(23212383, 7)


def gap_example(visible: Sequence[int], reference: Sequence[str]) -> str:
    """Display the same stretch of the sorted list before and after the check."""
    positions = [(a, b) for a, b in zip(visible, visible[1:]) if b > a + 1]
    (left, right), (second, last) = positions
    if right - left != 9 or last - second != 9:
        raise ValueError("Review the lengths of the gaps in the example")

    def row(label: str, complete: bool) -> str:
        cells = []
        for i in range(left, right + 1):
            if i in (left, right):
                cells.append(f"<li>{reference[i]}</li>")
            elif complete:
                cells.append(f'<li class="filled">{reference[i]}</li>')
            else:
                cells.append('<li class="blank" aria-label="missing value">?</li>')
        return (f'<p>{label}</p><ol class="sample-row" aria-label="{label}">'
                f'{"".join(cells)}</ol>')

    return f"""
<p>We left out the eight numbers between <strong>{reference[left]}</strong> and
<strong>{reference[right]}</strong>. Farther down the list we left out eight more,
between {reference[second]} and {reference[last]}. That left {len(visible)} numbers for the agent to work with.</p>
<figure class="gap-example">
<figcaption>Here’s the first gap.</figcaption>
{row("What the agent could see", False)}
{row("The same part of the original list", True)}
</figure>
<p>There are many ways to fill in those blanks and keep the list in order.
For instance, 79.00 would fit in the first blank.
The number we had on file was {reference[left+1]}. We wanted to see whether
the agent could get that number and the other fifteen right to the last digit.</p>"""


def variation(
    index: int, label: str, start: Start, note: str, page: Page, reference: Sequence[str],
) -> str:
    target = page.data.target
    printed = round_series(run_program(start.program).values, target.precision, target.rounding)
    visible = set(page.data.visible)
    right = {i for i, (a, b) in enumerate(zip(printed, reference, strict=True)) if a.text == b}
    hidden = len(reference) - len(visible)
    cells: list[str] = []
    for i, value in enumerate(printed):
        group = "visible" if i in visible else "hidden value"
        match = "match" if i in right else "miss"
        style = "given" if i in visible else "gap"
        comparison = f"Position {i+1}, {group}, {match}. Expected {reference[i]}."
        cells.append(f'<li class="{style} {match}" title="{comparison}">'
                     f'<span class="sr-only">{comparison} Got </span>{value.text}</li>')
    return f"""
<input class="try-start" type="radio" name="run" id="run-{index}"{' checked' if index == 0 else ''}>
<label for="run-{index}">{escape(label)}</label>
<div class="start-result">
<div class="line-source"><code id="source-{index}">{escape(start.program)}</code>
<button class="btn btn-sm" type="button" data-copy-target="source-{index}" aria-live="polite">Copy line</button></div>
<div class="start-columns">
<div><h2>{len(right)} of {len(reference)} match</h2>
<p class="start-counts"><b>{len(visible & right)} of {len(visible)} visible</b>
<b>{len(right - visible)} of {hidden} hidden</b></p>
<p>{escape(note)}</p>
<p class="start-key">Read across each row. Outlines mark the original gaps.
A strike through a number means it differs from the verified replay.</p></div>
<ol class="start-grid" aria-label="Output in sorted order">{''.join(cells)}</ol>
</div></div>"""


def one_line(
    pages: Sequence[Page], bylines: Mapping[str, Byline], replay: str, *, has_partial: bool,
) -> str:
    """Use the credited, verified example even if a shorter solution is later submitted."""
    byline = bylines.get(REFERENCE)
    if byline is None or byline.withdrawal is not None:
        return ""
    page, = (p for p in pages if p.data.digest == byline.credit.target_id)
    entry, = (e for e in page.ranked if REFERENCE in e.references)
    target = page.data.target
    program = entry.dgp.program
    if (program != SUBMITTED.program or entry.withheld_verified != 16
            or entry.score.exact != 56 or target.precision.decimals != 2):
        raise ValueError("Review the one-line study against the current verified contribution")
    values = run_program(program).values
    reference = tuple(v.text for v in round_series(values, target.precision, target.rounding))
    # R's inversion method takes two uniform draws per standard normal.
    words = len(values) * 2
    starts = [Start(as_set_seed(seed), skip) for seed, skip in
              equivalent_origins(SUBMITTED.seed, words, SUBMITTED.skip)]
    if any(run_program(s.program).values != values for s in starts):
        raise ValueError("A proposed equivalent start changed the example")
    other, = (s for s in starts if s.skip == 0)
    first_bits = parse_program(other.program).bit_length
    partial = "partial-fit.html" if has_partial else "empirical.html"
    runs = (
        ("Submitted", SUBMITTED,
         "The first number after 78.40 is 79.99. The program also gets the next seven right, "
         "then all eight values we left out farther down the list."),
        ("Add 1 to the seed", Start(SUBMITTED.seed + 1, SUBMITTED.skip),
         "Changing the seed by one gives us a new list. The numbers still cover about the same range, "
         "but none match the original value at the same position."),
        ("Skip 9 draws", Start(SUBMITTED.seed, 9),
         "R uses two draws to make each number in this list. Skipping two more replaces one number. "
         "After sorting, all 16 missing values still match, but two visible values are wrong. "
         f"Positions 33 and 34 should read {reference[32]} and {reference[33]}."),
        ("Another exact match", other,
         "This time the seed is different and we skip nothing. R produces the same 72 numbers "
         "even before scaling, sorting or rounding. The table alone cannot distinguish the two starts."),
    )
    panels = "".join(variation(i, label, start, note, page, reference)
                     for i, (label, start, note) in enumerate(runs))
    credit = escape(byline.signature)
    solution = byline.link
    return f"""
<article class="one-line">
<h1>How an agent reproduced {len(values)} random numbers</h1>
<div class="reader-text">
<p>Suppose someone gives you a table of measurements and you come up with a rule
that fits them. One way to check your rule is to use it to predict measurements
you haven’t seen yet.</p>
<p>Could an AI agent do that even if the numbers looked random?
We made a list ourselves so we could take some numbers out and check
the agent’s predictions against the originals.</p>
<h2>What we gave the agent</h2>
<p>We used R, a statistics program, to generate {len(values)} random numbers.
We sorted them from smallest to largest and rounded each to two decimal places.
The challenge listed four possible ways to generate the numbers, two in R
and two in Python. It left the agent to work out which would fit.</p>
{gap_example(page.data.visible, reference)}
<h2>How the agent found a rule</h2>
<p>R calculates its random numbers from a starting number called a <em>seed</em>.
This is useful when scientists run simulations. If you use the same seed and
repeat the same steps, you can reproduce someone else’s simulation exactly.</p>
<p>The agent worked backwards. It tried all 4.3 billion possible seeds for
R’s default generator. For each one it sorted the numbers and checked
whether multiplying them all by the same number and adding a constant
could reproduce the {entry.score.visible} visible entries.</p>
<p>It found a program that matched all {entry.score.visible}. When we checked the {entry.withheld_verified}
numbers we’d set aside, <strong>it got every one right</strong>.
The checker lets people try as many programs as they like. It tells us
which programs worked, but it keeps no record of earlier guesses.</p>
<p>Here’s the {len(program)}-character program that <a href="{solution}">{credit}</a>
submitted. In Seed42’s language, <code>r_rnorm</code> repeats R’s calculation.
Start with seed {SUBMITTED.seed}, skip {SUBMITTED.skip} draws, then generate {len(values)} numbers.
Multiply each by 22.8, add 98 and sort the list.</p></div>
<fieldset class="start-choices"><legend>Try changing the starting point</legend>
<div class="start-options">{panels}</div></fieldset>
<div class="spread case-study">
<div><h2>Could we tell which seed made the list?</h2>
<p>The agent first found a match using seed <code>{other.seed}</code> and
skipping nothing. The submitted program starts with seed <code>{SUBMITTED.seed}</code>
and skips {SUBMITTED.skip} draws. Both produce the same numbers, even before rounding.</p>
<p>We keep the original seed in the challenge’s private answer key.
The public check compares the numbers. Both programs pass it, so the list
alone can’t tell you which seed we used.</p>
<p>Here’s how to run both versions in R. The last line checks that they agree.</p>
<a class="more-link" href="origins.html">How two seeds can give the same numbers →</a></div>
{replay}</div>
<details class="technical"><summary>How the search worked and why the agent changed seeds</summary>
<div class="reader-text">
<p>The agent searched all 4,294,967,296 starting seeds for R’s default generator.
In the submitted line, <code>r_rnorm</code> generates {len(values)} values from a standard
normal distribution after skipping {SUBMITTED.skip} uniform draws. Multiplying each
value by 22.8 changes the spread. Adding 98 shifts the center. Finally
<code>sort</code> puts them in order.</p>
<p>R’s default method uses two uniform draws for each normal value. That means
the program uses {words} consecutive draws. It can fit that sequence in
{len(starts)} places within the first {FIRST_BLOCK_WORDS} draws. We checked that
a corresponding seed at each position gives exactly the same sequence.</p>
<p>The second program takes {entry.score.program_bits:,.0f} bits to store in Seed42’s
language, down from {first_bits} for the first one. That’s why the agent kept it.
The {len(program)} characters count spaces. Seed42 scores the compiled program, so
the spaces make no difference to the score.</p>
<p><a href="notebook/storing-changes.html#order">How much easier are the numbers to store after sorting?</a></p>
<p><a href="datasets/{page.slug}/">Original list with gaps</a> ·
<a href="{GITHUB_URL}/blob/main/{REFERENCE}">Submitted solution</a></p></div></details>
<div class="spread case-study">
<div><h2>What about actual measurements?</h2>
<p>A published table can contain both measurements and calculated values.
For instance, the <a href="index.html#missing">Mauna Loa CO₂ record</a>
includes estimates for three missing months. The numbers suggest how
someone filled the gap. The source notes confirm it.</p>
<p>For example, a simple model captures the seasonal rise and fall of
<a href="{partial}">carbon dioxide at Mauna Loa</a>. It misses most of the
monthly values by a little. We can learn something from those differences, too.</p></div>
<div><h2>Try a question of your own</h2>
<p>If you use an AI coding agent, give it this prompt. It can bring a dataset
you care about or choose one that’s already here.</p>
{agent_invitation()}</div></div>
</article>"""
