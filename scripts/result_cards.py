"""Render the name and the checked result on a link preview, using the site's SVG renderer."""

from __future__ import annotations

from functools import lru_cache
from hashlib import sha256
from html import escape
from pathlib import Path
import shutil
import struct
import subprocess

from scripts.credits import Kind
from scripts.results import LABELS, Result
from scripts.storage import comparison

INK, GREEN, AMBER, BLUE, PAPER = "#16181d", "#0b7448", "#b45309", "#1d4ed8", "#faf9f5"
SERIF = "Liberation Serif, serif"
SANS = "Liberation Sans, sans-serif"


def render(svg: str, *args: str) -> bytes:
    return subprocess.check_output(["rsvg-convert", *args], input=svg.encode("utf-8"))


@lru_cache(maxsize=512)
def width(text: str, family: str) -> int:
    # Let the renderer measure the actual glyphs, including Unicode and fallback fonts.
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="200">'
           f'<text id="sample" y="80" font-size="64" font-weight="bold" '
           f'font-family="{family}">{escape(text)}</text></svg>')
    return struct.unpack_from(">I", render(svg, "--export-id", "sample"), 16)[0]


def line(text: str, y: int, size: int, *, family: str = SERIF, x: int = 62,
         room: int = 1060, color: str = INK, right: bool = False) -> str:
    scale = min(size, room * 64 / max(1, width(text, family)))
    anchor = "end" if right else "start"
    return (f'<text x="{x}" y="{y}" fill="{color}" text-anchor="{anchor}" font-weight="bold" '
            f'font-size="{scale:.2f}" font-family="{family}">{escape(text)}</text>')


def heading(text: str) -> str:
    if len(text) <= 32 or " " not in text:
        return line(text, 247, 81)
    middle = min((i for i, char in enumerate(text) if char == " "), key=lambda i: abs(len(text) - 2*i))
    first, last = text[:middle], text[middle+1:]
    size = min(73, int(1060 * 64 / max(1, width(first, SERIF), width(last, SERIF))))
    return line(first, 197, size) + line(last, 273, size)


def chart(result: Result) -> str:
    entry = result.entry
    if not entry:
        label = result.page.count
        if result.row.credit.kind is Kind.NOTE:
            label = result.page.title.replace("CO2", "CO₂") + " · " + label
        return line(label, 362, 40, family=SANS, color=GREEN)
    score = entry.score
    if result.row.credit.kind is Kind.SOLUTION:
        visible = set(result.page.data.visible)
        n = score.visible + entry.withheld_verified
        step = 1072 / n
        left = ""
        if n <= 300:
            left = "".join(f'<rect x="{64+i*step:.2f}" y="366" width="{step*.8:.2f}" height="33" '
                           f'rx="1" fill="{GREEN if i in visible else AMBER}"/>' for i in range(n))
        return (line(f"{score.visible} numbers shown", 345, 34, family=SANS, color=GREEN, room=530)
                + line(f"{entry.withheld_verified} recovered", 345, 34, x=1136, right=True,
                       family=SANS, color=AMBER, room=512) + left)
    rows = comparison(result.page.data.storage_v2, score)
    shortest = min(row.bits for row in rows)
    scale = max(row.bits for row in rows)
    lines = []
    for i, (label, bits) in enumerate(rows):
        y = 370 + 46 * (i - (len(rows) - 1) / 2)
        color = GREEN if bits == shortest else "#525966"
        lines.append(line(label, int(y), 30, family=SANS, color=color, room=335))
        lines.append(f'<rect x="428" y="{y-20}" width="492" height="16" rx="4" fill="#e2dfd6"/>')
        if i == len(rows) - 1:
            code_w = 492 * score.program_bits / scale
            res_w = 492 * score.residual_bits / scale
            speed_w = 492 * score.speed_bits / scale
            lines.append(f'<rect x="428" y="{y-20}" width="{code_w:.2f}" height="16" rx="4" fill="{GREEN}"/>')
            if res_w > 0:
                lines.append(f'<rect x="{428 + code_w:.2f}" y="{y-20}" width="{res_w:.2f}" height="16" rx="2" fill="{AMBER}"/>')
            if speed_w > 0:
                lines.append(f'<rect x="{428 + code_w + res_w:.2f}" y="{y-20}" width="{speed_w:.2f}" height="16" rx="2" fill="{BLUE}"/>')
        else:
            lines.append(f'<rect x="428" y="{y-20}" width="{492*bits/scale:.2f}" height="16" rx="4" fill="{color}"/>')
        lines.append(line(f"{bits:,} bits", int(y), 31, x=1136, right=True, family=SANS, color=color, room=194))
    return "".join(lines)


def card(site: Path, result: Result) -> str | None:
    """Plain Python builds can use the project card when librsvg is unavailable."""
    row = result.row
    if row.withdrawal or not shutil.which("rsvg-convert"):
        return None
    title = result.title
    status = LABELS[row.credit.kind]
    if row.credit.kind is Kind.SOLUTION:
        status = "Synthetic challenge · " + row.credit.title
        title = title.removesuffix(" · " + row.credit.title)
    elif row.credit.kind is Kind.PROGRAM:
        status = f"{status} · {result.page.count}"
    agent = row.agent
    subline = [f"@{row.handle}"] if row.handle else []
    if not subline and row.publication:
        day = row.publication.day
        subline.append(f"{day.day} {day:%B %Y}")
    if agent:
        subline.append(f"with {agent}")
    signature = line("  ·  ".join(subline), 578, 32, family=SANS, room=724, color=GREEN) if subline else ""
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="630">
<rect width="1200" height="630" fill="{PAPER}"/>
<g transform="translate(62 41) scale(1.5)" stroke="{GREEN}" fill="{GREEN}">
<path d="M1 24 8 15 14 20 23 7 33 11M2 30H33" fill="none" stroke-width="2"/>
<circle cx="2" cy="24" r="2"/><circle cx="8" cy="15" r="2"/><circle cx="14" cy="20" r="2"/>
<circle cx="23" cy="7" r="2.6"/><circle cx="33" cy="11" r="2"/></g>
{line("Seed42", 86, 53, x=126)}
{line(status, 81, 32, x=1136, family=SANS, room=765, color=GREEN, right=True)}
{heading(title)}
{chart(result)}
<path d="M64 448H1136" stroke="#bbb8af" stroke-width="2"/>
{line(row.name, 527 if signature else 552, 57)}
{signature}
{line("seed42.beatarxiv.org", 578, 28, x=1136, right=True, family=SANS, room=320)}
</svg>"""
    image = render(svg)
    filename = "data/result-" + sha256(image).hexdigest()[:20] + ".png"
    (site / filename).write_bytes(image)
    return filename
