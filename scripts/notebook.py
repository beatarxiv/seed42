"""Publish the Seed42 notebook and a text edition from the same articles."""

from __future__ import annotations

import re
import shutil
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from html import escape
from pathlib import Path

from scripts import posts
from scripts.layout import THEME_INIT_JS, Area, header

SOURCE = Path(__file__).resolve().parents[1] / "docs" / "notebook"


@dataclass(frozen=True)
class Entry:
    slug: str
    published: date
    byline: str
    topic: str
    title: str
    summary: str
    body: ET.Element

    @classmethod
    def read(cls, path: Path) -> Entry:
        if path.is_symlink() or not re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", path.stem):
            raise ValueError(f"Invalid notebook path {path.name}")
        article = ET.parse(path).getroot()
        if article.tag != "article" or len(article) < 2 or article[0].tag != "h1" or article[1].tag != "p":
            raise ValueError(f"Expected an article with a title and opening paragraph in {path.name}")
        return cls(path.stem, date.fromisoformat(article.attrib["data-date"]),
                   article.attrib["data-byline"], article.get("data-topic", ""),
                   "".join(article[0].itertext()),
                   "".join(article[1].itertext()), article)

    def plain_text(self) -> str:
        paragraphs = [self.title, f"{self.byline} · {self.published.isoformat()}"]
        for block in self.body.iter():
            if block.tag in {"h2", "p", "pre", "summary", "figcaption", "li"}:
                paragraphs.append("".join(block.itertext()).strip())
            elif block.tag == "tr":
                paragraphs.append(" | ".join("".join(cell.itertext()) for cell in block))
        for a in self.body.iter("a"):
            href = a.attrib["href"]
            if re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*\.html", href):
                href = Path(href).with_suffix(".txt").name
            paragraphs.append(f'{"".join(a.itertext())}  {href}')
        return "\n\n".join(paragraphs) + "\n"


def document(title: str, description: str, content: str) -> str:
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escape(title)} · Seed42</title>
<meta name="description" content="{escape(description)}">
{THEME_INIT_JS}
<link rel="stylesheet" href="notebook.css">
<script defer src="../common.js"></script></head>
<body>{header(Area.NOTES, "../")}<main id="content">{content}</main></body></html>
"""


def publish_notebook(site: Path, css: str, source: Path = SOURCE,
                     contributed: Sequence[posts.Post] | None = None) -> None:
    """Only regular, explicitly dated HTML articles in the public directory are entries."""
    if contributed is None:
        contributed = posts.load()
    if source.is_symlink() or not source.is_dir():
        raise ValueError("Missing public notebook directory")
    entries = [Entry.read(file) for file in sorted(source.glob("*.html"))]
    entries.sort(key=lambda item: item.published, reverse=True)
    if not entries or any(e.slug == "index" for e in entries):
        raise ValueError("The notebook needs entries with individual slugs")
    out = site / "notebook"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir()
    (out / "notebook.css").write_text(css + (source / "style.css").read_text(encoding="utf-8"),
                                      encoding="utf-8")
    intro = "What can we learn about a world from the numbers it leaves behind?"
    listing = [
        '<div class="mast"><div><span class="eyebrow">Seed42</span><h1>Notebook</h1>',
        f'<p>{intro}</p><a href="index.txt">Plain text index</a></div>',
        '<a class="figure" href="running-a-universe.html" aria-label="Explore the rule behind this figure">'
        + rule_90() + '<span>Rule 90 · 32 generations</span></a></div>'
    ]
    text = ["SEED42 NOTEBOOK", intro, "Optional reading. The essays discuss worked examples and answers.",
            "Follow the paths relative to this index.", ""]
    for i, entry in enumerate(entries):
        stamp = entry.published.strftime("%d %b %Y")
        label = escape(entry.title)
        listing.append(
            f'<a class="entry" href="{entry.slug}.html"><span class="topic">{escape(entry.topic or stamp)}</span>'
            f'<div><h2>{label}</h2><p>{escape(entry.summary)}</p></div><span aria-hidden="true">↗</span></a>'
        )
        text.extend([f"{entry.slug}.txt    {entry.title}", entry.topic or stamp, entry.summary, ""])
        header = (f'<div class="date"><a href="./">Notebook</a> / <time datetime="{entry.published}">{stamp}</time>'
                  f' · <a href="{entry.slug}.txt">Plain text</a></div>')
        credit = ET.Element("div", {"class": "byline"})
        credit.text = entry.byline
        entry.body.insert(1, credit)
        article = ET.tostring(entry.body, encoding="unicode", method="html")
        following = entries[(i + 1) % len(entries)]
        more = (f'<div class="more"><a href="./">All entries</a>'
                f'<a href="{following.slug}.html">{escape(following.title)} →</a></div>')
        (out / (entry.slug + ".html")).write_text(
            document(entry.title, entry.summary, header + article + more), encoding="utf-8")
        (out / (entry.slug + ".txt")).write_text(entry.plain_text(), encoding="utf-8")
    listing.append(posts.section(contributed))
    text.extend(posts.text_index(contributed))
    (out / "index.html").write_text(document("Notebook", intro, "".join(listing)), encoding="utf-8")
    (out / "index.txt").write_text("\n".join(text), encoding="utf-8")


def rule_90() -> str:
    """Draw the evolution of a single occupied cell with xor of the two neighbors."""
    row = 1 << 31
    pixels = []
    for y in range(32):
        pixels.extend(f"M{x} {y}h.87v.87h-.87Z" for x in range(63) if row & (1 << x))
        row = (row << 1) ^ (row >> 1)
    return ('<svg viewBox="0 0 63 32" aria-hidden="true"><path fill="currentColor" d="'
            + "".join(pixels) + '"/></svg>')
