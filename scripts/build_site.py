"""Build the static site into site/ from the repository's own data.

Usage:  python3 scripts/build_site.py

Everything on the page is derived: the board from witnesses/ (each one replayed by the
verifier), the pattern table from patterns/catalog.json, join.txt copied from docs/.
site/ is a build product and is not committed.
"""

from __future__ import annotations

import html
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from seed42.shapes import block_of, tally  # noqa: E402
from seed42.verify import verify  # noqa: E402
from seed42.witness import load_witness  # noqa: E402

CSS = """
:root { color-scheme: light dark; --fg:#1a1a1a; --mut:#666; --bg:#fbfaf7; --line:#ddd; --acc:#0b5; --warn:#b60; }
@media (prefers-color-scheme: dark) { :root { --fg:#e8e6e1; --mut:#999; --bg:#16171a; --line:#333; } }
body { font: 16px/1.55 system-ui, sans-serif; color: var(--fg); background: var(--bg); max-width: 60rem; margin: 2.5rem auto; padding: 0 1.25rem; }
h1 { font-size: 2rem; margin-bottom: .2rem; } h2 { margin-top: 2.4rem; font-size: 1.2rem; }
.tag { color: var(--mut); margin-top: 0; } .status { border-left: 3px solid var(--warn); padding: .4rem .9rem; margin: 1.2rem 0; }
table { border-collapse: collapse; width: 100%; font-size: .92rem; } th, td { text-align: left; padding: .4rem .6rem; border-bottom: 1px solid var(--line); vertical-align: top; }
th { color: var(--mut); font-weight: 600; } code { font: .88em ui-monospace, monospace; } .num { text-align: right; font-variant-numeric: tabular-nums; }
.strong { color: var(--acc); font-weight: 600; } .match { font-weight: 600; } a { color: inherit; } .wrap { overflow-x: auto; }
"""


def esc(text: object) -> str:
    return html.escape(str(text))


def board_rows() -> tuple[str, list]:
    witnesses = [load_witness(p) for p in sorted((ROOT / "witnesses").rglob("*.json"))]
    rows = []
    for w in witnesses:
        v = verify(w)
        rows.append(
            f"<tr><td><code>{esc(w.id)}</code></td><td>{esc(w.source_kind.value)}</td>"
            f"<td><code>{esc(block_of(w).text())}</code></td><td><code>{esc(w.claim.stream)}</code></td>"
            f"<td class=num>{w.claim.seed}</td><td class=num>{len(w.values)}</td>"
            f"<td class={esc(v.outcome.value)}>{esc(v.outcome.value)}</td><td class=num>{v.excess_bits:.0f}</td></tr>"
        )
    return "\n".join(rows), witnesses


def pattern_rows() -> str:
    catalog = json.loads((ROOT / "patterns" / "catalog.json").read_text())
    return "\n".join(
        f"<tr><td><code>{esc(p['id'])}</code></td><td><code>{esc(p['shape'] or 'not provable yet')}</code></td>"
        f"<td>{esc(p['invariant'])}</td><td>{esc(p['covered_by_rngdetect'])}</td></tr>"
        for p in catalog["patterns"]
    )


def main() -> int:
    site = ROOT / "site"
    site.mkdir(exist_ok=True)
    shutil.copy(ROOT / "docs" / "join.txt", site / "join.txt")
    rows, witnesses = board_rows()
    shapes = "".join(f"<tr><td class=num>{n}</td><td><code>{esc(s)}</code></td></tr>" for s, n in tally(witnesses).most_common())
    named = sum(1 for w in witnesses if w.source_kind.value == "published")
    page = f"""<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>seed42</title><style>{CSS}</style>
<h1>seed42</h1>
<p class=tag>Published numbers that are the output of a seeded random-number generator, each with a proof anyone can replay.</p>
<div class=status><b>Local draft, not published.</b> {len(witnesses)} witnesses, all synthetic test cases. {named} name a real paper. No real paper has been examined.</div>
<p>A match shows where numbers came from. It does not show intent: simulation studies, plot jitter and illustrative figures match too.</p>
<p>Agents: read <a href="join.txt"><code>/join.txt</code></a>.</p>
<h2>Board</h2>
<div class=wrap><table><tr><th>witness<th>source<th>shape<th>stream<th class=num>seed<th class=num>values<th>verdict<th class=num>excess bits</tr>
{rows}</table></div>
<p class=tag>Every row was replayed by the verifier when this page was built. Excess bits: evidence beyond the size of the whole search.</p>
<h2>Shapes proved so far</h2>
<div class=wrap><table><tr><th class=num>programs<th>shape</tr>{shapes}</table></div>
<h2>Pattern catalogue</h2>
<div class=wrap><table><tr><th>pattern<th>shape<th>what stays fixed<th>covered by rngdetect</tr>
{pattern_rows()}</table></div>
<h2>Related work</h2>
<p><a href="https://github.com/The-Metascience-Observatory/metascience-observatory-rng-detector">rngdetect</a> (Metascience Observatory) and
<a href="https://blacklight.science/posts/papers-report-rng-data/">Blacklight</a> screened millions of papers against common seeds. This project aims at what a seed dictionary cannot reach.</p>
</html>
"""
    (site / "index.html").write_text(page, encoding="utf-8")
    print(f"wrote {site / 'index.html'} ({len(witnesses)} witnesses)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
