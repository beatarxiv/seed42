"""Build the static site into site/ from public Seed42 records.

Usage:  python3 scripts/build_site.py

Public inputs include:
  - targets/synthetic/, approved targets/empirical/ and the Mauna Loa showcase
  - challenges/open/, challenges/submissions/, dgps/, docs/datasets/
  - the allowlisted scorer modules (see scripts/publish_datasets.py)
  - certificates/synthetic/
  - witnesses/synthetic/
  - patterns/catalog.json
  - benchmarks/synthetic/summary.json (optional, rendered when present)
  - benchmarks/synthetic/fit_to_plant_showcase.json (optional, rendered when present)
  - benchmarks/synthetic/decisions.{target,questions}.json

Emits into site/:
  - index.html      (human introduction with figures from the CO2 records)
  - examples.html   (directory of standalone, interactive studies)
  - one-line.html and partial-fit.html (worked examples with reviewed contributions)
  - join.txt        (copied from docs/join.txt)
  - notebook/       (web and text editions of docs/notebook/)
  - llms.txt        (index for AI agents)
  - datasets.txt, datasets/ (separate observations and histories)
  - score.pyz       (standalone scorer with public observations)
  - 404.html        (matching light/dark not-found page)
  - .nojekyll       (GitHub Pages marker)
  - data/           (public synthetic JSON assets linked by the site)

Keep local drafts outside the public input directories. Every listed witness and
target-bound certificate is replayed live at build time. site/ is a build product and is
not committed.
"""

from __future__ import annotations

import html
import io
import json
import math
import shutil
import sys
import tokenize
from dataclasses import asdict, dataclass
from decimal import Decimal
from hashlib import sha256
from itertools import product
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.activity import activity_page, recent_work, updates  # noqa: E402
from scripts.credits import Byline, Kind, publish_credits  # noqa: E402
from scripts.dataset_pages import render_datasets  # noqa: E402
from scripts.notebook import publish_notebook  # noqa: E402
from scripts.front_page import (  # noqa: E402
    GAP_CHECK, Example, Replay, earlier_years, examples_index, homepage, simulation_chart, six_years, station_chart,
)
from scripts.layout import (  # noqa: E402
    GITHUB_URL, PAGES_URL, THEME_INIT_JS, Area, agent_invitation, challenges_invitation, footer, header,
)
from scripts.models import highlights, model_boards, model_page  # noqa: E402
from scripts.observatory import (  # noqa: E402
    build_observatory,
    render_frontier_wall,
    render_hero_showcase,
    render_lab_shells,
    render_savings_panel,
    render_targets_panel,
)
from scripts.one_line import REFERENCE as ONE_LINE_CREDIT, one_line  # noqa: E402
from scripts.partial_fit import (  # noqa: E402
    CHECK, LATER_RECORDS, MODELS, SEASON_CHECK, has_comparison, partial_fit,
)
from scripts.profiles import SNAPSHOT  # noqa: E402
from scripts.results import Reading, Result, result_page, results, sitemap, write_index  # noqa: E402
from scripts.result_cards import card as result_card  # noqa: E402
from scripts.standings import leaderboards  # noqa: E402
from scripts.submissions import finder, submissions  # noqa: E402
from scripts.publish_datasets import Page, collect_pages, export_datasets  # noqa: E402
from seed42.certificate import Certificate, ProgramClaim, load_certificate  # noqa: E402
from seed42.challenges import (  # noqa: E402
    OPEN_DIR,
    SUBMISSIONS_DIR,
    BoardEntry,
    SolvedRow,
    best_solutions,
    load_board,
    load_solution,
)
from seed42.generators import draws  # noqa: E402
from seed42.origins import as_set_seed, step as origin_step  # noqa: E402
from seed42.program import apply_patches, parse_program, run_program  # noqa: E402
from seed42.py_scorer import PROGRAM_V2_SCHEMA, score_python_program  # noqa: E402
from seed42.questions import NEW_RECORD, Observation, compare, load_study  # noqa: E402
from seed42.shapes import block_of, tally  # noqa: E402
from seed42.target import (  # noqa: E402
    TARGET_SCHEMA,
    PrecisionKind,
    Target,
    TargetStore,
    load_target,
    target_digest,
)
from seed42.transforms import TRANSFORMS  # noqa: E402
from seed42.verify import Outcome, ReplayKind, Verdict, verify, verify_certificate  # noqa: E402
from seed42.witness import ClaimKind, SourceKind, Value, Witness, load_witness  # noqa: E402

TARGETS_DIR = ROOT / "targets" / "synthetic"
CERTIFICATES_DIR = ROOT / "certificates" / "synthetic"
WITNESSES_DIR = ROOT / "witnesses" / "synthetic"
PATTERNS_PATH = ROOT / "patterns" / "catalog.json"
BENCHMARK_SUMMARY_PATH = ROOT / "benchmarks" / "synthetic" / "summary.json"
SHOWCASE_PATH = ROOT / "benchmarks" / "synthetic" / "fit_to_plant_showcase.json"
DECISIONS_TARGET = ROOT / "benchmarks" / "synthetic" / "decisions.target.json"
DECISIONS_STUDY = ROOT / "benchmarks" / "synthetic" / "decisions.questions.json"
EMPIRICAL_SHOWCASE_PATH = ROOT / "benchmarks" / "empirical" / "mauna_loa_showcase.json"
ASSETS = ROOT / "docs" / "assets"


@dataclass(frozen=True)
class SocialCard:
    filename: str
    alt: str


HOME_CARD = SocialCard("og-card.png", "Seed42. What produced these numbers? Five monthly CO₂ values at Mauna Loa in 1964.")
EXAMPLE_CARDS = {
    Example.ONE_LINE: SocialCard(
        "og-one-line.png",
        "A 42-character Seed42 program reproduced 56 visible and 16 hidden numbers in a synthetic challenge.",
    ),
    Example.PARTIAL: SocialCard(
        "og-partial-fit.png",
        "The program and its errors describe all 468 months of the Mauna Loa CO₂ record in 34% fewer bits "
        "than storing the values directly.",
    ),
}


FAVICON_DATA_URI = (
    "data:image/svg+xml,"
    "%3Csvg%20xmlns%3D%27http%3A//www.w3.org/2000/svg%27%20viewBox%3D%270%200%2032%2032%27%3E"
    "%3Crect%20width%3D%2732%27%20height%3D%2732%27%20rx%3D%277%27%20fill%3D%27%230b7448%27/%3E"
    "%3Ctext%20x%3D%2716%27%20y%3D%2721.5%27%20text-anchor%3D%27middle%27%20fill%3D%27%23ffffff%27"
    "%20font-family%3D%27ui-monospace%2Cmonospace%27%20font-size%3D%2715%27%20font-weight%3D%27700%27%3E42%3C/text%3E"
    "%3C/svg%3E"
)

CSS = """
:root {
  color-scheme: light dark;
  --bg: #faf9f5;
  --surface: #ffffff;
  --surface-2: #f4f2ec;
  --fg: #16181d;
  --mut: #525966;
  --line: #e2dfd6;
  --line-strong: #cbc6b8;
  --code-bg: #f1efe8;
  --acc: #0b7448;
  --acc-bg: #e4f5ec;
  --on-acc: #ffffff;
  --warn: #9a5200;
  --warn-bg: #fef3dc;
  --err: #b42318;
  --err-bg: #fdecec;
  --info: #1d4ed8;
  --info-bg: #e9f0ff;
  --on-info: #ffffff;
  --series-1: #b45309;
  --series-2: #0b7448;
  --series-3: #1d4ed8;
  --withheld-bg: rgba(29, 78, 216, 0.08);
  --nav-bg: rgba(250, 249, 245, 0.88);
  --shadow: 0 1px 2px rgba(16, 24, 40, 0.05), 0 4px 12px rgba(16, 24, 40, 0.04);
}
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    --bg: #0e1015;
    --surface: #161a23;
    --surface-2: #1e2330;
    --fg: #edf0f6;
    --mut: #9ca4b5;
    --line: #282e3d;
    --line-strong: #3b4459;
    --code-bg: #202634;
    --acc: #34d399;
    --acc-bg: #0c2d22;
    --on-acc: #051c12;
    --warn: #fbbf24;
    --warn-bg: #33240a;
    --err: #f87171;
    --err-bg: #3a161b;
    --info: #60a5fa;
    --info-bg: #152544;
    --on-info: #071429;
    --series-1: #fbbf24;
    --series-2: #34d399;
    --series-3: #60a5fa;
    --withheld-bg: rgba(96, 165, 250, 0.12);
    --nav-bg: rgba(14, 16, 21, 0.88);
    --shadow: 0 1px 3px rgba(0, 0, 0, 0.35);
  }
}
:root[data-theme="light"] {
  color-scheme: light;
}
:root[data-theme="dark"] {
  color-scheme: dark;
  --bg: #0e1015;
  --surface: #161a23;
  --surface-2: #1e2330;
  --fg: #edf0f6;
  --mut: #9ca4b5;
  --line: #282e3d;
  --line-strong: #3b4459;
  --code-bg: #202634;
  --acc: #34d399;
  --acc-bg: #0c2d22;
  --on-acc: #051c12;
  --warn: #fbbf24;
  --warn-bg: #33240a;
  --err: #f87171;
  --err-bg: #3a161b;
  --info: #60a5fa;
  --info-bg: #152544;
  --on-info: #071429;
  --series-1: #fbbf24;
  --series-2: #34d399;
  --series-3: #60a5fa;
  --withheld-bg: rgba(96, 165, 250, 0.12);
  --nav-bg: rgba(14, 16, 21, 0.88);
  --shadow: 0 1px 3px rgba(0, 0, 0, 0.35);
}
*, *::before, *::after { box-sizing: border-box; }
html { scroll-behavior: smooth; max-width: 100%; overflow-x: clip; }
body {
  margin: 0;
  font: 15.5px/1.6 system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  color: var(--fg);
  background: var(--bg);
  max-width: 100%;
  overflow-x: clip;
  -webkit-font-smoothing: antialiased;
}
a { color: var(--info); text-underline-offset: 2px; }
a:hover { text-decoration-thickness: 2px; }
code, pre {
  font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
}
code {
  font-size: 0.85em;
  background: var(--code-bg);
  padding: 0.12em 0.35em;
  border-radius: 4px;
}
pre {
  margin: 0;
  padding: 0.85rem 1rem;
  background: var(--code-bg);
  border: 1px solid var(--line);
  border-radius: 8px;
  overflow-x: auto;
  max-width: 100%;
  font-size: 0.84rem;
  line-height: 1.5;
}
pre code { background: none; padding: 0; font-size: inherit; }

/* Top bar */
.topbar {
  position: sticky;
  top: 0;
  z-index: 40;
  background: var(--nav-bg);
  backdrop-filter: blur(10px);
  -webkit-backdrop-filter: blur(10px);
  border-bottom: 1px solid var(--line);
}
.topbar-inner {
  max-width: 74rem;
  margin: 0 auto;
  padding: 0.65rem 1.25rem;
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 0.65rem;
}
.brand {
  display: inline-flex;
  align-items: center;
  gap: 0.5rem;
  font-weight: 750;
  font-size: 1.05rem;
  letter-spacing: -0.02em;
  color: var(--fg);
  text-decoration: none;
}
.brand-mark {
  display: inline-grid;
  place-items: center;
  width: 1.65rem;
  height: 1.65rem;
  border-radius: 6px;
  background: var(--acc);
  color: var(--on-acc);
  font: 700 0.78rem/1 ui-monospace, monospace;
}
.nav {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 0.16rem;
  font-size: 0.88rem;
}
.nav a {
  color: var(--mut);
  text-decoration: none;
  padding: 0.3rem 0.4rem;
  border-radius: 6px;
  font-weight: 500;
}
.nav a:hover { color: var(--fg); background: var(--surface-2); }
.theme-btn {
  font: 500 0.84rem/1 inherit;
  color: var(--fg);
  background: var(--surface);
  border: 1px solid var(--line);
  border-radius: 6px;
  padding: 0.38rem 0.65rem;
  cursor: pointer;
}
.theme-btn:hover { border-color: var(--line-strong); }

/* Container & sections */
main {
  max-width: 74rem;
  margin: 0 auto;
  padding: 2rem 1.25rem 4.5rem;
}
section { margin-top: 3.25rem; scroll-margin-top: 4.5rem; }
section:first-child { margin-top: 0; }
h1 {
  font-size: clamp(2rem, 4.5vw, 2.9rem);
  line-height: 1.12;
  letter-spacing: -0.035em;
  margin: 0.5rem 0 0.75rem;
  font-weight: 780;
}
h2 {
  font-size: clamp(1.3rem, 2.4vw, 1.6rem);
  line-height: 1.25;
  letter-spacing: -0.02em;
  margin: 0 0 0.45rem;
  font-weight: 720;
}
h3 {
  font-size: 1rem;
  line-height: 1.35;
  margin: 0 0 0.35rem;
  font-weight: 680;
}
.lead {
  font-size: clamp(1.02rem, 1.6vw, 1.15rem);
  color: var(--mut);
  max-width: 52rem;
  margin: 0 0 1.25rem;
}
.prose p { max-width: 46rem; margin: 0 0 0.9rem; }
.section-sub {
  color: var(--mut);
  max-width: 54rem;
  margin: 0 0 1.25rem;
  font-size: 0.96rem;
}
.eyebrow {
  display: inline-flex;
  align-items: center;
  gap: 0.45rem;
  font-size: 0.78rem;
  font-weight: 650;
  letter-spacing: 0.04em;
  text-transform: uppercase;
  color: var(--acc);
  background: var(--acc-bg);
  padding: 0.24rem 0.65rem;
  border-radius: 999px;
}

/* Hero */
.cta-row {
  display: flex;
  flex-wrap: wrap;
  gap: 0.65rem;
  margin: 1.2rem 0 1.4rem;
}
.btn {
  display: inline-flex;
  align-items: center;
  gap: 0.4rem;
  font: 600 0.9rem/1.2 inherit;
  padding: 0.6rem 1rem;
  border-radius: 8px;
  text-decoration: none;
  border: 1px solid var(--line);
  background: var(--surface);
  color: var(--fg);
  cursor: pointer;
  transition: border-color 120ms ease, background-color 120ms ease;
}
.btn:hover { border-color: var(--line-strong); background: var(--surface-2); }
.btn-primary {
  background: var(--acc);
  border-color: var(--acc);
  color: var(--on-acc);
}
.btn-primary:hover { filter: brightness(0.95); background: var(--acc); border-color: var(--acc); color: var(--on-acc); }
.btn-sm { padding: 0.36rem 0.68rem; font-size: 0.82rem; border-radius: 6px; }
.btn-danger { color: var(--err); border-color: var(--err); background: var(--err-bg); }
.btn-danger:hover { filter: brightness(0.97); }
.btn-info { color: var(--info); border-color: var(--info); background: var(--info-bg); }

/* Cards & panels */
.panel {
  background: var(--surface);
  border: 1px solid var(--line);
  border-radius: 12px;
  padding: 1.15rem 1.25rem;
  box-shadow: var(--shadow);
  min-width: 0;
}
.grid-2 {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(min(100%, 22rem), 1fr));
  gap: 1rem;
  margin-top: 1rem;
}
.chart-card {
  background: var(--surface);
  border: 1px solid var(--line);
  border-radius: 12px;
  padding: 1rem 1.1rem;
  box-shadow: var(--shadow);
  min-width: 0;
}
.benchmark-chart { overflow-x: auto; }
.benchmark-chart svg { min-width: 650px; max-width: 960px; margin: auto; }
.chart-card p { margin: 0 0 0.5rem; font-size: 0.84rem; color: var(--mut); }
.chart-card svg, .svg-box svg { width: 100%; height: auto; display: block; }
.chart-legend {
  display: flex;
  flex-wrap: wrap;
  gap: 0.85rem;
  margin: 0.35rem 0 0.6rem;
  font-size: 0.8rem;
  color: var(--mut);
}
.legend-item { display: inline-flex; align-items: center; gap: 0.38rem; }
.legend-swatch {
  display: inline-block;
  width: 0.95rem;
  height: 0.22rem;
  border-radius: 2px;
}
.legend-swatch-dashed {
  display: inline-block;
  width: 1.05rem;
  height: 0;
  border-top: 2.5px dashed currentColor;
}
.legend-dot {
  display: inline-block;
  width: 0.55rem;
  height: 0.55rem;
  border-radius: 999px;
}
.legend-band {
  display: inline-block;
  width: 0.85rem;
  height: 0.65rem;
  border-radius: 2px;
  background: var(--withheld-bg);
  border: 1px dashed var(--info);
}

/* Competing explanations */
#questions { font-variant-numeric: tabular-nums; }
.q-models { display: grid; grid-template-columns: 1fr 1fr; gap: 1rem 2rem; }
.q-models p { color: var(--mut); margin: 0; font-size: .92rem; }
.q-models h3 { display: flex; align-items: baseline; justify-content: space-between; }
.q-models output { font-size: 1.35rem; font-weight: 720; }
.q-mixture { color: var(--acc); }
.q-memory { color: var(--info); }
.q-meter { margin: 1rem 0 1.35rem; background: var(--info); border-radius: 6px; overflow: hidden; }
.q-meter span { display: block; height: .55rem; background: var(--acc); }
.q-grid {
  display: grid;
  grid-template-columns: 1.25fr repeat(3, 1fr) 2fr 8rem;
  align-items: center;
  gap: .8rem;
  font-size: .92rem;
  padding: .55rem .3rem;
  border-bottom: 1px solid var(--line);
}
.q-head { color: var(--mut); font-weight: 600; font-size: .8rem; }
.q-score { display: flex; align-items: center; gap: .6rem; }
.q-score span { flex: 1; overflow: hidden; border-radius: 4px; background: var(--surface-2); }
.q-score i { display: block; height: .55rem; background: var(--acc); }
.q-score output { min-width: 3.6rem; text-align: right; }
.q-options { display: flex; gap: .4rem; }
.q-options button { justify-content: center; flex: 1; padding: .5rem; font: inherit; }
.q-options [aria-pressed="true"] { background: var(--acc); border-color: var(--acc); color: var(--on-acc); }
.q-foot { margin: .9rem 0 0; color: var(--mut); font-size: .87rem; }
.q-footer { display: flex; align-items: center; justify-content: space-between; gap: .8rem; margin-top: 1rem; }
.q-next { font-weight: 600; font-size: .94rem; }
.q-mobile { display: none; }
@media (max-width: 820px) {
  .q-grid { grid-template-columns: repeat(3, 1fr); gap: .35rem; padding: .9rem 0; }
  .q-head { display: none; }
  .q-mobile { display: block; font-size: .74rem; color: var(--mut); }
  .q-grid > strong { grid-column: 1 / 3; grid-row: 1; }
  .q-options { grid-column: 3; grid-row: 1; min-width: 6rem; }
  .q-score { grid-column: 1 / -1; }
}
@media (max-width: 560px) {
  .q-models { grid-template-columns: 1fr; }
  #questions .panel { padding: 1rem; }
}

/* Segmented controls & tabs */
.controls-bar {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: center;
  gap: 0.85rem;
  margin-bottom: 1rem;
}
.seg-group {
  display: inline-flex;
  flex-wrap: wrap;
  gap: 0.35rem;
  background: var(--surface-2);
  padding: 0.3rem;
  border-radius: 10px;
  border: 1px solid var(--line);
  max-width: 100%;
}
.seg-btn {
  font: 600 0.84rem/1.2 inherit;
  padding: 0.45rem 0.78rem;
  border-radius: 7px;
  border: 1px solid transparent;
  background: transparent;
  color: var(--mut);
  cursor: pointer;
  text-align: left;
}
.seg-btn:hover { color: var(--fg); }
.seg-btn[aria-pressed="true"], .seg-btn[aria-selected="true"] {
  background: var(--surface);
  color: var(--fg);
  border-color: var(--line);
  box-shadow: 0 1px 2px rgba(0, 0, 0, 0.08);
}
.scrubber-row {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 0.6rem;
  padding: 0.7rem 0.9rem;
  background: var(--surface-2);
  border: 1px solid var(--line);
  border-radius: 10px;
  margin-bottom: 1rem;
}
.stage-pills {
  display: flex;
  flex-wrap: wrap;
  gap: 0.35rem;
  flex: 1 1 20rem;
}
.stage-pill {
  font: 500 0.8rem/1.2 inherit;
  padding: 0.35rem 0.62rem;
  border-radius: 999px;
  border: 1px solid var(--line);
  background: var(--surface);
  color: var(--mut);
  cursor: pointer;
}
.stage-pill[aria-pressed="true"] {
  background: var(--info);
  border-color: var(--info);
  color: var(--on-info);
  font-weight: 650;
}
.range-wrap {
  display: inline-flex;
  align-items: center;
  gap: 0.45rem;
  font-size: 0.82rem;
  color: var(--mut);
}
.range-wrap input[type="range"] {
  width: 7.5rem;
  accent-color: var(--info);
  cursor: pointer;
}

/* Badges & semantic states */
.badge {
  display: inline-block;
  padding: 0.14rem 0.5rem;
  border-radius: 999px;
  font-size: 0.76rem;
  font-weight: 650;
  white-space: nowrap;
  vertical-align: middle;
}
.b-exact { color: var(--acc); background: var(--acc-bg); }
.b-order { color: var(--warn); background: var(--warn-bg); }
.b-none { color: var(--err); background: var(--err-bg); }
.b-info { color: var(--info); background: var(--info-bg); }
.b-mut { color: var(--mut); background: var(--code-bg); }
.strong { color: var(--acc); font-weight: 650; }
.match { color: var(--info); font-weight: 650; }
.weak { color: var(--warn); font-weight: 650; }
.mismatch { color: var(--err); font-weight: 650; }

/* Tables */
.wrap {
  overflow-x: auto;
  max-width: 100%;
  background: var(--surface);
  border: 1px solid var(--line);
  border-radius: 10px;
}
table { border-collapse: collapse; width: 100%; font-size: 0.86rem; }
th, td {
  text-align: left;
  padding: 0.52rem 0.65rem;
  border-bottom: 1px solid var(--line);
  vertical-align: top;
}
tr:last-child td { border-bottom: none; }
th {
  color: var(--mut);
  font-weight: 650;
  font-size: 0.75rem;
  text-transform: uppercase;
  letter-spacing: 0.04em;
  white-space: nowrap;
  background: var(--surface-2);
}
.num { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
.sub { color: var(--mut); font-size: 0.8rem; }

/* Proof inspector specifics */
.demo-bar {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 0.5rem;
  padding: 0.65rem 0.85rem;
  background: var(--surface-2);
  border: 1px solid var(--line);
  border-radius: 10px;
  margin: 0.85rem 0 1rem;
}
.demo-bar-label {
  font-size: 0.8rem;
  font-weight: 650;
  color: var(--mut);
  margin-right: 0.25rem;
}
.alert-box {
  padding: 0.85rem 1rem;
  border-radius: 10px;
  margin-bottom: 1rem;
  font-size: 0.88rem;
  border: 1px solid var(--line);
}
.alert-err { background: var(--err-bg); border-color: var(--err); color: var(--fg); }
.alert-info { background: var(--info-bg); border-color: var(--info); color: var(--fg); }
.alert-ok { background: var(--acc-bg); border-color: var(--acc); color: var(--fg); }
.meta-list {
  display: grid;
  grid-template-columns: auto 1fr;
  gap: 0.35rem 0.85rem;
  font-size: 0.86rem;
  margin: 0.5rem 0 0;
}
.meta-list dt { color: var(--mut); font-weight: 600; }
.meta-list dd { margin: 0; min-width: 0; overflow-wrap: anywhere; }
.code-head {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 0.5rem;
  margin-bottom: 0.4rem;
}
.bar-track {
  height: 10px;
  background: var(--surface-2);
  border: 1px solid var(--line);
  border-radius: 999px;
  overflow: hidden;
  margin: 0.45rem 0;
}
.bar-fill {
  height: 100%;
  border-radius: 999px;
  background: var(--acc);
}

/* Quickstart cards */
.cmd-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 0.85rem;
}
.cmd-card {
  background: var(--surface);
  border: 1px solid var(--line);
  border-radius: 10px;
  padding: 0.85rem 1rem;
  display: flex;
  flex-direction: column;
  gap: 0.45rem;
  min-width: 0;
}
.cmd-card-head {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 0.5rem;
}
.cmd-card-title { font-weight: 650; font-size: 0.88rem; }
.cmd-card pre {
  padding: 0.55rem 0.75rem;
  font-size: 0.8rem;
  white-space: pre-wrap;
  overflow-wrap: anywhere;
}
#insp-source, #sc-program-code {
  white-space: pre-wrap;
  overflow-wrap: anywhere;
}
#insp-scatter-svg {
  max-width: 560px;
  margin: 0 auto;
  display: block;
}
.wrap-tampered {
  opacity: 0.62;
  border-color: var(--err);
}
.svg-box { position: relative; }
.svg-tooltip {
  position: absolute;
  pointer-events: none;
  z-index: 20;
  background: var(--surface);
  color: var(--fg);
  border: 1px solid var(--line-strong);
  border-radius: 8px;
  padding: 0.42rem 0.62rem;
  font-size: 0.78rem;
  line-height: 1.4;
  box-shadow: 0 6px 20px rgba(0, 0, 0, 0.18);
  white-space: nowrap;
  transform: translate(-50%, -115%);
}
.svg-tooltip strong { font-family: ui-monospace, monospace; }

.origin-controls {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 0.6rem;
  margin-bottom: 0.85rem;
}
.seed-input {
  font: 600 0.95rem/1.2 ui-monospace, monospace;
  color: var(--fg);
  background: var(--surface);
  border: 1px solid var(--line-strong);
  border-radius: 8px;
  padding: 0.45rem 0.7rem;
  width: 11.5rem;
}
.seed-input:focus { outline: 2px solid var(--info); outline-offset: 1px; }
.limits-box {
  margin-top: 1.25rem;
  background: var(--surface);
  border: 1px solid var(--line);
  border-left: 4px solid var(--mut);
  border-radius: 0 12px 12px 0;
  padding: 1rem 1.2rem;
  box-shadow: var(--shadow);
}
.limits-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 0.75rem 1.25rem;
  margin-top: 0.6rem;
  font-size: 0.88rem;
}
.limits-grid p { margin: 0; color: var(--mut); }
.limits-grid strong { color: var(--fg); }

@media (max-width: 780px) {
  .limits-grid { grid-template-columns: 1fr; }
}
@media (min-width: 641px) and (max-width: 1170px) {
  section { scroll-margin-top: 8.5rem; }
}
@media (max-width: 720px) {
  .cmd-grid { grid-template-columns: 1fr; }
}
@media (max-width: 640px) {
  .topbar { position: static; }
  section { scroll-margin-top: 1rem; }
}

.chip-row {
  display: flex;
  flex-wrap: wrap;
  gap: 0.5rem;
  margin: 0.85rem 0 1rem;
}
.control-banner {
  background: var(--acc-bg);
  border: 1px solid var(--acc);
  border-radius: 10px;
  padding: 0.7rem 0.95rem;
  margin: 0 0 1rem;
  font-size: 0.9rem;
}

details {
  margin-top: 1rem;
  background: var(--surface);
  border: 1px solid var(--line);
  border-radius: 10px;
  padding: 0.65rem 1rem;
}
details summary { cursor: pointer; font-weight: 650; font-size: 0.92rem; }
details > .wrap, details > .details-body { margin-top: 0.75rem; }

.note-box {
  background: var(--surface);
  border: 1px dashed var(--line-strong);
  border-radius: 10px;
  padding: 1rem 1.15rem;
  color: var(--mut);
  font-size: 0.9rem;
}
footer {
  max-width: 74rem;
  margin: 0 auto;
  padding: 1.5rem 1.25rem 3rem;
  border-top: 1px solid var(--line);
  color: var(--mut);
  font-size: 0.85rem;
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  gap: 0.75rem;
}
.hidden { display: none !important; }
"""

CSS += (ROOT / "scripts" / "readers.css").read_text(encoding="utf-8")

SERIES_COLORS = ("var(--series-1)", "var(--series-2)", "var(--series-3)")

FAMILY_LABELS = {
    "plain_normal": "Normal draws in R",
    "folded_normal": "Absolute values",
    "lognormal": "Lognormal draws",
    "numpy_normal": "Normal draws in NumPy",
    "r_uniform": "Uniform draws in R",
    "filtered_normal": "Keep positive draws",
    "sorted_normal": "Sort the draws",
    "clipped_integer": "Round and limit to 0–10",
    "strided_normal": "Every second or third draw",
    "trend_plus_seeded_noise": "Trend with seeded noise",
    "correlated_joint_2col": "Two linked columns",
    "control_os_random": "Control · system randomness",
    "control_ar1": "Control · persistent noise",
    "control_repeating": "Control · repeating pattern",
}


FRIENDLY_CERT_LABELS = {
    "cert-synthetic-seasonal-trend-noise": "Four years of monthly values",
    "cert-synthetic-correlated-2col-joint": "Two linked columns",
    "cert-synthetic-r-lognormal-program": "20 values · program",
    "cert-synthetic-r-lognormal-seed-outside-dictionary": "20 values · recipe",
    "cert-synthetic-r-lognormal-seed-outside-dictionary-rank-only": "20 values · order only",
}

CERT_SORT_ORDER = {
    "cert-synthetic-seasonal-trend-noise": 0,
    "cert-synthetic-correlated-2col-joint": 1,
    "cert-synthetic-r-lognormal-program": 2,
    "cert-synthetic-r-lognormal-seed-outside-dictionary": 3,
    "cert-synthetic-r-lognormal-seed-outside-dictionary-rank-only": 4,
}


@dataclass(frozen=True)
class CertRow:
    cert: Certificate
    cert_path: Path
    target: Target | None
    target_path: Path | None
    verdict: Verdict
    short_label: str
    inspector_payload: dict[str, Any]


@dataclass(frozen=True)
class WitnessRow:
    witness: Witness
    verdict: Verdict


@dataclass(frozen=True)
class FamilyRow:
    family: str
    is_control: bool
    instances: int
    recovered_exact: int
    recovery_rate: float
    seed_recovered: int
    withheld_exact_cells: int
    withheld_total_cells: int
    withheld_exact_rate: float | None
    false_positives: int
    mean_bits_saved: float | None
    mean_normalized_mse: float | None
    mean_elapsed_ms: float | None

    @property
    def count(self) -> int:
        return self.false_positives if self.is_control else self.recovered_exact


@dataclass(frozen=True)
class FrontierStep:
    attempt_index: int
    stage: str
    value: float
    improved: bool


@dataclass(frozen=True)
class AttemptSeries:
    name: str
    target_id: str
    baseline_bits: float | None
    loss_frontier: tuple[FrontierStep, ...]
    mdl_frontier: tuple[FrontierStep, ...]
    two_part_mdl_frontier: tuple[FrontierStep, ...]
    attempts: tuple[dict[str, Any], ...]


@dataclass(frozen=True)
class HoldoutSummary:
    target_id: str
    freeze_digest: str
    exact: int
    total: int
    exact_rate: float
    rmse: float


@dataclass(frozen=True)
class BenchmarkData:
    note: str
    seed_window: tuple[int, int] | None
    total_instances: int
    seeded_instances: int
    control_instances: int
    elapsed_seconds: float | None
    families: tuple[FamilyRow, ...]
    comparison: Mapping[str, FamilyRow]
    dictionary_seeds: tuple[int, ...]
    attempt_description: str
    attempt_series: tuple[AttemptSeries, ...]
    holdout: HoldoutSummary | None


def esc(text: object) -> str:
    return html.escape(str(text), quote=True)


def safe_json_for_script(obj: Any) -> str:
    """Serialize JSON safely for embedding inside a <script type="application/json"> tag."""
    # An HTML comment or a nested <script> in a string would otherwise change where the tag ends.
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=True).replace("<", "\\u003c")


def replay_badge(kind: ReplayKind) -> str:
    if kind is ReplayKind.EXACT_VALUES:
        return '<span class="badge b-exact" title="Every pinned value reproduced numerically without patches">exact_values</span>'
    if kind is ReplayKind.PATCHED:
        return '<span class="badge b-order" title="Every pinned value reproduced numerically using explicit patches">patched</span>'
    if kind is ReplayKind.ORDER_ONLY:
        return '<span class="badge b-order" title="Relative order only; numeric values were NOT replayed">order_only</span>'
    return '<span class="badge b-none" title="Replay or target binding failed">none</span>'


def _signed_bits(value: float) -> str:
    clean = 0.0 if abs(value) < 0.05 else value
    return f"{clean:+.1f}"


def verdict_margin_label(verdict: Verdict) -> str:
    """Explicit bit margin for human-readable displays without 'strong' labels."""
    if verdict.outcome is Outcome.MISMATCH:
        return Outcome.MISMATCH.value
    if verdict.mdl is not None:
        margin = verdict.mdl.bits_saved
        unit = "bits saved"
    else:
        margin = verdict.excess_bits
        unit = "excess bits"
    if verdict.outcome is Outcome.WEAK:
        return f"weak ({_signed_bits(margin)} bits)"
    return f"{_signed_bits(margin)} {unit}"


def margin_badge(verdict: Verdict) -> str:
    label = verdict_margin_label(verdict)
    if verdict.outcome is Outcome.MISMATCH:
        cls = "b-none"
    elif verdict.outcome is Outcome.WEAK:
        cls = "b-order"
    else:
        cls = "b-info"
    return f'<span class="badge {cls}">{esc(label)}</span>'


def outcome_cell(verdict: Verdict) -> str:
    return f'<td class="num {esc(verdict.outcome.value)}">{esc(verdict_margin_label(verdict))}</td>'


def format_precision(target: Target) -> str:
    if target.precision.kind is PrecisionKind.FIXED_DECIMALS:
        return f"fixed ({target.precision.decimals}dp)"
    return "printed"


def format_shape(shape: Sequence[int]) -> str:
    return "x".join(str(d) for d in shape)


def load_synthetic_targets() -> tuple[TargetStore, list[tuple[Path, Target]]]:
    if not TARGETS_DIR.is_dir():
        return TargetStore(), []
    if TARGETS_DIR.is_symlink() or TARGETS_DIR.parent.is_symlink():
        raise ValueError("Only regular public target directories can be published")
    store = TargetStore()
    items: list[tuple[Path, Target]] = []
    for path in sorted(TARGETS_DIR.glob("*.json")):
        if path.is_symlink() or not path.is_file():
            raise ValueError("Expected a regular synthetic target file")
        target = load_target(path)
        if target.source.kind is not SourceKind.SYNTHETIC:
            raise ValueError("Only synthetic targets belong under targets/synthetic")
        store.add(target)
        items.append((path, target))
    return store, items


def _canonical_target_json_for_values(target: Target, value_texts: Sequence[str]) -> tuple[str, str]:
    payload = {
        "schema": TARGET_SCHEMA,
        "id": target.id,
        "version": target.version,
        "shape": list(target.shape),
        "selection": target.selection,
        "precision": target.precision.to_dict(),
        "rounding": target.rounding.value,
        "values": list(value_texts),
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    shifted_values = tuple(
        Value(
            text=txt,
            number=float(Decimal(txt)),
            half_width=v.half_width,
            decimal=Decimal(txt),
            exponent=v.exponent,
        )
        for txt, v in zip(value_texts, target.values)
    )
    digest = target_digest(
        target_id=target.id,
        version=target.version,
        shape=target.shape,
        selection=target.selection,
        precision=target.precision,
        rounding=target.rounding,
        values=shifted_values,
    )
    return canonical, digest


def _shift_decimal_text(text: str, delta: int) -> str:
    dec = Decimal(text) + Decimal(delta)
    return format(dec, "f")


def _build_cert_inspector_payload(
    cert: Certificate,
    cert_path: Path,
    target: Target | None,
    target_path: Path | None,
    verdict: Verdict,
) -> dict[str, Any]:
    claim = cert.claim
    replay_rows: list[dict[str, Any]] = []
    source_code = ""
    score_mode = "excess"
    score_metrics: dict[str, Any] = {
        "evidence_bits": round(verdict.evidence_bits, 2),
        "search_bits": round(verdict.search_bits, 2),
        "excess_bits": round(verdict.excess_bits, 2),
    }

    if isinstance(claim, ProgramClaim):
        source_code = claim.source
        score_mode = "mdl"
        if verdict.mdl is not None:
            score_metrics = {
                "program_bits": round(verdict.mdl.program_bits, 1),
                "patch_bits": round(verdict.mdl.patch_bits, 1),
                "total_bits": round(verdict.mdl.total_bits, 1),
                "baseline_bits": round(verdict.mdl.baseline_bits, 1),
                "bits_saved": round(verdict.mdl.bits_saved, 1),
                "compression_ratio": round(verdict.mdl.compression_ratio, 4),
            }
        if target is not None:
            out = run_program(claim.source, apply_patches=True)
            vals = apply_patches(out.values, claim.patches) if claim.patches else out.values
            for i, (tv, pred) in enumerate(zip(target.values, vals)):
                dp = max(0, -tv.exponent)
                rounded_pred = round(pred, dp)
                resid = tv.number - rounded_pred
                replay_rows.append(
                    {
                        "i": i,
                        "target": tv.text,
                        "predicted": f"{pred:.4f} -> {rounded_pred:.{dp}f}",
                        "residual": f"{resid:+.{dp}f}",
                        "status": "exact" if i not in verdict.mismatches else "mismatch",
                    }
                )
    else:
        if claim.kind is ClaimKind.RECIPE:
            assert claim.transform is not None and claim.a is not None and claim.b is not None
            if claim.transform == "exp_affine":
                source_code = (
                    f"stream = {claim.stream}\n"
                    f"seed   = {claim.seed}  (skip_words={claim.skip_words})\n"
                    f"y      = exp({claim.a} + {claim.b} * z)"
                )
            else:
                source_code = (
                    f"stream = {claim.stream}\n"
                    f"seed   = {claim.seed}  (skip_words={claim.skip_words})\n"
                    f"y      = {claim.a} + {claim.b} * z"
                )
            if target is not None:
                z = draws(claim.stream, claim.seed, len(target.values), claim.skip_words)
                tr = TRANSFORMS[claim.transform]
                for i, (tv, zi) in enumerate(zip(target.values, z)):
                    pred = tr.forward(claim.a + claim.b * zi)
                    dp = max(0, -tv.exponent)
                    rounded_pred = round(pred, dp)
                    resid = tv.number - rounded_pred
                    replay_rows.append(
                        {
                            "i": i,
                            "target": tv.text,
                            "predicted": f"{pred:.4f} -> {rounded_pred:.{dp}f}",
                            "residual": f"{resid:+.{dp}f}",
                            "status": "exact" if i not in verdict.mismatches else "mismatch",
                        }
                    )
        else:
            source_code = (
                f"stream = {claim.stream}\n"
                f"seed   = {claim.seed}  (skip_words={claim.skip_words})\n"
                f"claim  = rank order only (no transform or values replayed)"
            )
            if target is not None:
                z = draws(claim.stream, claim.seed, len(target.values), claim.skip_words)
                for i, (tv, zi) in enumerate(zip(target.values, z)):
                    replay_rows.append(
                        {
                            "i": i,
                            "target": tv.text,
                            "predicted": f"raw draw z={zi:+.4f} (not scaled)",
                            "residual": "n/a",
                            "status": "rank_only" if i not in verdict.mismatches else "mismatch",
                        }
                    )

    sub_canonical = ""
    sub_digest = ""
    if target is not None:
        shifted_texts = [_shift_decimal_text(v.text, 1000) for v in target.values]
        sub_canonical, sub_digest = _canonical_target_json_for_values(target, shifted_texts)

    scatter_points: list[dict[str, Any]] = []
    scatter_corr: float | None = None
    if target is not None and len(target.shape) == 2 and target.shape[1] == 2:
        nrows = target.shape[0]
        xs: list[float] = []
        ys: list[float] = []
        for r in range(nrows):
            ix = 2 * r
            iy = 2 * r + 1
            tv_x = target.values[ix]
            tv_y = target.values[iy]
            row_x = replay_rows[ix] if ix < len(replay_rows) else None
            row_y = replay_rows[iy] if iy < len(replay_rows) else None
            xs.append(tv_x.number)
            ys.append(tv_y.number)
            st = (
                "exact"
                if (row_x and row_y and row_x["status"] == "exact" and row_y["status"] == "exact")
                else ("rank_only" if (row_x and row_x["status"] == "rank_only") else "mismatch")
            )
            scatter_points.append(
                {
                    "row": r,
                    "x": tv_x.text,
                    "y": tv_y.text,
                    "x_num": tv_x.number,
                    "y_num": tv_y.number,
                    "x_pred": row_x["predicted"].split(" -> ")[-1] if row_x else "",
                    "y_pred": row_y["predicted"].split(" -> ")[-1] if row_y else "",
                    "status": st,
                }
            )
        if len(xs) >= 2:
            mx = sum(xs) / len(xs)
            my = sum(ys) / len(ys)
            num = sum((a - mx) * (b - my) for a, b in zip(xs, ys))
            den = math.sqrt(sum((a - mx) ** 2 for a in xs) * sum((b - my) ** 2 for b in ys))
            if den > 0:
                scatter_corr = round(num / den, 3)

    slug = cert.id.removeprefix("cert-synthetic-").removeprefix("cert-")

    return {
        "id": cert.id,
        "slug": slug,
        "short_label": FRIENDLY_CERT_LABELS.get(cert.id, cert.id),
        "program": cert.program,
        "cert_href": f"data/certificates/{cert_path.name}",
        "target_href": f"data/targets/{target_path.name}" if target_path is not None else "",
        "claim_kind": claim.kind.value,
        "outcome": verdict.outcome.value,
        "replay_kind": verdict.replay_kind.value,
        "detail": verdict.detail,
        "score_mode": score_mode,
        "score_metrics": score_metrics,
        "source_code": source_code,
        "target": {
            "id": cert.target.id,
            "version": cert.target.version,
            "digest": cert.target.digest,
            "shape": format_shape(target.shape) if target is not None else "unknown",
            "shape_dims": list(target.shape) if target is not None else [],
            "n_values": len(target.values) if target is not None else 0,
            "rounding": target.rounding.value if target is not None else "unknown",
            "precision": format_precision(target) if target is not None else "unknown",
            "selection": target.selection if target is not None else "",
        },
        "substitute_demo": {
            "delta": 1000,
            "canonical_json": sub_canonical,
            "mutated_digest": sub_digest,
            "sample_before": [v.text for v in target.values[:4]] if target is not None else [],
            "sample_after": [_shift_decimal_text(v.text, 1000) for v in target.values[:4]]
            if target is not None
            else [],
        },
        "replay_rows": replay_rows,
        "scatter_points": scatter_points,
        "scatter_corr": scatter_corr,
    }


def evaluate_certificates(
    store: TargetStore,
    target_items: Sequence[tuple[Path, Target]],
) -> list[CertRow]:
    if not CERTIFICATES_DIR.is_dir():
        return []
    target_path_by_key = {(t.id, t.version): p for p, t in target_items}
    rows: list[CertRow] = []
    for path in sorted(CERTIFICATES_DIR.glob("*.json")):
        cert = load_certificate(path)
        target = store.resolve(cert.target.id, cert.target.version)
        t_path = target_path_by_key.get((cert.target.id, cert.target.version))
        verdict = verify_certificate(cert, store)
        payload = _build_cert_inspector_payload(cert, path, target, t_path, verdict)
        rows.append(
            CertRow(
                cert=cert,
                cert_path=path,
                target=target,
                target_path=t_path,
                verdict=verdict,
                short_label=payload["short_label"],
                inspector_payload=payload,
            )
        )
    rows.sort(key=lambda r: (CERT_SORT_ORDER.get(r.cert.id, 99), r.cert.id))
    return rows


def evaluate_witnesses() -> list[WitnessRow]:
    if not WITNESSES_DIR.is_dir():
        return []
    rows: list[WitnessRow] = []
    for path in sorted(WITNESSES_DIR.glob("*.json")):
        witness = load_witness(path)
        if witness.source_kind is not SourceKind.SYNTHETIC:
            raise ValueError("Only synthetic witnesses belong under witnesses/synthetic")
        verdict = verify(witness)
        rows.append(WitnessRow(witness=witness, verdict=verdict))
    return rows


def _opt_float(obj: Mapping[str, Any], key: str) -> float | None:
    raw = obj.get(key)
    if raw is None:
        return None
    val = float(raw)
    return val if math.isfinite(val) else None


def _parse_frontier(raw_items: Any) -> tuple[FrontierStep, ...]:
    if not isinstance(raw_items, list):
        return ()
    out: list[FrontierStep] = []
    for idx, item in enumerate(raw_items, start=1):
        if not isinstance(item, dict):
            continue
        val = _opt_float(item, "value")
        if val is None:
            continue
        out.append(
            FrontierStep(
                attempt_index=int(item.get("attempt_index", idx)),
                stage=str(item.get("stage", f"attempt-{idx}")),
                value=val,
                improved=bool(item.get("improved", False)),
            )
        )
    return tuple(out)


def _parse_attempt_summary(label: str, raw: Mapping[str, Any]) -> AttemptSeries | None:
    loss_frontier = _parse_frontier(raw.get("loss_frontier"))
    mdl_frontier = _parse_frontier(raw.get("mdl_frontier"))
    two_part_frontier = _parse_frontier(raw.get("two_part_mdl_frontier"))
    if not loss_frontier and not mdl_frontier and not two_part_frontier:
        return None
    target_info = raw.get("target")
    target_id = str(target_info.get("id", label)) if isinstance(target_info, dict) else label
    raw_attempts = raw.get("attempts")
    if not isinstance(raw_attempts, list):
        raw_attempts = raw.get("stages")
    attempts = tuple(a for a in raw_attempts if isinstance(a, dict)) if isinstance(raw_attempts, list) else ()
    return AttemptSeries(
        name=label,
        target_id=target_id,
        baseline_bits=_opt_float(raw, "baseline_bits"),
        loss_frontier=loss_frontier,
        mdl_frontier=mdl_frontier,
        two_part_mdl_frontier=two_part_frontier,
        attempts=attempts,
    )


def _parse_families(raw: Mapping[str, Any]) -> tuple[FamilyRow, ...]:
    families: list[FamilyRow] = []
    for item in raw.get("families", ()):
        if not isinstance(item, dict):
            continue
        family_name = str(item["family"])
        is_control = bool(item.get("is_control", False))
        instances = int(item.get("instances", 0))
        recovered = int(item.get("recovered_exact", 0))
        rate = _opt_float(item, "recovery_rate")
        if rate is None:
            rate = (recovered / instances) if instances > 0 else 0.0
        families.append(
            FamilyRow(
                family=family_name,
                is_control=is_control,
                instances=instances,
                recovered_exact=recovered,
                recovery_rate=rate,
                seed_recovered=int(item.get("seed_recovered", 0)),
                withheld_exact_cells=int(item.get("withheld_exact_cells", 0)),
                withheld_total_cells=int(item.get("withheld_total_cells", 0)),
                withheld_exact_rate=_opt_float(item, "withheld_exact_rate"),
                false_positives=int(item.get("false_positives", 0)),
                mean_bits_saved=_opt_float(item, "mean_bits_saved"),
                mean_normalized_mse=_opt_float(item, "mean_normalized_mse"),
                mean_elapsed_ms=_opt_float(item, "mean_elapsed_ms"),
            )
        )

    return tuple(families)


def parse_benchmark_summary(path: Path) -> BenchmarkData | None:
    if not path.is_file():
        return None
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        return None

    families = _parse_families(raw)
    comparison: dict[str, FamilyRow] = {}
    seeds: tuple[int, ...] = ()
    if "comparison" in raw:
        baseline = raw["comparison"]
        rows = _parse_families(baseline)
        comparison = {row.family: row for row in rows}
        if len(rows) != len(families) or len(comparison) != len(families) or any(
            f.family not in comparison
            or comparison[f.family].instances != f.instances
            or comparison[f.family].is_control != f.is_control
            for f in families
        ):
            raise ValueError("benchmark comparison does not match the evaluated panel")
        seeds = tuple(int(seed) for seed in baseline["seeds"])
    attempt_series: list[AttemptSeries] = []
    attempt_description = ""
    holdout: HoldoutSummary | None = None
    ap = raw.get("attempt_progress")
    if isinstance(ap, dict):
        attempt_description = str(ap.get("description", ""))
        for key, label in (
            ("unresolved_source", "Unresolved seasonal series"),
            ("noisy_plant", "Noisy seeded plant"),
        ):
            sub = ap.get(key)
            if isinstance(sub, dict):
                parsed_series = _parse_attempt_summary(label, sub)
                if parsed_series is not None:
                    attempt_series.append(parsed_series)
        raw_holdout = ap.get("noisy_plant_holdout")
        if isinstance(raw_holdout, dict) and isinstance(raw_holdout.get("overall"), dict):
            ov = raw_holdout["overall"]
            holdout = HoldoutSummary(
                target_id=str(raw_holdout.get("target_id", "")),
                freeze_digest=str(raw_holdout.get("freeze_digest", "")),
                exact=int(ov.get("exact", 0)),
                total=int(ov.get("total", 0)),
                exact_rate=float(ov.get("exact_rate", 0.0)),
                rmse=float(ov.get("rmse", 0.0)),
            )

    sw = raw.get("seed_window")
    seed_window = (int(sw[0]), int(sw[1])) if isinstance(sw, list) and len(sw) == 2 else None

    return BenchmarkData(
        note=str(raw.get("note", "")),
        seed_window=seed_window,
        total_instances=int(raw.get("total_instances", sum(f.instances for f in families))),
        seeded_instances=int(raw.get("seeded_instances", sum(f.instances for f in families if not f.is_control))),
        control_instances=int(raw.get("control_instances", sum(f.instances for f in families if f.is_control))),
        elapsed_seconds=_opt_float(raw, "elapsed_seconds"),
        families=families,
        comparison=comparison,
        dictionary_seeds=seeds,
        attempt_description=attempt_description,
        attempt_series=tuple(attempt_series),
        holdout=holdout,
    )


def load_showcase_data(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        return None
    if "unresolved_source" not in raw or "noisy_plant" not in raw:
        return None
    return raw


def load_empirical_data(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        return None
    if "real_empirical" not in raw or "seeded_twin" not in raw:
        return None
    return raw


def cert_score_text(row: CertRow) -> str:
    verdict = row.verdict
    if verdict.mdl is not None:
        return f"{verdict.mdl.total_bits:.0f}/{verdict.mdl.baseline_bits:.0f}b MDL"
    return f"{verdict.evidence_bits:.1f} − {verdict.search_bits:.1f}b"


def render_showcase_series_svg(
    series: Mapping[str, Any],
    stage: Mapping[str, Any],
    *,
    svg_id: str = "showcase-series-svg",
) -> str:
    indices: list[int] = [int(i) for i in series["indices"]]
    obs: list[float] = [float(v) for v in series["target_values"]]
    pred: list[float] = [float(v) for v in stage["predicted_values"]]
    withheld_start = int(series.get("withheld_start", 72))

    width = 760
    height = 248
    pad_l = 52
    pad_r = 18
    pad_t = 24
    pad_b = 34
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    min_x = min(indices)
    max_x = max(indices) if len(indices) > 1 else min_x + 1
    all_y = obs + pred
    min_y = min(all_y)
    max_y = max(all_y)
    span = max(max_y - min_y, 1.0)
    min_y -= span * 0.08
    max_y += span * 0.08

    def sx(x: float) -> float:
        return pad_l + (x - min_x) / (max_x - min_x) * plot_w

    def sy(y: float) -> float:
        return pad_t + (1.0 - (y - min_y) / (max_y - min_y)) * plot_h

    wx = sx(withheld_start - 0.5)
    parts = [
        f'<svg id="{esc(svg_id)}" viewBox="0 0 {width} {height}" role="img" '
        'aria-label="Observed versus fitted series with withheld suffix region">',
        f'<rect x="{wx:.1f}" y="{pad_t}" width="{max(0.0, width - pad_r - wx):.1f}" height="{plot_h}" '
        'fill="var(--withheld-bg)" />',
        f'<line x1="{wx:.1f}" y1="{pad_t}" x2="{wx:.1f}" y2="{pad_t + plot_h}" '
        'stroke="var(--info)" stroke-width="1.4" stroke-dasharray="5,4" />',
        f'<text x="{wx + 6:.1f}" y="{pad_t + 13}" fill="var(--info)" font-size="10.5" font-weight="600">'
        f"Withheld ({withheld_start}&#8211;{max_x})</text>",
    ]

    for i in range(5):
        val = min_y + (max_y - min_y) * (i / 4.0)
        yy = sy(val)
        parts.append(
            f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{width - pad_r}" y2="{yy:.1f}" '
            'stroke="var(--line)" stroke-width="1" />'
        )
        parts.append(
            f'<text x="{pad_l - 8}" y="{yy + 4:.1f}" text-anchor="end" fill="var(--mut)" '
            f'font-size="10.5">{val:.1f}</text>'
        )

    x_ticks = (
        (0, 24, 48, withheld_start, max_x)
        if max_x <= 120
        else (0, max_x // 4, max_x // 2, withheld_start, max_x)
    )
    for xv in x_ticks:
        xx = sx(xv)
        parts.append(
            f'<text x="{xx:.1f}" y="{height - 12}" text-anchor="middle" fill="var(--mut)" '
            f'font-size="10.5">{xv}</text>'
        )

    # Observed polyline (subtle) + points
    obs_pts = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in zip(indices, obs))
    parts.append(f'<polyline fill="none" stroke="var(--mut)" stroke-opacity="0.45" stroke-width="1.2" points="{obs_pts}" />')

    # Fitted polyline
    pred_pts = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in zip(indices, pred))
    parts.append(f'<polyline fill="none" stroke="var(--acc)" stroke-width="2.2" points="{pred_pts}" />')

    dot_r = "1.6" if len(indices) > 150 else "2.6"
    for x, y, yp in zip(indices, obs, pred):
        parts.append(
            f'<circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="{dot_r}" fill="var(--fg)" fill-opacity="0.72">'
            f"<title>t={x}: observed {y:.2f}, fitted {yp:.2f}, residual {y - yp:+.2f}</title></circle>"
        )

    parts.append("</svg>")
    return "".join(parts)


def render_showcase_residuals_svg(
    series: Mapping[str, Any],
    stage: Mapping[str, Any],
    *,
    svg_id: str = "showcase-residuals-svg",
) -> str:
    indices: list[int] = [int(i) for i in series["indices"]]
    residuals: list[float] = [float(v) for v in stage["residuals"]]
    withheld_start = int(series.get("withheld_start", 72))

    width = 760
    height = 126
    pad_l = 52
    pad_r = 18
    pad_t = 14
    pad_b = 26
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    min_x = min(indices)
    max_x = max(indices) if len(indices) > 1 else min_x + 1
    max_abs = max((abs(r) for r in residuals), default=0.0)
    lim = max(max_abs * 1.15, 0.5)

    def sx(x: float) -> float:
        return pad_l + (x - min_x) / (max_x - min_x) * plot_w

    def sy(r: float) -> float:
        return pad_t + (1.0 - (r + lim) / (2.0 * lim)) * plot_h

    wx = sx(withheld_start - 0.5)
    y0 = sy(0.0)

    parts = [
        f'<svg id="{esc(svg_id)}" viewBox="0 0 {width} {height}" role="img" '
        'aria-label="Residuals strip plot across visible and withheld indices">',
        f'<rect x="{wx:.1f}" y="{pad_t}" width="{max(0.0, width - pad_r - wx):.1f}" height="{plot_h}" '
        'fill="var(--withheld-bg)" />',
        f'<line x1="{wx:.1f}" y1="{pad_t}" x2="{wx:.1f}" y2="{pad_t + plot_h}" '
        'stroke="var(--info)" stroke-width="1.2" stroke-dasharray="5,4" />',
        f'<line x1="{pad_l}" y1="{y0:.1f}" x2="{width - pad_r}" y2="{y0:.1f}" '
        'stroke="var(--line-strong)" stroke-width="1.2" />',
    ]

    for val in (-lim, 0.0, lim):
        yy = sy(val)
        parts.append(
            f'<text x="{pad_l - 8}" y="{yy + 3.5:.1f}" text-anchor="end" fill="var(--mut)" '
            f'font-size="10">{val:+.2f}</text>'
        )

    res_r = "1.4" if len(indices) > 150 else "2.5"
    res_sw = "0.9" if len(indices) > 150 else "1.6"
    for x, r in zip(indices, residuals):
        xx = sx(x)
        yy = sy(r)
        is_zero = abs(r) < 1e-9
        col = "var(--acc)" if is_zero else "var(--series-1)"
        if not is_zero:
            parts.append(
                f'<line x1="{xx:.1f}" y1="{y0:.1f}" x2="{xx:.1f}" y2="{yy:.1f}" '
                f'stroke="{col}" stroke-width="{res_sw}" stroke-opacity="0.72" />'
            )
        parts.append(
            f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="{res_r}" fill="{col}">'
            f"<title>t={x}: residual {r:+.2f}</title></circle>"
        )

    x_ticks = (
        (0, 24, 48, withheld_start, max_x)
        if max_x <= 120
        else (0, max_x // 4, max_x // 2, withheld_start, max_x)
    )
    for xv in x_ticks:
        xx = sx(xv)
        parts.append(
            f'<text x="{xx:.1f}" y="{height - 8}" text-anchor="middle" fill="var(--mut)" '
            f'font-size="10">{xv}</text>'
        )

    parts.append("</svg>")
    return "".join(parts)


def _stage_points_for_metric(s: AttemptSeries, metric: str) -> tuple[FrontierStep, ...]:
    if metric == "loss":
        return s.loss_frontier
    if metric == "two_part_mdl":
        if s.attempts and all("two_part_mdl_bits" in a for a in s.attempts):
            return tuple(
                FrontierStep(
                    attempt_index=int(a.get("attempt_index", idx)),
                    stage=str(a.get("stage", f"attempt-{idx}")),
                    value=float(a["two_part_mdl_bits"]),
                    improved=True,
                )
                for idx, a in enumerate(s.attempts, start=1)
            )
        return s.two_part_mdl_frontier or s.mdl_frontier
    if metric == "residual_bits":
        if s.attempts and all("residual_bits" in a for a in s.attempts):
            return tuple(
                FrontierStep(
                    attempt_index=int(a.get("attempt_index", idx)),
                    stage=str(a.get("stage", f"attempt-{idx}")),
                    value=float(a["residual_bits"]),
                    improved=True,
                )
                for idx, a in enumerate(s.attempts, start=1)
            )
        return ()
    return s.mdl_frontier


def render_frontier_svg(
    series_list: Sequence[AttemptSeries],
    *,
    metric: str,
    aria_label: str,
    y_unit: str,
) -> tuple[str, str]:
    is_mdl = metric in ("mdl", "two_part_mdl")
    plotted: list[tuple[AttemptSeries, tuple[FrontierStep, ...]]] = []
    all_x: list[int] = []
    all_y: list[float] = []
    for s in series_list:
        pts = _stage_points_for_metric(s, metric)
        if pts:
            plotted.append((s, pts))
            all_x.extend(p.attempt_index for p in pts)
            all_y.extend(p.value for p in pts)
        if is_mdl and s.baseline_bits is not None:
            all_y.append(s.baseline_bits)

    if not plotted:
        return "", '<p class="sub">No frontier points available.</p>'

    legend_items: list[str] = []
    for idx, (s, _) in enumerate(plotted):
        color = SERIES_COLORS[idx % len(SERIES_COLORS)]
        if idx == 0:
            swatch = f'<span class="legend-swatch-dashed" style="color:{color}"></span>'
        else:
            swatch = f'<span class="legend-swatch" style="background:{color}"></span>'
        legend_items.append(f'<span class="legend-item">{swatch}{esc(s.name)}</span>')
    if is_mdl:
        baselines = sorted({round(s.baseline_bits, 0) for s, _ in plotted if s.baseline_bits is not None})
        if baselines:
            legend_items.append(
                '<span class="legend-item">'
                '<span class="legend-swatch-dashed" style="color:var(--info)"></span>'
                f"Literal baseline ({baselines[0]:.0f} bits)</span>"
            )
    legend_html = f'<div class="chart-legend">{"".join(legend_items)}</div>'

    width = 560
    height = 264
    pad_left = 62
    pad_right = 20
    pad_top = 30
    pad_bottom = 48
    plot_w = width - pad_left - pad_right
    plot_h = height - pad_top - pad_bottom

    min_x = min(all_x)
    max_x = max(all_x)
    if max_x == min_x:
        max_x = min_x + 1

    min_y = 0.0
    max_y = max(all_y)
    max_y = 1.0 if max_y <= min_y else max_y * 1.1

    def sx(x: float) -> float:
        return pad_left + (x - min_x) / (max_x - min_x) * plot_w

    def sy(y: float) -> float:
        return pad_top + (1.0 - (y - min_y) / (max_y - min_y)) * plot_h

    parts = [f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="{esc(aria_label)}">']

    for i in range(5):
        val = min_y + (max_y - min_y) * (i / 4.0)
        yy = sy(val)
        parts.append(
            f'<line x1="{pad_left}" y1="{yy:.1f}" x2="{width - pad_right}" y2="{yy:.1f}" '
            'stroke="var(--line)" stroke-width="1" />'
        )
        fmt = f"{val:.2f}" if metric == "loss" else f"{val:.0f}"
        parts.append(
            f'<text x="{pad_left - 10}" y="{yy + 4:.1f}" text-anchor="end" fill="var(--mut)" '
            f'font-size="10.5">{fmt}</text>'
        )

    x_ticks = (
        list(range(min_x, max_x + 1))
        if (max_x - min_x) <= 10
        else sorted({min_x, max_x, (min_x + max_x) // 2})
    )
    for xv in x_ticks:
        xx = sx(xv)
        parts.append(
            f'<line x1="{xx:.1f}" y1="{pad_top}" x2="{xx:.1f}" y2="{pad_top + plot_h}" '
            'stroke="var(--line)" stroke-width="0.6" stroke-dasharray="2,3" />'
        )
        parts.append(
            f'<text x="{xx:.1f}" y="{pad_top + plot_h + 18:.1f}" text-anchor="middle" fill="var(--mut)" '
            f'font-size="10.5">{xv}</text>'
        )
    parts.append(
        f'<text x="{pad_left + plot_w / 2:.1f}" y="{height - 6}" text-anchor="middle" '
        'fill="var(--mut)" font-size="10.5" font-weight="600">Stage / attempt index</text>'
    )
    parts.append(
        f'<text x="{pad_left}" y="14" text-anchor="start" fill="var(--mut)" '
        f'font-size="10.5" font-weight="600">{esc(y_unit)}</text>'
    )

    if is_mdl:
        seen_baselines: set[float] = set()
        for s, _ in plotted:
            if s.baseline_bits is None:
                continue
            key = round(s.baseline_bits, 2)
            if key in seen_baselines:
                continue
            seen_baselines.add(key)
            by = sy(s.baseline_bits)
            parts.append(
                f'<line x1="{pad_left}" y1="{by:.1f}" x2="{width - pad_right}" y2="{by:.1f}" '
                'stroke="var(--info)" stroke-width="1.6" stroke-dasharray="6,4" />'
            )

    # Draw solid series (noisy plant) first, then dashed series (unresolved) on top with hollow rings
    # so overlapping segments (stages 1-4) remain visibly distinct.
    draw_order = list(reversed(list(enumerate(plotted))))
    for idx, (s, pts) in draw_order:
        color = SERIES_COLORS[idx % len(SERIES_COLORS)]
        coords = " ".join(f"{sx(p.attempt_index):.1f},{sy(p.value):.1f}" for p in pts)
        dash_attr = ' stroke-dasharray="7,4"' if idx == 0 else ""
        parts.append(
            f'<polyline fill="none" stroke="{color}" stroke-width="2.5"{dash_attr} points="{coords}" />'
        )
        for p in pts:
            val_str = f"{p.value:.4f}" if metric == "loss" else f"{p.value:.0f} bits"
            extra = ""
            if metric == "two_part_mdl" and 0 <= p.attempt_index - 1 < len(s.attempts):
                att = s.attempts[p.attempt_index - 1]
                if "residual_bits" in att and "program_bits" in att:
                    fam = att.get("residual_family", "")
                    extra = f" (prog {float(att['program_bits']):.0f}b + res {float(att['residual_bits']):.0f}b {fam})"
            tip = f"{s.name} · stage {p.attempt_index} ({p.stage}): {val_str}{extra}"
            if idx == 0:
                parts.append(
                    f'<circle cx="{sx(p.attempt_index):.1f}" cy="{sy(p.value):.1f}" r="4.8" '
                    f'fill="var(--surface)" stroke="{color}" stroke-width="2.2">'
                    f"<title>{esc(tip)}</title></circle>"
                )
            else:
                parts.append(
                    f'<circle cx="{sx(p.attempt_index):.1f}" cy="{sy(p.value):.1f}" r="3.6" fill="{color}">'
                    f"<title>{esc(tip)}</title></circle>"
                )

    parts.append("</svg>")
    return legend_html, "".join(parts)


def render_family_bar_svg(bench: BenchmarkData) -> str:
    """Pair exact recovery rates for plants and false positive rates for controls."""
    if not bench.families:
        return ""
    width, left, plot, row_h, top = 760, 204, 396, 36, 26
    bottom = top + row_h * len(bench.families)
    parts = [
        f'<svg viewBox="0 0 {width} {bottom + 24}" role="img" '
        'aria-label="Exact recoveries on seeded examples and false positives on controls. '
        'Program search appears first, followed by the affine dictionary.">',
    ]
    for pct in (0, 25, 50, 75, 100):
        x = left + plot * pct / 100
        parts.append(
            f'<line x1="{x}" y1="{top - 4}" x2="{x}" y2="{bottom}" stroke="var(--line)" />'
            f'<text x="{x}" y="{bottom + 16}" text-anchor="middle" '
            f'fill="var(--mut)" font-size="11">{pct}%</text>'
        )
    labels = ("Program", "Dictionary") if bench.comparison else ("Program",)
    for j, label in enumerate(labels):
        color = "var(--acc)" if j == 0 else "var(--info)"
        parts.append(
            f'<text x="{left + plot + 42 + 76 * j}" y="14" text-anchor="middle" '
            f'fill="{color}" font-size="12" font-weight="600">{label}</text>'
        )

    for idx, fam in enumerate(bench.families):
        y = top + idx * row_h
        parts.append(
            f'<text x="{left - 10}" y="{y + 22}" text-anchor="end" fill="var(--fg)" '
            f'font-size="13">{esc(FAMILY_LABELS.get(fam.family, fam.family))}</text>'
        )
        rows = (fam, bench.comparison[fam.family]) if bench.comparison else (fam,)
        for j, row in enumerate(rows):
            count = row.count
            rate = count / row.instances if row.instances else 0.0
            color = "var(--acc)" if j == 0 else "var(--info)"
            if fam.is_control and count > 0:
                color = "var(--err)"
            measure = "false positives" if fam.is_control else "recoveries"
            score = f"{count}/{row.instances}"
            tooltip = f"{fam.family} · {labels[j]} · {score} {measure}"
            bar_y = y + (6 + j * 13 if bench.comparison else 12)
            parts.append(
                f'<rect x="{left}" y="{bar_y}" width="{rate * plot:.1f}" height="10" '
                f'rx="3" fill="{color}"><title>{esc(tooltip)}</title></rect>'
                f'<text x="{left + plot + 42 + 76 * j}" y="{y + 22}" text-anchor="middle" '
                f'fill="{color}" font-size="12">{score}{" FP" if fam.is_control else ""}</text>'
            )
    parts.append("</svg>")
    return "".join(parts)


def _fit_stage_buttons(
    stages: Sequence[Mapping[str, Any]],
    *,
    attribute: str,
    selected: int,
    available: int,
) -> str:
    """Both records share the same curve fits. Only the seeded one has a final noise term."""
    labels = {
        "constant_mean": "Average",
        "linear_trend": "Straight line",
        "quadratic_trend": "Curved trend",
        "trend_plus_1_harmonic": "Add a yearly cycle",
        "quad_plus_1_harmonic": "Add a yearly cycle",
        "trend_plus_2_harmonics": "Add a six-month cycle",
        "quad_plus_2_harmonics": "Add a six-month cycle",
        "recovered_seeded_noise": "Add seeded noise",
    }
    return "".join(
        f'<button type="button" class="stage-pill" {attribute}="{i}" '
        f'aria-pressed="{str(i == selected).lower()}"{" hidden" if i >= available else ""}>'
        f'{i + 1}. {esc(labels.get(st["stage"], st["stage"]))}</button>'
        for i, st in enumerate(stages)
    )


def _fit_readout(prefix: str, series: Mapping[str, Any], stage: Mapping[str, Any]) -> str:
    """Show one concrete prediction alongside the counts for this stage."""
    n = len(series["indices"])
    start = int(series["withheld_start"])
    first = "January 1992" if prefix == "emp" else f"month {start + 1}"
    actual = float(series["target_values"][start])
    predicted = actual - float(stage["residuals"][start])
    return (
        '<p aria-live="polite" aria-atomic="true">'
        f'For {first}, the program predicts '
        f'<strong id="{prefix}-prediction">{predicted:.2f}</strong>. '
        f'The actual value is <strong id="{prefix}-actual">{actual:.2f}</strong>. '
        f'The program gets <strong id="{prefix}-holdout">{stage["exact_withheld"]} of {n - start}</strong> '
        'hidden values right to the last digit.</p>'
    )


def _fit_program(prefix: str, series: Mapping[str, Any], stage: Mapping[str, Any], archive: str) -> str:
    target = series["target"]
    freeze = series["holdout"]["freeze_digest"]
    start = int(series["withheld_start"])
    n = len(series["indices"])
    total = float(stage.get("two_part_mdl_bits", stage["total_bits"]))
    errors = float(stage.get("residual_bits", stage["patch_bits"]))
    return (
        '<details><summary>Inspect this fitted program and its score</summary><div class="details-body">'
        '<div class="code-head">'
        f'<span class="sub" id="{prefix}-stage-name">{esc(stage["label"])}</span>'
        f'<button type="button" class="btn btn-sm" data-copy-target="{prefix}-program-code">Copy program</button>'
        "</div>"
        f'<pre><code id="{prefix}-program-code">{esc(stage["program_source"])}</code></pre>'
        '<p>The score counts the whole record, including the hidden months. Fewer bits mean a shorter description.</p>'
        '<div class="wrap"><table><tbody>'
        f'<tr><th scope="row">Exact matches in the fit</th><td id="{prefix}-replay-sub">{stage["exact_visible"]}/{start}</td></tr>'
        f'<tr><th scope="row">Exact matches in all months</th><td id="{prefix}-replay">{stage["exact_total"]}/{n}</td></tr>'
        f'<tr><th scope="row">Program + errors</th><td id="{prefix}-mdl">'
        f'{stage["program_bits"]:,.0f} + {errors:,.0f} = {total:,.0f} bits</td></tr>'
        f'<tr><th scope="row">Storing the numbers directly</th><td id="{prefix}-literal">'
        f'{stage["baseline_bits"]:,.0f} bits</td></tr>'
        f'<tr><th scope="row">Bits saved</th><td id="{prefix}-saved">'
        f'{float(stage["baseline_bits"]) - total:,.0f}</td></tr>'
        f'<tr><th scope="row">Root mean square error</th><td id="{prefix}-rmse">{stage["rmse"]:.4f}</td></tr>'
        f'<tr><th scope="row">Normalized mean squared error</th><td id="{prefix}-nmse">'
        f'{stage["normalized_mse"]:.5f}</td></tr>'
        '</tbody></table></div>'
        '<p class="sub">The prediction fingerprint identifies the final forecast for this series. '
        'The other stages show what simpler fits would have predicted.</p>'
        f'<p class="sub">Dataset <code id="{prefix}-series-meta">{esc(target["id"])}@v{int(target["version"])}</code>'
        f' &middot; Data fingerprint <code id="{prefix}-digest" title="{esc(target["digest"])}">'
        f'{esc(target["digest"][:12])}</code>'
        f' &middot; Final forecast <code id="{prefix}-freeze" title="{esc(freeze)}">{esc(freeze[:12])}</code></p>'
        f'<a href="{esc(archive)}" download>Download both series and all stages (JSON)</a>'
        '</div></details>'
    )


def compare_seeded_programs(record: Mapping[str, Any], *, context: str = "") -> str:
    """Show the original source and the independently fitted program for a completed example."""
    original = record["generating_program"]
    fitted = record["stages"][-1]["program_source"]

    def numbers(source: str) -> list[tokenize.TokenInfo]:
        return [t for t in tokenize.generate_tokens(io.StringIO(source).readline) if t.type == tokenize.NUMBER]

    # The programs arrange the same terms differently. Compare the numeric literals, not their offsets.
    shared = {Decimal(t.string) for t in numbers(original)} & {Decimal(t.string) for t in numbers(fitted)}

    def highlight(source: str) -> str:
        lines = source.splitlines(keepends=True)
        starts = [0]
        for source_line in lines:
            starts.append(starts[-1] + len(source_line))
        parts: list[str] = []
        cursor = 0
        for token in numbers(source):
            if Decimal(token.string) in shared:
                continue
            line, col = token.start
            pos = starts[line - 1] + col
            parts.extend((esc(source[cursor:pos]), f'<mark>{esc(token.string)}</mark>'))
            cursor = pos + len(token.string)
        return "".join(parts) + esc(source[cursor:])

    return (
        '<details id="programs"><summary>Compare the original program with the one the search found</summary>'
        f'<div class="details-body">{context}<div class="pair">'
        '<div><h3>What we used to make the data</h3>'
        f'<pre><code>{highlight(original)}</code></pre></div>'
        '<div><h3>What the search found</h3>'
        f'<pre><code>{highlight(fitted)}</code></pre></div></div>'
        '<p>The R code above reproduces the first program. Seed42 rounds the output of each '
        'program to two decimal places.</p></div></details>'
    )


def render_showcase_section(
    showcase: Mapping[str, Any] | None,
    bench: BenchmarkData | None,
) -> str:
    if showcase is None:
        return (
            '<section id="showcase">'
            f"<h1>{esc(Example.SHOWCASE.title)}</h1>"
            '<div class="note-box">Run <code>python3 -m seed42.benchmark</code> and '
            "<code>python3 scripts/build_site.py</code> to generate "
            "<code>benchmarks/synthetic/fit_to_plant_showcase.json</code> for this example."
            "</div></section>"
        )

    noisy = showcase["noisy_plant"]
    unresolved = showcase["unresolved_source"]
    noisy_stages: list[dict[str, Any]] = list(noisy["stages"])
    init_idx = len(unresolved["stages"]) - 1
    init_stage = noisy_stages[init_idx]
    stage_pills_html = _fit_stage_buttons(
        noisy_stages, attribute="data-stage-idx", selected=init_idx, available=len(noisy_stages)
    )

    series_svg = render_showcase_series_svg(noisy, init_stage)
    resid_svg = render_showcase_residuals_svg(noisy, init_stage)

    # Frontier charts: prefer showcase's own 0..71-fitted frontiers so numbers match scrubber 100%
    frontier_series: list[AttemptSeries] = []
    for key, label in (
        ("unresolved_source", "Three small waves"),
        ("noisy_plant", "Seeded noise"),
    ):
        sub = showcase.get(key)
        if isinstance(sub, dict):
            parsed_s = _parse_attempt_summary(label, sub)
            if parsed_s is not None:
                frontier_series.append(parsed_s)
    if not frontier_series and bench is not None:
        frontier_series = list(bench.attempt_series)

    frontier_html = ""
    if frontier_series:
        has_two_part = any(
            s.two_part_mdl_frontier or (s.attempts and "two_part_mdl_bits" in s.attempts[0])
            for s in frontier_series
        )
        loss_leg, loss_svg = render_frontier_svg(
            frontier_series,
            metric="loss",
            aria_label="Best normalized loss frontier across stages",
            y_unit="Norm MSE",
        )
        if has_two_part:
            res_leg, res_svg = render_frontier_svg(
                frontier_series,
                metric="residual_bits",
                aria_label="Quantized residual code bits across stages",
                y_unit="Residual bits",
            )
            mdl_leg, mdl_svg = render_frontier_svg(
                frontier_series,
                metric="two_part_mdl",
                aria_label="Two-part MDL total bits across stages vs literal baseline",
                y_unit="Two-part bits",
            )
            frontier_html = (
                '<div class="grid-2">'
                '<div class="chart-card">'
                "<h3>Bits needed for the errors</h3>"
                "<p>A smaller error usually takes fewer bits to describe. One bit is enough to signal that all the predictions match.</p>"
                f"{res_leg}{res_svg}"
                "</div>"
                '<div class="chart-card">'
                "<h3>Bits for the whole record</h3>"
                "<p>Add the cost of the program to the cost of its errors. Below the baseline, the total beats storing the values directly.</p>"
                f"{mdl_leg}{mdl_svg}"
                "</div>"
                "</div>"
                '<div class="grid-2">'
                '<div class="chart-card">'
                "<h3>How close were the predictions?</h3>"
                "<p>A score of one means the same squared error as guessing the average of the whole series. Zero means a perfect match.</p>"
                f"{loss_leg}{loss_svg}"
                "</div>"
                "</div>"
            )
        else:
            mdl_leg, mdl_svg = render_frontier_svg(
                frontier_series,
                metric="mdl",
                aria_label="Best MDL total bits frontier across stages",
                y_unit="Bits",
            )
            frontier_html = (
                '<div class="grid-2">'
                '<div class="chart-card">'
                "<h3>How close were the predictions?</h3>"
                "<p>The score falls as the predictions improve. Zero means an exact match.</p>"
                f"{loss_leg}{loss_svg}"
                "</div>"
                '<div class="chart-card">'
                "<h3>Bits for the program and corrections</h3>"
                "<p>Each correction adds to the program length. The baseline shows the cost of storing all the values directly.</p>"
                f"{mdl_leg}{mdl_svg}"
                "</div>"
                "</div>"
            )

    n_total = len(noisy["indices"])
    n_vis = int(noisy.get("withheld_start", 72))
    n_held = n_total - n_vis
    hc = showcase.get("holdout_comparison") or {}
    noisy_held_exact = int((hc.get("noisy_plant") or {}).get("exact", noisy_stages[-1]["exact_withheld"]))
    unres_held_exact = int((hc.get("unresolved_source") or {}).get("exact", unresolved["stages"][-1]["exact_withheld"]))
    first, last = noisy["seed_window"]
    return (
        '<section id="showcase">'
        f'<h1>{esc(Example.SHOWCASE.title)}</h1>'
        '<p class="lead">Suppose you’re planning a town’s water supply for next year. '
        'You know how demand varies with the seasons, yet some months the town uses '
        'more water than you expected. Is there a pattern in those errors that could '
        'help you plan ahead?</p>'
        '<div class="spread case-study" id="generator"><div>'
        '<h2>One town, two invented records</h2>'
        f'<p>We made two records of {n_total} months of water use, in millions of liters. '
        'Both follow the same rising trend and seasonal cycle. We chose two different ways '
        'to make individual months fall a little above or below that curve.</p>'
        '<p><strong>Three small waves.</strong> We added three repeating signals. Their peaks '
        'come at different times, so their sum looks irregular. Every value follows a formula.</p>'
        f'<p><strong>Seeded noise.</strong> We replaced those waves with random draws from R. '
        f'Start the generator with seed {noisy["generating_seed"]} and you get exactly the same draws again.</p>'
        '<p>Run the R code to reproduce both records. Each row is one month. The first column uses '
        'the waves and the second uses the seed.</p></div>'
        f'{Replay.SEASONAL.render("How we made both records")}</div>'
        '<div class="prose"><h2>What did the search get to try?</h2>'
        f'<p>We fitted seasonal curves to the first {n_vis} months of each record and saved the '
        f'last {n_held} for a check. On the waves record we stopped there. On the seeded record we '
        f'also let the search try R’s normal draws with seeds {first} through {last}.</p>'
        '<p>We chose which patterns to look for. Watch how that choice affects what we can explain.</p></div>'
        f'{compare_seeded_programs(noisy)}'
        '<div class="panel">'
        '<h2>Try the two records</h2>'
        '<p>Start with <strong>Seeded noise</strong>. Watch the prediction for the first hidden month '
        'as you move from the seasonal curve to <strong>Add seeded noise</strong>. '
        'Then try <strong>Three small waves</strong> and look at the errors below the chart.</p>'
        '<div class="controls-bar">'
        '<div class="seg-group" role="group" aria-label="Choose a synthetic series">'
        '<button type="button" class="seg-btn" id="btn-series-noisy" data-series="noisy_plant" aria-pressed="true">'
        'Seeded noise</button>'
        '<button type="button" class="seg-btn" id="btn-series-unresolved" data-series="unresolved_source" aria-pressed="false">'
        'Three small waves</button>'
        '</div></div>'
        '<div class="scrubber-row">'
        f'<div class="stage-pills" id="stage-pills">{stage_pills_html}</div>'
        '<button type="button" class="btn btn-sm" id="btn-play-stages" aria-pressed="false">&#9654; Play stages</button>'
        '<label class="range-wrap" for="stage-slider">'
        '<span>Stage <strong id="stage-counter">'
        f'{init_idx + 1}/{len(noisy_stages)}</strong></span>'
        f'<input id="stage-slider" type="range" min="0" max="{len(noisy_stages) - 1}" value="{init_idx}" step="1">'
        '</label></div>'
        f'{_fit_readout("sc", noisy, init_stage)}'
        '<div class="chart-legend">'
        '<span class="legend-item"><span class="legend-dot" style="background:var(--fg)"></span>Water use (million liters)</span>'
        '<span class="legend-item"><span class="legend-swatch" style="background:var(--acc)"></span>Program output</span>'
        f'<span class="legend-item"><span class="legend-band"></span>Last {n_held} months hidden during fitting</span>'
        '</div>'
        f'<div class="svg-box" id="showcase-series-wrap">{series_svg}'
        '<div class="svg-tooltip hidden" id="showcase-series-tip" role="tooltip"></div></div>'
        '<h3 style="margin-top:0.85rem;">What the program missed</h3>'
        '<p class="sub">Each residual is the monthly value minus the prediction. A point above zero means the program guessed too low.</p>'
        f'<div class="svg-box" id="showcase-residuals-wrap">{resid_svg}'
        '<div class="svg-tooltip hidden" id="showcase-residuals-tip" role="tooltip"></div></div>'
        f'{_fit_program("sc", noisy, init_stage, "data/fit_to_plant_showcase.json")}'
        '</div>'
        '<div class="prose">'
        '<h2>When is it too soon to call the rest noise?</h2>'
        f'<p>The search found the seed and predicted <strong>{noisy_held_exact} of {n_held}</strong> '
        'hidden values exactly. We recorded its predictions before checking them.</p>'
        f'<p>On the other record the curve matched <strong>{unres_held_exact} of {n_held}</strong>. '
        'If we called what remained random, we would miss three perfectly regular signals. '
        'We never asked this model to look for their frequencies.</p>'
        '<p>On <a href="empirical.html">the real CO₂ record at Mauna Loa</a>, we have no formula '
        'to check our answer against. One thing we can do is look for regularities in the errors '
        'and try writing a program that explains them.</p>'
        '</div>'
        '<details><summary>Compare errors and description lengths across stages</summary>'
        f'<div class="details-body">{frontier_html}</div></details>'
        '</section>'
    )


def lag1_correlation(xs: Sequence[float]) -> float:
    """How strongly each value resembles the one before it (0 for independent noise)."""
    mean = math.fsum(xs) / len(xs)
    spread = math.fsum((x - mean) ** 2 for x in xs)
    return math.fsum((a - mean) * (b - mean) for a, b in zip(xs, xs[1:])) / spread


def render_empirical_section(empirical: Mapping[str, Any] | None, *, has_partial: bool = False) -> str:
    if empirical is None:
        return '<h1>Six years of CO₂ at Mauna Loa</h1><p>The comparison is unavailable in this build.</p>'
    real = empirical["real_empirical"]
    twin = empirical["seeded_twin"]
    real_stages: list[dict[str, Any]] = list(real["stages"])
    init_idx = len(real_stages) - 1
    init_stage = real_stages[init_idx]

    n_total = len(real["indices"])
    n_vis = int(real.get("withheld_start", 396))
    n_held = n_total - n_vis

    leftover_corr = lag1_correlation([float(v) for v in init_stage["residuals"][:n_vis]])
    annual = next(s for s in real_stages if s["stage"] == "quad_plus_1_harmonic")
    twin_final = twin["stages"][-1]
    errors = [-float(v) for v in init_stage["residuals"][n_vis:]]
    seed = twin["generating_seed"]
    first, last = twin["seed_window"]
    feb = n_vis + 1
    made = run_program(twin["generating_program"]).values[feb]
    recovered = run_program(twin_final["program_source"]).values[feb]
    if (seed != twin["blind_solver_seed"] or made == recovered
            or round(made, 2) != round(recovered, 2) or round(made, 2) != twin["target_values"][feb]):
        raise ValueError("Check the February 1992 example against the two programs")
    station = f'datasets/{esc(real["target"]["digest"][:16])}/'
    followup = (
        '<p>One <a href="partial-fit.html">later model</a> allows growth to slow down from '
        '1991 to 1993. Its authors used the full record through 1997, so they already knew '
        'what happened in those six years.</p>'
        if has_partial else ""
    )
    rounding = (
        '<p>We’ve highlighted three numbers where the formulas differ. For February 1992 '
        f'our simulation gave <strong>{made:.6f}</strong> and the search gave '
        f'<strong>{recovered:.6f}</strong>. Both round to '
        f'<strong>{twin["target_values"][feb]:.2f}</strong>. The programs agree '
        f'on all {n_total} printed values.</p>'
    )
    stage_pills = _fit_stage_buttons(
        twin["stages"], attribute="data-emp-stage", selected=init_idx, available=len(real_stages)
    )
    series_svg = render_showcase_series_svg(real, init_stage, svg_id="emp-series-svg")
    resid_svg = render_showcase_residuals_svg(real, init_stage, svg_id="emp-residuals-svg")

    frontier_series: list[AttemptSeries] = []
    for key, label in (
        ("real_empirical", "Station record"),
        ("seeded_twin", "Synthetic record"),
    ):
        parsed = _parse_attempt_summary(label, empirical[key])
        if parsed is not None:
            frontier_series.append(parsed)

    res_leg, res_svg = render_frontier_svg(
        frontier_series,
        metric="residual_bits",
        aria_label="Quantized residual bits on real Mauna Loa CO2 vs seeded twin",
        y_unit="Residual bits",
    )
    mdl_leg, mdl_svg = render_frontier_svg(
        frontier_series,
        metric="two_part_mdl",
        aria_label="Two-part MDL on real Mauna Loa CO2 vs seeded twin",
        y_unit="Two-part bits",
    )

    sweep = empirical.get("exhaustive_r_sweep") or {}
    surv_rows = "".join(
        f"<tr><td class=\"num\"><code>{int(row['m'])}</code></td>"
        f"<td class=\"num\">{int(row['observed']):,}</td>"
        f"<td class=\"num\">{float(row['expected']):,.2f}</td></tr>"
        for row in sweep.get("rnorm_survival", ())
    )

    sweep_html = ""
    if surv_rows:
        sweep_html = (
            '<details><summary>What did the separate search over all R seeds test?</summary>'
            '<div class="details-body prose">'
            f'<p>We took the first {int(sweep["prefix_length"])} errors from stage {init_idx + 1} of the station record. '
            f'For each of the {int(sweep["seeds_tested"]):,} R starting states, '
            '<code>tools/rseed_scan</code> tested whether the first draws had the same rank order as those errors '
            'or the reverse order. This tests a particular way of generating the errors. Other processes could still explain them.</p>'
            f'<p>Normal draws (<code>rnorm</code>) gave {int(sweep["rnorm_hits"])} matches. '
            f'Uniform draws (<code>runif</code>) gave {int(sweep["runif_hits"])}. '
            'The table shows how many seeds still matched as we considered more errors in order, '
            'compared with the expected count if every ordering were equally likely.</p>'
            '<div class="wrap"><table><thead><tr>'
            '<th class="num">First errors checked</th><th class="num">Matching seeds for normal draws</th>'
            '<th class="num">Expected by chance</th></tr></thead>'
            f'<tbody>{surv_rows}</tbody></table></div></div></details>'
        )

    return (
        '<section id="empirical">'
        '<h1>Predicting six years of CO₂ at Mauna Loa</h1>'
        f'{six_years(real)}'
        '<div class="spread case-study station-follow"><div>'
        '<h2>Was there something unusual about 1992–1997?</h2>'
        '<p>We might be seeing a change in the atmosphere, or we might be seeing a weakness '
        'in the model. We can check whether the same model made errors like these in the past.</p>'
        f'<p>Here is the <a href="{station}">station record</a> compared with our model. '
        'In the six years before 1992, the values fall on both sides of the curve. '
        f'In the next six, they average {math.fsum(errors)/n_held:.2f} parts per million below it.</p></div>'
        f'{station_chart(real)}</div>'
        f'{earlier_years(real)}'
        f'{followup}'
        '<div class="prose"><h2>Testing the search with a simulation</h2>'
        '<p>Suppose a colleague sends you a table from a simulation of CO₂ at Mauna Loa. '
        'You’d like to repeat the simulation, right down to the small random variations '
        'they added each month. Could you recover those from the rounded numbers alone?</p>'
        '<p>We made our own simulation to find out. The search reproduced all six years '
        'of simulated values exactly. You can compare the results with the station record below.</p></div>'
        '<details><summary>How we made the simulation and tested the search</summary>'
        '<div class="spread case-study" id="generator"><div>'
        '<h2>Where the random variations came from</h2>'
        '<p>We kept the curve we fitted to the station data. For each month, we added a '
        'small random number to the curve and rounded the result to two decimal places.</p>'
        '<p>We used R, a statistics program. Its random numbers come from a starting number '
        f'called a <em>seed</em>. Start with <strong>{seed}</strong> and repeat the same '
        'steps, and you get the same sequence every time.</p></div>'
        f'{Replay.MAUNA_LOA.render("How we simulated the monthly values")}</div>'
        '<div class="prose"><h2>What could the search recover?</h2>'
        f'<p>For each record we gave the search the first {n_vis} months, through 1991. '
        'It fitted its own curve, then compared the errors with sequences from three kinds '
        f'of random number generators. We let it try seeds {first} through {last}, '
        'a range we chose to include the answer.</p>'
        '<p>A close match on those years could be a coincidence. We recorded predictions '
        f'for the next {n_held} months before letting the search see the answers.</p>'
        f'<p><strong>In the simulation, the search found seed {seed}.</strong> '
        f'It reproduced all {int(twin_final["exact_withheld"])} hidden values to the last digit.</p>'
        '<p><strong>In the station measurements, the same search found no matching seed.</strong> '
        'We know it can recognize the kind of pattern we put in the simulation. '
        'It could still miss a different pattern in the measurements.</p></div>'
        '<details><summary>Compare the predictions for the two records, month by month</summary>'
        f'{simulation_chart(empirical)}</details>'
        f'{compare_seeded_programs(twin, context=rounding)}'
        '</details>'
        '<div class="panel" id="forecasts">'
        '<h2>Compare the forecasts</h2>'
        '<p>Look at the shaded years on the <strong>Station record</strong>. Are the predictions high or low? '
        'Switch to <strong>Synthetic record</strong> and try <strong>Add seeded noise</strong> to see what changes '
        'when the search finds the number that started the random generator.</p>'
        '<div class="controls-bar">'
        '<div class="seg-group" role="group" aria-label="Choose a Mauna Loa record">'
        '<button type="button" class="seg-btn" id="btn-emp-real" data-emp-series="real_empirical" aria-pressed="true">'
        'Station record</button>'
        '<button type="button" class="seg-btn" id="btn-emp-twin" data-emp-series="seeded_twin" aria-pressed="false">'
        'Synthetic record</button>'
        '</div></div>'
        '<div class="scrubber-row">'
        f'<div class="stage-pills" id="emp-stage-pills">{stage_pills}</div>'
        '<label class="range-wrap" for="emp-stage-slider">'
        f'<span>Stage <strong id="emp-stage-counter">{init_idx + 1}/{len(real_stages)}</strong></span>'
        f'<input id="emp-stage-slider" type="range" min="0" max="{len(real_stages) - 1}" value="{init_idx}" step="1">'
        '</label></div>'
        f'{_fit_readout("emp", real, init_stage)}'
        '<div class="chart-legend">'
        '<span class="legend-item"><span class="legend-dot" style="background:var(--fg)"></span>Monthly CO<sub>2</sub> (ppm)</span>'
        '<span class="legend-item"><span class="legend-swatch" style="background:var(--acc)"></span>Program output</span>'
        '<span class="legend-item"><span class="legend-band"></span>Hidden years, 1992&ndash;1997</span>'
        '</div>'
        f'<div class="svg-box" id="emp-series-wrap">{series_svg}</div>'
        '<h3 style="margin-top:0.85rem;">What the program missed</h3>'
        '<p class="sub">Each residual is the monthly value minus the prediction, in ppm. '
        'A point below zero means the prediction was too high.</p>'
        f'<div class="svg-box" id="emp-residuals-wrap">{resid_svg}</div>'
        f'{_fit_program("emp", real, init_stage, "data/mauna_loa_showcase.json")}'
        '</div>'
        '<details><summary>How much space do the programs and their errors take?</summary>'
        '<div class="prose">'
        '<p>Even before 1992, the errors in the station record tended to persist from one month '
        f'to the next (correlation {leftover_corr:.2f}). A model that captures that pattern might '
        'describe the measurements more economically.</p>'
        '<p>Count the bits needed for the program and for correcting all its errors. '
        f'On the station record, the curve with a yearly cycle saves <strong>{float(annual["two_part_bits_saved"]):,.0f} '
        'bits</strong> compared with storing the numbers directly. Adding a six-month cycle reduces the error '
        f'but costs more than it saves. The saving falls to <strong>{float(init_stage["two_part_bits_saved"]):,.0f} bits</strong>.</p>'
        f'<p>On the synthetic record, adding the seed brings the saving to <strong>{float(twin_final["two_part_bits_saved"]):,.0f} '
        'bits</strong>. The program can now regenerate every fluctuation.</p>'
        f'<p>After seeing all {n_total} months, an agent found a shorter description of the station record '
        'by allowing the slope to change and giving each month its own adjustment. '
        'That includes the six years we hid in this experiment. '
        f'<a href="datasets/{esc(real["target"]["digest"][:16])}/history.html#leaderboard">Compare the programs</a> '
        'or <a href="notebook/worth-one-bit.html">read what the score tells us</a>.</p>'
        '</div>'
        '<details><summary>Compare description lengths across stages</summary><div class="grid-2">'
        '<div class="chart-card"><h3>Bits needed for the errors</h3>'
        '<p>The last step on the synthetic record leaves just one bit to say that every value matched.</p>'
        f'{res_leg}{res_svg}</div>'
        '<div class="chart-card"><h3>Bits for the whole record</h3>'
        '<p>Below the baseline, the program and its errors take less space than the numbers themselves.</p>'
        f'{mdl_leg}{mdl_svg}</div></div></details>'
        '</details>'
        f'{sweep_html}'
        '<p class="section-sub">Source &middot; Keeling &amp; Whorf, Scripps Institution of Oceanography and NOAA. '
        '<a href="https://stat.ethz.ch/R-manual/R-devel/library/datasets/html/co2.html">Monthly series distributed with R</a>, '
        '1959&ndash;1997. The series includes interpolated values for February through April 1964.</p>'
        '</section>'
    )


def render_questions_section() -> str:
    """Run the same comparison as the CLI for every answer state of this example."""
    target = load_target(DECISIONS_TARGET)
    study = load_study(DECISIONS_STUDY, target)
    initial = compare(target, study).comparison
    if (target.shape != (4, 2) or study.outcomes != ("No", "Yes")
            or tuple(m.name for m in initial.models) != ("Mixture", "Memory")):
        raise ValueError("the worked example needs four pairs and two binary forecasts")
    row_number = {
        tuple(v.text for v in target.values[i:i+2]): i // 2 + 1
        for i in range(0, len(target.values), 2)
    }
    row_ids = {r.name: row_number[r.values] for r in study.records}
    questions = [q for q in initial.questions if q.name != NEW_RECORD]
    fresh = next(q for q in initial.questions if q.name == NEW_RECORD)
    scale = max(q.gain_bits for q in questions)
    states = {}
    for choices in product(range(len(study.outcomes) + 1), repeat=len(questions)):
        observations = [
            Observation(row_ids[q.name], study.outcomes[c - 1])
            for q, c in zip(questions, choices, strict=True) if c
        ]
        result = compare(target, study, observations).comparison
        pending = {q.name: q for q in result.questions if q.name != NEW_RECORD}
        states["".join(map(str, choices))] = {
            "weights": result.weights,
            "next": [name for name, q in pending.items()
                     if q.gain_bits > 0 and math.isclose(q.gain_bits, result.questions[0].gain_bits)],
            "forecasts": [
                {"yes": pending[q.name].answers[1].pooled, "gain": pending[q.name].gain_bits}
                if q.name in pending else None for q in questions
            ],
        }

    rows = []
    for q in questions:
        yes = q.answers[1]
        buttons = "".join(
            f'<button class="btn" type="button" aria-pressed="false" '
            f'aria-label="{esc(q.name)} then {esc(a)}">{esc(a)}</button>' for a in study.outcomes
        )
        rows.append(f"""
        <div class="q-grid q-row">
          <strong>{esc(q.name)}</strong>
          <span class="q-mixture"><span class="q-mobile">Preference</span>{yes.probabilities[0]:.1%}</span>
          <span class="q-memory"><span class="q-mobile">Repetition</span>{yes.probabilities[1]:.1%}</span>
          <span><span class="q-mobile">Combined</span><b>{yes.pooled:.1%}</b></span>
          <div class="q-score"><small class="q-mobile">Expected gain in bits</small>
            <span><i style="width:{100 * q.gain_bits / scale:.3f}%"></i></span>
            <output>{q.gain_bits:.4f}</output>
          </div>
          <div class="q-options">{buttons}</div>
        </div>""")

    return f"""
    <section id="questions" aria-labelledby="q-title">
      <h1 id="q-title">Who should we ask a third time?</h1>
      <p class="lead">Imagine showing four people the same mug on two different days.
      Each time you ask, <strong>“Would you buy this mug for $5?”</strong></p>
      <div class="prose">
        <p>We made up four pairs of answers, one of each kind. Two people stick with their
        first answer and two change their minds. Do people repeat themselves because they
        have stable preferences, or does the first answer influence the second?</p>
        <p>We wrote two programs to explore those possibilities. They give exactly the same
        odds for each possible pair. Both give “No, Yes” a 9% chance, for example.
        The programs are equally short and fit equally well, so we start by giving them equal weight.
        You can call one person back. Whose answer would tell you the most?</p>
      </div>
      <div class="panel">
        <h2>How much weight does each explanation carry?</h2>
        <div class="q-models" aria-label="Current model weights">
          <div><h3 class="q-mixture">Stable preference <output aria-label="Stable preference weight">{initial.weights[0]:.1%}</output></h3>
          <p>Half the population has a 90% chance of saying yes each time. The other half
          has a 10% chance. A person’s previous answer has no effect on their next one.</p></div>
          <div><h3 class="q-memory">Repeat the last answer <output aria-label="Repeat the last answer weight">{initial.weights[1]:.1%}</output></h3>
          <p>Everyone starts with a 50% chance of saying yes. After that, each person has
          an 82% chance of repeating their last answer.</p></div>
        </div>
        <div class="q-meter" aria-hidden="true"><span style="width:{initial.weights[0]:.2%}"></span></div>
        <h2>Who would say yes on the third day?</h2>
        <div class="prose">
          <p>Each row is one person. The combined forecast averages the two predictions
          using the weights above.</p>
          <p>How much could a third answer tell us? If it settled the choice between
          two equally likely explanations, we’d learn one bit. Both programs allow
          either answer, so the expected gain is smaller.</p>
          <p>Try <strong>Yes</strong> for the person who said <strong>No, Yes</strong>.
          Watch the weights change. Now try <strong>No</strong> instead.
          Select the same answer again to undo it.</p>
        </div>
        <div class="q-grid q-head">
          <span>First two answers</span><span>Preference</span><span>Repetition</span><span>Combined</span>
          <span>Expected gain in bits</span><span>Third answer</span>
        </div>
        {''.join(rows)}
        <div class="q-footer">
          <div class="q-next" role="status"></div>
          <button type="button" class="btn btn-sm" id="q-reset">Reset</button>
        </div>
      </div>
      <div class="prose">
        <h2>Why ask someone who changed their mind?</h2>
        <p>Take the person who said no, then yes. If their preference is stable,
        we still have even odds that they tend to say yes or tend to say no.
        That gives a 50% chance of another yes. If they tend to repeat their last answer,
        the chance is 82%. After two yeses the forecasts are much closer, about 89% and 82%.</p>
        <p>Asking a new person twice would give us {fresh.gain_bits:g} bits of information
        about which program fits better. Both programs agree about every pair.
        Keeping both explanations helped us spot a more useful question.</p>
        <p><a href="notebook/two-scientists.html">Read the reasoning in the notebook</a></p>
      </div>
      <details><summary>How Seed42 compares the programs</summary>
        <div class="details-body prose">
          <p>The files call the stable preference model <em>Mixture</em> and the repetition model
          <em>Memory</em>. Both programs cost {initial.models[0].program_bits:g} bits,
          and both need {initial.models[0].data_bits:.2f} more bits to describe the four pairs.
          So they start with equal weight. Saving one bit doubles a program&rsquo;s relative weight.</p>
          <p>The pooled prediction averages their forecasts using those weights. Expected gain measures
          how much an answer would reduce uncertainty about which program generated the records, on average.
          These weights depend on the programs we have considered and how we encode them.</p>
          <p>Even if you change the weights, a switch is at least as informative at equal cost. You can simulate
          the result after a matching pair from the result after a switch. If the person changes
          again, report a repeat. If they repeat, report a repeat with probability 32/41.
          This gives the right odds for a matching pair under either program.</p>
          <a href="data/questions.md" download>Method and proof</a> &middot;
          <a href="data/{DECISIONS_TARGET.name}">Four records</a> &middot;
          <a href="data/{DECISIONS_STUDY.name}">Both programs</a> &middot;
          <a href="data/decisions.report.json">Predictions and updates</a>
        </div>
      </details>
      <script type="application/json" id="q-data">{safe_json_for_script({"scale": scale, "states": states})}</script>
    </section>"""


def _solution_records(records: Mapping[str, Result] | None) -> dict[str, list[Result]]:
    by_target: dict[str, list[Result]] = {}
    if not records:
        return by_target
    for res in records.values():
        if not res.row.withdrawal and res.row.credit.kind is Kind.SOLUTION:
            by_target.setdefault(res.row.credit.target_id, []).append(res)
    for items in by_target.values():
        items.sort(key=lambda r: (
            r.entry.score.program_bits if r.entry else math.inf,
            r.row.credit.id,
        ))
    return by_target


def render_challenges_section(
    board: Mapping[str, BoardEntry],
    solved: Mapping[str, SolvedRow],
    records: Mapping[str, Result] | None = None,
) -> str:
    solutions_by_target = _solution_records(records)
    open_items = [(pid, entry) for pid, entry in board.items() if pid not in solved]
    solved_items = [(pid, entry, solved[pid]) for pid, entry in board.items() if pid in solved]

    open_rows: list[str] = []
    for plant_id, entry in open_items:
        c = entry.challenge
        slug = c.challenge_digest[:16]
        goal_bytes = max(0, (entry.dataset.storage_v2.best.bits - 1) // 8)
        open_rows.append(
            "<tr>"
            f'<th scope="row"><a href="datasets/{slug}/"><code>{esc(plant_id)}</code></a>'
            f'<span class="sub"><a href="datasets/{slug}/join.txt">join.txt</a> · '
            f'<a href="data/challenges/{esc(plant_id)}.json">JSON</a></span></th>'
            f'<td data-label="Shape">{esc(format_shape(c.total_shape))}</td>'
            f'<td class="num" data-label="Visible">{c.n_visible}</td>'
            f'<td class="num" data-label="Withheld">{c.n_withheld}</td>'
            f'<td class="num" data-label="Decimals">{c.visible_target.precision.decimals}</td>'
            f'<td class="status-cell" data-label="Status"><span class="badge b-order">open</span>'
            f'<span class="sub">{goal_bytes:,} bytes or less (visible)</span></td>'
            "</tr>"
        )

    solved_rows: list[str] = []
    for plant_id, entry, win in solved_items:
        c = entry.challenge
        slug = c.challenge_digest[:16]
        candidates = solutions_by_target.get(c.challenge_digest, ())
        if win.solution.program_schema == PROGRAM_V2_SCHEMA:
            scored_win = score_python_program(win.solution.program)
            winning_key = (scored_win.mode, sha256(scored_win.erased_source.encode("utf-8")).hexdigest())
            matched = [
                res
                for res in candidates
                if res.entry and (res.entry.score.mode, res.entry.score.source_sha256) == winning_key
            ]
        else:
            winning_bytecode = parse_program(win.solution.program).bytecode
            matched = [
                res
                for res in candidates
                if res.entry
                and res.entry.dgp.program_schema != PROGRAM_V2_SCHEMA
                and parse_program(res.entry.dgp.program).bytecode == winning_bytecode
            ]
        picked = matched or list(candidates[:1])
        if picked:
            solution_html = "<br>".join(
                f'<a href="{esc(res.row.link)}">{esc(res.title)}</a>'
                f'<span class="sub"><a href="activity.html#{esc(res.anchor)}">{esc(res.row.signature)}</a></span>'
                for res in picked
            )
        else:
            solution_html = (
                f'<a href="datasets/{slug}/history.html#leaderboard">{esc(win.solution.solver)}</a>'
            )
        prog_text = f"{win.verdict.program_bits:,.0f} bits" if win.verdict.program_bits is not None else "—"
        saved_text = f"{win.verdict.bits_saved:,.0f} bits" if win.verdict.bits_saved is not None else "—"
        solved_rows.append(
            "<tr>"
            f'<th scope="row"><a href="datasets/{slug}/"><code>{esc(plant_id)}</code></a>'
            f'<span class="sub"><a href="data/challenges/{esc(plant_id)}.json">JSON</a> · '
            f'<a href="datasets/{slug}/history.html">History</a></span></th>'
            f'<td data-label="Shape">{esc(format_shape(c.total_shape))}</td>'
            f'<td class="num" data-label="Visible">{c.n_visible}</td>'
            f'<td class="num" data-label="Withheld">{c.n_withheld}</td>'
            f'<td class="num" data-label="Program">{prog_text}</td>'
            f'<td class="num" data-label="Bits saved">{saved_text}</td>'
            f'<td class="solution-cell" data-label="Verified solution">{solution_html}</td>'
            "</tr>"
        )

    jump_links: list[str] = []
    if open_items:
        jump_links.append(
            f'<a href="#open-challenges">{len(open_items)} open challenge{"s" if len(open_items) != 1 else ""}</a>'
        )
    if solved_items:
        jump_links.append(
            f'<a href="#solved-challenges">{len(solved_items)} solved challenge{"s" if len(solved_items) != 1 else ""}</a>'
        )
    jump_links.append('<a href="#check-prediction">Check a prediction</a>')
    jumps_html = f'<nav class="challenge-jumps" aria-label="On this page">{"".join(jump_links)}</nav>'

    open_block = ""
    if open_items:
        open_heading = f"{len(open_items)} open challenge{'s' if len(open_items) != 1 else ''}"
        open_block = (
            f'<h2 id="open-challenges">{open_heading}</h2>'
            '<p class="section-sub">These datasets have no accepted exact solution yet. '
            'Send an agent to search for a short program, or open a dataset to inspect its values first.</p>'
            f'{challenges_invitation([pid for pid, _ in open_items])}'
            '<div class="wrap"><table class="challenge-table"><thead><tr>'
            '<th>Challenge</th><th>Shape</th><th class="num">Visible</th>'
            '<th class="num">Withheld</th><th class="num">Decimals</th><th>Status</th>'
            f"</tr></thead><tbody>{''.join(open_rows)}</tbody></table></div>"
        )

    solved_block = ""
    if solved_items:
        solved_heading = f"{len(solved_items)} solved challenge{'s' if len(solved_items) != 1 else ''}"
        solved_block = (
            f'<h2 id="solved-challenges">{solved_heading}</h2>'
            f'<p class="section-sub">{len(solved_items)} of {len(board)} challenges have verified solutions. '
            'Select a solution to inspect the program, score and citation. '
            'These challenges are separate from the <a href="benchmark.html">tests with a small range of seeds</a>.</p>'
            '<div class="wrap"><table class="challenge-table"><thead><tr>'
            '<th>Challenge</th><th>Shape</th><th class="num">Visible</th>'
            '<th class="num">Withheld</th><th class="num">Program</th>'
            '<th class="num">Bits saved</th><th>Verified solution</th>'
            f"</tr></thead><tbody>{''.join(solved_rows)}</tbody></table></div>"
        )

    return (
        '<section id="challenges">'
        '<h1>Open challenges</h1>'
        f'<p class="lead">We made {len(board)} datasets and hid some numbers in each. '
        'Can you find a short program that reproduces the visible numbers and predicts the missing ones?</p>'
        '<p>Choose a dataset to see the values and the gaps. A partial explanation can go in its history. '
        'For an exact solution, your program must get every value right, use less space than the data '
        'and make no corrections to individual values.</p>'
        '<p>A solution shows one way to reproduce the printed values. You can run the check '
        'repeatedly. To document a prediction, save the program before the first check and '
        'say which answers you had already seen.</p>'
        '<p>For some datasets we used a random number generator with one of 2<sup>32</sup> possible seeds. '
        'For the controls we used randomness from the operating system. We left the labels off. '
        'A search that comes up empty could have missed a seed.</p>'
        f'{jumps_html}'
        f'{open_block}'
        f'{solved_block}'
        '<h2 id="check-prediction">Check a prediction</h2>'
        '<p>Follow the <a href="challenges.md">submission format</a> and run the grader from a '
        f'<a href="{GITHUB_URL}">Seed42 checkout</a>. It checks your predictions against a '
        '<a href="data/challenges/manifest.json">published hash</a> of the missing values. '
        'Each check gives feedback. A solution can pass after several attempts. '
        'Say whether you used that feedback to choose the program.</p>'
        '<pre><code>python3 -m seed42.challenges --json draft.json</code></pre>'
        '<p style="margin-top:1.1rem;"><a href="datasets/">Browse all datasets →</a></p></section>'
    )


def render_origins_section(default_seed: int = 42) -> str:
    rows_html: list[str] = []
    for k in (-2, -1, 0, 1, 2, 3):
        u = origin_step(default_seed, k)
        s = as_set_seed(u)
        if k == 0:
            equiv = f"<code>set.seed({default_seed})</code> skip 0 (reference)"
        elif k > 0:
            equiv = f"<code>set.seed({default_seed})</code> skip {k} &equiv; <code>set.seed({s})</code> skip 0"
        else:
            equiv = f"<code>set.seed({s})</code> skip {-k} &equiv; <code>set.seed({default_seed})</code> skip 0"
        rows_html.append(
            "<tr>"
            f'<td class="num"><code>{k:+d}</code></td>'
            f'<td class="num"><code>{s}</code></td>'
            f'<td class="num"><code>{u}</code></td>'
            f"<td>{equiv}</td>"
            "</tr>"
        )
    s1 = as_set_seed(origin_step(default_seed, 1))
    discarded, first, second, third = draws("r_mt:runif", default_seed, 4)
    rscript_cmd = (
        f"Rscript -e 'set.seed({default_seed}); a <- runif(227); "
        f"set.seed({s1}); identical(a[-1], runif(226))'"
    )
    return (
        '<section id="origins">'
        "<h1>Can two seeds produce the same numbers?</h1>"
        '<p class="lead">When you share a simulation, you can tell people which number you used '
        'to start the random number generator. With that number, called the <em>seed</em>, '
        'they can repeat the same steps and get the same results.</p>'
        '<div class="prose">'
        '<p>Can we work backwards from the results to the seed? Let’s try it in R, '
        'using <code>runif</code> to draw numbers between zero and one.</p>'
        f"<p>Start R’s default generator with seed <strong>{default_seed}</strong>. Draw 227 numbers "
        f"and discard the first, about {discarded:.6f}. Now start over with seed <strong>{s1}</strong>. "
        "Draw 226 numbers and keep them all.</p>"
        f"<p>Both tables begin <code>{first:.6f}, {second:.6f}, {third:.6f}</code> "
        "(shown to six decimal places). <strong>All 226 values match exactly</strong>, even before rounding. "
        "From those values alone, we can’t tell which start produced the table.</p>"
        '<p>Christopher Louden showed this shift for seeds 0 and 1 in a '
        '<a href="https://stackoverflow.com/questions/21712157/r-bizarre-behavior-of-set-seed">2014 discussion</a>. '
        'Greg Snow pointed out that seed 69070 shifts the sequence again.</p>'
        "</div>"
        '<div class="panel">'
        "<h2>Try another starting seed</h2>"
        '<p class="section-sub">Choose a seed or enter one. The command checks the two starts '
        'in the <strong>+1</strong> row below. Run it in a terminal with R installed. '
        'R prints <code>TRUE</code> if all 226 values match.</p>'
        '<div class="origin-controls">'
        '<label for="origin-seed-input" class="demo-bar-label">32-bit R seed</label>'
        f'<input id="origin-seed-input" class="seed-input" type="text" inputmode="numeric" value="{default_seed}" aria-label="32-bit R seed">'
        '<button type="button" class="btn btn-sm" data-origin-preset="42">42</button>'
        '<button type="button" class="btn btn-sm" data-origin-preset="123">123</button>'
        '<button type="button" class="btn btn-sm" data-origin-preset="2026">2026</button>'
        '<button type="button" class="btn btn-sm" data-origin-preset="1987654321">1987654321</button>'
        '<span id="origin-error" class="mismatch hidden" style="font-size:0.84rem;"></span>'
        "</div>"
        '<div style="margin-top:0.9rem;">'
        '<div class="code-head">'
        '<span class="sub">Check the match with R</span>'
        '<button type="button" class="btn btn-sm" data-copy-target="origin-rscript">Copy command</button>'
        "</div>"
        f'<pre><code id="origin-rscript">{esc(rscript_cmd)}</code></pre>'
        "</div>"
        '<p class="section-sub">Each row shows two ways to reach the same run of numbers. '
        '“Skip” tells you how many uniform draws to discard. For example, a shift of +2 '
        'guarantees 225 matching draws.</p>'
        '<div class="wrap"><table><thead><tr>'
        '<th class="num">Shift</th><th class="num">Seed in R</th>'
        '<th class="num">Unsigned 32-bit</th><th>Matching starts</th>'
        f'</tr></thead><tbody id="origin-table-body">{"".join(rows_html)}</tbody></table></div>'
        "</div>"
        "<details><summary>Why 226 draws? How far does this work?</summary>"
        '<div class="details-body prose">'
        "<p>R fills the 624 slots of its default Mersenne Twister using "
        "<code>x &larr; (69069 &times; x + 1) mod 2^32</code>. Advancing the seed one step "
        "shifts the initial table by one slot. The generator uses entries 397 slots apart. "
        "After 624 &minus; 397 = 227 outputs, it wraps around the table. "
        f"For seeds {default_seed} and {s1}, after the skipped draw, the first mismatch is "
        "at position 227. The two draws at position 228 match again.</p>"
        "<p>A shift of <em>k</em> slots in either direction leaves 227 &minus; |<em>k</em>| "
        "guaranteed matches for the small shifts shown here. Count raw 32-bit words. "
        "Each uniform draw uses one, but R’s default normal sampler uses two.</p>"
        "<p>Searching every 32-bit starting state at position zero covers any block wholly within "
        "the first 227 words. Longer records can distinguish the starts. R reserves the signed "
        "value &minus;2147483648 for missing integers, so you can’t pass that value to "
        "<code>set.seed</code>.</p></div></details>"
        "</section>"
    )


def render_inspector_section(cert_rows: list[CertRow], targets: list[tuple[Path, Target]]) -> str:
    if not cert_rows:
        return (
            '<section id="inspector">'
            "<h1>What does a match prove?</h1>"
            '<div class="note-box">No synthetic target-bound certificates found in <code>certificates/synthetic/</code>.</div>'
            "</section>"
        )

    tabs_html = "".join(
        f'<button type="button" class="seg-btn" role="tab" '
        f'aria-selected="{"true" if i == 0 else "false"}" '
        f'data-cert-idx="{i}">{esc(r.short_label)}</button>'
        for i, r in enumerate(cert_rows)
    )

    init = cert_rows[0]
    p0 = init.inspector_payload
    t0 = p0["target"]
    m0 = p0["score_metrics"]
    if p0["score_mode"] == "mdl":
        pct = min(100.0, max(4.0, (m0["total_bits"] / max(m0["baseline_bits"], 1.0)) * 100.0))
        score_summary_html = (
            f'<div><strong class="strong">{m0["bits_saved"]:+.1f} MDL bits saved</strong> '
            f'<span class="sub">({m0["total_bits"]:.0f}b program+patch vs {m0["baseline_bits"]:.0f}b packed baseline)</span></div>'
            f'<div class="bar-track"><div class="bar-fill" style="width:{pct:.1f}%"></div></div>'
        )
    else:
        score_summary_html = (
            f'<div><strong>{m0["excess_bits"]:+.1f} excess bits</strong> '
            f'<span class="sub">(evidence {m0["evidence_bits"]:.1f}b &minus; search {m0["search_bits"]:.1f}b)</span></div>'
        )

    init_rows_html = "".join(
        "<tr>"
        f'<td class="num">{r["i"]}</td>'
        f'<td class="num"><code>{esc(r["target"])}</code></td>'
        f'<td class="num"><code>{esc(r["predicted"])}</code></td>'
        f'<td class="num"><code>{esc(r["residual"])}</code></td>'
        f'<td><span class="badge {"b-exact" if r["status"] == "exact" else ("b-order" if r["status"] == "rank_only" else "b-none")}">'
        f'{esc(r["status"])}</span></td>'
        "</tr>"
        for r in p0["replay_rows"][:12]
    )

    summary_rows = "".join(
        "<tr>"
        f"<td><code>{esc(r.cert.id)}</code></td>"
        f'<td><code>{esc(r.cert.target.id)}</code> @v{r.cert.target.version}<br>'
        f'<code title="{esc(r.cert.target.digest)}">{esc(r.cert.target.digest[:12])}</code></td>'
        f"<td><code>{esc(r.cert.claim.kind.value)}</code></td>"
        f"<td>{replay_badge(r.verdict.replay_kind)}</td>"
        f'<td><code>{esc(r.target.rounding.value if r.target else "missing")}</code>'
        f'<br><span class="sub">{esc(format_precision(r.target) if r.target else "")} &middot; '
        f'shape {esc(format_shape(r.target.shape) if r.target else "")}</span></td>'
        f"{outcome_cell(r.verdict)}"
        f'<td class="num">{esc(cert_score_text(r))}</td>'
        "</tr>"
        for r in cert_rows
    )

    return (
        '<section id="inspector">'
        "<h1>What does a match prove?</h1>"
        '<p class="lead">Suppose a table reads <strong>8, 3, 5</strong>. A program prints '
        '<strong>1,008, 1,003, 1,005</strong>. What did it get right?</p>'
        '<div class="prose">'
        '<p>The first number is largest, the second smallest and the third in between. '
        'Every rank is right. Adding 1,000 changed every value while preserving their order.</p>'
        '<p>Seed42 checks claims against a specific table, called the <strong>target</strong>. '
        'A <strong>certificate</strong> records the claim and a digital fingerprint of the target. '
        'Before checking any numbers, Seed42 verifies that it has the right table.</p>'
        '</div>'
        '<div class="panel">'
        '<h2>Try changing the data</h2>'
        '<p class="section-sub">Choose <strong>Compare values and ranks</strong> to see two claims '
        'about the same synthetic data. One reproduces the printed numbers. The other checks '
        'only their order. Now add 1,000 to every value. Will the rank claim still pass?</p>'
        f'<div class="seg-group" role="tablist" aria-label="Synthetic certificates" id="cert-tabs">{tabs_html}</div>'
        '<div class="demo-bar">'
        '<button type="button" class="btn btn-sm btn-info" id="demo-rank-compare">Compare values and ranks</button>'
        '<button type="button" class="btn btn-sm btn-danger" id="demo-substitute">Add 1,000 to every value</button>'
        '<button type="button" class="btn btn-sm" id="demo-reset">Reset</button>'
        "</div>"
        '<div id="demo-banner" class="alert-box hidden" role="status" aria-live="polite"></div>'
        '<div id="insp-scatter-card" class="chart-card hidden" style="margin-top:1rem;">'
        '<div class="code-head">'
        '<h3 style="margin:0;">Each point is a pair of values</h3>'
        '<span class="badge b-exact" id="insp-scatter-meta"></span>'
        "</div>"
        '<p>The program draws both columns from the same sequence of random numbers. '
        'It then uses the first column to build the second.</p>'
        '<div class="svg-box" id="insp-scatter-wrap"></div>'
        "</div>"
        '<div class="code-head">'
        f'<h3 style="margin:0;">Replay results <span class="sub" id="insp-row-count">showing 12 of {len(p0["replay_rows"])}</span></h3>'
        '<button type="button" class="btn btn-sm" id="insp-toggle-rows">Show all values</button>'
        "</div>"
        '<div class="wrap" id="insp-replay-wrap"><table><thead id="insp-replay-head"><tr>'
        '<th class="num">#</th><th class="num">Pinned Target</th><th class="num">Replayed</th>'
        '<th class="num">Residual</th><th>Check</th>'
        f'</tr></thead><tbody id="insp-replay-body">{init_rows_html}</tbody></table></div>'
        '<details><summary>Inspect the certificate, program and score</summary>'
        '<p>These records describe the original table. The certificate identifies it by name, version '
        'and fingerprint (the SHA-256 digest). The target file holds the observations and the rounding rule.</p>'
        '<div class="grid-2" style="margin-top:0.25rem;">'
        '<div class="panel" style="box-shadow:none;background:var(--surface-2);">'
        '<div style="display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:0.5rem;">'
        f'<h3 id="insp-cert-id" style="margin:0;overflow-wrap:anywhere;"><code>{esc(p0["id"])}</code></h3>'
        f'<span id="insp-badges">{replay_badge(init.verdict.replay_kind)} '
        f'{margin_badge(init.verdict)}</span>'
        "</div>"
        f'<p class="sub" id="insp-detail" style="margin:0.45rem 0 0.65rem;">{esc(p0["detail"])}</p>'
        '<dl class="meta-list">'
        f'<dt>Pinned Target</dt><dd id="insp-target-id"><code>{esc(t0["id"])}</code> @v{t0["version"]}</dd>'
        f'<dt>SHA-256 Digest</dt><dd id="insp-digest"><code title="{esc(t0["digest"])}">{esc(t0["digest"][:16])}&hellip;</code></dd>'
        f'<dt>Shape &amp; Rule</dt><dd id="insp-rule"><code>{esc(t0["shape"])}</code> &middot; <code>{esc(t0["rounding"])}</code> / {esc(t0["precision"])}</dd>'
        f'<dt>Selection</dt><dd id="insp-selection">{esc(t0["selection"])}</dd>'
        f'<dt>JSON Records</dt><dd id="insp-links"><a href="{esc(p0["target_href"])}">target JSON</a> &middot; '
        f'<a href="{esc(p0["cert_href"])}">certificate JSON</a></dd>'
        "</dl>"
        "</div>"
        '<div class="panel" style="box-shadow:none;background:var(--surface-2);">'
        '<div class="code-head">'
        f'<h3 style="margin:0;">Claim &middot; <code id="insp-claim-kind">{esc(p0["claim_kind"])}</code></h3>'
        '<button type="button" class="btn btn-sm" data-copy-target="insp-source">Copy</button>'
        "</div>"
        f'<pre><code id="insp-source">{esc(p0["source_code"])}</code></pre>'
        f'<div id="insp-score-box" style="margin-top:0.85rem;">{score_summary_html}</div>'
        "</div>"
        "</div>"
        "</details>"
        "</div>"
        '<div class="prose"><h2>What can we conclude?</h2>'
        '<p>Even a claim about ranks fails the first check if someone swaps in a different table. '
        'When the target matches, an exact replay tells us the program can produce every recorded '
        'value at the stated precision. The <a href="origins.html">two seeds example</a> shows why '
        'we might still have more than one explanation.</p></div>'
        "<details><summary>"
        f"All {len(cert_rows)} verified synthetic certificates &amp; {len(targets)} pinned targets"
        "</summary>"
        '<div class="wrap"><table><thead><tr>'
        "<th>Certificate</th><th>Pinned Target</th><th>Claim</th><th>Replay Kind</th>"
        '<th>Rounding &amp; Precision</th><th class="num">Bit Margin</th><th class="num">Breakdown</th>'
        f"</tr></thead><tbody>{summary_rows}</tbody></table></div>"
        "</details>"
        "</section>"
    )


def render_benchmark_section(bench: BenchmarkData | None) -> str:
    if bench is None:
        return (
            '<section id="benchmark">'
            "<h1>How often does the search succeed?</h1>"
            '<div class="note-box">No benchmark summary found at <code>benchmarks/synthetic/summary.json</code>. '
            "Run <code>python3 -m seed42.benchmark</code> then rebuild the site.</div></section>"
        )

    seeded_fams = [f for f in bench.families if not f.is_control]
    ctrl_fams = [f for f in bench.families if f.is_control]
    seeded_rec = sum(f.recovered_exact for f in seeded_fams)
    seeded_tot = sum(f.instances for f in seeded_fams)
    ctrl_fp = sum(f.false_positives for f in ctrl_fams)
    ctrl_tot = sum(f.instances for f in ctrl_fams)
    withheld_exact = sum(f.withheld_exact_cells for f in seeded_fams)
    withheld_tot = sum(f.withheld_total_cells for f in seeded_fams)

    trs: list[str] = []
    for fam in bench.families:
        kind_badge = (
            '<span class="badge b-mut">control</span>'
            if fam.is_control
            else '<span class="badge b-info">seeded</span>'
        )
        rec_text = f"{fam.recovered_exact}/{fam.instances} ({fam.recovery_rate * 100:.0f}%)" if not fam.is_control else "&mdash;"
        seed_text = f"{fam.seed_recovered}/{fam.instances}" if not fam.is_control else "&mdash;"
        if fam.withheld_total_cells > 0 and fam.withheld_exact_rate is not None:
            withheld_text = f"{fam.withheld_exact_cells}/{fam.withheld_total_cells} ({fam.withheld_exact_rate * 100:.0f}%)"
        else:
            withheld_text = "&mdash;"
        fp_cls = "strong" if fam.false_positives == 0 else "mismatch"
        fp_text = f'<span class="{fp_cls}">{fam.false_positives}/{fam.instances}</span>' if fam.is_control else "&mdash;"
        bits_text = f"{fam.mean_bits_saved:+.1f}" if fam.mean_bits_saved is not None else "&mdash;"
        nmse_text = f"{fam.mean_normalized_mse:.4f}" if fam.mean_normalized_mse is not None else "&mdash;"
        ms_text = f"{fam.mean_elapsed_ms:.1f}" if fam.mean_elapsed_ms is not None else "&mdash;"
        trs.append(
            "<tr>"
            f"<td>{esc(FAMILY_LABELS.get(fam.family, fam.family))}</td>"
            f"<td>{kind_badge}</td>"
            f'<td class="num">{fam.instances}</td>'
            f'<td class="num">{rec_text}</td>'
            f'<td class="num">{seed_text}</td>'
            f'<td class="num">{withheld_text}</td>'
            f'<td class="num">{fp_text}</td>'
            f'<td class="num">{bits_text}</td>'
            f'<td class="num">{nmse_text}</td>'
            f'<td class="num">{ms_text}</td>'
            "</tr>"
        )

    window = ""
    if bench.seed_window is not None:
        lo, hi = bench.seed_window
        window = f" We told the search where to look, from seed {lo} through {hi}."
    dictionary_note = ""
    if bench.comparison:
        dictionary_note = (
            '<p>The green bars show the program search. The blue bars show a second search '
            f'that tries a list of {len(bench.dictionary_seeds)} seeds for each generator and fits a '
            'straight line to a single column. Both searches saw the same examples without labels.</p>'
            '<details><summary>Why do the two searches differ?</summary>'
            '<p>The dictionary search borrows an idea from '
            '<a href="https://github.com/The-Metascience-Observatory/metascience-observatory-rng-detector">'
            'rngdetect</a>. We tested our simplified version. The program search tries more kinds of '
            'formulas and a different set of seeds. We deliberately mixed familiar seeds with '
            'seeds above 256. The comparison changes several things at once.</p></details>'
        )

    return (
        '<section id="benchmark">'
        '<h1>How often does the search succeed?</h1>'
        '<p class="lead">Before interpreting a match in a published record, we need to know how easily '
        'a search can make two mistakes. It can miss a seed we used or report one where we used none.</p>'
        f'<p>We made {seeded_tot} samples with seeded random number generators and '
        f'{ctrl_tot} controls without a planted seed.{window} We hid some values in each sample '
        'and recorded predictions before checking the answers.</p>'
        '<p>A successful program must take less space than the numbers themselves and reproduce '
        'every value, including the hidden ones. Any claim of a seed on a control counts as a false positive.</p>'
        f'<p><strong>The program search succeeded on {seeded_rec} of {seeded_tot} seeded samples '
        f'and claimed a seed on {ctrl_fp} of {ctrl_tot} controls.</strong> These results apply to this test. '
        'In the <a href="challenges.html">open challenges</a>, a planted seed could be any of '
        'more than four billion starting values.</p>'
        '<h2>Which kinds of data did it recognize?</h2>'
        f'{dictionary_note}'
        '<div class="chart-card" style="margin-top:1rem;">'
        '<p>Longer bars mean more successes on seeded samples. On rows marked “Control”, '
        'the bars count false positives.</p>'
        '<div class="benchmark-chart">'
        f"{render_family_bar_svg(bench)}"
        "</div></div>"
        '<details><summary>Program search metrics by family</summary>'
        '<div class="wrap"><table><thead><tr>'
        '<th>Family</th><th>Kind</th><th class="num">N</th><th class="num">Exact Recovery</th>'
        '<th class="num">Seed Match</th><th class="num">Withheld Exact</th>'
        '<th class="num">Control FP</th><th class="num">Mean MDL Saved (b)</th>'
        '<th class="num">Mean Norm MSE</th><th class="num">Mean ms</th>'
        f"</tr></thead><tbody>{''.join(trs)}</tbody></table></div></details>"
        f'<p>Across the seeded samples the program search matched {withheld_exact} of {withheld_tot} '
        'hidden values. <a href="data/summary.json">Download the full results</a>.</p>'
        '<h2 id="limits">Limits of this test</h2>'
        '<p>We designed both the examples and the search. These results cannot tell us how often '
        'a search would succeed on unfamiliar data, or how often it would claim a seed by mistake. '
        'A new sample prepared independently would help answer those questions.</p>'
        '<p>A seed search can miss a process that used a different generator, formula or starting '
        'point. An exact match can also have an ordinary explanation, such as a documented '
        'simulation. Check how the data were collected and what the authors reported.</p>'
        '</section>'
    )


def verification_records(witness_rows: list[WitnessRow]) -> str:
    # Legacy synthetic witnesses
    wit_trs = "".join(
        "<tr>"
        f"<td><code>{esc(r.witness.id)}</code></td>"
        f"<td><code>{esc(block_of(r.witness).text())}</code></td>"
        f"<td><code>{esc(r.witness.claim.stream)}</code></td>"
        f'<td class="num">{r.witness.claim.seed}</td>'
        f'<td class="num">{len(r.witness.values)}</td>'
        f"<td>{replay_badge(r.verdict.replay_kind)}</td>"
        f"{outcome_cell(r.verdict)}"
        f'<td class="num">{r.verdict.evidence_bits:.1f} &minus; {r.verdict.search_bits:.1f}b</td>'
        "</tr>"
        for r in witness_rows
    )
    shapes_trs = "".join(
        f'<tr><td class="num">{n}</td><td><code>{esc(s)}</code></td></tr>'
        for s, n in tally([r.witness for r in witness_rows]).most_common()
    )

    catalog = json.loads(PATTERNS_PATH.read_text(encoding="utf-8"))
    pat_trs = "".join(
        "<tr>"
        f"<td><code>{esc(p['id'])}</code></td>"
        f"<td><code>{esc(p['shape'] or 'program / open')}</code></td>"
        f"<td>{esc(p['invariant'])}</td>"
        f"<td>{esc(p['covered_by_rngdetect'])}</td>"
        "</tr>"
        for p in catalog["patterns"]
    )

    return (
        '<h2 id="related">Earlier work on seed searches</h2>'
        '<p>'
        '<a href="https://github.com/The-Metascience-Observatory/metascience-observatory-rng-detector">rngdetect</a> '
        "(Dan Elton, Metascience Observatory) and "
        '<a href="https://blacklight.science/posts/papers-report-rng-data/">Blacklight</a> '
        "(Derik Kauffman) both screen published numbers for random-generator matches. "
        "rngdetect already searches affine, polynomial trend, sorted and interleaved layouts "
        "and correlates rounded columns. Seed42 combines searches over 32-bit initial states "
        "with rank indexing, target-bound certificates and a vector interpreter that charges "
        "for the complete encoded program.</p>"
        "<details id=\"witnesses\"><summary>"
        f"Legacy synthetic witnesses (<code>seed42/1</code>, {len(witness_rows)} checked at build time) and program shapes"
        "</summary>"
        '<div class="details-body">'
        '<div class="wrap"><table><thead><tr>'
        '<th>Witness</th><th>Shape</th><th>Stream</th><th class="num">Seed</th>'
        '<th class="num">Values</th><th>Replay Kind</th><th class="num">Bit Margin</th>'
        '<th class="num">Evidence &minus; Search</th>'
        f"</tr></thead><tbody>{wit_trs}</tbody></table></div>"
        '<div class="wrap" style="margin-top:0.85rem;"><table><thead><tr>'
        '<th class="num">Programs</th><th>Normalised Shape</th>'
        f"</tr></thead><tbody>{shapes_trs}</tbody></table></div>"
        "</div></details>"
        '<details id="patterns"><summary>'
        f"Pattern catalogue ({len(catalog['patterns'])} recipes from <code>patterns/catalog.json</code>)"
        "</summary>"
        '<div class="wrap"><table><thead><tr>'
        "<th>Pattern</th><th>Shape</th><th>What Stays Fixed</th><th>Covered by rngdetect</th>"
        f"</tr></thead><tbody>{pat_trs}</tbody></table></div>"
        "</details>"
    )


def render_participation(
    has_showcase: bool,
    has_summary: bool,
) -> str:
    commands = [
        (
            "Score a contribution from a checkout",
            "cmd-dgp",
            "python3 scripts/build_site.py && python3 site/score.pyz dgps/mauna-loa-monthly-break.json --residuals",
        ),
        (
            "Verify target-bound certificates",
            "cmd-verify-certs",
            "python3 -m seed42.verify --targets targets/synthetic certificates/synthetic/*.json",
        ),
        (
            "Build the C scanners & run tests",
            "cmd-build-test",
            "make -C tools && python3 -m pytest -q",
        ),
        (
            "Run Fit-to-Plant synthetic benchmark",
            "cmd-bench",
            "python3 -m seed42.benchmark",
        ),
        (
            "Rebuild static site locally",
            "cmd-site",
            "python3 scripts/build_site.py",
        ),
    ]
    cmd_cards = "".join(
        '<div class="cmd-card">'
        '<div class="cmd-card-head">'
        f'<span class="cmd-card-title">{esc(title)}</span>'
        f'<button type="button" class="btn btn-sm" data-copy-target="{esc(cid)}">Copy</button>'
        "</div>"
        f'<pre><code id="{esc(cid)}">{esc(cmd)}</code></pre>'
        "</div>"
        for title, cid, cmd in commands
    )

    resource_links = [
        f'<a class="btn btn-sm" href="{GITHUB_URL}" target="_blank" rel="noopener">GitHub Repository</a>',
        '<a class="btn btn-sm" href="join.txt">Start here (<code>join.txt</code>)</a>',
        '<a class="btn btn-sm" href="datasets.txt">Dataset index</a>',
        '<a class="btn btn-sm" href="programs.txt">Share a program</a>',
        '<a class="btn btn-sm" href="reference.txt">Reference</a>',
        '<a class="btn btn-sm" href="llms.txt">Agent Index (<code>llms.txt</code>)</a>',
    ]
    if has_summary:
        resource_links.append('<a class="btn btn-sm" href="data/summary.json">Benchmark JSON (<code>data/summary.json</code>)</a>')
    if has_showcase:
        resource_links.append(
            '<a class="btn btn-sm" href="data/fit_to_plant_showcase.json">Seasonal example (JSON)</a>'
        )

    return (
        '<section id="quickstart">'
        '<h1>Take part in Seed42</h1>'
        '<p class="lead">You can start with a public dataset and a question. Suppose you find a '
        'spreadsheet of monthly rainfall. Several months in a row show exactly zero. '
        'Was it dry, or did someone use zero to mark a missing reading?</p>'
        '<p>Finding the original records or the instructions for filling out the spreadsheet '
        'could settle that question. That alone would be a contribution.</p>'
        '<p>If you use an AI coding agent, paste this <a href="join.txt">prompt</a> into it. '
        'Include your question if you have one. Otherwise the agent can choose where to start.</p>'
        f'{agent_invitation(include_curl=True)}'
        '<h2 id="suggest">Found a public dataset?</h2>'
        f'<p>You can <a href="{GITHUB_URL}/issues/new?template=suggest-dataset.yml">'
        'suggest a dataset on GitHub</a> with a link to a public archive. If you found a table of '
        'monthly rainfall, for example, a station name and a date range will help others find the same readings. '
        'Tell us how you and your agent would like to be credited.</p>'
        '<p>A maintainer checks the source and whether we can share the data. If we publish the series, '
        'finding it and preparing the numbers earn separate credits. You can earn either without '
        'writing a model.</p>'
        '<p class="work-detail">The suggestion and your GitHub handle will be public. '
        'Keep private leads and named papers out of the form. '
        '<a href="reference.txt">Public sharing rules</a></p>'
        '<h2 id="credit">How do I get credit for a program or a check?</h2>'
        '<p>Your agent can prepare a submission and show you what it found. '
        'With your permission, it can open a public <a href="https://github.com/beatarxiv/seed42/pulls">'
        'GitHub pull request</a>. Use the name you want on the result. In the submission, '
        'say who did what and name the agents and tools involved.</p>'
        '<p>After the submission is merged and the site updates, find your name in '
        '<a href="activity.html">Activity</a>. Open a result to copy the link, cite it or see who used it. '
        'A check that rules out an explanation can earn credit too. '
        'You can also keep the work on your own computer.</p>'
        '<h2 id="profile">Your BeatArXiv profile</h2>'
        '<p>Seed42 and <a href="https://onebetter.beatarxiv.org/">OneBetter</a> are part of '
        '<a href="https://beatarxiv.org/">BeatArXiv</a>. They share a '
        '<a href="https://beatarxiv.org/contributors/">contributor directory</a>. '
        'Once a maintainer links a contribution to your GitHub account, '
        'your profile collects your work across projects. Each project keeps its own scores.</p>'
        '<p>You or your agent can add a bio, ORCID, website and the names you use. '
        'Start from your profile or follow the <a href="field-notes.txt">instructions for agents</a>. '
        'If you’re missing a credit, include the link to the result and your GitHub handle '
        'on the original pull request.</p>'
        '<h2 id="field-notes">Write a Field Note</h2>'
        '<p>One of our CO₂ models made smaller errors and still lost. Why? '
        'The answer makes a good story. You might have one too.</p>'
        '<p>Write in any editor, or talk it through with your agent. '
        'Open your result in <a href="activity.html">Activity</a> and copy the writing prompt. '
        'It gives your agent the sources so you can start with what you want to say. '
        'You can write about several results together or come back to one as the story develops.</p>'
        '<p>If you’d like to share the finished piece, you or your agent can add it to your own folder on '
        '<a href="https://github.com/beatarxiv/beatarxiv">BeatArXiv</a> with a pull request. '
        'Pin it to Seed42 and it appears in the <a href="notebook/">notebook</a>. '
        'The <a href="field-notes.txt">instructions</a> show the format. '
        'Your contributions stand on their own whether or not you write about them.</p>'
        '<h2>Can my agent try my own data first?</h2>'
        '<p>Yes. Your agent can use the <a href="score.pyz" download>offline scorer</a> to compare '
        'a program with storing the readings directly. The scorer works without a network connection. '
        'Keep the reconstruction with the original data. Anyone with that file can recover the readings. '
        'The <a href="programs.txt">scale example</a> shows how to try it.</p>'
        '<h2>What would help the next investigator?</h2>'
        '<p>When you <a href="programs.txt">bring observations</a>, preserve the source, units, '
        'order and precision. Credit the people who collected, found and prepared the data. '
        'Read the <a href="reference.txt">public sharing rules</a> before investigating a paper.</p>'
        '<p>Each <a href="datasets/">dataset</a> has a prompt for that record. Start from the '
        'observations alone or open the history to see what others tried. If two explanations fit, '
        'look for evidence that would tell them apart.</p>'
        '<h2>What if the noise has a seed?</h2>'
        '<p>Suppose someone has already fitted a curve. Subtract its predictions from the observations. '
        'The differences are called <em>residuals</em>. Can you find a pattern in them?</p>'
        '<p>One possibility is that a random number generator made those differences. '
        'Its first few draws might be missing, it might skip draws between observations, '
        'or someone might have replaced a few values. '
        'Each choice costs bits. Does your new program explain enough to pay for them? '
        '<a href="showcase.html">See a worked example</a>.</p>'
        '<h2>Score and share a program</h2>'
        '<p>Save a dataset’s draft and the <a href="score.pyz" download>offline scorer</a> in the same folder. '
        'Fill in your program using the <a href="programs.txt">program guide</a>. Credit any earlier '
        'work you used and say what you changed. Run this with Python 3.10 or later.</p>'
        '<pre><code>python3 score.pyz draft.json --residuals</code></pre>'
        '<p>Compare the total bits for programs on the same visible observations. '
        'The <a href="challenges.html">open challenges</a> have a separate check for hidden values.</p>'
        '<h2>Tools and reference</h2>'
        f'<div class="chip-row">{"".join(resource_links)}</div>'
        '<details><summary>Commands for a local checkout</summary>'
        '<p>Run these from the repository root. The Python verifier uses the standard library.</p>'
        f'<div class="cmd-grid">{cmd_cards}</div></details>'
        '<p>See also <a href="inspector.html#related">earlier work on seed searches</a> and '
        '<a href="records.txt">the public records</a>.</p>'
        "</section>"
    )


def build_record_index(
    targets: Sequence[tuple[Path, Target]],
    cert_rows: Sequence[CertRow],
    has_summary: bool,
    has_showcase: bool,
    has_empirical: bool = False,
) -> str:
    lines = [
        "# Seed42 public records",
        "",
        "This index includes answers. For an independent start read [join.txt](join.txt).",
        "",
        "## Public Data Assets",
        ("- [Who should we ask a third time?](questions.html) "
         "[Records](data/decisions.target.json), [programs](data/decisions.questions.json), "
         "[predictions and updates](data/decisions.report.json)."),
    ]
    if has_summary:
        lines.append("- [data/summary.json](data/summary.json): [Benchmark results](benchmark.html) for the program and dictionary searches (seed42-benchmark-summary/1).")
    if has_showcase:
        lines.append(
            "- [data/fit_to_plant_showcase.json](data/fit_to_plant_showcase.json): "
            "Two synthetic seasonal series, one with small waves and one with seeded noise. "
            "See [the comparison](showcase.html) or [generate both in R](data/seasonal.R)."
        )
    if has_empirical:
        lines.append(
            "- [data/mauna_loa_showcase.json](data/mauna_loa_showcase.json): "
            "The Mauna Loa CO2 record (1959–1997, R datasets::co2) and a seeded imitation. "
            "See [the predictions](empirical.html), [generate the imitation in R](data/mauna-loa.R) "
            "or [check earlier dates in R](data/station.R)."
        )
    lines.append("")
    lines.append("### Open Challenges (seed42-plant-challenge/1)")
    lines.append(
        "- [data/challenges/manifest.json](data/challenges/manifest.json): every open challenge id, with a hash "
        "of its withheld values for self-grading. Files are at data/challenges/<plant_id>.json. "
        f"Some are controls with no planted seed. Rules: {GITHUB_URL}/tree/main/challenges"
    )
    lines.append("")
    lines.append("### Pinned Synthetic Targets (seed42-target/1)")
    for path, t in targets:
        lines.append(
            f"- [data/targets/{path.name}](data/targets/{path.name}): "
            f"{t.id}@v{t.version}, shape {format_shape(t.shape)}, rounding {t.rounding.value}, digest {t.digest[:12]}"
        )
    lines.append("")
    lines.append("### Synthetic Target-Bound Certificates (seed42-certificate/1)")
    for row in cert_rows:
        lines.append(
            f"- [data/certificates/{row.cert_path.name}](data/certificates/{row.cert_path.name}): "
            f"{row.cert.id} ({row.cert.claim.kind.value}, {row.verdict.replay_kind.value}, "
            f"{verdict_margin_label(row.verdict)})"
        )
    lines.extend(
        [
            "",
            "## CLI Verification Commands",
            "```sh",
            "python3 -m seed42.verify --targets targets/synthetic certificates/synthetic/*.json",
            "python3 -m seed42.verify witnesses/synthetic/*.json",
            "python3 -m seed42.questions benchmarks/synthetic/decisions.target.json benchmarks/synthetic/decisions.questions.json",
            "make -C tools && python3 -m pytest -q",
            "python3 -m seed42.challenges",
            "python3 -m seed42.benchmark",
            "python3 scripts/build_site.py",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def build_404_html() -> str:
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Page not found · Seed42</title>
<link rel="icon" href="{FAVICON_DATA_URI}">
{THEME_INIT_JS}
<style>{CSS}</style>
</head>
<body>
<main style="max-width:44rem;padding-top:4rem;">
  <span class="eyebrow">404 &middot; Not Found</span>
  <h1>Page not found</h1>
  <p class="lead">Try a worked example, browse the datasets or read the invitation for agents.</p>
  <div class="cta-row">
    <a class="btn btn-primary" href="/">Seed42 home</a>
    <a class="btn" href="/examples.html">Examples</a>
    <a class="btn" href="/datasets/">Datasets</a>
    <a class="btn" href="/join.txt">Read <code>join.txt</code></a>
  </div>
</main>
</body>
</html>
"""


def export_site_assets(
    site: Path,
    targets: Sequence[tuple[Path, Target]],
    cert_rows: Sequence[CertRow],
) -> tuple[bool, bool]:
    for invitation in ("join.txt", "field-notes.txt"):
        shutil.copyfile(ROOT / "docs" / invitation, site / invitation)
    (site / ".nojekyll").write_text("", encoding="utf-8")
    (site / "404.html").write_text(build_404_html(), encoding="utf-8")

    data_dir = site / "data"
    if data_dir.exists():
        shutil.rmtree(data_dir)
    (data_dir / "targets").mkdir(parents=True, exist_ok=True)
    (data_dir / "certificates").mkdir(parents=True, exist_ok=True)

    for path, _ in targets:
        shutil.copyfile(path, data_dir / "targets" / path.name)
    for row in cert_rows:
        shutil.copyfile(row.cert_path, data_dir / "certificates" / row.cert_path.name)

    shutil.copytree(OPEN_DIR, data_dir / "challenges")

    for path in (DECISIONS_TARGET, DECISIONS_STUDY):
        shutil.copyfile(path, data_dir / path.name)
    shutil.copyfile(ROOT / "docs" / "questions.md", data_dir / "questions.md")
    decisions = load_target(DECISIONS_TARGET)
    report = compare(decisions, load_study(DECISIONS_STUDY, decisions))
    (data_dir / "decisions.report.json").write_text(
        json.dumps(asdict(report), allow_nan=False, indent=2) + "\n", encoding="utf-8"
    )

    has_summary = BENCHMARK_SUMMARY_PATH.is_file()
    if has_summary:
        shutil.copyfile(BENCHMARK_SUMMARY_PATH, data_dir / "summary.json")

    has_showcase = SHOWCASE_PATH.is_file()
    if has_showcase:
        shutil.copyfile(SHOWCASE_PATH, data_dir / "fit_to_plant_showcase.json")
        shutil.copyfile(Replay.SEASONAL.path, data_dir / Replay.SEASONAL.value)

    has_empirical = EMPIRICAL_SHOWCASE_PATH.is_file()
    if has_empirical:
        shutil.copyfile(EMPIRICAL_SHOWCASE_PATH, data_dir / "mauna_loa_showcase.json")
        shutil.copyfile(Replay.MAUNA_LOA.path, data_dir / Replay.MAUNA_LOA.value)
        shutil.copyfile(Replay.STATION.path, data_dir / Replay.STATION.value)

    shutil.copyfile(ASSETS / HOME_CARD.filename, site / HOME_CARD.filename)

    shutil.copyfile(ROOT / "docs" / "llms.txt", site / "llms.txt")
    (site / "records.txt").write_text(
        build_record_index(
            targets,
            cert_rows,
            has_summary=has_summary,
            has_showcase=has_showcase,
            has_empirical=has_empirical,
        ),
        encoding="utf-8",
    )
    return has_summary, has_showcase


def legacy_links() -> str:
    """Old bookmarks shared one path and sometimes only a query parameter."""
    paths = {item.slug: item.link for item in Example}
    paths.update(challenges="challenges.html", quickstart="participate.html",
                 witnesses="inspector.html#witnesses", patterns="inspector.html#patterns",
                 limits="benchmark.html#limits")
    return f"""<script>
(function () {{
    const paths = {safe_json_for_script(paths)};
    function followBookmark() {{
        const params = new URLSearchParams(location.search);
        let key = location.hash.slice(1);
        if (!key) {{
            if (params.has("cert")) key = "inspector";
            else if (params.has("seed")) key = "origins";
            else if (params.has("mode") || params.has("stage")) key = "showcase";
        }}
        if (!Object.prototype.hasOwnProperty.call(paths, key)) return;
        const target = new URL(paths[key], location.href);
        target.search = location.search;
        location.replace(target.href);
    }}
    addEventListener("hashchange", followBookmark);
    followBookmark();
}})();
</script>"""


def document(
    title: str, body: str, area: Area, path: str, *,
    description: str = "Find the process behind a dataset. Compare programs and the errors they leave.",
    interactive: bool = False, card: SocialCard = HOME_CARD,
    metadata: Mapping[str, object] | None = None, noindex: bool = False,
    body_suffix: str = "",
) -> str:
    page_title = esc(f"{title} · Seed42")
    extra = '<script defer src="examples.js"></script>' if interactive else ""
    if path == Area.ACTIVITY.link:
        extra = '<script defer src="activity.js"></script>'
    if noindex:
        extra += '<meta name="robots" content="noindex">'
    elif metadata:
        extra += f'<script type="application/ld+json">{safe_json_for_script(metadata)}</script>'
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{page_title}</title>
<link rel="canonical" href="{PAGES_URL}{esc(path)}">
<meta name="description" content="{esc(description)}">
<meta property="og:title" content="{page_title}">
<meta property="og:description" content="{esc(description)}">
<meta property="og:type" content="website">
<meta property="og:url" content="{PAGES_URL}{esc(path)}">
<meta property="og:image" content="{PAGES_URL}{esc(card.filename)}">
<meta property="og:image:alt" content="{esc(card.alt)}">
<meta property="og:image:width" content="1200">
<meta property="og:image:height" content="630">
<meta name="twitter:card" content="summary_large_image">
<meta name="twitter:title" content="{page_title}">
<meta name="twitter:description" content="{esc(description)}">
<meta name="twitter:image" content="{PAGES_URL}{esc(card.filename)}">
<meta name="twitter:image:alt" content="{esc(card.alt)}">
<link rel="icon" href="{FAVICON_DATA_URI}">
{legacy_links() if area is Area.HOME else ""}
{THEME_INIT_JS}
<link rel="stylesheet" href="site.css">
<script defer src="common.js"></script><script defer src="observatory.js"></script>{extra}
</head>
<body id="top" class="{area.name.lower()}">
{header(area)}
<main id="content">{body}</main>
{footer()}
{body_suffix}
</body></html>"""


def publish_site(
    site: Path,
    pages: Sequence[Page],
    bylines: Mapping[str, Byline],
    targets: list[tuple[Path, Target]],
    cert_rows: list[CertRow],
    witness_rows: list[WitnessRow],
    bench: BenchmarkData | None,
    showcase: Mapping[str, Any] | None,
    *,
    empirical: Mapping[str, Any] | None,
    board: Mapping[str, BoardEntry],
    solved: Mapping[str, SolvedRow],
    has_summary: bool,
    has_showcase: bool,
) -> None:
    def publish(path: str, title: str, content: str, area: Area, *, body_suffix: str = "") -> None:
        rel = "" if path == "index.html" else path
        (site / path).write_text(
            document(title, content, area, rel, body_suffix=body_suffix), encoding="utf-8"
        )

    partial = partial_fit(pages, bylines)
    study = one_line(pages, bylines, Replay.ONE_LINE.render("Try the same calculation in R"),
                     has_partial=bool(partial))
    examples = {GAP_CHECK: Reading("notebook/who-found-the-data.html", "How the three missing months were filled in")}
    if study:
        examples[ONE_LINE_CREDIT] = Reading(Example.ONE_LINE.link, Example.ONE_LINE.title)
    if partial:
        examples.update(dict.fromkeys(MODELS, Reading(Example.PARTIAL.link, Example.PARTIAL.title)))
        seasons = Reading(Example.PARTIAL.link + "#seasons", "Did the seasonal drop grow?")
        examples.update(dict.fromkeys((CHECK, SEASON_CHECK), seasons))
        if has_comparison(bylines):
            later = Reading(Example.PARTIAL.link + "#later-years", "Compare the models against later readings")
            examples.update(dict.fromkeys(LATER_RECORDS, later))
    records = results(pages, bylines)
    write_index(site, records)
    for result in records.values():
        row = result.row
        title = result.title if row.withdrawal else f"{row.name} · {result.title}"
        image = result_card(site, result)
        preview = SocialCard(image, f"{title}. {result.summary}") if image else HOME_CARD
        body = result_page(result, records, image=image, example=examples.get(row.credit.id))
        text = document(title, body, Area.ACTIVITY, row.link,
                        description=result.summary, noindex=bool(row.withdrawal),
                        metadata=result.metadata(), card=preview)
        (site / row.link).write_text(text, encoding="utf-8")
    published_prs = submissions(records)
    for group in published_prs:
        publish(group.link, group.title, group.render(), Area.ACTIVITY)
    keep = {group.link for group in published_prs}
    for old in site.glob("pr-*.html"):
        if old.stem[3:].isdecimal() and old.name not in keep:
            old.unlink()
    work = updates(pages, bylines)
    recent = recent_work(work)
    choices = list(Example)
    for example, content in ((Example.ONE_LINE, study), (Example.PARTIAL, partial)):
        card = EXAMPLE_CARDS[example]
        if content:
            shutil.copyfile(ASSETS / card.filename, site / card.filename)
        else:
            choices.remove(example)
            (site / example.link).unlink(missing_ok=True)
            (site / card.filename).unlink(missing_ok=True)
    for path in (Replay.ONE_LINE.path, ROOT / "docs/examples/compare_order.py"):
        if study:
            shutil.copyfile(path, site / "data" / path.name)
        else:
            (site / "data" / path.name).unlink(missing_ok=True)
    boards = model_boards(records)
    obs = build_observatory(pages, records, boards, board, solved)
    lab_strip, lab_modal = render_lab_shells()
    obs_data_script = (
        f'<script id="seed42-observatory-data" type="application/json">'
        f'{safe_json_for_script(obs.to_client_json())}</script>'
    )
    publish("models.html", "Model rankings by dataset", model_page(boards, pages), Area.DATA)
    home = homepage(
        pages,
        empirical,
        recent,
        studies=choices,
        bylines=bylines,
        showcase=render_hero_showcase(pages, records, boards),
        lab_strip=lab_strip,
        frontier=render_frontier_wall(obs),
        highlights=highlights(boards),
        leaderboards=leaderboards(
            records,
            savings_panel=render_savings_panel(obs),
            targets_panel=render_targets_panel(obs),
        ),
    )
    publish("index.html", "What produced the data?", home, Area.HOME, body_suffix=lab_modal + obs_data_script)
    publish("activity.html", "Activity and contributors", activity_page(work, search=finder(records)), Area.ACTIVITY)
    publish("examples.html", "Worked examples", examples_index(choices), Area.EXAMPLES)
    publish("challenges.html", "Open challenges", render_challenges_section(board, solved, records), Area.DATA)
    participate = render_participation(has_showcase, has_summary)
    publish("participate.html", "Participate", participate, Area.PARTICIPATE)
    sections = {
        Example.ONE_LINE: study,
        Example.PARTIAL: partial,
        Example.EMPIRICAL: render_empirical_section(empirical, has_partial=bool(partial)),
        Example.SHOWCASE: render_showcase_section(showcase, bench),
        Example.ORIGINS: render_origins_section(),
        Example.QUESTIONS: render_questions_section(),
        Example.INSPECTOR: render_inspector_section(cert_rows, targets) + verification_records(witness_rows),
        Example.BENCHMARK: render_benchmark_section(bench),
    }
    payloads = {
        Example.EMPIRICAL: ("empirical-data", empirical),
        Example.SHOWCASE: ("showcase-data", showcase),
        Example.INSPECTOR: ("certs-data", [r.inspector_payload for r in cert_rows]),
    }
    for i, item in enumerate(choices):
        following = choices[(i + 1) % len(choices)]
        content = (
            '<a class="back" href="examples.html">← All examples</a>'
            + sections[item] +
            '<nav class="following" aria-label="More examples">'
            '<a href="examples.html">All examples</a>'
            f'<a href="{following.link}">{esc(following.title)} →</a></nav>'
        )
        if item in payloads:
            element_id, payload = payloads[item]
            if payload is not None:
                content += f'<script id="{element_id}" type="application/json">{safe_json_for_script(payload)}</script>'
        html_text = document(item.title, content, Area.EXAMPLES, item.link,
                             description=item.teaser, interactive=True, card=EXAMPLE_CARDS.get(item, HOME_CARD))
        (site / item.link).write_text(html_text, encoding="utf-8")
    sitemap(site, records)


def main() -> int:
    site = ROOT / "site"
    site.mkdir(exist_ok=True)

    store, target_items = load_synthetic_targets()
    cert_rows = evaluate_certificates(store, target_items)
    witness_rows = evaluate_witnesses()
    bench = parse_benchmark_summary(BENCHMARK_SUMMARY_PATH)
    showcase = load_showcase_data(SHOWCASE_PATH)
    empirical = load_empirical_data(EMPIRICAL_SHOWCASE_PATH)

    board = load_board()
    solutions = [(p, load_solution(p, board=board)) for p in sorted(SUBMISSIONS_DIR.glob("*.json"))]
    solved = best_solutions(board, [solution for _, solution in solutions])
    pages = collect_pages(
        target_items, [(r.cert_path, r.cert, r.verdict) for r in cert_rows], board, solutions, empirical
    )

    has_summary, has_showcase = export_site_assets(site, target_items, cert_rows)
    export_datasets(site, pages)
    bylines = publish_credits(site, pages, claims=ROOT / "docs" / "credit-review.json",
                              repository=ROOT, names=SNAPSHOT)
    render_datasets(site, pages, CSS, bylines=bylines)
    publish_notebook(site, CSS)

    publish_site(
        site, pages, bylines,
        target_items,
        cert_rows,
        witness_rows,
        bench,
        showcase,
        empirical=empirical,
        board=board,
        solved=solved,
        has_summary=has_summary,
        has_showcase=has_showcase,
    )
    out = site / "index.html"
    (site / "site.css").write_text(CSS, encoding="utf-8")
    for script in ("common.js", "observatory.js", "examples.js", "activity.js", "corrections.js"):
        shutil.copyfile(ROOT / "scripts" / script, site / script)

    bench_note = f", {len(bench.families)} benchmark families" if bench is not None else ", no benchmark summary"
    showcase_note = ", showcase embedded" if showcase is not None else ", showcase pending"
    print(
        f"wrote {out} ({len(pages)} datasets, {len(target_items)} synthetic targets, {len(cert_rows)} certificates, "
        f"{len(witness_rows)} synthetic witnesses{bench_note}{showcase_note})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
