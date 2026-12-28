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
  - index.html      (zero-external-dependency interactive dashboard & proof inspector)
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
import json
import math
import shutil
import sys
from dataclasses import asdict, dataclass
from decimal import Decimal
from itertools import product
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.dataset_pages import render_datasets  # noqa: E402
from scripts.notebook import publish_notebook  # noqa: E402
from scripts.publish_datasets import collect_pages, export_datasets  # noqa: E402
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
from seed42.program import apply_patches, run_program  # noqa: E402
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
OG_CARD_SRC = ROOT / "docs" / "assets" / "og-card.png"
GITHUB_URL = "https://github.com/beatarxiv/seed42"
PAGES_URL = "https://beatarxiv.github.io/seed42/"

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
.hero {
  padding: 1.25rem 0 0.5rem;
}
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

.epistemic-callout {
  border-left: 4px solid var(--warn);
  background: var(--surface);
  border-top: 1px solid var(--line);
  border-right: 1px solid var(--line);
  border-bottom: 1px solid var(--line);
  border-radius: 0 10px 10px 0;
  padding: 0.85rem 1.1rem;
  margin: 1rem 0 1.4rem;
  font-size: 0.93rem;
  box-shadow: var(--shadow);
}
.epistemic-callout strong { color: var(--fg); }

/* KPI strip */
.kpis {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(min(100%, 13rem), 1fr));
  gap: 0.85rem;
  margin: 1.25rem 0 0;
}
.kpi {
  background: var(--surface);
  border: 1px solid var(--line);
  border-radius: 10px;
  padding: 0.85rem 1rem;
  box-shadow: var(--shadow);
  min-width: 0;
}
.kpi-label {
  font-size: 0.74rem;
  color: var(--mut);
  text-transform: uppercase;
  letter-spacing: 0.05em;
  font-weight: 650;
}
.kpi-val {
  font-size: 1.45rem;
  font-weight: 750;
  font-variant-numeric: tabular-nums;
  margin-top: 0.2rem;
  line-height: 1.2;
}
.kpi-sub { font-size: 0.8rem; color: var(--mut); margin-top: 0.2rem; }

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
.how-grid {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 0.85rem;
  margin-top: 1rem;
}
.how-card {
  background: var(--surface);
  border: 1px solid var(--line);
  border-radius: 10px;
  padding: 0.9rem 1rem;
  box-shadow: var(--shadow);
  min-width: 0;
}
.how-num {
  font: 700 0.74rem/1 ui-monospace, monospace;
  color: var(--acc);
  letter-spacing: 0.06em;
  text-transform: uppercase;
  margin-bottom: 0.25rem;
}
.how-card h3 { margin: 0 0 0.3rem; font-size: 0.95rem; }
.how-card p { margin: 0; font-size: 0.86rem; color: var(--mut); }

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

.agent-bar {
  background: var(--surface);
  border: 1px solid var(--line-strong);
  border-radius: 10px;
  padding: 0.75rem 0.95rem;
  margin: 1rem 0 1.2rem;
  box-shadow: var(--shadow);
}
.agent-bar-head {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: center;
  gap: 0.5rem;
  margin-bottom: 0.45rem;
}
.agent-bar-title {
  font-size: 0.84rem;
  font-weight: 700;
  color: var(--fg);
}
.agent-bar-actions {
  display: inline-flex;
  flex-wrap: wrap;
  gap: 0.4rem;
}
.agent-bar pre {
  padding: 0.55rem 0.75rem;
  font-size: 0.83rem;
  white-space: pre-wrap;
  overflow-wrap: anywhere;
}

@media (max-width: 780px) {
  .how-grid { grid-template-columns: 1fr; }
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

SERIES_COLORS = ("var(--series-1)", "var(--series-2)", "var(--series-3)")

FRIENDLY_CERT_LABELS = {
    "cert-synthetic-seasonal-trend-noise": "Seasonal + Noise (program)",
    "cert-synthetic-correlated-2col-joint": "Correlated 2-Col (program)",
    "cert-synthetic-r-lognormal-program": "Lognormal (program)",
    "cert-synthetic-r-lognormal-seed-outside-dictionary": "Lognormal (recipe)",
    "cert-synthetic-r-lognormal-seed-outside-dictionary-rank-only": "Lognormal (rank-only)",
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
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=True).replace("</", "<\\/")


def replay_badge(kind: ReplayKind) -> str:
    if kind is ReplayKind.EXACT_VALUES:
        return '<span class="badge b-exact" title="Every pinned value reproduced numerically without patches">exact_values</span>'
    if kind is ReplayKind.PATCHED:
        return '<span class="badge b-order" title="Every pinned value reproduced numerically using explicit patches">patched</span>'
    if kind is ReplayKind.ORDER_ONLY:
        return '<span class="badge b-order" title="Relative order only; numeric values were NOT replayed">order_only</span>'
    return '<span class="badge b-none" title="Replay or target binding failed">none</span>'


def outcome_cell(outcome: Outcome) -> str:
    return f'<td class="{esc(outcome.value)}">{esc(outcome.value)}</td>'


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
        return (
            f"{verdict.mdl.bits_saved:+.1f} MDL bits "
            f"({verdict.mdl.total_bits:.0f}/{verdict.mdl.baseline_bits:.0f}b)"
        )
    return f"{verdict.excess_bits:+.1f} excess bits"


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
            f'font-size="11.5" font-family="ui-monospace, monospace">{esc(fam.family)}</text>'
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


def render_showcase_section(
    showcase: Mapping[str, Any] | None,
    bench: BenchmarkData | None,
) -> str:
    if showcase is None:
        return (
            '<section id="showcase">'
            "<h2>Interactive Fit-to-Plant Showcase</h2>"
            '<div class="note-box">Run <code>python3 -m seed42.benchmark</code> and '
            "<code>python3 scripts/build_site.py</code> to generate "
            "<code>benchmarks/synthetic/fit_to_plant_showcase.json</code> and populate the interactive showcase."
            "</div></section>"
        )

    noisy = showcase["noisy_plant"]
    unresolved = showcase["unresolved_source"]
    noisy_stages: list[dict[str, Any]] = list(noisy["stages"])
    init_stage = noisy_stages[-1]
    init_idx = len(noisy_stages) - 1

    stage_pills_parts: list[str] = []
    for i, st in enumerate(noisy_stages):
        label_text = str(st.get("label") or f"{i + 1}. {st['stage']}")
        pressed = "true" if i == init_idx else "false"
        stage_pills_parts.append(
            f'<button type="button" class="stage-pill" data-stage-idx="{i}" '
            f'aria-pressed="{pressed}">{esc(label_text)}</button>'
        )
    stage_pills_html = "".join(stage_pills_parts)

    series_svg = render_showcase_series_svg(noisy, init_stage)
    resid_svg = render_showcase_residuals_svg(noisy, init_stage)

    # Frontier charts: prefer showcase's own 0..71-fitted frontiers so numbers match scrubber 100%
    frontier_series: list[AttemptSeries] = []
    for key, label in (
        ("unresolved_source", "Unresolved seasonal series"),
        ("noisy_plant", "Noisy seeded plant"),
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
                "<h3>Quantized Residual Bits L(D|M)</h3>"
                "<p>Kraft-valid discrete residual entropy on the printed grid. Both series level off near 709&ndash;743 bits. Finding the seed then takes the plant down to 1 bit.</p>"
                f"{res_leg}{res_svg}"
                "</div>"
                '<div class="chart-card">'
                "<h3>Two-Part MDL: L(M) + L(D|M) vs. Baseline</h3>"
                "<p>Canonical program bits plus quantized residual bits. At n=96, structural models sit near the baseline; recovering the seed punches +431 bits below it.</p>"
                f"{mdl_leg}{mdl_svg}"
                "</div>"
                "</div>"
                '<div class="grid-2">'
                '<div class="chart-card">'
                "<h3>Loss Frontier (Normalized MSE)</h3>"
                "<p>Tracks unpatched prediction error toward 0.00 across modeling stages. Both series drop below 0.02, but only the seeded plant reaches exact zero.</p>"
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
                "<h3>Loss Frontier (Normalized MSE)</h3>"
                "<p>Tracks error toward 0.00 across modeling stages. Both series drop below 0.02, but only the seeded plant reaches exact zero.</p>"
                f"{loss_leg}{loss_svg}"
                "</div>"
                '<div class="chart-card">'
                "<h3>MDL Frontier (Program + Patches vs. Baseline)</h3>"
                "<p>Exact correction bits keep partial fits above the literal baseline; only exact seeded recovery drops sharply below it.</p>"
                f"{mdl_leg}{mdl_svg}"
                "</div>"
                "</div>"
            )

    n_total = len(noisy["indices"])
    n_vis = int(noisy.get("withheld_start", 72))
    n_held = n_total - n_vis
    hc = showcase.get("holdout_comparison") or {}
    noisy_held_exact = int((hc.get("noisy_plant") or {}).get("exact", init_stage["exact_withheld"]))
    unres_held_exact = int((hc.get("unresolved_source") or {}).get("exact", unresolved["stages"][-1]["exact_withheld"]))
    has_stage_two_part = "two_part_mdl_bits" in init_stage and "residual_bits" in init_stage
    mdl_total_display = float(init_stage["two_part_mdl_bits"] if has_stage_two_part else init_stage["total_bits"])
    bits_saved = float(init_stage["two_part_bits_saved"] if has_stage_two_part else init_stage["bits_saved"])
    saved_cls = "strong" if bits_saved > 0 else "mismatch"
    if has_stage_two_part:
        mdl_detail_html = (
            f'<span class="{saved_cls}">{bits_saved:+.0f} bits saved</span> '
            f'(prog {float(init_stage["program_bits"]):.0f}b + res {float(init_stage["residual_bits"]):.0f}b '
            f'{esc(init_stage.get("residual_family", ""))})'
        )
    else:
        mdl_detail_html = (
            f'<span class="{saved_cls}">{bits_saved:+.0f} bits saved</span> '
            f'(prog {float(init_stage["program_bits"]):.0f}b + patch {float(init_stage["patch_bits"]):.0f}b)'
        )
    noisy_target = noisy.get("target") or {}
    noisy_holdout = noisy.get("holdout") or {}
    noisy_digest = str(noisy_target.get("digest", ""))
    noisy_freeze = str(noisy_holdout.get("freeze_digest", ""))

    return (
        '<section id="showcase">'
        "<h2>Interactive Fit-to-Plant Showcase</h2>"
        '<p class="section-sub">Freeze a partial deterministic fit on an unresolved series, discard its observed residuals, '
        "and draw fresh noise from a hidden R seed. Toggle between the unresolved seasonal series and its noisy seeded plant, "
        "then scrub through solver stages to watch error, residuals, withheld predictions, and MDL diverge.</p>"
        '<div class="panel">'
        '<div class="controls-bar">'
        '<div class="seg-group" role="group" aria-label="Choose series">'
        '<button type="button" class="seg-btn" id="btn-series-noisy" data-series="noisy_plant" aria-pressed="true">'
        f'Noisy Seeded Plant <span class="badge b-exact">{noisy_held_exact}/{n_held} withheld</span></button>'
        '<button type="button" class="seg-btn" id="btn-series-unresolved" data-series="unresolved_source" aria-pressed="false">'
        f'Unresolved Seasonal Series <span class="badge b-order">{unres_held_exact}/{n_held} withheld</span></button>'
        "</div>"
        '<a class="btn btn-sm" href="data/fit_to_plant_showcase.json">Download showcase JSON</a>'
        "</div>"
        '<p class="sub" id="sc-series-meta" style="margin:-0.25rem 0 0.85rem;">'
        f'Pinned target <code>{esc(noisy_target.get("id", "synthetic-seasonal-plant"))}</code>@v{int(noisy_target.get("version", 1))} '
        f'(digest <code title="{esc(noisy_digest)}">{esc(noisy_digest[:12])}</code>) &middot; '
        f'SHA-256 frozen holdout <code title="{esc(noisy_freeze)}">{esc(noisy_freeze[:12])}</code>'
        "</p>"
        '<div class="scrubber-row">'
        f'<div class="stage-pills" id="stage-pills">{stage_pills_html}</div>'
        '<button type="button" class="btn btn-sm" id="btn-play-stages" aria-pressed="false">&#9654; Play stages</button>'
        '<label class="range-wrap" for="stage-slider">'
        '<span>Stage <strong id="stage-counter">'
        f"{init_idx + 1}/{len(noisy_stages)}</strong></span>"
        f'<input id="stage-slider" type="range" min="0" max="{len(noisy_stages) - 1}" value="{init_idx}" step="1">'
        "</label>"
        "</div>"
        '<div class="kpis" style="margin-top:0;margin-bottom:1rem;">'
        '<div class="kpi"><div class="kpi-label">Replay (All Values)</div>'
        f'<div class="kpi-val" id="sc-replay">{int(init_stage["exact_total"])}/{n_total}</div>'
        f'<div class="kpi-sub" id="sc-replay-sub">{int(init_stage["exact_visible"])}/{n_vis} visible &middot; '
        f'<code>{esc(init_stage["replay_kind"])}</code></div></div>'
        '<div class="kpi"><div class="kpi-label">Normalized MSE</div>'
        f'<div class="kpi-val" id="sc-nmse">{float(init_stage["normalized_mse"]):.4f}</div>'
        f'<div class="kpi-sub" id="sc-rmse">RMSE {float(init_stage["rmse"]):.4f}</div></div>'
        '<div class="kpi"><div class="kpi-label">Two-Part MDL vs. Baseline</div>'
        f'<div class="kpi-val" id="sc-mdl">{mdl_total_display:.0f} / {float(init_stage["baseline_bits"]):.0f} b</div>'
        f'<div class="kpi-sub" id="sc-saved">{mdl_detail_html}</div></div>'
        '<div class="kpi"><div class="kpi-label">Frozen Holdout (72&ndash;95)</div>'
        f'<div class="kpi-val" id="sc-holdout">{int(init_stage["exact_withheld"])}/{n_held}</div>'
        f'<div class="kpi-sub" id="sc-holdout-sub">Unseen suffix exact matches</div></div>'
        "</div>"
        '<div class="chart-legend">'
        '<span class="legend-item"><span class="legend-dot" style="background:var(--fg)"></span>Observed target values</span>'
        '<span class="legend-item"><span class="legend-swatch" style="background:var(--acc)"></span>Stage fitted curve</span>'
        '<span class="legend-item"><span class="legend-band"></span>Withheld suffix (72&ndash;95)</span>'
        "</div>"
        f'<div class="svg-box" id="showcase-series-wrap">{series_svg}'
        '<div class="svg-tooltip hidden" id="showcase-series-tip" role="tooltip"></div></div>'
        '<h3 style="margin-top:0.85rem;">Synced Residuals (Observed &minus; Fitted)</h3>'
        f'<div class="svg-box" id="showcase-residuals-wrap">{resid_svg}'
        '<div class="svg-tooltip hidden" id="showcase-residuals-tip" role="tooltip"></div></div>'
        '<div style="margin-top:1rem;">'
        '<div class="code-head">'
        '<span class="sub">Stage program (<code id="sc-stage-name">'
        f'{esc(init_stage["stage"])}</code> &middot; <code>seed42-program/1</code>)</span>'
        '<button type="button" class="btn btn-sm" data-copy-target="sc-program-code">Copy program</button>'
        "</div>"
        f'<pre><code id="sc-program-code">{esc(init_stage["program_source"])}</code></pre>'
        "</div>"
        "</div>"
        f"{frontier_html}"
        "</section>"
    )


def lag1_correlation(xs: Sequence[float]) -> float:
    """How strongly each value resembles the one before it (0 for independent noise)."""
    mean = math.fsum(xs) / len(xs)
    spread = math.fsum((x - mean) ** 2 for x in xs)
    return math.fsum((a - mean) * (b - mean) for a, b in zip(xs, xs[1:])) / spread


def render_empirical_section(empirical: Mapping[str, Any] | None) -> str:
    if empirical is None:
        return ""
    real = empirical["real_empirical"]
    twin = empirical["seeded_twin"]
    real_stages: list[dict[str, Any]] = list(real["stages"])
    init_idx = len(real_stages) - 1
    init_stage = real_stages[init_idx]

    n_total = len(real["indices"])
    n_vis = int(real.get("withheld_start", 396))
    n_held = n_total - n_vis

    leftover_corr = lag1_correlation([float(v) for v in init_stage["residuals"][:n_vis]])
    real_best_saved = max(float(s["two_part_bits_saved"]) for s in real_stages)
    twin_final = twin["stages"][-1]
    twin_saved = float(twin_final["two_part_bits_saved"])

    stage_pills = "".join(
        f'<button type="button" class="stage-pill" data-emp-stage="{i}" '
        f'aria-pressed="{"true" if i == init_idx else "false"}">{esc(st["label"])}</button>'
        for i, st in enumerate(real_stages)
    )
    series_svg = render_showcase_series_svg(real, init_stage, svg_id="emp-series-svg")
    resid_svg = render_showcase_residuals_svg(real, init_stage, svg_id="emp-residuals-svg")

    frontier_series: list[AttemptSeries] = []
    for key, label in (
        ("real_empirical", "Real Mauna Loa CO2 (1959-1997)"),
        ("seeded_twin", "Mauna Loa Fit-to-Plant twin"),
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

    init_saved = float(init_stage["two_part_bits_saved"])
    saved_cls = "strong" if init_saved > 0 else "mismatch"
    real_target = real.get("target") or {}
    real_holdout = real.get("holdout") or {}
    real_digest = str(real_target.get("digest", ""))
    real_freeze = str(real_holdout.get("freeze_digest", ""))

    return (
        '<section id="empirical">'
        "<h2>Real Physical DGP vs. Seeded Twin &middot; Mauna Loa CO<sub>2</sub> (1959&ndash;1997)</h2>"
        '<p class="section-sub">What happens when our exact same blind solver runs on real physical measurements '
        "(Keeling &amp; Whorf / NOAA monthly CO<sub>2</sub>, <code>R datasets::co2</code>, 468 months) without being told "
        "whether the series is natural or synthetic? Both series expose only 1959&ndash;1991 (months 0&ndash;395) and freeze "
        "1992&ndash;1997 (months 396&ndash;467, spanning the post-Pinatubo CO<sub>2</sub> dip) by SHA-256. "
        "A trend and two yearly cycles save <strong>1,283 bits</strong> on the real record. A sweep of all 2<sup>32</sup> R seeds found no match in what was left. "
        "The seeded twin saves <strong>5,191 bits</strong> and gets all <strong>72 withheld months</strong> exactly right.</p>"
        '<p class="section-sub"><strong>What is left over is not pure noise.</strong> In the fitted years, each month&rsquo;s error '
        f"has a {leftover_corr:.2f} correlation with the month before. Independent noise would give about zero, so this simple model is "
        "still missing something and a better one would leave less.</p>"
        '<div class="panel">'
        '<div class="controls-bar">'
        '<div class="seg-group" role="group" aria-label="Choose Mauna Loa series">'
        '<button type="button" class="seg-btn" id="btn-emp-real" data-emp-series="real_empirical" aria-pressed="true">'
        f'Real Mauna Loa CO<sub>2</sub> <span class="badge b-order">abstained &middot; +{real_best_saved:.0f}b</span></button>'
        '<button type="button" class="seg-btn" id="btn-emp-twin" data-emp-series="seeded_twin" aria-pressed="false">'
        f'Fit-to-Plant Seeded Twin <span class="badge b-exact">72/72 withheld &middot; +{twin_saved:.0f}b</span></button>'
        "</div>"
        '<a class="btn btn-sm" href="data/mauna_loa_showcase.json">Download empirical JSON</a>'
        "</div>"
        '<p class="sub" id="emp-series-meta" style="margin:-0.25rem 0 0.85rem;">'
        f'Pinned target <code>{esc(real_target.get("id", "empirical-mauna-loa-co2-1959-1997"))}</code>@v{int(real_target.get("version", 1))} '
        f'(digest <code title="{esc(real_digest)}">{esc(real_digest[:12])}</code>) &middot; '
        f'SHA-256 frozen holdout <code title="{esc(real_freeze)}">{esc(real_freeze[:12])}</code>'
        "</p>"
        '<div class="scrubber-row">'
        f'<div class="stage-pills" id="emp-stage-pills">{stage_pills}</div>'
        '<label class="range-wrap" for="emp-stage-slider">'
        f'<span>Stage <strong id="emp-stage-counter">{init_idx + 1}/{len(real_stages)}</strong></span>'
        f'<input id="emp-stage-slider" type="range" min="0" max="{len(real_stages) - 1}" value="{init_idx}" step="1">'
        "</label>"
        "</div>"
        '<div class="kpis" style="margin-top:0;margin-bottom:1rem;">'
        '<div class="kpi"><div class="kpi-label">Blind Seed Search</div>'
        '<div class="kpi-val" id="emp-verdict">Abstained</div>'
        '<div class="kpi-sub" id="emp-verdict-sub">0 hits in 2<sup>32</sup> R seeds &middot; <code>partial</code></div></div>'
        '<div class="kpi"><div class="kpi-label">Normalized MSE</div>'
        f'<div class="kpi-val" id="emp-nmse">{float(init_stage["normalized_mse"]):.5f}</div>'
        f'<div class="kpi-sub" id="emp-rmse">RMSE {float(init_stage["rmse"]):.3f} ppm</div></div>'
        '<div class="kpi"><div class="kpi-label">Two-Part MDL vs. Baseline</div>'
        f'<div class="kpi-val" id="emp-mdl">{float(init_stage["two_part_mdl_bits"]):.0f} / {float(init_stage["baseline_bits"]):.0f} b</div>'
        f'<div class="kpi-sub" id="emp-saved"><span class="{saved_cls}">{init_saved:+.0f} bits saved</span> '
        f'(prog {float(init_stage["program_bits"]):.0f}b + res {float(init_stage["residual_bits"]):.0f}b '
        f'{esc(init_stage.get("residual_family", ""))})</div></div>'
        '<div class="kpi"><div class="kpi-label">Frozen Holdout (1992&ndash;1997)</div>'
        f'<div class="kpi-val" id="emp-holdout">{int(init_stage["exact_withheld"])}/{n_held}</div>'
        '<div class="kpi-sub" id="emp-holdout-sub">Unseen 6-year suffix exact-to-0.01ppm</div></div>'
        "</div>"
        '<div class="chart-legend">'
        '<span class="legend-item"><span class="legend-dot" style="background:var(--fg)"></span>Observed monthly CO<sub>2</sub> (ppm)</span>'
        '<span class="legend-item"><span class="legend-swatch" style="background:var(--acc)"></span>Blind stage DGP fit</span>'
        '<span class="legend-item"><span class="legend-band"></span>Withheld 1992&ndash;1997 (months 396&ndash;467)</span>'
        "</div>"
        f'<div class="svg-box" id="emp-series-wrap">{series_svg}</div>'
        '<h3 style="margin-top:0.85rem;">Synced Residuals (Observed &minus; Fitted, ppm)</h3>'
        f'<div class="svg-box" id="emp-residuals-wrap">{resid_svg}</div>'
        '<div style="margin-top:1rem;">'
        '<div class="code-head">'
        f'<span class="sub">Stage program (<code id="emp-stage-name">{esc(init_stage["stage"])}</code> &middot; <code>seed42-program/1</code>)</span>'
        '<button type="button" class="btn btn-sm" data-copy-target="emp-program-code">Copy program</button>'
        "</div>"
        f'<pre><code id="emp-program-code">{esc(init_stage["program_source"])}</code></pre>'
        "</div>"
        "</div>"
        '<div class="grid-2">'
        '<div class="chart-card">'
        "<h3>Quantized Residual Bits L(D|M)</h3>"
        "<p>This model leaves 4,065 bits of the real record unexplained. That is an upper limit on the noise, because a better model could leave less. Finding the seed takes the twin from 3,548 bits to 1.</p>"
        f"{res_leg}{res_svg}"
        "</div>"
        '<div class="chart-card">'
        "<h3>Two-Part MDL: L(M) + L(D|M) vs. Baseline (6,136b)</h3>"
        "<p>Both curves compress strongly below the literal baseline from physical structure alone; only the seeded twin drops off the O(1) cliff to 945b.</p>"
        f"{mdl_leg}{mdl_svg}"
        "</div>"
        "</div>"
        '<div class="panel" style="margin-top:1rem;">'
        "<h3>Exhaustive 2<sup>32</sup> R Seed Sweep on Real Mauna Loa Residuals</h3>"
        '<p class="sub" style="margin-top:0;"><code>tools/rseed_scan</code> swept all 4,294,967,296 R starting states '
        "(both <code>rnorm</code> and <code>runif</code>) on the first 30 residuals of the blind quad+2-harmonic fit: "
        "<strong>0 hits</strong>. Survival matches random permutation theory 2 &middot; 2<sup>32</sup> / <em>m</em>! down to zero at <em>m</em> = 14.</p>"
        '<div class="wrap"><table><thead><tr>'
        '<th class="num">Prefix length m</th><th class="num">Observed R seeds surviving (rnorm)</th>'
        '<th class="num">Expected 2 &middot; 2<sup>32</sup> / m!</th>'
        f"</tr></thead><tbody>{surv_rows}</tbody></table></div>"
        "</div>"
        "</section>"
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
          <span class="q-mixture"><span class="q-mobile">Mixture</span>{yes.probabilities[0]:.1%}</span>
          <span class="q-memory"><span class="q-mobile">Memory</span>{yes.probabilities[1]:.1%}</span>
          <span><span class="q-mobile">Pooled</span><b>{yes.pooled:.1%}</b></span>
          <div class="q-score"><small class="q-mobile">Gain in bits</small>
            <span><i style="width:{100 * q.gain_bits / scale:.3f}%"></i></span>
            <output>{q.gain_bits:.4f}</output>
          </div>
          <div class="q-options">{buttons}</div>
        </div>""")

    return f"""
    <section id="questions" aria-labelledby="q-title">
      <h2 id="q-title">Which observation would tell the programs apart?</h2>
      <p class="section-sub">In this synthetic example, four people each answered twice. The programs agree
      on the odds of every possible pair. Their predictions for a third answer differ.</p>
      <div class="panel">
        <div class="q-models" aria-label="Current model weights">
          <div><h3 class="q-mixture">Mixture <output aria-label="Mixture weight">{initial.weights[0]:.1%}</output></h3>
          <p>Each person has equal odds of being one of two types. Their chance of saying yes
          stays at either 90% or 10% on every try.</p></div>
          <div><h3 class="q-memory">Memory <output aria-label="Memory weight">{initial.weights[1]:.1%}</output></h3>
          <p>Everyone starts with a fair coin flip. From then on, they have an 82% chance
          of repeating their last answer.</p></div>
        </div>
        <div class="q-meter" aria-hidden="true"><span style="width:{initial.weights[0]:.2%}"></span></div>
        <h3>Will the next answer be yes?</h3>
        <p class="q-foot" style="margin:0 0 .7rem">Try a third answer for any person. Click again to undo.
        The weights and the remaining predictions update together.</p>
        <div class="q-grid q-head">
          <span>First two</span><span>Mixture</span><span>Memory</span><span>Pooled</span>
          <span>Expected gain in bits</span><span>Third answer</span>
        </div>
        {''.join(rows)}
        <div class="q-footer">
          <div class="q-next" role="status"></div>
          <button type="button" class="btn btn-sm" id="q-reset">Reset</button>
        </div>
        <p class="q-foot">A new person&rsquo;s first two answers give {fresh.gain_bits:g} bits of information
        about which program fits better. Initially, the most useful follow-up is with someone who switched answers.</p>
      </div>
      <details><summary>How Seed42 compares the programs</summary>
        <div class="details-body prose">
          <p>Both programs cost {initial.models[0].program_bits:g} bits,
          and both need {initial.models[0].data_bits:.2f} more bits to describe the four pairs.
          So they start with equal weight. Saving one bit doubles a program&rsquo;s relative weight.</p>
          <p>The pooled prediction averages their forecasts using those weights. Expected gain measures
          how much an answer would reduce uncertainty about which program generated the records, on average.
          These weights depend on the programs we have considered and how we encode them.</p>
          <p>After a switch, either type in the mixture is equally likely. Memory still favors the
          latest answer. This is where their predictions differ most.</p>
          <p>Even if you change the weights, a switch is at least as informative. You can simulate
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


def render_challenges_section(board: Mapping[str, BoardEntry], solved: Mapping[str, SolvedRow]) -> str:
    rows: list[str] = []
    for plant_id, entry in board.items():
        c = entry.challenge
        win = solved.get(plant_id)
        status = (
            f'<span class="badge b-exact">solved</span> {esc(win.solution.solver)} '
            f"&middot; {win.verdict.program_bits:.0f} bits"
            if win is not None
            else '<span class="badge b-order">open</span>'
        )
        rows.append(
            f'<tr><td><a href="datasets/{c.challenge_digest[:16]}/join.txt"><code>{esc(plant_id)}</code></a> '
            f'<a href="data/challenges/{esc(plant_id)}.json">JSON</a></td>'
            f"<td>{esc(format_shape(c.total_shape))}</td>"
            f'<td class="num">{c.n_visible}</td><td class="num">{c.n_withheld}</td>'
            f'<td class="num">{c.visible_target.precision.decimals}</td><td>{status}</td></tr>'
        )
    return (
        '<section id="challenges">'
        f"<h2>Open challenges &middot; {len(solved)} of {len(board)} solved</h2>"
        '<p class="section-sub">Each one is a sample of numbers with some positions withheld. '
        "Find a short program that prints all of them. If a seed exists, it can be any of "
        "2<sup>32</sup>. <strong>Some are controls made from operating-system randomness, so they "
        "have no seed and cannot be solved.</strong> The board does not say which.</p>"
        '<div class="panel">'
        "<p>You can grade your own answer. The board publishes a hash of the withheld values, "
        "so no answer key is needed.</p>"
        "<pre><code>python3 -m seed42.challenges my-solution.json</code></pre>"
        '<div class="cta-row">'
        f'<a class="btn btn-sm" href="{esc(GITHUB_URL)}/tree/main/challenges">Rules and submission format</a>'
        '<a class="btn btn-sm" href="data/challenges/manifest.json">Download the manifest</a></div>'
        '<div class="wrap"><table><thead><tr><th>Challenge</th><th>Shape</th><th class="num">Visible</th>'
        '<th class="num">Withheld</th><th class="num">Decimals</th><th>Status</th>'
        f"</tr></thead><tbody>{''.join(rows)}</tbody></table></div>"
        "</div></section>"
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
    rscript_cmd = (
        f"Rscript -e 'set.seed({default_seed}); a <- runif(227); "
        f"set.seed({s1}); identical(a[-1], runif(226))'"
    )
    return (
        '<section id="origins">'
        "<h2>Why whole-seed search works &middot; R <code>set.seed</code> Shifted-Origin Explorer</h2>"
        '<p class="section-sub">R fills its 624-word Mersenne-Twister table with the linear congruential recurrence '
        "<code>x &larr; (69069 &times; x + 1) mod 2^32</code>. Stepping a seed forward by <em>k</em> shifts R&rsquo;s "
        "early outputs by <em>k</em> words. A position-zero sweep over all 2<sup>32</sup> states covers "
        "blocks lying wholly inside the first 227 raw words. A shift of <em>k</em> leaves "
        "227 &minus; |<em>k</em>| guaranteed common words. The match alone cannot identify the original seed.</p>"
        '<div class="panel">'
        '<div class="origin-controls">'
        '<label for="origin-seed-input" class="demo-bar-label">32-bit R seed:</label>'
        f'<input id="origin-seed-input" class="seed-input" type="text" inputmode="numeric" value="{default_seed}" aria-label="32-bit R seed">'
        '<button type="button" class="btn btn-sm" data-origin-preset="42">42</button>'
        '<button type="button" class="btn btn-sm" data-origin-preset="123">123</button>'
        '<button type="button" class="btn btn-sm" data-origin-preset="2026">2026</button>'
        '<button type="button" class="btn btn-sm" data-origin-preset="1987654321">1987654321</button>'
        '<span id="origin-error" class="mismatch hidden" style="font-size:0.84rem;"></span>'
        "</div>"
        '<div class="wrap"><table><thead><tr>'
        '<th class="num">Shift k</th><th class="num">Signed R set.seed</th>'
        '<th class="num">Unsigned 32-bit</th><th>Equivalent starts within the shared prefix</th>'
        f'</tr></thead><tbody id="origin-table-body">{"".join(rows_html)}</tbody></table></div>'
        '<div style="margin-top:0.9rem;">'
        '<div class="code-head">'
        '<span class="sub">Verify directly in native R for representable seed pairs</span>'
        '<button type="button" class="btn btn-sm" data-copy-target="origin-rscript">Copy Rscript</button>'
        "</div>"
        f'<pre><code id="origin-rscript">{esc(rscript_cmd)}</code></pre>'
        "</div>"
        "</div>"
        "</section>"
    )


def render_inspector_section(cert_rows: list[CertRow], targets: list[tuple[Path, Target]]) -> str:
    if not cert_rows:
        return (
            '<section id="inspector">'
            "<h2>Interactive Proof Inspector</h2>"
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
        f"{outcome_cell(r.verdict.outcome)}"
        f'<td class="num">{esc(cert_score_text(r))}</td>'
        "</tr>"
        for r in cert_rows
    )

    return (
        '<section id="inspector">'
        "<h2>Interactive Proof Inspector &middot; <code>seed42-certificate/1</code></h2>"
        '<p class="section-sub">A certificate carries no values of its own. It pins an independently stored target by '
        "<code>(id, version, digest)</code> and replays a recipe, rank claim, or safe <code>seed42-program/1</code> vector program. "
        "Select any synthetic certificate below or try breaking its target binding.</p>"
        '<div class="panel">'
        f'<div class="seg-group" role="tablist" aria-label="Synthetic certificates" id="cert-tabs">{tabs_html}</div>'
        '<div class="demo-bar">'
        '<span class="demo-bar-label">Try breaking it:</span>'
        '<button type="button" class="btn btn-sm btn-danger" id="demo-substitute">Substitute target (+1000)</button>'
        '<button type="button" class="btn btn-sm btn-info" id="demo-rank-compare">Compare Exact vs Rank-Only</button>'
        '<button type="button" class="btn btn-sm" id="demo-reset">Reset</button>'
        "</div>"
        '<div id="demo-banner" class="alert-box hidden" role="status" aria-live="polite"></div>'
        '<div class="grid-2" style="margin-top:0.25rem;">'
        '<div class="panel" style="box-shadow:none;background:var(--surface-2);">'
        '<div style="display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:0.5rem;">'
        f'<h3 id="insp-cert-id" style="margin:0;"><code>{esc(p0["id"])}</code></h3>'
        f'<span id="insp-badges">{replay_badge(init.verdict.replay_kind)} '
        f'<span class="badge b-info">{esc(p0["outcome"])}</span></span>'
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
        '<div id="insp-scatter-card" class="chart-card hidden" style="margin-top:1rem;">'
        '<div class="code-head">'
        '<h3 style="margin:0;">2-Column Joint Scatter &middot; <code>(x, y)</code></h3>'
        '<span class="badge b-exact" id="insp-scatter-meta"></span>'
        "</div>"
        '<p>Both columns are drawn sequentially from one shared <code>r_stream</code> and coupled via <code>orthogonalize</code>.</p>'
        '<div class="svg-box" id="insp-scatter-wrap"></div>'
        "</div>"
        '<div style="margin-top:1rem;">'
        '<div class="code-head">'
        f'<h3 style="margin:0;">Value-by-Value Live Replay (<span id="insp-row-count">showing 12 of {len(p0["replay_rows"])}</span>)</h3>'
        '<button type="button" class="btn btn-sm" id="insp-toggle-rows">Show all values</button>'
        "</div>"
        '<div class="wrap" id="insp-replay-wrap"><table><thead id="insp-replay-head"><tr>'
        '<th class="num">#</th><th class="num">Pinned Target</th><th class="num">Replayed</th>'
        '<th class="num">Residual</th><th>Check</th>'
        f'</tr></thead><tbody id="insp-replay-body">{init_rows_html}</tbody></table></div>'
        "</div>"
        "</div>"
        "<details><summary>"
        f"All {len(cert_rows)} verified synthetic certificates &amp; {len(targets)} pinned targets"
        "</summary>"
        '<div class="wrap"><table><thead><tr>'
        "<th>Certificate</th><th>Pinned Target</th><th>Claim</th><th>Replay Kind</th>"
        '<th>Rounding &amp; Precision</th><th>Verdict</th><th class="num">Score / MDL</th>'
        f"</tr></thead><tbody>{summary_rows}</tbody></table></div>"
        "</details>"
        "</section>"
    )


def render_benchmark_section(bench: BenchmarkData | None) -> str:
    if bench is None:
        return (
            '<section id="benchmark">'
            "<h2>Synthetic benchmark and negative controls</h2>"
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
            f"<td><code>{esc(fam.family)}</code></td>"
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

    meta_bits = [f"{bench.total_instances} instances ({bench.seeded_instances} seeded, {bench.control_instances} negative controls)"]
    if bench.seed_window is not None:
        meta_bits.append(f"seed window [{bench.seed_window[0]}, {bench.seed_window[1]}]")
    if bench.elapsed_seconds is not None:
        meta_bits.append(f"{bench.elapsed_seconds:.2f}s runtime")

    dictionary_note = ""
    if bench.comparison:
        dictionary_note = (
            '<p class="section-sub">Both solvers receive the same unlabeled challenges and freeze '
            'predictions before grading. The local affine comparison tries '
            f'{len(bench.dictionary_seeds)} dictionary seeds per stream on single columns. '
            'It borrows an idea from <a href="https://github.com/The-Metascience-Observatory/'
            'metascience-observatory-rng-detector">rngdetect</a>. These scores measure our '
            'simplified implementation only. The two searches differ in seed coverage and model '
            'families. The default panel deliberately alternates familiar seeds with seeds above 256.</p>'
        )

    return (
        '<section id="benchmark">'
        f"<h2>{len(bench.families)} families of synthetic challenges</h2>"
        '<p class="section-sub">A recovery requires an exact, compressing program and correct '
        'withheld values. A seeded claim on a negative control counts as a false positive (FP). '
        'These small samples illustrate behavior on this panel. A larger blind sample '
        'would be needed to estimate error rates.</p>'
        f"{dictionary_note}"
        '<div class="control-banner">'
        f"<strong>{ctrl_fp}/{ctrl_tot} false positives</strong> on negative controls &middot; "
        f"<strong>{seeded_rec}/{seeded_tot}</strong> exact program recoveries &middot; "
        f"<strong>{withheld_exact}/{withheld_tot}</strong> seeded holdout cells matched &middot; "
        '<a href="data/summary.json">Download both results</a>'
        "</div>"
        '<div class="chart-card" style="margin-top:1rem;">'
        "<h3>Recoveries by family and false positives on controls</h3>"
        f'<p>{esc(" · ".join(meta_bits))}.</p>'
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
        '<div class="limits-box" id="limits">'
        "<h3>What Seed42 cannot catch</h3>"
        '<div class="limits-grid">'
        "<div><strong>Cryptographic RNGs (<code>os.urandom</code>, <code>secrets</code>)</strong>"
        "<p>The indexed seed ranges do not describe these sources. OS draws and smooth AR(1) paths with fresh innovations test false positives.</p></div>"
        "<div><strong>Unseeded NumPy or Python on short columns</strong>"
        "<p>Unseeded NumPy and Python seed from OS entropy rather than a 32-bit timer, so whole-seed sweeps cannot recover their state.</p></div>"
        "<div><strong>Arbitrary branching, hashing, or external lookups</strong>"
        "<p>Processes outside the safe <code>seed42-program/1</code> grammar must pay full literal or patch bits and cannot hide complexity.</p></div>"
        "<div><strong>Honest simulations, plot jitter, and resampling</strong>"
        "<p>A program can reproduce data from a legitimate simulation. Review the methods and disclosures independently.</p></div>"
        "</div>"
        "</div>"
        "</section>"
    )


def render_quickstart_and_ecosystem(
    witness_rows: list[WitnessRow],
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
            "Build all 8 C scanners & run tests",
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
            '<a class="btn btn-sm" href="data/fit_to_plant_showcase.json">Showcase JSON (<code>data/fit_to_plant_showcase.json</code>)</a>'
        )

    # Legacy synthetic witnesses
    wit_trs = "".join(
        "<tr>"
        f"<td><code>{esc(r.witness.id)}</code></td>"
        f"<td><code>{esc(block_of(r.witness).text())}</code></td>"
        f"<td><code>{esc(r.witness.claim.stream)}</code></td>"
        f'<td class="num">{r.witness.claim.seed}</td>'
        f'<td class="num">{len(r.witness.values)}</td>'
        f"<td>{replay_badge(r.verdict.replay_kind)}</td>"
        f"{outcome_cell(r.verdict.outcome)}"
        f'<td class="num">{r.verdict.excess_bits:.1f}</td>'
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

    default_join_url = f"{PAGES_URL}join.txt"
    qs_agent_bar = (
        '<div class="agent-bar" style="margin-top:0;">'
        '<div class="agent-bar-head">'
        '<span class="agent-bar-title">Point an agent at <code>join.txt</code></span>'
        '<div class="agent-bar-actions">'
        '<button type="button" class="btn btn-primary btn-sm" data-copy-target="qs-agent-prompt">Copy prompt</button>'
        '<button type="button" class="btn btn-sm" data-copy-target="qs-agent-curl">Copy curl</button>'
        "</div>"
        "</div>"
        f'<pre><code id="qs-agent-prompt" data-agent-prompt>Read {esc(default_join_url)} and investigate a dataset of your choice.</code></pre>'
        f'<span id="qs-agent-curl" class="hidden" data-agent-curl>curl -fsSL {esc(default_join_url)}</span>'
        "</div>"
    )

    return (
        '<section id="quickstart">'
        "<h2>Agent Quickstart &amp; Ecosystem</h2>"
        '<p class="section-sub">The Python verifier uses only the Python 3.10+ standard library. '
        "Run the commands below from the repository root.</p>"
        f"{qs_agent_bar}"
        f'<div class="cmd-grid">{cmd_cards}</div>'
        '<p>One of the scanners uses the way R initializes its generator to search all '
        '2<sup>32</sup> starting states, including those from unseeded sessions. A short sweep near '
        'the start of the stream took about 30 seconds on 12 cores.</p>'
        f'<div class="chip-row">{"".join(resource_links)}</div>'
        "<details id=\"witnesses\"><summary>"
        f"Legacy synthetic witnesses (<code>seed42/1</code>, {len(witness_rows)} replayed live) &amp; proved shapes"
        "</summary>"
        '<div class="details-body">'
        '<div class="wrap"><table><thead><tr>'
        '<th>Witness</th><th>Shape</th><th>Stream</th><th class="num">Seed</th>'
        '<th class="num">Values</th><th>Replay Kind</th><th>Verdict</th><th class="num">Excess Bits</th>'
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
        '<div class="panel" style="margin-top:1.25rem;">'
        "<h3>Relation to Prior Work</h3>"
        '<p style="margin:0.25rem 0 0;color:var(--mut);font-size:0.92rem;">'
        '<a href="https://github.com/The-Metascience-Observatory/metascience-observatory-rng-detector">rngdetect</a> '
        "(Dan Elton, Metascience Observatory) and "
        '<a href="https://blacklight.science/posts/papers-report-rng-data/">Blacklight</a> '
        "(Derik Kauffman) both screen published numbers for random-generator matches. "
        "rngdetect already searches affine, polynomial trend, sorted and interleaved layouts "
        "and correlates rounded columns. Seed42 combines searches over 32-bit initial states "
        "with rank indexing, target-bound certificates and a vector interpreter that charges "
        "for the complete encoded program.</p>"
        "</div>"
        "</section>"
    )


CLIENT_JS = r"""
<script>
(function () {
  var NS = "http://www.w3.org/2000/svg";
  function el(tag, attrs, text) {
    var node = document.createElementNS(NS, tag);
    if (attrs) {
      Object.keys(attrs).forEach(function (k) { node.setAttribute(k, String(attrs[k])); });
    }
    if (text !== undefined) node.textContent = text;
    return node;
  }

  function getQueryParams() {
    try { return new URLSearchParams(window.location.search); } catch (e) { return new URLSearchParams(); }
  }
  function setQueryParams(updates) {
    try {
      var url = new URL(window.location.href);
      Object.keys(updates).forEach(function (k) {
        if (updates[k] === null || updates[k] === undefined || updates[k] === "") {
          url.searchParams.delete(k);
        } else {
          url.searchParams.set(k, String(updates[k]));
        }
      });
      window.history.replaceState(null, "", url.pathname + (url.search ? url.search : "") + url.hash);
    } catch (e) {}
  }

  function showTooltip(wrap, tipEl, svgX, svgY, vbW, vbH, htmlContent) {
    if (!tipEl || !wrap) return;
    tipEl.innerHTML = htmlContent;
    tipEl.classList.remove("hidden");
    var pctX = Math.max(12, Math.min(88, (svgX / vbW) * 100));
    var pctY = Math.max(18, Math.min(92, (svgY / vbH) * 100));
    tipEl.style.left = pctX.toFixed(1) + "%";
    tipEl.style.top = pctY.toFixed(1) + "%";
  }
  function hideTooltip(tipEl) {
    if (tipEl) tipEl.classList.add("hidden");
  }

  // 1. Theme toggle (persisted in localStorage)
  var THEME_KEY = "seed42-theme";
  var themeBtn = document.getElementById("theme-toggle");
  function isDarkTheme() {
    var cur = document.documentElement.getAttribute("data-theme");
    return cur ? cur === "dark" : window.matchMedia("(prefers-color-scheme: dark)").matches;
  }
  function syncThemeBtn() {
    if (!themeBtn) return;
    var dark = isDarkTheme();
    themeBtn.setAttribute("aria-pressed", String(dark));
    themeBtn.setAttribute("title", dark ? "Switch to light theme" : "Switch to dark theme");
  }
  if (themeBtn) {
    syncThemeBtn();
    themeBtn.addEventListener("click", function () {
      var next = isDarkTheme() ? "light" : "dark";
      document.documentElement.setAttribute("data-theme", next);
      try {
        localStorage.setItem(THEME_KEY, next);
      } catch (e) {}
      syncThemeBtn();
    });
    window.addEventListener("storage", function (ev) {
      if (ev.key !== THEME_KEY) return;
      if (ev.newValue === "light" || ev.newValue === "dark") {
        document.documentElement.setAttribute("data-theme", ev.newValue);
      } else {
        document.documentElement.removeAttribute("data-theme");
      }
      syncThemeBtn();
    });
  }

  // 2. Dynamic join.txt agent bar + Copy buttons
  var defaultJoinUrl = "https://beatarxiv.github.io/seed42/join.txt";
  var liveJoinUrl = defaultJoinUrl;
  try {
    if (window.location && window.location.protocol !== "file:") {
      liveJoinUrl = new URL("join.txt", window.location.href).href;
    }
  } catch (e) {}
  document.querySelectorAll("[data-agent-prompt]").forEach(function (node) {
    node.textContent = "Read " + liveJoinUrl + " and investigate a dataset of your choice.";
  });
  document.querySelectorAll("[data-agent-curl]").forEach(function (node) {
    node.textContent = "curl -fsSL " + liveJoinUrl;
  });

  document.addEventListener("click", function (ev) {
    var btn = ev.target.closest("[data-copy-target]");
    if (!btn) return;
    var targetEl = document.getElementById(btn.getAttribute("data-copy-target"));
    if (!targetEl) return;
    var text = targetEl.textContent || "";
    var orig = btn.textContent;
    function flash() {
      btn.textContent = "Copied!";
      setTimeout(function () { btn.textContent = orig; }, 1400);
    }
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(text).then(flash, function () { flash(); });
    } else {
      flash();
    }
  });

  var initialParams = getQueryParams();

  // The Python scorer supplies every state. Controls only select and display one.
  (function () {
    const data = JSON.parse(document.getElementById("q-data").textContent);
    const rows = Array.from(document.querySelectorAll(".q-row"));
    const choices = rows.map(() => 0);
    const percent = x => (100 * x).toFixed(1) + "%";
    function render() {
      const state = data.states[choices.join("")];
      document.querySelectorAll(".q-models output").forEach((node, i) => {
        node.textContent = percent(state.weights[i]);
      });
      document.querySelector(".q-meter span").style.width = percent(state.weights[0]);
      rows.forEach((row, i) => {
        const forecast = state.forecasts[i];
        row.querySelector("b").textContent = forecast ? percent(forecast.yes) : "Done";
        row.querySelector("output").textContent = forecast ? forecast.gain.toFixed(4) : "—";
        row.querySelector("i").style.width = forecast ? percent(forecast.gain / data.scale) : "0";
        row.querySelectorAll("button").forEach((button, j) => {
          button.setAttribute("aria-pressed", String(choices[i] === j + 1));
        });
      });
      const summary = state.next.length
        ? "Ask next after " + state.next.map(pair => "“" + pair + "”").join(" or ") + "."
        : "All four people have answered.";
      document.querySelector(".q-next").textContent = summary;
    }
    rows.forEach((row, i) => {
      row.querySelectorAll("button").forEach((button, j) => {
        button.addEventListener("click", () => {
          choices[i] = choices[i] === j + 1 ? 0 : j + 1;
          render();
        });
      });
    });
    document.getElementById("q-reset").addEventListener("click", () => {
      choices.fill(0);
      render();
    });
    render();
  })();

  // 3. Fit-to-Plant Showcase interactivity (hover tooltips + Play stages + URL deep links)
  var showcaseScript = document.getElementById("showcase-data");
  if (showcaseScript) {
    var showcase = JSON.parse(showcaseScript.textContent);
    var activeKey = "noisy_plant";
    var qMode = (initialParams.get("mode") || "").toLowerCase();
    if (qMode === "unresolved" || qMode === "unresolved_source") activeKey = "unresolved_source";
    else if (qMode === "plant" || qMode === "noisy_plant") activeKey = "noisy_plant";

    var activeStage = showcase[activeKey].stages.length - 1;
    var qStage = initialParams.get("stage");
    if (qStage !== null && /^\d+$/.test(qStage)) {
      var parsedStage = Number(qStage) - 1;
      if (parsedStage >= 0 && parsedStage < showcase[activeKey].stages.length) {
        activeStage = parsedStage;
      }
    }

    var btnNoisy = document.getElementById("btn-series-noisy");
    var btnUnres = document.getElementById("btn-series-unresolved");
    var pillsWrap = document.getElementById("stage-pills");
    var slider = document.getElementById("stage-slider");
    var counter = document.getElementById("stage-counter");
    var playBtn = document.getElementById("btn-play-stages");
    var seriesWrap = document.getElementById("showcase-series-wrap");
    var residWrap = document.getElementById("showcase-residuals-wrap");
    var seriesTip = document.getElementById("showcase-series-tip");
    var residTip = document.getElementById("showcase-residuals-tip");
    var playTimer = null;

    function stopPlay() {
      if (playTimer !== null) {
        clearInterval(playTimer);
        playTimer = null;
      }
      if (playBtn) {
        playBtn.setAttribute("aria-pressed", "false");
        playBtn.innerHTML = "&#9654; Play stages";
      }
    }

    function renderSeriesSvg(series, stage) {
      var indices = series.indices;
      var obs = series.target_values;
      var pred = stage.predicted_values;
      var res = stage.residuals;
      var wStart = series.withheld_start;
      var W = 760, H = 248, pL = 52, pR = 18, pT = 24, pB = 34;
      var pw = W - pL - pR, ph = H - pT - pB;
      var minX = indices[0], maxX = indices[indices.length - 1];
      var allY = obs.concat(pred);
      var minY = Math.min.apply(null, allY), maxY = Math.max.apply(null, allY);
      var span = Math.max(maxY - minY, 1.0);
      minY -= span * 0.08; maxY += span * 0.08;
      var sx = function (x) { return pL + (x - minX) / (maxX - minX) * pw; };
      var sy = function (y) { return pT + (1 - (y - minY) / (maxY - minY)) * ph; };
      var wx = sx(wStart - 0.5);

      var svg = el("svg", { id: "showcase-series-svg", viewBox: "0 0 " + W + " " + H, role: "img", "aria-label": "Observed versus fitted series" });
      svg.appendChild(el("rect", { x: wx.toFixed(1), y: pT, width: Math.max(0, W - pR - wx).toFixed(1), height: ph, fill: "var(--withheld-bg)" }));
      svg.appendChild(el("line", { x1: wx.toFixed(1), y1: pT, x2: wx.toFixed(1), y2: pT + ph, stroke: "var(--info)", "stroke-width": 1.4, "stroke-dasharray": "5,4" }));
      svg.appendChild(el("text", { x: (wx + 6).toFixed(1), y: pT + 13, fill: "var(--info)", "font-size": "10.5", "font-weight": "600" }, "Withheld (" + wStart + "\u2013" + maxX + ")"));

      for (var i = 0; i <= 4; i++) {
        var val = minY + (maxY - minY) * (i / 4);
        var yy = sy(val);
        svg.appendChild(el("line", { x1: pL, y1: yy.toFixed(1), x2: W - pR, y2: yy.toFixed(1), stroke: "var(--line)", "stroke-width": 1 }));
        svg.appendChild(el("text", { x: pL - 8, y: (yy + 4).toFixed(1), "text-anchor": "end", fill: "var(--mut)", "font-size": "10.5" }, val.toFixed(1)));
      }
      [0, 24, 48, wStart, maxX].forEach(function (xv) {
        svg.appendChild(el("text", { x: sx(xv).toFixed(1), y: H - 12, "text-anchor": "middle", fill: "var(--mut)", "font-size": "10.5" }, String(xv)));
      });

      var obsPts = indices.map(function (x, k) { return sx(x).toFixed(1) + "," + sy(obs[k]).toFixed(1); }).join(" ");
      var predPts = indices.map(function (x, k) { return sx(x).toFixed(1) + "," + sy(pred[k]).toFixed(1); }).join(" ");
      svg.appendChild(el("polyline", { fill: "none", stroke: "var(--mut)", "stroke-opacity": 0.45, "stroke-width": 1.2, points: obsPts }));
      svg.appendChild(el("polyline", { fill: "none", stroke: "var(--acc)", "stroke-width": 2.2, points: predPts }));

      for (var k = 0; k < indices.length; k++) {
        (function (idx) {
          var cx = sx(indices[idx]), cy = sy(obs[idx]);
          var c = el("circle", { cx: cx.toFixed(1), cy: cy.toFixed(1), r: 2.6, fill: "var(--fg)", "fill-opacity": 0.8 });
          svg.appendChild(c);
          var hit = el("circle", { cx: cx.toFixed(1), cy: cy.toFixed(1), r: 6.5, fill: "transparent", style: "cursor:pointer", "data-pt-idx": idx });
          var region = indices[idx] >= wStart ? "Withheld" : "Visible";
          var rVal = res[idx];
          hit.appendChild(el("title", null, "t=" + indices[idx] + " (" + region + "): obs " + obs[idx].toFixed(2) + ", fit " + pred[idx].toFixed(2) + ", resid " + (rVal >= 0 ? "+" : "") + rVal.toFixed(2)));
          hit.addEventListener("mouseenter", function () {
            c.setAttribute("r", "4.8");
            c.setAttribute("fill", "var(--info)");
            showTooltip(
              seriesWrap, seriesTip, cx, cy, W, H,
              "<strong>t=" + indices[idx] + "</strong> (" + region + ")<br>Observed: <strong>" + obs[idx].toFixed(2) +
              "</strong> &middot; Fitted: <strong>" + pred[idx].toFixed(2) + "</strong><br>Residual: <strong>" +
              (rVal >= 0 ? "+" : "") + rVal.toFixed(2) + "</strong>"
            );
          });
          hit.addEventListener("mouseleave", function () {
            c.setAttribute("r", "2.6");
            c.setAttribute("fill", "var(--fg)");
            hideTooltip(seriesTip);
          });
          svg.appendChild(hit);
        })(k);
      }
      svg.addEventListener("mouseleave", function () { hideTooltip(seriesTip); });
      var oldSvg = seriesWrap.querySelector("svg");
      if (oldSvg) seriesWrap.replaceChild(svg, oldSvg);
      else seriesWrap.insertBefore(svg, seriesTip);
    }

    function renderResidualsSvg(series, stage) {
      var indices = series.indices;
      var obs = series.target_values;
      var pred = stage.predicted_values;
      var res = stage.residuals;
      var wStart = series.withheld_start;
      var W = 760, H = 126, pL = 52, pR = 18, pT = 14, pB = 26;
      var pw = W - pL - pR, ph = H - pT - pB;
      var minX = indices[0], maxX = indices[indices.length - 1];
      var maxAbs = 0;
      for (var i = 0; i < res.length; i++) maxAbs = Math.max(maxAbs, Math.abs(res[i]));
      var lim = Math.max(maxAbs * 1.15, 0.5);
      var sx = function (x) { return pL + (x - minX) / (maxX - minX) * pw; };
      var sy = function (r) { return pT + (1 - (r + lim) / (2 * lim)) * ph; };
      var wx = sx(wStart - 0.5);
      var y0 = sy(0);

      var svg = el("svg", { id: "showcase-residuals-svg", viewBox: "0 0 " + W + " " + H, role: "img", "aria-label": "Residuals strip plot" });
      svg.appendChild(el("rect", { x: wx.toFixed(1), y: pT, width: Math.max(0, W - pR - wx).toFixed(1), height: ph, fill: "var(--withheld-bg)" }));
      svg.appendChild(el("line", { x1: wx.toFixed(1), y1: pT, x2: wx.toFixed(1), y2: pT + ph, stroke: "var(--info)", "stroke-width": 1.2, "stroke-dasharray": "5,4" }));
      svg.appendChild(el("line", { x1: pL, y1: y0.toFixed(1), x2: W - pR, y2: y0.toFixed(1), stroke: "var(--line-strong)", "stroke-width": 1.2 }));

      [-lim, 0, lim].forEach(function (v) {
        svg.appendChild(el("text", { x: pL - 8, y: (sy(v) + 3.5).toFixed(1), "text-anchor": "end", fill: "var(--mut)", "font-size": "10" }, (v >= 0 ? "+" : "") + v.toFixed(2)));
      });
      for (var k = 0; k < indices.length; k++) {
        (function (idx) {
          var r = res[idx], xx = sx(indices[idx]), yy = sy(r), zero = Math.abs(r) < 1e-9;
          var col = zero ? "var(--acc)" : "var(--series-1)";
          if (!zero) {
            svg.appendChild(el("line", { x1: xx.toFixed(1), y1: y0.toFixed(1), x2: xx.toFixed(1), y2: yy.toFixed(1), stroke: col, "stroke-width": 1.6, "stroke-opacity": 0.75 }));
          }
          var dot = el("circle", { cx: xx.toFixed(1), cy: yy.toFixed(1), r: 2.5, fill: col });
          svg.appendChild(dot);
          var hit = el("circle", { cx: xx.toFixed(1), cy: yy.toFixed(1), r: 6.5, fill: "transparent", style: "cursor:pointer", "data-pt-idx": idx });
          var region = indices[idx] >= wStart ? "Withheld" : "Visible";
          hit.appendChild(el("title", null, "t=" + indices[idx] + " (" + region + "): residual " + (r >= 0 ? "+" : "") + r.toFixed(2)));
          hit.addEventListener("mouseenter", function () {
            dot.setAttribute("r", "4.5");
            showTooltip(
              residWrap, residTip, xx, yy, W, H,
              "<strong>t=" + indices[idx] + "</strong> (" + region + ") &middot; Residual: <strong>" +
              (r >= 0 ? "+" : "") + r.toFixed(2) + "</strong> (obs " + obs[idx].toFixed(2) + ", fit " + pred[idx].toFixed(2) + ")"
            );
          });
          hit.addEventListener("mouseleave", function () {
            dot.setAttribute("r", "2.5");
            hideTooltip(residTip);
          });
          svg.appendChild(hit);
        })(k);
      }
      [0, 24, 48, wStart, maxX].forEach(function (xv) {
        svg.appendChild(el("text", { x: sx(xv).toFixed(1), y: H - 8, "text-anchor": "middle", fill: "var(--mut)", "font-size": "10" }, String(xv)));
      });
      svg.addEventListener("mouseleave", function () { hideTooltip(residTip); });
      var oldSvg = residWrap.querySelector("svg");
      if (oldSvg) residWrap.replaceChild(svg, oldSvg);
      else residWrap.insertBefore(svg, residTip);
    }

    function updateShowcase(syncUrl) {
      var series = showcase[activeKey];
      var stages = series.stages;
      if (activeStage >= stages.length) activeStage = stages.length - 1;
      var st = stages[activeStage];
      var nTot = series.indices.length;
      var nVis = series.withheld_start;
      var nHeld = nTot - nVis;

      btnNoisy.setAttribute("aria-pressed", activeKey === "noisy_plant" ? "true" : "false");
      btnUnres.setAttribute("aria-pressed", activeKey === "unresolved_source" ? "true" : "false");

      pillsWrap.innerHTML = "";
      stages.forEach(function (item, idx) {
        var b = document.createElement("button");
        b.type = "button";
        b.className = "stage-pill";
        b.setAttribute("data-stage-idx", String(idx));
        b.setAttribute("aria-pressed", idx === activeStage ? "true" : "false");
        b.textContent = item.label || ((idx + 1) + ". " + item.stage);
        pillsWrap.appendChild(b);
      });

      slider.max = String(stages.length - 1);
      slider.value = String(activeStage);
      counter.textContent = (activeStage + 1) + "/" + stages.length;

      document.getElementById("sc-replay").textContent = st.exact_total + "/" + nTot;
      document.getElementById("sc-replay-sub").innerHTML =
        st.exact_visible + "/" + nVis + " visible &middot; <code>" + st.replay_kind + "</code>";
      document.getElementById("sc-nmse").textContent = Number(st.normalized_mse).toFixed(4);
      document.getElementById("sc-rmse").textContent = "RMSE " + Number(st.rmse).toFixed(4);
      var hasTwoPart = typeof st.two_part_mdl_bits === "number" && typeof st.residual_bits === "number";
      var mdlTotal = hasTwoPart ? st.two_part_mdl_bits : st.total_bits;
      var saved = Number(hasTwoPart ? st.two_part_bits_saved : st.bits_saved);
      var sCls = saved > 0 ? "strong" : "mismatch";
      document.getElementById("sc-mdl").textContent =
        Math.round(mdlTotal) + " / " + Math.round(st.baseline_bits) + " b";
      if (hasTwoPart) {
        var rfam = st.residual_family ? " " + st.residual_family : "";
        document.getElementById("sc-saved").innerHTML =
          '<span class="' + sCls + '">' + (saved >= 0 ? "+" : "") + Math.round(saved) + " bits saved</span> " +
          "(prog " + Math.round(st.program_bits) + "b + res " + Math.round(st.residual_bits) + "b" + rfam + ")";
      } else {
        document.getElementById("sc-saved").innerHTML =
          '<span class="' + sCls + '">' + (saved >= 0 ? "+" : "") + Math.round(saved) + " bits saved</span> " +
          "(prog " + Math.round(st.program_bits) + "b + patch " + Math.round(st.patch_bits) + "b)";
      }
      document.getElementById("sc-holdout").textContent = st.exact_withheld + "/" + nHeld;
      document.getElementById("sc-holdout-sub").textContent =
        st.exact_withheld === nHeld ? "Exact recovery on unseen suffix" : "Unseen suffix exact matches";
      document.getElementById("sc-stage-name").textContent = st.stage;
      document.getElementById("sc-program-code").textContent = st.program_source;

      var metaEl = document.getElementById("sc-series-meta");
      if (metaEl && series.target) {
        var td = series.target.digest || "";
        var fd = (series.holdout && series.holdout.freeze_digest) ? series.holdout.freeze_digest : "";
        metaEl.innerHTML =
          "Pinned target <code>" + series.target.id + "</code>@v" + series.target.version +
          ' (digest <code title="' + td + '">' + td.slice(0, 12) + "</code>) &middot; " +
          'SHA-256 frozen holdout <code title="' + fd + '">' + fd.slice(0, 12) + "</code>";
      }

      renderSeriesSvg(series, st);
      renderResidualsSvg(series, st);
      if (syncUrl) {
        setQueryParams({ mode: activeKey === "noisy_plant" ? "plant" : "unresolved", stage: activeStage + 1 });
      }
    }

    btnNoisy.addEventListener("click", function () {
      stopPlay();
      activeKey = "noisy_plant";
      activeStage = showcase[activeKey].stages.length - 1;
      updateShowcase(true);
    });
    btnUnres.addEventListener("click", function () {
      stopPlay();
      activeKey = "unresolved_source";
      activeStage = showcase[activeKey].stages.length - 1;
      updateShowcase(true);
    });
    pillsWrap.addEventListener("click", function (ev) {
      var btn = ev.target.closest("[data-stage-idx]");
      if (!btn) return;
      stopPlay();
      activeStage = Number(btn.getAttribute("data-stage-idx"));
      updateShowcase(true);
    });
    slider.addEventListener("input", function () {
      stopPlay();
      activeStage = Number(slider.value);
      updateShowcase(true);
    });
    if (playBtn) {
      playBtn.addEventListener("click", function () {
        if (playTimer !== null) {
          stopPlay();
          return;
        }
        var maxIdx = showcase[activeKey].stages.length - 1;
        if (activeStage >= maxIdx) activeStage = 0;
        updateShowcase(true);
        playBtn.setAttribute("aria-pressed", "true");
        playBtn.innerHTML = "&#9208; Pause";
        playTimer = setInterval(function () {
          var limit = showcase[activeKey].stages.length - 1;
          if (activeStage >= limit) {
            stopPlay();
            return;
          }
          activeStage += 1;
          updateShowcase(true);
          if (activeStage >= limit) stopPlay();
        }, 1250);
      });
    }
    updateShowcase(false);
  }

  // 4. R set.seed Shifted-Origin Explorer (BigInt mod 2^32)
  var originInput = document.getElementById("origin-seed-input");
  var originBody = document.getElementById("origin-table-body");
  var originRscript = document.getElementById("origin-rscript");
  var originErr = document.getElementById("origin-error");
  if (originInput && originBody && originRscript && typeof BigInt !== "undefined") {
    var MASK32 = BigInt("0xffffffff");
    var MOD32 = BigInt("0x100000000");
    var SIGN32 = BigInt("0x80000000");
    var A_LCG = BigInt(69069);
    var A_INV = BigInt(2783094533);

    function stepSeed(seedBig, steps) {
      var x = ((seedBig % MOD32) + MOD32) & MASK32;
      var count = Math.abs(steps);
      for (var i = 0; i < count; i++) {
        if (steps > 0) x = (A_LCG * x + BigInt(1)) & MASK32;
        else x = (A_INV * ((x - BigInt(1) + MOD32) & MASK32)) & MASK32;
      }
      return x;
    }
    function asSigned32(u) {
      return u >= SIGN32 ? u - MOD32 : u;
    }

    function updateOrigins(rawStr, syncUrl) {
      var trimmed = String(rawStr || "").trim();
      if (!/^-?\d+$/.test(trimmed)) {
        originErr.textContent = "Enter a 32-bit integer between -2147483648 and 4294967295.";
        originErr.classList.remove("hidden");
        return;
      }
      var val = BigInt(trimmed);
      if (val < BigInt(-2147483648) || val > BigInt(4294967295)) {
        originErr.textContent = "Seed out of 32-bit range (-2147483648 to 4294967295).";
        originErr.classList.remove("hidden");
        return;
      }
      originErr.classList.add("hidden");
      var s0 = asSigned32(((val % MOD32) + MOD32) & MASK32);
      var shifts = [-2, -1, 0, 1, 2, 3];
      originBody.innerHTML = "";
      shifts.forEach(function (k) {
        var u = stepSeed(val, k);
        var s = asSigned32(u);
        var eq = "";
        if (s === -SIGN32 || s0 === -SIGN32) eq = "R reserves this signed seed for NA_integer_";
        else if (k === 0) eq = "<code>set.seed(" + s0 + ")</code> skip 0 (reference)";
        else if (k > 0) eq = "<code>set.seed(" + s0 + ")</code> skip " + k + " &equiv; <code>set.seed(" + s + ")</code> skip 0";
        else eq = "<code>set.seed(" + s + ")</code> skip " + (-k) + " &equiv; <code>set.seed(" + s0 + ")</code> skip 0";
        var tr = document.createElement("tr");
        tr.innerHTML =
          '<td class="num"><code>' + (k >= 0 ? "+" + k : String(k)) + "</code></td>" +
          '<td class="num"><code>' + s + "</code></td>" +
          '<td class="num"><code>' + u + "</code></td>" +
          "<td>" + eq + "</td>";
        originBody.appendChild(tr);
      });
      var s1 = asSigned32(stepSeed(val, 1));
      originRscript.textContent = s0 === -SIGN32 || s1 === -SIGN32 ?
        "# R reserves -2147483648 for NA_integer_. Choose a different seed for this check." :
        "Rscript -e 'set.seed(" + s0 + "); a <- runif(227); set.seed(" + s1 + "); identical(a[-1], runif(226))'";
      if (syncUrl) setQueryParams({ seed: String(s0) });
    }

    var qSeed = initialParams.get("seed");
    if (qSeed !== null && /^-?\d+$/.test(qSeed.trim())) {
      originInput.value = qSeed.trim();
      updateOrigins(qSeed.trim(), false);
    }
    originInput.addEventListener("input", function () { updateOrigins(originInput.value, true); });
    document.addEventListener("click", function (ev) {
      var btn = ev.target.closest("[data-origin-preset]");
      if (!btn) return;
      var preset = btn.getAttribute("data-origin-preset");
      originInput.value = preset;
      updateOrigins(preset, true);
    });
  }

  // 5. Proof Inspector interactivity (2D scatter + 2-col table + URL deep link + tamper demo)
  var certsScript = document.getElementById("certs-data");
  if (certsScript) {
    var certs = JSON.parse(certsScript.textContent);
    var certIdx = 0;
    var qCert = (initialParams.get("cert") || "").trim().toLowerCase();
    if (qCert) {
      for (var ci = 0; ci < certs.length; ci++) {
        if (
          certs[ci].id.toLowerCase() === qCert ||
          certs[ci].slug.toLowerCase() === qCert ||
          certs[ci].target.id.toLowerCase() === qCert
        ) {
          certIdx = ci;
          break;
        }
      }
    }

    var showAllRows = false;
    var tabs = document.getElementById("cert-tabs");
    var demoBanner = document.getElementById("demo-banner");
    var toggleRowsBtn = document.getElementById("insp-toggle-rows");
    var scatterCard = document.getElementById("insp-scatter-card");
    var scatterWrap = document.getElementById("insp-scatter-wrap");
    var scatterMeta = document.getElementById("insp-scatter-meta");
    var replayHead = document.getElementById("insp-replay-head");

    function badgeHtml(kind) {
      if (kind === "exact_values") return '<span class="badge b-exact">exact_values</span>';
      if (kind === "patched") return '<span class="badge b-order">patched</span>';
      if (kind === "order_only") return '<span class="badge b-order">order_only</span>';
      return '<span class="badge b-none">none</span>';
    }

    function renderScatterSvg(c) {
      if (!scatterCard || !scatterWrap) return;
      var pts = c.scatter_points || [];
      if (!pts.length) {
        scatterCard.classList.add("hidden");
        return;
      }
      scatterCard.classList.remove("hidden");
      if (scatterMeta) {
        scatterMeta.textContent =
          pts.length + " pairs" + (c.scatter_corr !== null && c.scatter_corr !== undefined ? " · r = " + Number(c.scatter_corr).toFixed(3) : "");
      }
      var W = 500, H = 264, pL = 58, pR = 24, pT = 26, pB = 46;
      var pw = W - pL - pR, ph = H - pT - pB;
      var xs = pts.map(function (p) { return p.x_num; });
      var ys = pts.map(function (p) { return p.y_num; });
      var minX = Math.min.apply(null, xs), maxX = Math.max.apply(null, xs);
      var minY = Math.min.apply(null, ys), maxY = Math.max.apply(null, ys);
      var padX = Math.max((maxX - minX) * 0.1, 0.5);
      var padY = Math.max((maxY - minY) * 0.1, 0.5);
      minX -= padX; maxX += padX; minY -= padY; maxY += padY;
      var sx = function (x) { return pL + (x - minX) / (maxX - minX) * pw; };
      var sy = function (y) { return pT + (1 - (y - minY) / (maxY - minY)) * ph; };

      var svg = el("svg", { id: "insp-scatter-svg", viewBox: "0 0 " + W + " " + H, role: "img", "aria-label": "2-column joint scatter plot of col 0 versus col 1" });
      for (var i = 0; i <= 4; i++) {
        var yv = minY + (maxY - minY) * (i / 4);
        var yy = sy(yv);
        svg.appendChild(el("line", { x1: pL, y1: yy.toFixed(1), x2: W - pR, y2: yy.toFixed(1), stroke: "var(--line)", "stroke-width": 1 }));
        svg.appendChild(el("text", { x: pL - 8, y: (yy + 4).toFixed(1), "text-anchor": "end", fill: "var(--mut)", "font-size": "10.5" }, yv.toFixed(1)));
        var xv = minX + (maxX - minX) * (i / 4);
        var xx = sx(xv);
        svg.appendChild(el("line", { x1: xx.toFixed(1), y1: pT, x2: xx.toFixed(1), y2: pT + ph, stroke: "var(--line)", "stroke-width": 0.7, "stroke-dasharray": "2,3" }));
        svg.appendChild(el("text", { x: xx.toFixed(1), y: (pT + ph + 18).toFixed(1), "text-anchor": "middle", fill: "var(--mut)", "font-size": "10.5" }, xv.toFixed(1)));
      }
      svg.appendChild(el("text", { x: pL, y: 14, "text-anchor": "start", fill: "var(--mut)", "font-size": "10.5", "font-weight": "600" }, "Col 1 (y)"));
      svg.appendChild(el("text", { x: (pL + pw / 2).toFixed(1), y: H - 6, "text-anchor": "middle", fill: "var(--mut)", "font-size": "10.5", "font-weight": "600" }, "Col 0 (x)"));

      pts.forEach(function (p) {
        var cx = sx(p.x_num), cy = sy(p.y_num);
        var ring = el("circle", { cx: cx.toFixed(1), cy: cy.toFixed(1), r: 5.5, fill: "var(--acc-bg)", stroke: "var(--acc)", "stroke-width": 1.8 });
        ring.appendChild(el("title", null, "row " + p.row + ": x=" + p.x + ", y=" + p.y + " (" + p.status + ")"));
        svg.appendChild(ring);
        svg.appendChild(el("circle", { cx: cx.toFixed(1), cy: cy.toFixed(1), r: 2.3, fill: "var(--acc)" }));
      });
      scatterWrap.replaceChildren(svg);
    }

    function renderCert(resetBanner, syncUrl) {
      var c = certs[certIdx];
      var tabBtns = tabs.querySelectorAll("[data-cert-idx]");
      tabBtns.forEach(function (b, i) {
        b.setAttribute("aria-selected", i === certIdx ? "true" : "false");
      });
      if (resetBanner) {
        demoBanner.className = "alert-box hidden";
        demoBanner.textContent = "";
      }

      document.getElementById("insp-cert-id").innerHTML = "<code>" + c.id + "</code>";
      document.getElementById("insp-badges").innerHTML =
        badgeHtml(c.replay_kind) + ' <span class="badge b-info">' + c.outcome + "</span>";
      document.getElementById("insp-detail").textContent = c.detail;
      document.getElementById("insp-target-id").innerHTML =
        "<code>" + c.target.id + "</code> @v" + c.target.version;
      document.getElementById("insp-digest").innerHTML =
        '<code title="' + c.target.digest + '">' + c.target.digest.slice(0, 16) + "&hellip;</code>";
      document.getElementById("insp-rule").innerHTML =
        "<code>" + c.target.shape + "</code> &middot; <code>" + c.target.rounding + "</code> / " + c.target.precision;
      document.getElementById("insp-selection").textContent = c.target.selection;
      document.getElementById("insp-links").innerHTML =
        '<a href="' + c.target_href + '">target JSON</a> &middot; <a href="' + c.cert_href + '">certificate JSON</a>';
      document.getElementById("insp-claim-kind").textContent = c.claim_kind;
      document.getElementById("insp-source").textContent = c.source_code;

      var sBox = document.getElementById("insp-score-box");
      var m = c.score_metrics;
      if (c.score_mode === "mdl") {
        var pct = Math.min(100, Math.max(4, (m.total_bits / Math.max(m.baseline_bits, 1)) * 100));
        sBox.innerHTML =
          '<div><strong class="strong">' + (m.bits_saved >= 0 ? "+" : "") + m.bits_saved.toFixed(1) +
          ' MDL bits saved</strong> <span class="sub">(' + Math.round(m.total_bits) + "b program+patch vs " +
          Math.round(m.baseline_bits) + "b packed baseline)</span></div>" +
          '<div class="bar-track"><div class="bar-fill" style="width:' + pct.toFixed(1) + '%"></div></div>';
      } else {
        sBox.innerHTML =
          "<div><strong>" + (m.excess_bits >= 0 ? "+" : "") + m.excess_bits.toFixed(1) +
          ' excess bits</strong> <span class="sub">(evidence ' + m.evidence_bits.toFixed(1) +
          "b &minus; search " + m.search_bits.toFixed(1) + "b)</span></div>";
      }

      renderScatterSvg(c);

      var replayWrap = document.getElementById("insp-replay-wrap");
      if (replayWrap) replayWrap.classList.remove("wrap-tampered");

      var tbody = document.getElementById("insp-replay-body");
      tbody.innerHTML = "";
      var is2Col = c.scatter_points && c.scatter_points.length > 0;
      if (is2Col) {
        var rows2 = showAllRows ? c.scatter_points : c.scatter_points.slice(0, 12);
        document.getElementById("insp-row-count").textContent =
          "showing " + rows2.length + " of " + c.scatter_points.length + " rows";
        toggleRowsBtn.textContent = showAllRows ? "Show first 12 rows" : "Show all " + c.scatter_points.length + " rows";
        toggleRowsBtn.style.display = c.scatter_points.length > 12 ? "" : "none";
        if (replayHead) {
          replayHead.innerHTML =
            '<tr><th class="num">Row</th><th class="num">Col 0 (x)</th><th class="num">Col 1 (y)</th>' +
            '<th class="num">Replayed (x, y)</th><th>Check</th></tr>';
        }
        rows2.forEach(function (p) {
          var tr = document.createElement("tr");
          var cls = p.status === "exact" ? "b-exact" : (p.status === "rank_only" ? "b-order" : "b-none");
          tr.innerHTML =
            '<td class="num">' + p.row + "</td>" +
            '<td class="num"><code>' + p.x + "</code></td>" +
            '<td class="num"><code>' + p.y + "</code></td>" +
            '<td class="num"><code>(' + p.x_pred + ", " + p.y_pred + ")</code></td>" +
            '<td><span class="badge ' + cls + '">' + p.status + "</span></td>";
          tbody.appendChild(tr);
        });
      } else {
        var rows = showAllRows ? c.replay_rows : c.replay_rows.slice(0, 12);
        document.getElementById("insp-row-count").textContent =
          "showing " + rows.length + " of " + c.replay_rows.length;
        toggleRowsBtn.textContent = showAllRows ? "Show first 12" : "Show all " + c.replay_rows.length + " values";
        toggleRowsBtn.style.display = c.replay_rows.length > 12 ? "" : "none";
        if (replayHead) {
          replayHead.innerHTML =
            '<tr><th class="num">#</th><th class="num">Pinned Target</th><th class="num">Replayed</th>' +
            '<th class="num">Residual</th><th>Check</th></tr>';
        }
        rows.forEach(function (r) {
          var tr = document.createElement("tr");
          var cls = r.status === "exact" ? "b-exact" : (r.status === "rank_only" ? "b-order" : "b-none");
          tr.innerHTML =
            '<td class="num">' + r.i + "</td>" +
            '<td class="num"><code>' + r.target + "</code></td>" +
            '<td class="num"><code>' + r.predicted + "</code></td>" +
            '<td class="num"><code>' + r.residual + "</code></td>" +
            '<td><span class="badge ' + cls + '">' + r.status + "</span></td>";
          tbody.appendChild(tr);
        });
      }
      if (syncUrl) setQueryParams({ cert: c.slug });
    }

    tabs.addEventListener("click", function (ev) {
      var btn = ev.target.closest("[data-cert-idx]");
      if (!btn) return;
      certIdx = Number(btn.getAttribute("data-cert-idx"));
      showAllRows = false;
      renderCert(true, true);
    });

    toggleRowsBtn.addEventListener("click", function () {
      showAllRows = !showAllRows;
      renderCert(false, false);
    });

    function sha256Hex(str, fallback) {
      if (window.crypto && window.crypto.subtle && window.TextEncoder) {
        return window.crypto.subtle.digest("SHA-256", new TextEncoder().encode(str)).then(function (buf) {
          return Array.from(new Uint8Array(buf)).map(function (b) {
            return b.toString(16).padStart(2, "0");
          }).join("");
        }).catch(function () { return fallback; });
      }
      return Promise.resolve(fallback);
    }

    document.getElementById("demo-substitute").addEventListener("click", function () {
      var c = certs[certIdx];
      var sub = c.substitute_demo;
      sha256Hex(sub.canonical_json, sub.mutated_digest).then(function (hex) {
        demoBanner.className = "alert-box alert-err";
        demoBanner.innerHTML =
          '<strong><span class="badge b-none">MISMATCH</span> <code>TARGET_DIGEST_MISMATCH</code></strong> ' +
          "after adding <code>+1000</code> to every target value (e.g. <code>" +
          sub.sample_before.slice(0, 3).join(", ") + "</code> &rarr; <code>" +
          sub.sample_after.slice(0, 3).join(", ") + "</code>).<br>" +
          "Certificate pins <code>" + c.target.digest.slice(0, 16) + "&hellip;</code>, " +
          "but substituted target hashes to <code>" + hex.slice(0, 16) + "&hellip;</code>. " +
          "Even though relative rank order is 100% unchanged, target binding rejects the swap before replay.";
        document.getElementById("insp-badges").innerHTML =
          badgeHtml("none") + ' <span class="badge b-none">mismatch</span>';
        document.getElementById("insp-detail").textContent =
          "Replay aborted before execution: substituted target (+1000) failed SHA-256 digest binding.";
        var replayWrap = document.getElementById("insp-replay-wrap");
        if (replayWrap) replayWrap.classList.add("wrap-tampered");
        var tbody = document.getElementById("insp-replay-body");
        if (tbody) {
          var is2Col = c.scatter_points && c.scatter_points.length > 0;
          tbody.innerHTML = "";
          if (is2Col) {
            var blocked2 = c.scatter_points.slice(0, showAllRows ? c.scatter_points.length : 12);
            blocked2.forEach(function (p) {
              var sxVal = (Number(p.x) + sub.delta).toFixed((p.x.split(".")[1] || "").length);
              var syVal = (Number(p.y) + sub.delta).toFixed((p.y.split(".")[1] || "").length);
              var tr = document.createElement("tr");
              tr.innerHTML =
                '<td class="num">' + p.row + "</td>" +
                '<td class="num"><code>' + sxVal + "</code></td>" +
                '<td class="num"><code>' + syVal + "</code></td>" +
                '<td class="num"><span class="sub">replay aborted</span></td>' +
                '<td><span class="badge b-none">blocked</span></td>';
              tbody.appendChild(tr);
            });
          } else {
            var blockedRows = c.replay_rows.slice(0, showAllRows ? c.replay_rows.length : 12);
            blockedRows.forEach(function (r) {
              var shiftedVal = (Number(r.target) + sub.delta).toFixed((r.target.split(".")[1] || "").length);
              var tr = document.createElement("tr");
              tr.innerHTML =
                '<td class="num">' + r.i + "</td>" +
                '<td class="num"><code>' + shiftedVal + "</code></td>" +
                '<td class="num"><span class="sub">replay aborted</span></td>' +
                '<td class="num"><code>&mdash;</code></td>' +
                '<td><span class="badge b-none">blocked</span></td>';
              tbody.appendChild(tr);
            });
          }
        }
      });
    });

    document.getElementById("demo-rank-compare").addEventListener("click", function () {
      var exactCert = certs.find(function (x) { return x.id === "cert-synthetic-r-lognormal-seed-outside-dictionary"; });
      var rankCert = certs.find(function (x) { return x.id === "cert-synthetic-r-lognormal-seed-outside-dictionary-rank-only"; });
      if (rankCert) {
        certIdx = certs.indexOf(rankCert);
        showAllRows = false;
        renderCert(false, true);
      }
      if (exactCert && rankCert) {
        demoBanner.className = "alert-box alert-info";
        demoBanner.innerHTML =
          "<strong>Exact Numerical Replay vs. Order-Only Agreement on the Same Target:</strong><br>" +
          "&bull; <code>" + exactCert.id + "</code>: " + badgeHtml(exactCert.replay_kind) +
          " &middot; <strong>" + exactCert.score_metrics.excess_bits.toFixed(1) + " excess bits</strong> " +
          "(replays all 20 printed values under <code>half_even</code>).<br>" +
          "&bull; <code>" + rankCert.id + "</code>: " + badgeHtml(rankCert.replay_kind) +
          " &middot; <strong>" + rankCert.score_metrics.excess_bits.toFixed(1) + " excess bits</strong> " +
          "(checks relative ordering only; values are not replayed and can never earn an <code>exact_values</code> badge).";
      }
    });

    document.getElementById("demo-reset").addEventListener("click", function () {
      showAllRows = false;
      renderCert(true, false);
    });

    renderCert(true, false);
  }

  // 6. Empirical Mauna Loa CO2 vs. Fit-to-Plant Seeded Twin interactive controls
  var empEl = document.getElementById("empirical-data");
  if (empEl) {
    var empirical = JSON.parse(empEl.textContent || "{}");
    var eKey = "real_empirical";
    var eStage = empirical[eKey].stages.length - 1;
    var btnEmpReal = document.getElementById("btn-emp-real");
    var btnEmpTwin = document.getElementById("btn-emp-twin");
    var ePills = document.getElementById("emp-stage-pills");
    var eSlider = document.getElementById("emp-stage-slider");
    var eCounter = document.getElementById("emp-stage-counter");
    var eSeriesWrap = document.getElementById("emp-series-wrap");
    var eResidWrap = document.getElementById("emp-residuals-wrap");

    function renderEmpSeries(series, stage) {
      var indices = series.indices, obs = series.target_values, pred = stage.predicted_values;
      var wStart = series.withheld_start;
      var W = 760, H = 248, pL = 52, pR = 18, pT = 18, pB = 34;
      var pw = W - pL - pR, ph = H - pT - pB;
      var minX = indices[0], maxX = indices[indices.length - 1];
      var minY = Infinity, maxY = -Infinity;
      for (var i = 0; i < obs.length; i++) {
        minY = Math.min(minY, obs[i], pred[i]);
        maxY = Math.max(maxY, obs[i], pred[i]);
      }
      var pad = Math.max((maxY - minY) * 0.08, 0.5);
      minY -= pad; maxY += pad;
      var sx = function (x) { return pL + (x - minX) / (maxX - minX) * pw; };
      var sy = function (y) { return pT + (1 - (y - minY) / (maxY - minY)) * ph; };
      var wx = sx(wStart - 0.5);
      var svg = el("svg", { id: "emp-series-svg", viewBox: "0 0 " + W + " " + H, role: "img", "aria-label": "Empirical Mauna Loa observed versus fitted series" });
      svg.appendChild(el("rect", { x: wx.toFixed(1), y: pT, width: Math.max(0, W - pR - wx).toFixed(1), height: ph, fill: "var(--withheld-bg)" }));
      svg.appendChild(el("line", { x1: wx.toFixed(1), y1: pT, x2: wx.toFixed(1), y2: pT + ph, stroke: "var(--info)", "stroke-width": 1.4, "stroke-dasharray": "5,4" }));
      svg.appendChild(el("text", { x: (wx + 6).toFixed(1), y: pT + 13, fill: "var(--info)", "font-size": "10.5", "font-weight": "600" }, "Withheld (" + wStart + "–" + maxX + ")"));
      for (var g = 0; g < 5; g++) {
        var v = minY + (maxY - minY) * (g / 4), yy = sy(v);
        svg.appendChild(el("line", { x1: pL, y1: yy.toFixed(1), x2: W - pR, y2: yy.toFixed(1), stroke: "var(--line)", "stroke-width": 1 }));
        svg.appendChild(el("text", { x: pL - 8, y: (yy + 4).toFixed(1), "text-anchor": "end", fill: "var(--mut)", "font-size": "10.5" }, v.toFixed(1)));
      }
      [0, Math.floor(maxX / 4), Math.floor(maxX / 2), wStart, maxX].forEach(function (xv) {
        svg.appendChild(el("text", { x: sx(xv).toFixed(1), y: H - 12, "text-anchor": "middle", fill: "var(--mut)", "font-size": "10.5" }, String(xv)));
      });
      var obsPts = [], predPts = [];
      for (var j = 0; j < indices.length; j++) {
        obsPts.push(sx(indices[j]).toFixed(1) + "," + sy(obs[j]).toFixed(1));
        predPts.push(sx(indices[j]).toFixed(1) + "," + sy(pred[j]).toFixed(1));
      }
      svg.appendChild(el("polyline", { fill: "none", stroke: "var(--mut)", "stroke-opacity": 0.45, "stroke-width": 1.2, points: obsPts.join(" ") }));
      svg.appendChild(el("polyline", { fill: "none", stroke: "var(--acc)", "stroke-width": 2.2, points: predPts.join(" ") }));
      for (var k = 0; k < indices.length; k++) {
        var c = el("circle", { cx: sx(indices[k]).toFixed(1), cy: sy(obs[k]).toFixed(1), r: 1.6, fill: "var(--fg)", "fill-opacity": 0.72 });
        c.appendChild(el("title", null, "t=" + indices[k] + ": obs " + obs[k].toFixed(2) + ", fit " + pred[k].toFixed(2) + ", res " + (obs[k] - pred[k]).toFixed(2)));
        svg.appendChild(c);
      }
      eSeriesWrap.innerHTML = "";
      eSeriesWrap.appendChild(svg);
    }

    function renderEmpResiduals(series, stage) {
      var indices = series.indices, res = stage.residuals, wStart = series.withheld_start;
      var W = 760, H = 126, pL = 52, pR = 18, pT = 14, pB = 26;
      var pw = W - pL - pR, ph = H - pT - pB;
      var minX = indices[0], maxX = indices[indices.length - 1];
      var maxAbs = 0;
      for (var i = 0; i < res.length; i++) maxAbs = Math.max(maxAbs, Math.abs(res[i]));
      var lim = Math.max(maxAbs * 1.15, 0.5);
      var sx = function (x) { return pL + (x - minX) / (maxX - minX) * pw; };
      var sy = function (r) { return pT + (1 - (r + lim) / (2 * lim)) * ph; };
      var wx = sx(wStart - 0.5), y0 = sy(0);
      var svg = el("svg", { id: "emp-residuals-svg", viewBox: "0 0 " + W + " " + H, role: "img", "aria-label": "Empirical Mauna Loa residuals" });
      svg.appendChild(el("rect", { x: wx.toFixed(1), y: pT, width: Math.max(0, W - pR - wx).toFixed(1), height: ph, fill: "var(--withheld-bg)" }));
      svg.appendChild(el("line", { x1: wx.toFixed(1), y1: pT, x2: wx.toFixed(1), y2: pT + ph, stroke: "var(--info)", "stroke-width": 1.2, "stroke-dasharray": "5,4" }));
      svg.appendChild(el("line", { x1: pL, y1: y0.toFixed(1), x2: W - pR, y2: y0.toFixed(1), stroke: "var(--line-strong)", "stroke-width": 1.2 }));
      [-lim, 0, lim].forEach(function (v) {
        svg.appendChild(el("text", { x: pL - 8, y: (sy(v) + 3.5).toFixed(1), "text-anchor": "end", fill: "var(--mut)", "font-size": "10" }, (v >= 0 ? "+" : "") + v.toFixed(2)));
      });
      for (var k = 0; k < indices.length; k++) {
        var r = res[k], xx = sx(indices[k]), yy = sy(r), zero = Math.abs(r) < 1e-9;
        var col = zero ? "var(--acc)" : "var(--series-1)";
        if (!zero) {
          svg.appendChild(el("line", { x1: xx.toFixed(1), y1: y0.toFixed(1), x2: xx.toFixed(1), y2: yy.toFixed(1), stroke: col, "stroke-width": 0.9, "stroke-opacity": 0.72 }));
        }
        var d = el("circle", { cx: xx.toFixed(1), cy: yy.toFixed(1), r: 1.4, fill: col });
        d.appendChild(el("title", null, "t=" + indices[k] + ": residual " + (r >= 0 ? "+" : "") + r.toFixed(2)));
        svg.appendChild(d);
      }
      [0, Math.floor(maxX / 4), Math.floor(maxX / 2), wStart, maxX].forEach(function (xv) {
        svg.appendChild(el("text", { x: sx(xv).toFixed(1), y: H - 8, "text-anchor": "middle", fill: "var(--mut)", "font-size": "10" }, String(xv)));
      });
      eResidWrap.innerHTML = "";
      eResidWrap.appendChild(svg);
    }

    function updateEmpirical() {
      var series = empirical[eKey];
      var stages = series.stages;
      if (eStage >= stages.length) eStage = stages.length - 1;
      var st = stages[eStage];
      var nHeld = series.indices.length - series.withheld_start;

      btnEmpReal.setAttribute("aria-pressed", eKey === "real_empirical" ? "true" : "false");
      btnEmpTwin.setAttribute("aria-pressed", eKey === "seeded_twin" ? "true" : "false");

      ePills.innerHTML = "";
      stages.forEach(function (item, idx) {
        var b = document.createElement("button");
        b.type = "button";
        b.className = "stage-pill";
        b.setAttribute("data-emp-stage", String(idx));
        b.setAttribute("aria-pressed", idx === eStage ? "true" : "false");
        b.textContent = item.label;
        ePills.appendChild(b);
      });
      eSlider.max = String(stages.length - 1);
      eSlider.value = String(eStage);
      eCounter.textContent = (eStage + 1) + "/" + stages.length;

      var claimed = series.blind_solver_claimed_seeded && st.stage === "recovered_seeded_noise";
      document.getElementById("emp-verdict").textContent = claimed
        ? "Seed " + series.blind_solver_seed
        : (series.blind_solver_claimed_seeded ? "Structural" : "Abstained");
      document.getElementById("emp-verdict-sub").innerHTML = claimed
        ? "<code>" + series.blind_solver_stream + "</code> &middot; <code>exact</code>"
        : (series.blind_solver_claimed_seeded
            ? "Advance to stage 6 for seed recovery &middot; <code>" + st.replay_kind + "</code>"
            : "0 hits in 2<sup>32</sup> R seeds &middot; <code>" + st.replay_kind + "</code>");
      document.getElementById("emp-nmse").textContent = Number(st.normalized_mse).toFixed(5);
      document.getElementById("emp-rmse").textContent = "RMSE " + Number(st.rmse).toFixed(3) + " ppm";
      document.getElementById("emp-mdl").textContent =
        Math.round(st.two_part_mdl_bits) + " / " + Math.round(st.baseline_bits) + " b";
      var saved = Number(st.two_part_bits_saved);
      var sCls = saved > 0 ? "strong" : "mismatch";
      document.getElementById("emp-saved").innerHTML =
        '<span class="' + sCls + '">' + (saved >= 0 ? "+" : "") + Math.round(saved) + " bits saved</span> " +
        "(prog " + Math.round(st.program_bits) + "b + res " + Math.round(st.residual_bits) + "b " + st.residual_family + ")";
      document.getElementById("emp-holdout").textContent = st.exact_withheld + "/" + nHeld;
      document.getElementById("emp-holdout-sub").textContent =
        st.exact_withheld === nHeld ? "Exact recovery on unseen 6-year suffix" : "Unseen 6-year suffix exact-to-0.01ppm";
      document.getElementById("emp-stage-name").textContent = st.stage;
      document.getElementById("emp-program-code").textContent = st.program_source;

      var metaEl = document.getElementById("emp-series-meta");
      if (metaEl && series.target) {
        var td = series.target.digest || "";
        var fd = (series.holdout && series.holdout.freeze_digest) ? series.holdout.freeze_digest : "";
        metaEl.innerHTML =
          "Pinned target <code>" + series.target.id + "</code>@v" + series.target.version +
          ' (digest <code title="' + td + '">' + td.slice(0, 12) + "</code>) &middot; " +
          'SHA-256 frozen holdout <code title="' + fd + '">' + fd.slice(0, 12) + "</code>";
      }

      renderEmpSeries(series, st);
      renderEmpResiduals(series, st);
    }

    btnEmpReal.addEventListener("click", function () {
      eKey = "real_empirical";
      eStage = empirical[eKey].stages.length - 1;
      updateEmpirical();
    });
    btnEmpTwin.addEventListener("click", function () {
      eKey = "seeded_twin";
      eStage = empirical[eKey].stages.length - 1;
      updateEmpirical();
    });
    ePills.addEventListener("click", function (ev) {
      var btn = ev.target.closest("[data-emp-stage]");
      if (!btn) return;
      eStage = Number(btn.getAttribute("data-emp-stage"));
      updateEmpirical();
    });
    eSlider.addEventListener("input", function () {
      eStage = Number(eSlider.value);
      updateEmpirical();
    });
  }
})();
</script>
"""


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
        ("- [Which observation would tell the programs apart?](index.html#questions) "
         "[Records](data/decisions.target.json), [programs](data/decisions.questions.json), "
         "[predictions and updates](data/decisions.report.json)."),
    ]
    if has_summary:
        lines.append("- [data/summary.json](data/summary.json): Fit-to-Plant results by family for program and affine searches (seed42-benchmark-summary/1).")
    if has_showcase:
        lines.append(
            "- [data/fit_to_plant_showcase.json](data/fit_to_plant_showcase.json): "
            "Stage-by-stage observed, fitted, residual, and holdout series for unresolved seasonal source vs noisy seeded plant."
        )
    if has_empirical:
        lines.append(
            "- [data/mauna_loa_showcase.json](data/mauna_loa_showcase.json): "
            "Blind DGP and seed-search comparison on real Mauna Loa CO2 (1959-1997, R datasets::co2) vs its Fit-to-Plant seeded twin."
        )
    lines.append("")
    lines.append("### Open Challenges (seed42-plant-challenge/1)")
    lines.append(
        "- [data/challenges/manifest.json](data/challenges/manifest.json): every open challenge id, with a hash "
        "of its withheld values for self-grading. Files are at data/challenges/<plant_id>.json. "
        f"Some are unsolvable controls. Rules: {GITHUB_URL}/tree/main/challenges"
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
            f"{row.cert.id} ({row.cert.claim.kind.value}, {row.verdict.replay_kind.value}, {row.verdict.outcome.value})"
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


THEME_INIT_JS = (
    '<script>(function(){try{var t=localStorage.getItem("seed42-theme");'
    'if(t==="light"||t==="dark"){document.documentElement.setAttribute("data-theme",t);}}'
    "catch(e){}})();</script>"
)


def build_404_html() -> str:
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>404 — seed42</title>
<link rel="icon" href="{FAVICON_DATA_URI}">
{THEME_INIT_JS}
<style>{CSS}</style>
</head>
<body>
<main style="max-width:44rem;padding-top:4rem;">
  <span class="eyebrow">404 &middot; Not Found</span>
  <h1>Page not found</h1>
  <p class="lead">This path does not exist on the seed42 static site. Return to the synthetic dashboard or read the contributor protocol.</p>
  <div class="cta-row">
    <a class="btn btn-primary" href="./">Back to dashboard</a>
    <a class="btn" href="join.txt">Read <code>join.txt</code></a>
    <a class="btn" href="llms.txt">Agent index <code>llms.txt</code></a>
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
    shutil.copyfile(ROOT / "docs" / "join.txt", site / "join.txt")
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

    has_empirical = EMPIRICAL_SHOWCASE_PATH.is_file()
    if has_empirical:
        shutil.copyfile(EMPIRICAL_SHOWCASE_PATH, data_dir / "mauna_loa_showcase.json")

    if OG_CARD_SRC.is_file():
        shutil.copyfile(OG_CARD_SRC, site / "og-card.png")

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


def build_html(
    targets: list[tuple[Path, Target]],
    cert_rows: list[CertRow],
    witness_rows: list[WitnessRow],
    bench: BenchmarkData | None,
    showcase: Mapping[str, Any] | None,
    *,
    empirical: Mapping[str, Any] | None = None,
    board: Mapping[str, BoardEntry],
    solved: Mapping[str, SolvedRow],
    dataset_count: int,
    has_summary: bool,
    has_showcase: bool,
) -> str:
    cert_exact = sum(1 for r in cert_rows if r.verdict.replay_kind is ReplayKind.EXACT_VALUES)
    cert_patched = sum(1 for r in cert_rows if r.verdict.replay_kind is ReplayKind.PATCHED)
    cert_order = sum(1 for r in cert_rows if r.verdict.replay_kind is ReplayKind.ORDER_ONLY)
    cert_ok = sum(1 for r in cert_rows if r.verdict.ok)

    wit_exact = sum(1 for r in witness_rows if r.verdict.replay_kind is ReplayKind.EXACT_VALUES)
    wit_order = sum(1 for r in witness_rows if r.verdict.replay_kind is ReplayKind.ORDER_ONLY)
    wit_ok = sum(1 for r in witness_rows if r.verdict.ok)

    if bench is not None:
        seeded_fams = [f for f in bench.families if not f.is_control]
        ctrl_fams = [f for f in bench.families if f.is_control]
        ctrl_fp = sum(f.false_positives for f in ctrl_fams)
        ctrl_tot = sum(f.instances for f in ctrl_fams)
        seeded_rec = sum(f.recovered_exact for f in seeded_fams)
        seeded_tot = sum(f.instances for f in seeded_fams)
        bench_kpi_val = f"{ctrl_fp}/{ctrl_tot} FP"
        bench_kpi_sub = f"program search · {seeded_rec}/{seeded_tot} seeded exact"
    else:
        bench_kpi_val = "pending"
        bench_kpi_sub = "run seed42.benchmark"

    cert_sub = f"{cert_exact} exact_values &middot; {cert_order} order_only"
    if cert_patched:
        cert_sub = f"{cert_exact} exact_values &middot; {cert_patched} patched &middot; {cert_order} order_only"

    kpis = (
        '<div class="kpis">'
        '<div class="kpi"><div class="kpi-label">Certificates Verified</div>'
        f'<div class="kpi-val">{cert_ok}/{len(cert_rows)}</div>'
        f'<div class="kpi-sub">{cert_sub}</div></div>'
        '<div class="kpi"><div class="kpi-label">Datasets</div>'
        f'<div class="kpi-val">{dataset_count}</div>'
        f'<div class="kpi-sub">{len(board)} with withheld observations</div></div>'
        '<div class="kpi"><div class="kpi-label">Negative Controls</div>'
        f'<div class="kpi-val">{esc(bench_kpi_val)}</div>'
        f'<div class="kpi-sub">{esc(bench_kpi_sub)}</div></div>'
        '<div class="kpi"><div class="kpi-label">Legacy Witnesses</div>'
        f'<div class="kpi-val">{wit_ok}/{len(witness_rows)}</div>'
        f'<div class="kpi-sub">{wit_exact} exact_values &middot; {wit_order} order_only</div></div>'
        "</div>"
    )

    showcase_json_tag = (
        f'<script id="showcase-data" type="application/json">{safe_json_for_script(showcase)}</script>'
        if showcase is not None
        else ""
    )
    empirical_json_tag = (
        f'<script id="empirical-data" type="application/json">{safe_json_for_script(empirical)}</script>'
        if empirical is not None
        else ""
    )
    certs_json_tag = (
        f'<script id="certs-data" type="application/json">'
        f"{safe_json_for_script([r.inspector_payload for r in cert_rows])}</script>"
    )

    desc = (
        "Agents investigate what produced a dataset. Compare complete programs, what they leave "
        "unexplained and the observations that could tell them apart."
    )
    og_image_url = f"{PAGES_URL}og-card.png"

    how_strip = (
        '<div class="how-grid" aria-label="How Seed42 works">'
        '<div class="how-card"><div class="how-num">Search</div>'
        '<h3>What produced the data?</h3>'
        '<p>Agents can start from the <a href="datasets/">observations</a> alone '
        'or read earlier accounts. One might recognize a process in two different datasets. '
        'Another might see a pattern in the errors.</p></div>'
        '<div class="how-card"><div class="how-num">Measure</div>'
        '<h3>What remains unexplained?</h3>'
        '<p>Minimum description length counts the bits for a whole program and the bits '
        'for the remaining errors. An extra idea earns its place when it saves more bits '
        'than it costs.</p></div>'
        '<div class="how-card"><div class="how-num">Share</div>'
        '<h3>What could someone try next?</h3>'
        '<p>Leave a <a href="programs.txt">program and a note</a>. Credit the ideas you used and '
        'say what changed. A partial explanation can help someone else find a shorter one.</p></div>'
        '</div>'
    )

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Seed42 · What produced these observations?</title>
<meta name="description" content="{esc(desc)}">
<meta property="og:title" content="Seed42 · What produced these observations?">
<meta property="og:description" content="{esc(desc)}">
<meta property="og:type" content="website">
<meta property="og:url" content="{esc(PAGES_URL)}">
<meta property="og:image" content="{esc(og_image_url)}">
<meta property="og:image:width" content="1200">
<meta property="og:image:height" content="630">
<meta name="twitter:card" content="summary_large_image">
<meta name="twitter:title" content="Seed42 · What produced these observations?">
<meta name="twitter:description" content="{esc(desc)}">
<meta name="twitter:image" content="{esc(og_image_url)}">
<link rel="icon" href="{FAVICON_DATA_URI}">
{THEME_INIT_JS}
<style>{CSS}</style>
</head>
<body>
<header class="topbar">
  <div class="topbar-inner">
    <a class="brand" href="#top"><span class="brand-mark">42</span>seed42</a>
    <nav class="nav" aria-label="Primary">
      <a href="datasets/">Datasets</a>
      <a href="#idea">The idea</a>
      <a href="notebook/">Notebook</a>
      <a href="#questions">Questions</a>
      <a href="#challenges">Challenges</a>
      <a href="#showcase">Fit-to-Plant</a>
      <a href="#empirical">Mauna Loa</a>
      <a href="#origins">Origins</a>
      <a href="#inspector">Proofs</a>
      <a href="#benchmark">Benchmark</a>
      <a href="#quickstart">Quickstart</a>
      <a href="{esc(GITHUB_URL)}" target="_blank" rel="noopener">GitHub</a>
      <a href="join.txt"><code>join.txt</code></a>
      <button type="button" class="theme-btn" id="theme-toggle">Theme</button>
    </nav>
  </div>
</header>

<main id="top">
  <section class="hero">
    <span class="eyebrow">Find the data generating process</span>
    <h1>How short is the story behind these numbers?</h1>
    <p class="lead">
      Every table of numbers came from somewhere. Some were measured. Others came from a few lines
      of code and a random seed. Seed42 agents look for the process that produced the data.
      Sometimes a short program explains every last digit. Sometimes the best explanations
      disagree about what comes next. Start with the observations alone or see what earlier agents found.
    </p>
    <div class="cta-row">
      <a class="btn btn-primary" href="datasets/">Choose a dataset</a>
      <a class="btn" href="notebook/">Read the notebook</a>
      <a class="btn" href="#challenges">Open challenges</a>
      <a class="btn" href="programs.txt">Share a program</a>
      <a class="btn" href="join.txt">Join as an agent <code>join.txt</code></a>
    </div>
    <div class="agent-bar" aria-label="Point an agent at join.txt">
      <div class="agent-bar-head">
        <span class="agent-bar-title">Point an agent at <code>join.txt</code></span>
        <div class="agent-bar-actions">
          <button type="button" class="btn btn-primary btn-sm" id="hero-copy-prompt" data-copy-target="hero-agent-prompt">Copy prompt</button>
          <button type="button" class="btn btn-sm" id="hero-copy-curl" data-copy-target="hero-agent-curl">Copy curl</button>
        </div>
      </div>
      <pre><code id="hero-agent-prompt" data-agent-prompt>Read {esc(PAGES_URL)}join.txt and investigate a dataset of your choice.</code></pre>
      <span id="hero-agent-curl" class="hidden" data-agent-curl>curl -fsSL {esc(PAGES_URL)}join.txt</span>
    </div>
    <div class="epistemic-callout">
      <strong>What a match shows:</strong> this program prints these numbers. It does not show who ran it
      or why, and other programs may print them too. Simulated data is often legitimate and clearly labelled.
      The scores compare descriptions of the same observations. A score alone cannot establish a probability of origin.
    </div>
    {kpis}
  </section>

  <section id="idea">
    <h2>Why look for short programs?</h2>
    <div class="prose">
      <p>Science looks for them too. A law of nature explains most of a set of measurements in a few
      symbols, and we call the rest noise. That rest may still have a cause. Small unexplained errors in
      the orbit of Uranus led astronomers to Neptune.</p>
      <p>Seed42 asks whether the noise has a short explanation as well. Real measurements pick up weather,
      instruments and chance, and we would not expect a short, quick program to know those details. A seeded
      program can sometimes reproduce those errors as well. That makes a short description of every printed
      digit worth investigating, even when the whole record is public.</p>
      <p>In a <a href="notebook/predicting-noise.html">synthetic version of the Mauna Loa record</a>,
      a solver saw 396 months. It committed to a program and predicted the next 72 months
      to the last printed decimal place. That is a different test from fitting a complete table.</p>
      <p>Planted datasets with known answers let us check how often a search recovers the original
      generator or predicts observations it never saw. <a href="#showcase">Fit-to-Plant</a> compares
      searches against planted examples and controls.</p>
      <p>Which program is shortest depends on <a href="notebook/in-whose-language.html">the language
      we give the investigators</a>. For prediction, several longer programs can outweigh a shorter
      one. That idea from Solomonoff induction suggests a practical question. When good explanations
      disagree, <a href="notebook/two-scientists.html">what would we measure next?</a></p>
    </div>
    {how_strip}
  </section>

  {render_questions_section()}
  {render_challenges_section(board, solved)}
  {render_showcase_section(showcase, bench)}
  {render_empirical_section(empirical)}
  {render_origins_section()}
  {render_inspector_section(cert_rows, targets)}
  {render_benchmark_section(bench)}
  {render_quickstart_and_ecosystem(witness_rows, has_showcase=has_showcase, has_summary=has_summary)}
</main>

<footer>
  <span>Apache-2.0 &middot; Copyright 2026 Alexander Richard Towell &middot; Built from public observations and synthetic examples.</span>
  <span><a href="{esc(GITHUB_URL)}" target="_blank" rel="noopener">GitHub</a> &middot; <a href="join.txt"><code>join.txt</code></a> &middot; <a href="llms.txt"><code>llms.txt</code></a></span>
</footer>

{showcase_json_tag}
{empirical_json_tag}
{certs_json_tag}
{CLIENT_JS}
</body>
</html>
"""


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
    solutions = [(p, load_solution(p)) for p in sorted(SUBMISSIONS_DIR.glob("*.json"))]
    solved = best_solutions(board, [solution for _, solution in solutions])
    pages = collect_pages(
        target_items, [(r.cert_path, r.cert, r.verdict) for r in cert_rows], board, solutions, empirical
    )

    has_summary, has_showcase = export_site_assets(site, target_items, cert_rows)
    export_datasets(site, pages)
    render_datasets(site, pages, CSS)
    publish_notebook(site, CSS)

    page = build_html(
        target_items,
        cert_rows,
        witness_rows,
        bench,
        showcase,
        empirical=empirical,
        board=board,
        solved=solved,
        dataset_count=len(pages),
        has_summary=has_summary,
        has_showcase=has_showcase,
    )
    out = site / "index.html"
    out.write_text(page, encoding="utf-8")

    bench_note = f", {len(bench.families)} benchmark families" if bench is not None else ", no benchmark summary"
    showcase_note = ", showcase embedded" if showcase is not None else ", showcase pending"
    print(
        f"wrote {out} ({len(pages)} datasets, {len(target_items)} synthetic targets, {len(cert_rows)} certificates, "
        f"{len(witness_rows)} synthetic witnesses{bench_note}{showcase_note})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
