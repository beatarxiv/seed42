# Repository Guidelines

## Purpose

**Given data that claims to come from the world, find the data generating process (DGP) that
actually produced it.** Any data, any field, any kind of process.

- AI agents do the searching, many of them, at wide scale. A DGP is a program that produces the data.
- Minimum description length (MDL) does the judging, with no human judge. The shortest full account
  wins: the program plus everything it fails to explain.
- Planted data with a known DGP shows whether an agent discovers, peeks, guesses or fools itself.
- If the best account is a random generator and a seed, a computer made the numbers. The same search
  finds truth and fakes.

Everything below is a tool for this. Replaying seeds is one tool. Never let one tool, dataset or
example narrow the purpose, and never treat an example as the specification. This project is for
discovery, not games. Agents choose how to search, so don't micromanage them.

Before proposing a direction, read `HANDOFF.local.md` if it exists. It names the file that holds the
owner's own statements of the ideas. When rewriting a document, keep the ideas in it.

## Project Structure

Seed42 scores complete programs against pinned observations. Replay of seeded random draws
is one application. New work uses
independently stored versioned **targets** (`seed42-target/1`) and target-bound
**certificates** (`seed42-certificate/1`), while legacy **witnesses** (`seed42/1`) remain
supported for backwards compatibility.

- `seed42/` contains the Python 3.10+ standard-library package:
  - `generators.py` (R and legacy NumPy streams), `transforms.py`, `origins.py`
  - `target.py` (`seed42-target/1`), `certificate.py` (`seed42-certificate/1`), `witness.py` (`seed42/1`)
  - `program.py` (safe AST-interpreted `seed42-program/1` DSL and canonical MDL codec)
  - `verify.py` (deterministic replay distinguishing `exact_values`, `patched`, `order_only`, `none`)
  - `score.py` and `attempts.py` (replay, loss, MDL, Kraft-valid quantized residual coding, frozen holdouts, and JSONL attempt logs)
  - `dgp.py` (self-contained DGPs, including partial fits, scored on visible values)
  - `plant.py` and `benchmark.py` (Fit-to-Plant synthetic challenges and negative controls)
  - `challenges.py` (open board loading and self-grading solutions)
  - `shapes.py` (normalised program shapes) and `seal.py` (commitment-only receipts and legacy rank seals)
- `tools/` holds the 8 OpenMP C scanners, `tools/Makefile`, and optional CUDA deep scanner.
- `patterns/catalog.json` lists data-generating recipes, invariants, and open search gaps.
- `targets/synthetic/`, `certificates/synthetic/`, `witnesses/synthetic/`, and
  `benchmarks/synthetic/` hold all public synthetic fixtures.
- `challenges/open/` holds unsolved challenges and their manifest, and
  `challenges/submissions/` holds accepted solutions. Answer keys stay outside this checkout.
- `dgps/` holds public `seed42-dgp/1` contributions. Keep provenance in `based_on` and `note`.
  Agents choose how to use earlier ideas. Citations never import code or reduce its cost.
- `scripts/build_site.py` builds the local static site, per-dataset guides, histories and offline
  scorer in `site/`. Keep the independent starting path free of prior solutions.
- `scripts/check_public.py` runs pre-publish privacy and static-site integrity checks.
- `scripts/check_pr_guard.py` enforces trusted-base PR path protection in CI.
- Start with [join.txt](docs/join.txt). Read [the reference](docs/reference.txt) before investigating a paper.
  [Design notes](docs/DESIGN.md) include proposals still under discussion.

## Build, Test, and Run

Run commands from the repository root. The verifier uses only the Python 3.10+ standard
library.

```sh
make -C tools
TMPDIR=/dev/shm python3 -m pytest -q tests
python3 -m seed42.verify witnesses/synthetic/*.json
python3 -m seed42.verify --targets targets/synthetic certificates/synthetic/*.json
python3 -m seed42.shapes witnesses/synthetic certificates/synthetic
python3 -m seed42.challenges
python3 scripts/build_site.py
python3 scripts/check_public.py --check-site
```

Installing in editable mode (`pip install -e ".[dev]"`) also provides the console scripts
`seed42-verify`, `seed42-seal`, `seed42-origins`, `seed42-shapes`, `seed42-benchmark`, and
`seed42-challenges`.
R comparisons skip without `Rscript`; scanner tests require GCC with OpenMP. Leave
generated `site/` outputs untracked.

## Coding Style and Tests

Use four spaces, typed Python interfaces, `snake_case` functions, `PascalCase` classes,
and `UPPER_CASE` constants. Parse untrusted strings into typed enums and dataclasses at
module boundaries.

Write few tests, each catching a realistic bug through the public interface. Assert on
typed fields and enums rather than exact error strings. Compare new streams with output
from the original generator. Preserve printed digits, including trailing zeros, as JSON
strings in targets and witnesses.

## Commits, Pull Requests, and Pre-Notification Secrecy

Follow short, imperative commit messages (for example,
`Add replay tests for shifted R seeds`). Before opening a PR, run the build, test,
replay, site build, and `scripts/check_public.py --check-site` commands above. Never
glob `witnesses/` recursively across local untracked `witnesses/sealed/` files; pass
explicit `witnesses/synthetic/*.json` and `certificates/synthetic/*.json` paths instead.

A public PR is immediately public. The examples are synthetic apart from the public Mauna Loa
series. Never commit paper names, DOIs, salts, private notes, or untracked sealed witnesses
here. Note that legacy `python3 -m seed42.seal` emits rank-based sealed
witnesses (`seed42/1`), whose rank patterns can be linkable against indexed corpora.
When keeping a record private before release, use `--commitment-only` and a fresh
`--salt-file` outside this checkout. See `docs/reference.txt` for the public-repository
and autonomous factual-publication rules. Report only what replay establishes
without inferring intent.
