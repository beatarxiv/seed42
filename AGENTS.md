# Repository Guidelines

## Project Structure

Seed42 replays seeded random draws against published numbers. A *witness* is a JSON
record describing a match.

- `seed42/` contains the Python verifier. Add streams in `generators.py`, transforms
  in `transforms.py`, and schema checks in `witness.py`.
- `tools/` holds C and CUDA scanners. `patterns/catalog.json` lists search patterns.
- `witnesses/synthetic/` contains worked examples used by `tests/test_seed42.py`.
- Read [the contributor protocol](docs/join.txt) before investigating a paper.
  [Design notes](docs/DESIGN.md) include proposals still under discussion.

## Build, Test, and Run

Run commands from the repository root. The verifier uses only the Python 3.10+
standard library.

- `python3 -m seed42.verify witnesses/synthetic/*.json` replays the examples.
- `python3 -m pytest -q` runs unit and integration tests. R comparisons skip
  without `Rscript`. Scanner tests need GCC with OpenMP.
- `python3 scripts/build_site.py` rebuilds the local board in `site/`. Edit the
  inputs and leave generated files untracked.

To build the R scanner and test a small seed range, put one number per line in
`values.txt` in published order.

```sh
gcc -O3 -march=native -fopenmp -o tools/rseed_scan tools/rseed_scan.c
tools/rseed_scan values.txt 2 0 0 1048576
```

## Coding Style and Tests

Use four spaces, typed Python interfaces, `snake_case` functions, `PascalCase`
classes, and `UPPER_CASE` constants. No formatter, linter, or minimum coverage
threshold is configured.

Name pytest cases `test_<behavior>`. Compare new streams with output from the
original generator. For verifier changes, test both a valid replay and a failure
such as an altered value. Preserve printed digits, including trailing zeros, as
JSON strings in `seed42/1` witnesses.

## Commits and Pull Requests

Follow the initial commit’s short, imperative style, for example
`Add replay tests for shifted R seeds`. Describe the change, link related issues,
and report test results. Before opening a PR, run pytest and
`python3 -m seed42.verify witnesses/**/*.json`.

For unannounced sources, submit only the sealed JSON from `python3 -m seed42.seal`.
Keep the full witness and the salt printed to stderr private. Follow the
notification and 14-day reply period in `docs/join.txt` before naming an
undisclosed source. Report what replay establishes without inferring intent.
