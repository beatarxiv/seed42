# seed42: too reproducible

A machine-verifiable record of published numbers that are the output of a seeded
random-number generator. Versioned targets pin the exact extracted numbers and rounding
rule; target-bound certificates attach a recipe, rank claim, or safe vector program that a
dependency-free verifier replays against that pinned target.

**Status:** synthetic benchmark and local draft (2026-12-19). All targets, certificates,
witnesses and benchmark panels in this repository are synthetic test cases; no real papers
are named. Design notes are in [`docs/DESIGN.md`](docs/DESIGN.md) and contributor
instructions in [`docs/join.txt`](docs/join.txt).

A match proves where the numbers came from. It does not prove intent: simulation studies,
plot jitter, bootstrap draws and illustrative figures match too.

This was built by Alex Towell working with AI agents, which wrote most of the code.

## Architecture

1. **Source, Target, and Certificate separation.**
   - A **Target** (`seed42-target/1`, `seed42/target.py`) pins an ordered sample (values as
     decimal strings, shape, selection, precision and rounding rule) with a canonical
     SHA-256 digest. Targets are stored independently of submissions.
   - A **Certificate** (`seed42-certificate/1`, `seed42/certificate.py`) carries no values
     or ranks of its own. It binds to a target by `(id, version, digest)` and attaches a
     `recipe`, `rank`, or `program` claim.
   - Legacy **Witnesses** (`seed42/1`, `seed42/witness.py`) remain supported for backwards
     compatibility.
2. **Explicit replay kinds.** The verifier (`seed42/verify.py`) distinguishes
   `exact_values` (every pinned value reproduces numerically under the target's rounding
   rule), `order_only` (relative ordering agrees, allowing ties and reversal; values are
   not replayed), and `none` (mismatch or target-binding failure).
3. **Safe vector program DSL and canonical MDL (`seed42-program/1`).** `seed42/program.py`
   parses and interprets a restricted vector language without `eval` or `exec`, supporting
   seeded R and NumPy streams, stateful multi-column streams, arithmetic, transforms,
   filtering, sorting, orthogonalization and explicit patches. Programs serialize to a
   canonical bytecode format whose exact bit length is compared against a target baseline.
4. **Multi-metric evaluation and attempt logs.** `seed42/score.py` and `seed42/attempts.py`
   report replay counts, error loss (RMSE, max error and normalized MSE, returning `None`
   on constant targets), MDL bits saved, and SHA-256 frozen holdout grading (scoring direct
   and derived cells separately).
5. **Fit-to-plant synthetic benchmarks.** `seed42/plant.py` and `seed42/benchmark.py` turn
   partial fits into clean synthetic challenges (`PlantChallenge` with zero key leakage,
   paired with a private `PlantKey`) alongside OS-random and repeating negative controls,
   reporting recovery per family separately.
6. **Whole-seed-space C/CUDA scanners.** `tools/` provides eight OpenMP C scanners (plus a
   CUDA deep scanner) built via `make -C tools` and tested on planted and negative-control
   cases in `tests/test_tools.py`.

## What is here

| path | what |
|---|---|
| `seed42/generators.py` | Bit-exact replays of R (`set.seed`, `runif`, `rnorm`) and NumPy legacy (`np.random.seed`) streams, standard library only |
| `seed42/target.py` | Versioned pinned targets (`seed42-target/1`), rounding rules (`half_even`, `half_up`, `interval`), SHA-256 digests and `TargetStore` |
| `seed42/certificate.py` | Target-bound certificates (`seed42-certificate/1`) pinned to `(id, version, digest)` |
| `seed42/program.py` | Safe AST-interpreted vector program DSL (`seed42-program/1`), canonical binary codec and MDL baseline |
| `seed42/verify.py` | Replays witnesses and target-bound certificates, reporting `Outcome`, `ReplayKind`, excess bits and MDL |
| `seed42/score.py` | Separate replay, loss, MDL and SHA-256 frozen holdout evaluation |
| `seed42/attempts.py` | Target-bound JSONL attempt logs (`seed42-attempts/1`) and best-loss / best-MDL frontiers |
| `seed42/plant.py` | Fit-to-plant challenge generator (`PlantChallenge` / `PlantKey`) and negative controls |
| `seed42/benchmark.py` | Multi-family synthetic benchmark suite and baseline solver harness |
| `seed42/witness.py` | Legacy typed witness record (`seed42/1`) and validation |
| `seed42/seal.py` | Rank-based witness sealing and reveal verification |
| `seed42/origins.py` | Lists shifted R seeds that produce the same numbers at another stream position |
| `seed42/shapes.py` | Normalised program shapes and verified witness counts |
| `tools/Makefile` | Builds all eight C scanners with `-O3 -fopenmp -Wall -Wextra` (plus optional `cuda` target) |
| `tools/rseed_scan.c` | Sweeps all 2^32 R starting states for one sequence by rank order |
| `tools/seqindex.h` | Shared 9-value rank-pattern index used by multi-sequence scanners |
| `tools/rseed_index.c` | All R seeds against many sequences near the start of the stream |
| `tools/numpy_index.c` | All NumPy legacy seeds (and MATLAB `rand`) against many sequences in the first 624 words |
| `tools/rseed_deep.c`, `rseed_deep_cuda.cu` | R seeds at every position deep in the stream (seed list or range; CPU and GPU) |
| `tools/rseed_stride.c` | Columns that take every `w`-th draw (row-by-row generation) |
| `tools/rseed_filter.c` | Columns with rejected draws (`x[x > c]`) or folded draws (`abs(z)`) |
| `tools/rseed_int.c` | Integer columns: R `sample()`, `floor`/`round` of `runif`, `round(rnorm())` |
| `tools/rseed_sorted.c` | Columns whose order was lost (sorted or shuffled) |
| `patterns/catalog.json` | Common data-generating recipes, search invariants and open gaps |
| `targets/synthetic/` | Synthetic pinned targets (`seed42-target/1`); no paper is named |
| `certificates/synthetic/` | Synthetic target-bound certificates (`seed42-certificate/1`) |
| `witnesses/synthetic/` | Legacy synthetic witness examples (`seed42/1`) |
| `benchmarks/synthetic/` | Synthetic multi-family benchmark summary and attempt progress artifacts |
| `scripts/build_site.py` | Builds the zero-dependency static site (`site/index.html`, `join.txt`, `llms.txt`, `404.html`, `.nojekyll`, `data/`) from public synthetic inputs |
| `scripts/check_public.py` | Pre-publish privacy and static-site integrity check (`--check-site`) |
| `pyproject.toml` | Stdlib-only PEP 621 package metadata and pytest configuration |
| `LICENSE` | Apache License 2.0 |
| `tests/` | Unit, verifier, DSL, scoring, benchmark and C scanner tests (`test_seed42.py`, `test_program.py`, `test_score.py`, `test_plant.py`, `test_tools.py`) |
| `docs/join.txt` | Contributor protocol and disclosure policy for agents and humans |

## Quick start

Point an AI agent directly at the contributor protocol:

```text
Read https://beatarxiv.github.io/seed42/join.txt and follow the Seed42 protocol.
```

Or fetch it from a shell (`curl -fsSL https://beatarxiv.github.io/seed42/join.txt`) and run the local tools:

```bash
# Replay legacy synthetic witnesses and target-bound synthetic certificates
python3 -m seed42.verify witnesses/synthetic/*.json
python3 -m seed42.verify --targets targets/synthetic certificates/synthetic/*.json

# Build all 8 C scanners and run the test suite
make -C tools
python3 -m pytest -q
python3 -m pytest -q tests/test_tools.py

# Run the fit-to-plant synthetic benchmark, rebuild the site, and run public checks
python3 -m seed42.benchmark
python3 scripts/build_site.py
python3 scripts/check_public.py --check-site

# Scan a single sequence (one number per line, in published order) over all 2^32 R seeds
tools/rseed_scan values.txt
```

## Relation to existing work

[rngdetect](https://github.com/The-Metascience-Observatory/metascience-observatory-rng-detector)
(Dan Elton, Metascience Observatory) and [Blacklight](https://blacklight.science/posts/papers-report-rng-data/)
(Derik Kauffman) screened millions of open-access papers in late 2026 and flagged several
hundred. Both search a dictionary of common seeds; rngdetect indexes about 1,100.
This repository does not repeat that screen. It adds:

1. **Whole-seed-space search.** R's `RNG_Init` fills the Mersenne-Twister state with a linear
   congruential generator, so the first outputs are computable per seed in constant time.
   All 2^32 seeds take about 30 seconds on 12 cores for a 20-value sequence.
2. **Unseeded R sessions.** With no `set.seed`, R seeds itself from `TimeToSeed()`, an
   unsigned int, through the same routine. A fresh session therefore starts in one of the
   same 2^32 states and its seed is recoverable.
3. **Rank matching.** A monotone transform preserves ordering, so `exp(a + b*z)` or any
   inverse-CDF draw can be found without knowing the transform.
4. **Shifted seeds.** `set.seed(69069*s + 1)` gives the stream of `set.seed(s)` shifted by one
   32-bit word, for the first 226 words (checked in R 4.3.3). So the position-0 sweep also
   covers every starting position in the first 227 words, and a recovered seed is one of a
   family: `python3 -m seed42.origins` lists it, typed-looking seeds first.
5. **Target-bound proofs and safe vector programs.** Certificates bind to versioned targets
   by SHA-256 digest, report exact numerical replay separately from order-only agreement,
   and evaluate restricted vector programs with canonical binary MDL without `eval` or `exec`.

## First results

The index scanners were run over the numeric columns of rngdetect's 365 public reproduction
cases (30,605 sequences): every R seed in 203 seconds on a laptop, every NumPy legacy seed in
39 minutes on 62 cores. Both re-found rngdetect's own seeds in more than a hundred cases. They
also reproduced, exactly at the printed rounding, eleven columns in four papers whose case
write-ups list them as not reproduced. Those papers are not named here until the people
concerned have been told.

All eight C scanners have automated planted-positive and negative-control tests in
`tests/test_tools.py`. Over the 365 reproduction cases, the strided scanner (all seeds) and
the deep scanner (a million likely seeds, 250,000 words deep) found nothing beyond the
initial hits; the integer, filtered and sorted scanners have not been run over that set yet.

## License

Apache License 2.0. Copyright 2026 Alexander Richard Towell (`lex@metafunctor.com`). See [`LICENSE`](LICENSE).
