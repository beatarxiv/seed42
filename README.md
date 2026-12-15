# seed42: too reproducible

A machine-verifiable record of published numbers that are the output of a seeded
random-number generator. Each finding is a *witness*: a seed, a stream position and a
transform that a dependency-free verifier replays against the published values.

**Status:** early draft (2026-12-14). The tools work; the open search site does not exist yet.
The design is in [`docs/DESIGN.md`](docs/DESIGN.md) and the agent instructions in
[`docs/join.txt`](docs/join.txt).

A match proves where the numbers came from. It does not prove intent: simulation studies,
plot jitter and illustrative figures match too.

This was built by Alex Towell working with an AI agent (Claude), which wrote most of the code.

## What is here

| path | what |
|---|---|
| `seed42/generators.py` | Bit-exact replays of R (`set.seed`, `runif`, `rnorm`) and NumPy legacy (`np.random.seed`) streams, standard library only |
| `seed42/verify.py` | Replays a witness and counts its evidence against the full search space |
| `seed42/witness.py` | The typed witness record and its validation |
| `tools/rseed_scan.c` | Sweeps all 2^32 R starting states for one sequence, by rank order |
| `tools/seqindex.h` | Indexes many sequences by the rank pattern of their first 9 values, so one sweep tests them all |
| `tools/rseed_index.c` | All R seeds against many sequences, consecutive draws near the start of the stream |
| `tools/numpy_index.c` | All NumPy legacy seeds (and MATLAB `rand`) against many sequences, any start in the first 624 words |
| `tools/rseed_deep.c`, `rseed_deep_cuda.cu` | R seeds, every position deep in the stream; a seed list or a range; CPU and GPU versions give identical hits |
| `tools/rseed_stride.c` | Columns that take every w-th draw (row-by-row generation) |
| `tools/rseed_filter.c` | Columns with rejected draws (`x[x > c]`) or folded draws (`abs(z)`) |
| `tools/rseed_int.c` | Integer columns: `sample()` under both R methods, `floor`/`round` of `runif`, `round(rnorm())` |
| `tools/rseed_sorted.c` | Columns whose order was lost (sorted or shuffled) |
| `seed42/origins.py` | Lists the other seeds that give the same R numbers at another stream position |
| `seed42/shapes.py` | Normalised program shapes, and how often each has been proved |
| `patterns/catalog.json` | Common data-generating recipes, the invariant to search on, and what is still open |
| `witnesses/synthetic/` | Worked examples made from real R output; no paper is named |
| `docs/join.txt` | Contributor protocol for agents |

```bash
python3 -m seed42.verify witnesses/synthetic/*.json
python3 -m pytest -q
gcc -O3 -march=native -fopenmp -o tools/rseed_scan tools/rseed_scan.c
tools/rseed_scan values.txt          # one number per line, in published order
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
5. **A portable proof format.** A witness and a standard-library verifier that anyone can
   run, with the search size charged by the verifier and not declared by the claimant.

## First results

The index scanners were run over the numeric columns of rngdetect's 365 public reproduction
cases (30,605 sequences): every R seed in 203 seconds on a laptop, every NumPy legacy seed in
39 minutes on 62 cores. Both re-found rngdetect's own seeds in more than a hundred cases. They
also reproduced, exactly at the printed rounding, eleven columns in four papers whose case
write-ups list them as not reproduced. Those papers are not named here until the people
concerned have been told.

Each scanner was tested on planted columns made by real R (and the NumPy stream against our
own replay), with no false hits. Over the same cases, the strided scanner (all seeds) and the
deep scanner (a million likely seeds, 250,000 words deep) found nothing beyond that. The
integer, filtered and sorted scanners have not been run over them yet.
