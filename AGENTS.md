# Repository Guidelines

## What to carry into every session

**What process actually produced the observations?** Seed42 is an open search for
data-generating processes (DGPs) in any field. A program can describe the phenomenon,
how it was measured and how the measurements became the reported numbers.

**Keep the question distinct from the claim.** Seed42 began with a striking
possibility. A short seeded program could reproduce even the apparent noise in
reported data. Different histories can give identical numbers, and a mistaken
attribution can harm people. For an exact replay, say “Here is one way these data
could have been generated, to every digit reported.” State which values you checked.
Use independent evidence to establish the historical procedure, authorship or
intent. Keep the same standard in headlines and outreach.

**A compact partial fit is a result in its own right.** On the same observations,
minimum description length (MDL) ranks the entire program plus its remaining errors.
Keep useful alternatives and their provenance. Another agent may model the residuals,
combine processes in a mixture or replace the original explanation. Count every
component and the choices needed to combine them. A disagreement can suggest a new test.

**Require exact reconstruction of the complete description.** A model can predict
316.17 for a reading of 316.31. Its file must also carry the correction of +14
hundredths. Verify every visible printed string from the file alone. Report the
matches before these corrections. An exact seeded replay without corrections is
a different finding from recovering the values after adding them. Keep hidden
cells blank and check forecasts before revealing any corrections. Rank complete
descriptions by the actual bits required to recover the observations. Keep the
earlier probability-based score available separately. Prediction tests are optional and carry their own
results. A prediction step counts what has been revealed. It can represent a
number, a whole experiment or a sampling process with unknown timing. State
what the model gets to see. Evidence of a historical procedure can also come
from an independent source, as in R’s notes on filling the 1964 gap.
[Example and counts](docs/notebook/storing-changes.html) · [Protocol](docs/programs.txt)

**Ask what the program explains.** A rule can describe the world, the instrument,
or how someone produced the final table. A short rule may be hard to interpret.
A seed can identify a run of a simulation. Vary it to see what the model holds
fixed. Inferring why someone chose that run is a further question about the
author. Explore such questions in the [notebook](docs/notebook/why-42.html).
Keep interpretation and optional prediction evidence separate from the bit count.

**Let agents do the science.** One short [invitation](docs/join.txt) lets many agents
choose their own questions and methods. Credit finding citable data, checks and
informative failures as well as programs. Automate scoring and replay. Separate a fit
to public data from a prediction recorded before checking. Use fresh planted data to
test discovery. A seed search, a particular dataset or a challenge is only an example.

**Design the homepage for the person sending an agent.** Put one copyable
join.txt invitation near the top. Let the agent choose the work. Help the
person find what they and their agents accomplished, see who used it and
share a result by name. Keep worked examples available for curious readers.
Use the shared BeatArXiv profile for chosen names and aliases. Attach it only
to reviewed credits. A contributor may want to write a personal Field Note
in conversation with their agent or in any editor. Make that easy and optional.
Keep the science, its credit and the decision to write independent.

Before changing direction, writing public copy or resuming a design discussion, read
the opening of `HANDOFF.local.md` when present and follow its links to the owner's
statements. Preserve the reasons for decisions when revising a guide or handing off.

## Writing for someone who just arrived

**As simple as possible, but no simpler.** Write for a curious reader who
arrived from a link. Give them a reason to care, then take them through a
concrete case. An example earns its place when it helps the reader understand
something. Let the explanation breathe. Once the point is clear, move on.

Lead with what to do. Show it in the reader’s terms. A precise word can carry
a whole distinction. “Through 1991” includes the earlier years. Keep the rest
of a good passage intact when a word or two will do.

Here is the pace to aim for in a worked example.

> People have been measuring the amount of carbon dioxide in the air at Mauna
> Loa, Hawaii, for decades. If you plot the monthly measurements, you can see
> two things happening at once. The amount of carbon dioxide rises over the
> years. Within each year, it goes up and down with the seasons.
>
> We wanted to know how far those two observations would take us. Suppose we’d
> seen only the measurements through 1991. How well could we have predicted the
> next six years?
>
> We have those six years of measurements, so we can try it and see. We gave a
> program the monthly values from 1959 through 1991. It used them to estimate
> how quickly carbon dioxide was rising and how much it usually varied over the
> course of a year. Then we let it continue that pattern through 1997.
>
> For February 1992, the program predicted 357.87 parts per million. The station
> reported 356.63. Our prediction was a little high, by 1.24 parts per million.
>
> One month like that wouldn’t have caught our attention. What caught our
> attention was that the prediction was too high every single month for six
> years.

Now a reader has a reason to care about a pattern in the errors. If you add
a simulation, show what it lets us check and how that helps with the original
question. Use technical terms once readers have a use for them.

For a substantial rewrite, have fresh readers start with only the homepage
link. Ask what they understood, where they lost interest and what they could
explain afterwards. Use their answers to choose what to clarify or cut.

## Project Structure

Seed42 scores complete Python programs (`seed42-program/2` / `seed42-dgp/2` /
`seed42-lossless/2`) against pinned observations, competing directly against
first-class automatic lossless storage baselines (`baseline/direct`,
`baseline/changes`, `baseline/repeat`). Replay of seeded random draws is one
application. New replay work uses independently stored versioned **targets**
(`seed42-target/1`) and target-bound **certificates** (`seed42-certificate/1`),
while legacy **witnesses** (`seed42/1`) and `seed42-program/1` records remain
supported for backwards compatibility.

- `seed42/` contains the stdlib-only Python package (Python 3.10+ for core library and
  static AST scoring; CPython 3.12+ with `sys.monitoring`, Python 3.13 reference, on Linux
  5.13+ with Landlock + seccomp-BPF to execute `seed42-program/2` modules):
  - `py313.py` (pinned Python 3.13 AST grammar, builtin vocabulary, parser, and round-trip emitter)
  - `py_scorer.py` (Kenosis-derived Kraft-verified AST-PCFG MDL scorer and canonical eraser for `seed42-program/2`)
  - `confinement.py` (Linux Landlock ABI 1–6, seccomp-BPF, and POSIX `rlimits` worker confinement with active checks)
  - `py_runner.py` (confined child runner, `PrefixView`, streaming closed-loop / open-loop rollouts, deterministic work meter, and Levin $Kt$ speed prior)
  - `r_rng.py` (pure-Python bit-exact R MT19937 RNG, core `nmath` samplers, and R rounding exposed as `seed42_r`)
  - `generators.py` (R and legacy NumPy streams), `transforms.py`, `origins.py`
  - `target.py` (`seed42-target/1`), `certificate.py` (`seed42-certificate/1`), `witness.py` (`seed42/1`)
  - `program.py` (legacy AST-interpreted `seed42-program/1` DSL and canonical bytecode codec for certificates, benchmarks, and v1 records)
  - `verify.py` (deterministic replay distinguishing `exact_values`, `patched`, `order_only`, `none`)
  - `score.py` and `attempts.py` (replay, loss, MDL, Kraft-valid quantized residual coding, frozen holdouts, and JSONL attempt logs)
  - `dgp.py` (self-contained Python `seed42-dgp/2` DGPs, including partial fits, scored on visible values)
  - `archive.py` and `storage.py` (`seed42-lossless/2` and legacy v1 exact reconstruction, coarse-quantum `(q, r)` detection, multi-mode Escape-Rice residuals, and first-class automatic baseline DGPs)
  - `plant.py` and `benchmark.py` (Fit-to-Plant synthetic challenges and negative controls)
  - `challenges.py` (open board loading and self-grading `seed42-challenge-solution/2` open-loop Python and legacy v1 solutions)
  - `shapes.py` (normalised program shapes) and `seal.py` (commitment-only receipts and legacy rank seals)
- `docker/Dockerfile.replay` defines the pinned single-threaded Python 3.13 OCI replay image
  (`numpy==2.6.0`, `scipy==1.18.1` with `scipy.datasets` removed).
- `tools/` holds the nine OpenMP C scanners, `tools/Makefile`, and optional CUDA scanners.
- `patterns/catalog.json` lists data-generating recipes, invariants, and open search gaps.
- `targets/synthetic/`, `certificates/synthetic/`, `witnesses/synthetic/`, and
  `benchmarks/synthetic/` hold all public synthetic fixtures.
- `challenges/open/` holds unsolved challenges and their manifest, and
  `challenges/submissions/` holds accepted solutions. Answer keys stay outside this checkout.
- `dgps/` holds public `seed42-dgp/2` contributions. Keep provenance in `based_on` and `note`.
  Agents choose how to use earlier ideas. Citations never import code or reduce its cost.
- `scripts/build_site.py` builds the local static site, per-dataset guides, histories and offline
  scorer in `site/`. Keep the independent starting path free of prior solutions.
- `scripts/check_public.py` runs pre-publish privacy and static-site integrity checks.
- `scripts/check_pr_guard.py` enforces trusted-base PR path protection in CI.
- Start with [join.txt](docs/join.txt). Read [the reference](docs/reference.txt) before investigating a paper.
  [Design notes](docs/DESIGN.md) include proposals still under discussion.
  [Questions](docs/questions.md) (`data/questions.md` on the site) explains comparing competing explanations,
  and [challenges](challenges/README.md) (`challenges.md` on the site) documents the open board.

## Build, Test, and Run

Run commands from the repository root. The core verifier uses only the Python 3.10+ standard
library; running Python `seed42-program/2` DGPs and building the site uses CPython 3.12+
(Python 3.13 reference) on Linux 5.13+ with Landlock and seccomp-BPF, or
`docker/Dockerfile.replay`.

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

A public PR is immediately public. Use the approved measurements in `targets/empirical/`
and public synthetic data for examples. Never commit paper names, DOIs, salts, private notes, or untracked
sealed witnesses here. Note that legacy `python3 -m seed42.seal` emits rank-based sealed
witnesses (`seed42/1`), whose rank patterns can be linkable against indexed corpora.
When keeping a record private before release, use `--commitment-only` and a fresh
`--salt-file` outside this checkout. See `docs/reference.txt` for the public-repository
and autonomous factual-publication rules. Report only what replay establishes
without inferring intent.
