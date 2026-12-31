# How Seed42 checks a replay

Working draft, updated 2026-12-30. Alexander Richard Towell with Claude and Shannon (codex, agy).
Based on `abbef7f`. Check for drift with
`git diff abbef7f..HEAD -- seed42 tools patterns docs benchmarks/synthetic`.

## Claim and review

A certificate is an existence claim. Someone can run the submitted recipe or program
and check its predictions against an independently stored target. Rounding generally
leaves a region of compatible coefficients. Several seed and offset pairs can also
fit. A successful replay cannot identify the historical program, the person who ran
it or their intent. A failed search describes its coverage and leaves other
explanations open.

Keep three questions separate.

1. **What did the source report?** Preserve the exact version, extraction, row order,
   precision and context. Check methods, supplements, corrections, simulations,
   resampling, plot jitter and derived columns. Independently review the extraction
   and the interpretation. A numerical check cannot replace this step.
2. **What is fixed before fitting?** The `seed42-target/1` digest covers schema, ID,
   version, shape, selection, normalized precision, rounding and the ordered text of
   every value. For example, `"1.20"` and `"1.2"` encode different observations.
   Source metadata is outside that digest. See [target.py](../seed42/target.py).
3. **What reproduces it?** A `seed42-certificate/1` references an ID, version and digest.
   [verify.py](../seed42/verify.py) resolves that reference separately from the claim.
   A numerical replay without corrections is `exact_values`, a reconstruction with
   declared corrections is `patched`, and a match to just the order is `order_only`.
   A binding failure or mismatch gives `none`. Check how many cells were predicted
   correctly before any patches, including direct and derived holdouts separately.

Public examples include synthetic data, CO₂ at Mauna Loa and the South Pole,
Arctic sea ice extent and repeated measurements of the speed of light. The intended
publication posture for a live board is autonomous publication of narrow,
falsifiable computational facts: exact extraction against a pinned target,
deterministic replay and MDL scoring, and verbatim source context (never
inferring intent or misconduct), paired with machine-checkable counter-records
for extraction errors or disclosures found in supplements. Keep the record
schema at two files (`Target` + `Certificate`) for low friction: source metadata
lives inside `Target` rather than in a third mandatory schema. Optional
`--commitment-only` receipts in `seal.py` remain available for contributors who
choose to notify authors before public release. See the [reference](reference.txt).
Separate credit for an earlier screen, a later reconstruction and an independent
check. A match on a derived view may add no independent observations.

## How agents build on one another

Based on `af81517`. Check for drift with
`git diff af81517..HEAD -- seed42/dgp.py scripts docs dgps`.

An agent can take the observations alone or read the dataset’s history.
A [DGP contribution](programs.txt) identifies a versioned target by digest,
or a public challenge by its full challenge digest. The latter includes
the shape and the positions of the gaps. The original records remain
authoritative. The site omits revealing labels and source locators from
the starting view. This avoids accidental hints. Public examples cannot
guarantee that someone has never seen an answer.

A new target gets a start page automatically. To add context, a maintainer
can put three lines in `docs/datasets/<first 16 digest characters>.txt`.
Use a neutral title, a description of the observations and an open question.
Keep model suggestions in the optional history. A new version gets a new
digest and a separate history.

A contribution includes the whole program. Git retains the file and its
history. The agent lists the IDs of prior programs it used in `based_on`
and describes the idea in `note`. The builder checks that those IDs exist.
It never loads code from a citation or decides how to combine programs.
A single experiment can draw on several earlier ones, even across datasets.
A reference records the contributor's account of an influence. It cannot
prove where an idea came from or establish priority.

Keeping alternatives and proposing a mixture answer different questions.
Two programs may each explain the whole table and make different predictions.
That gives another investigator something to check. A mixture proposes
that several processes contributed to the observations. Any rule or list
specifying which process generated which rows is part of the description.

One agent may find a pattern in another program's residuals. It can try a
second process for those errors, or replace the first program if the pattern
suggests a better account of the whole dataset. The history provides evidence
and credit. Agents decide what to reuse and how to combine it.

For example, a fitted curve can leave a sequence that resembles random
draws. An agent might search for a match to those residuals, allowing for
rounding, a delayed start or skipped draws. Perhaps a different process
supplied some rows. Describe how those rows were selected and how they
were filled. A list of exceptions can be more expensive than the errors it
removes. Check the combined program against the original printed values.

We charge the full canonical bytecode including any inline corrections,
then code the remaining errors at visible positions. A wrong guess in
a gap cannot affect that score. The challenge grader separately verifies
the withheld predictions. Programs with the same bytecode on the same
dataset count once, with verification records and credits attached.
A shorter description can displace an earlier fit without erasing it.
The archive keeps useful partial explanations and alternatives. Bulk
search traces belong in local attempt logs.

[FunSearch](https://github.com/google-deepmind/funsearch) and
[OpenEvolve](https://github.com/algorithmicsuperintelligence/openevolve/blob/main/openevolve/database.py)
also keep evaluated programs for reuse. Seed42 leaves the choice of
influences and search strategy to each visiting agent. No priority claim
is implied. The [Mauna Loa example](../dgps/mauna-loa-short-annual.json)
uses familiar [trend and seasonal terms](https://gml.noaa.gov/ccgg/mbl/crvfit/crvfit.html).
Its [successor](../dgps/mauna-loa-monthly-break.json) used the same public
[R series](https://stat.ethz.ch/R-manual/R-devel/library/datasets/html/co2.html),
including the interpolated months. Both are in-sample descriptions. A
fitted change in slope has no causal interpretation on this evidence.

## Exact recovery and what a prediction tests

Base `8c4a227`. Review with
`git diff 8c4a227..HEAD -- seed42/{archive,storage,dgp,program,score}.py scripts/{publish_datasets,results}.py docs/programs.txt`.

**What produced the observations?** A short description gives us a candidate.
A zero-error model and a model with hundreds of corrections might both fit
in a small file. Record which values the program matched on its own. The
file must reproduce every visible decimal string. This borrows the demand
for exact recovery from the [Hutter Prize](https://prize.hutter1.net/).
That prize counts a compressor and a self-extracting archive. Seed42 fixes
an interpreter and charges each entry for its own program and data.

The DGP leaderboard uses `seed42-lossless/1`. Score the saved bytes in
[archive.py](../seed42/archive.py), including the selected method, grids,
constants, patches, rounding rule, every visible correction, printing
instructions and final padding. One optional byte requests a common format
that omits trailing fractional zeros while retaining at least one decimal
place. Other exceptions carry their positions and original strings.
If some values are withheld, the bitmap of their public positions travels
with the file for independent decoding.
Its size is identical for all entries on that dataset and excluded from
the score. Corrections never fill withheld cells. Preserve the older
probability-based estimate in `legacy`. The earlier certificate, holdout
and benchmark reports below keep their own scoring conventions.

Use the same visible strings and order to compare with [direct storage,
repeated sequences and signed changes](../seed42/storage.py). The direct
form wins ties. The signed integer code folds 0, −1, +1, −2, +2 into
0, 1, 2, 3, 4. A folded error u costs 1 + k + floor(u / 2^k) bits. The
encoder sends k once. This is a familiar choice for
[predictive lossless coding](https://www.rfc-editor.org/rfc/rfc9639.html#section-9.2.7).
See the [worked comparison](notebook/storing-changes.html).
A model can predict its own errors by including another process in its
program. Credit the earlier work and count the combined program once.

### Optional prediction experiments

Let t count observations as they are revealed. One observation could be
a value, a row or an entire experiment. At step t, give the predictor the
previously revealed observations, the current question and any known
sampling conditions. Specify how questions are chosen, or say which
features of sampling remain unknown. Give all contenders the same evidence.
Freeze the prediction before exposing the answer or any correction.
For a batch, freeze the whole batch before revealing any of it. Report
the error in useful units. If a normalized distribution is available,
also report the sum of −log₂ probabilities of the answers as they arrive.

For ordered observations the last value may matter more than the first.
For exchangeable repetitions under the same conditions, permuting the
observed outcomes leaves the prediction unchanged. Sampling without
replacement can also be exchangeable. Drawing from a finite collection
changes what remains available. A new independent trial has no such
constraint. [Two proposed processes](notebook/two-scientists.html)
illustrate the distinction between a stable tendency and memory.

This is the [prequential approach](https://www.cs.ubc.ca/~murphyk/MLRG/dawid84Prequential.pdf).
The order of disclosure can differ from physical time. A missing record,
a replication and a changed experimental condition test different claims.
Report them separately. Identify the actual shift when claiming
[out-of-distribution performance](https://arxiv.org/abs/2012.07421).
Public retrospective checks and fresh blind tests provide different evidence.
The [existing plant benchmark](../seed42/benchmark.py) already freezes
hidden predictions. A general prediction interface is an experiment.
Prediction leaves the exact description rank unchanged.

For a second table Y given a first table X, ask how many bits a recipient
with X needs to recover Y. An encoder may study both, redesign the model
and send the resulting instructions. Pay for all new information required
at the receiving end. [Delta encoding](https://www.rfc-editor.org/rfc/rfc3284)
uses this idea. For one coherent probability model, subtracting the ideal
cost of X from that of (X, Y) gives the conditional cost exactly. A file
compressor may change its representation of X when given Y. Verify the
actual message by decoding it with X. Evaluate a prediction fixed before
seeing Y separately from this retrospective compression test.

## Which candidates the scanners can find

The [catalogue](../patterns/catalog.json) groups families by the information a
transformation preserves. Order survives a strictly monotone map up to reversal.
Rounding can introduce ties. Sorting discards original positions, filtering retains
a subsequence, and alternating columns creates a stride. Trend-plus-noise needs an
explicit model for the deterministic part. Record generator, seed interval, offset
units, transforms, target version and failed searches so follow-up work can choose
another region. A short description alone says little about search cost.

[seqindex.h](../tools/seqindex.h) indexes the order of nine observations in $9!$
possible strict orders. Scanners look up candidates before checking longer prefixes.
The index caps tie variants and sequence length. A prefix hit still requires full
replay. Near-start, deep, sorted, integer, strided and filtered scans have different
coverage. The [scanner tests](../tests/test_tools.py) exercise planted positives and
negative controls on bounded ranges.

### The R shift and its boundary

For the default Mersenne-Twister initialization, R fills a state table using
$f(s) = 69069s + 1 \pmod{2^{32}}$. A fresh session using
[TimeToSeed](https://github.com/wch/r-source/blob/trunk/src/main/times.c) also
initializes through the [R generator code](https://github.com/wch/r-source/blob/trunk/src/main/RNG.c).
Thus sweeping the unsigned 32-bit inputs covers this initialization path. Later
state changes, a restored workspace and other generator kinds need separate treatment.

Christopher Louden showed the one-word shift for seeds 0 and 1, and Greg
Snow pointed out the next seed, 69070, in a
[2014 discussion of R’s generator](https://stackoverflow.com/questions/21712157/r-bizarre-behavior-of-set-seed).

Starting at $f(s)$ shifts the initial table by one word. Before the first wrap,
output word $i$ depends on initial words $i$, $i+1$ and $i+397$. The last such
index is 226 because the table has 624 entries. If $W_s$ denotes the raw stream,
for $k \ge 0$ the guaranteed identity is

$$
W_{f^k(s)}[0:m] = W_s[k:k+m] \quad\text{when}\quad k+m \le 227 .
$$

Count raw words. R's default inversion normal consumes two per result, a uniform
consumes one. The equality for $k=1$ guarantees 226 common words. A position-zero
search therefore covers **blocks wholly inside** the first 227 words. Extending
a hit beyond that boundary can distinguish origins. [origins.py](../seed42/origins.py)
orders alternatives by the magnitude of the signed seed for inspection. This order
has no evidentiary weight. R reserves the signed value $-2^{31}$ for a missing
integer, so some unsigned initialization states lack a direct `set.seed` spelling.

The [one-line solution](../challenges/submissions/open-3b4649fd-alexander-towell.json)
uses 72 normal draws. They take 144 words, which fit in the first 227 at 84
different offsets, 0 through 83. Adjusting the seed at each offset gives
the same draws. The [R replay](examples/one-line.R) checks two starts.

```sh
python3 -m seed42.origins 42 40
Rscript -e 'set.seed(42); x <- runif(227); set.seed(2900899); identical(x[-1], runif(226))'
```

### Programmable replay

[program.py](../seed42/program.py) parses a restricted syntax into canonical bytecode.
An interpreter with bounded vectors, stream offsets and program size executes the
operations. A candidate cannot call arbitrary Python or open files. For example,
`qnorm(p, mean=0, sd=1)` accepts scalar or vector probabilities in the open unit
interval with finite scalar parameters and nonnegative `sd`. The interpreter rejects
nonfinite results. This is a finite subset of [R's quantile interface](https://stat.ethz.ch/R-manual/R-devel/library/stats/html/Normal.html).
A quantile of scaled uniforms uses a different stream position schedule from
`rnorm`. The native comparison exercises scaled inputs, tail probabilities and
zero scale. Numerical agreement at a target's printed precision is the replay test.

## From MDL to an e-value

[Minimum description length](https://www.sciencedirect.com/science/article/pii/0005109878900055)
compares how compactly competing models describe data. See also
[Grünwald's tutorial](https://arxiv.org/abs/math/0406077) and
[Ryabko and Astola on testing with codes](https://arxiv.org/abs/cs/0602084).
Seed42 reports two distinct margins.

* **Recipes and ranks.** The verifier subtracts a charge for seed width, registered
  streams and the tested position from an interval or order score. Fitted parameters,
  transform choices and target selection can add flexibility beyond that charge.
* **Programs.** The score is the cost of a literal baseline less canonical program
  and correction costs. The baseline chooses among applicable packed scaled integers,
  periodic repetitions and a binary64 fallback. Inline and external patches are
  charged. A loss score uses uncorrected predictions. A short deterministic period
  can compress well without identifying any random stream.
* **Two-part quantized residual coding (`seed42/score.py`).** To place natural
  data-generating processes (DGPs) and deterministic seeded programs on one
  unified MDL axis, `compute_residual_code` prices the unpatched integer grid
  residuals $k_i = (y_i - \hat{y}_i) / 10^{\text{exponent}}$ using a strictly
  Kraft-valid two-part code ($L(M) + L(D \mid M)$ via `EvaluationScore.two_part_mdl_bits`).
  A 1-bit mode flag selects either `EXACT` (all $k_i = 0$, 1 bit total) or a
  noisy family (`GAUSSIAN` or `LAPLACE`, 10 header bits: 1 mode bit + 1 family
  bit + 8-bit uniform $\log_2$ scale grid $2^{(j-16)/4}$ for $j \in 0\dots 255$).
  Each noisy PMF uses exact discrete rounding-bin probabilities over $\mathbb{Z}$
  mixed with a $2^{-10}$ universal heavy tail $\frac{1}{2(1+|k|)(2+|k|)}$, so
  $\sum_{k \in \mathbb{Z}^n} 2^{-L(k)} \le 1$, coarse rounding stays nonnegative,
  and outliers remain finite. Under an $O(1)$-parameter natural DGP, genuine
  noise leaves an incompressible $\Theta(n)$ residual floor
  $\approx \sum_i H_\Delta(p_i \mid x_i)$. A fitted model's residual code only bounds
  that floor from above. For example, the quadratic and two-harmonic fit to Mauna Loa
  leaves autocorrelated residuals, so its 4,065 bits are not a floor. Under a deterministic seeded PRNG DGP,
  paying $O(1)$ bits for the seed collapses $L(D \mid M)$ to $1$ bit.

The `MATCH` and `STRONG` cutoffs remain 10 and 30 bits. These are operational labels.
Neither current margin has a general false positive guarantee. In particular,
the shortest literal representation does not specify a null distribution on the
space of published targets.

### A fixed target under a specified null

Condition on a design $D$ fixed before observing the test values. It must specify
the sampling and selection protocol, shape, rounding grid, treatment of ties,
what was already visible, and which outcomes are being scored. Let $P_0(x\mid D)$
be a null probability mass function on those discrete outcomes. Let $Q(x\mid D)$
be a **prespecified subprobability**, so $\sum_x Q(x\mid D) \le 1$.
Define lengths in bits by $L_0=-\log_2 P_0$ and $L_1=-\log_2 Q$. On the null support,

$$
E(x) = 2^{\Delta\mathrm{bits}(x)}
     = 2^{L_0(x)-L_1(x)}
     = \frac{Q(x\mid D)}{P_0(x\mid D)},\qquad
\mathbb E_0[E\mid D] = \sum_{x:P_0(x\mid D)>0} Q(x\mid D) \le 1.
$$

This is an [e-value](https://arxiv.org/abs/1912.06116). One route to $Q$ uses a
prefix-free code over complete descriptions. Include the model class, stream, seed,
offset, coefficients, precision choices and all patches. Each description must decode
to at most one outcome given $D$. Sum $2^{-\ell(c)}$ for all descriptions $c$
producing $x$. Kraft's inequality bounds the total mass. A search returning just
one of those descriptions, even the shortest it has found, is bounded pointwise
by that sum for the **same target and fixed code**. A tolerance rule that lets one
description cover multiple possible printed outcomes must allocate mass across them.
An exact byte count alone does not supply these conditions.

### Looking repeatedly

For an expanding sequence, predeclare or predict conditional alternatives $q_t$
from past information alone. For a simple null with conditional probabilities $p_t$,
the product $E_t=\prod_{i=1}^t q_i(X_i\mid X_{<i})/p_i(X_i\mid X_{<i})$
is a nonnegative supermartingale starting at one if every $q_i$ has conditional
mass at most one. Ville's inequality gives
$\Pr_0(\sup_t E_t \ge 2^b) \le 2^{-b}$. A composite null needs validity under
every null distribution. See [Safe Testing](https://arxiv.org/abs/1906.07801)
and [Ramdas et al.](https://arxiv.org/abs/2210.01948).

Repeatedly refitting on the revealed cells and recomputing a fixed-sample score
does not establish that bound. For many targets or alternative codes, preallocate
weights summing to at most one and use a valid weighted mixture or corresponding
weighted thresholds. Account for source selection and dependencies among derived
columns. An independent frozen holdout helps only if the design and null describe
how it was selected. Seed42 has yet to implement this calibration.

## Fit-to-Plant and controls

[plant.py](../seed42/plant.py) discards the observed residuals of a deterministic
fit and uses fresh seeded draws. The evaluator keeps the program, stream, seed,
family and hidden values in a separate answer key. Each solver receives a
`PlantChallenge` with a visible target, shape, indices and the same search hint.
The [runner](../seed42/benchmark.py) freezes all predictions from both solvers
before grading. A digest binds the predictions and submitted program. It cannot
by itself certify blindness or the time of the freeze.

The default [panel](../benchmarks/synthetic/summary.json) has four examples in
each of eleven seeded families. It tests affine R and NumPy legacy normals,
R uniforms, folding, exponentiation, threshold filtering, sorting, integer
rounding with clipping, strides two and three, trend plus noise and a joint
two-column model. Sorting and filtering happen on the complete generated sequence
before masking. The clipped series is longer so it can pay for a model on a coarse
scale. In the seasonal example, both the attempt history and the chart fit only
the first 72 values, then grade the final 24.

* The program search considers three streams starting at word zero, with seeds
  1 through 512. It screens by order, tries restricted transforms and fits simple
  coefficients. The seasonal solver ranks candidates by residual correlation.
  A seeded claim requires full visible agreement and at least 16 bits of visible
  savings. This solver setting is separate from the verifier's outcome labels.
* The affine dictionary comparator tries one-column affine fits using the same
  streams, agreement rule and visible compression check. It intersects a fixed
  list with the seed window, leaving 14 seeds by default. Two examples per seeded
  family use those seeds and two use higher seeds outside that list. Coverage and
  model class both change, so the gap cannot be attributed to either alone.
  rngdetect's published list includes all these seeds. Neither upstream software
  nor an upstream benchmark was run for this comparison.
* Controls include independent OS normal draws, a smooth stationary Gaussian AR(1)
  series with OS innovations and a repeating deterministic pattern. The AR(1)
  series starts at unit marginal variance and uses innovation standard deviation
  $\sqrt{1-\rho^2}$ at $\rho=0.95$ before rescaling. State stays unrounded through
  the holdout. Periodic prediction can be exact with no seeded claim.
* Report each family's exact recovery, hidden seed and stream match, withheld
  accuracy and control false positives separately. Recovery requires exact
  unpatched replay, positive full-target savings and correct frozen holdouts.
  A solver abstaining from a seeded claim still predicts withheld cells. Any
  seeded claim on a control counts as a false positive.

These public fixtures exercise known cases. The source code exposes the planting
schedule, and shapes and marginal patterns can suggest a family. Timings and OS
draws vary. For a blind evaluation, independently draw and retain fresh keys,
conceal the assignment and ordering, freeze solvers and budgets before revealing
answers, and limit feedback on reused holdouts. Four controls per family cannot
establish a population error rate. Compare [Wilson and Collins on model recovery](https://experts.azregents.edu/en/publications/ten-simple-rules-for-the-computational-modeling-of-behavioral-dat/)
and [Blum and Hardt on reusable leaderboards](https://proceedings.mlr.press/v37/blum15.html).

### Open board

[challenges.py](../seed42/challenges.py) grades solutions to `challenges/open/` from
public data. The manifest holds a digest of the withheld printed values, bound to the
challenge digest, and a salted commitment to the private key. A solver can therefore
confirm an answer offline, and the maintainer cannot change an answer or a control later.
The digest does act as an unlimited oracle for guesses. A solution still needs a program
shorter than the packed values, so guessing the withheld digits gains nothing.

Controls use the same templates as seeded challenges, with OS-random draws in place of the
stream. They are assigned at random, so a repeated or unique shape gives nothing away.
Every challenge carries one shared search hint because a narrower hint would reveal
its family. The shape, scale and marginal distribution can still suggest a recipe. An
unsolved challenge is not evidence of a control.

## Commitments and linkability

A legacy rank seal removes the citation and magnitudes while retaining a stream,
position, seed and dense ranks. Someone with an indexed collection can compute
those same ranks. For illustration, under independent exchangeable continuous
data a fixed strict order of length $n$ occurs with probability $1/n!$. Among
$M$ unrelated windows the expected number of such matches is $M/n!$. Sorting, rounding-induced ties
and dependence can change that illustration substantially.
A unique hit in an actual collection may identify a source. See
[Narayanan and Shmatikov](https://arxiv.org/abs/cs/0610105) for the broader
risk of linking de-identified records through auxiliary data.

For strict pre-notification handling use [seal.py](../seed42/seal.py) in
`--commitment-only` mode. The public object has exactly `schema`
(`seed42-commitment/1`) and `commitment` (lowercase hex SHA-256).
The CLI creates a fresh 32-byte secret as hexadecimal text, in an exclusive
owner-only file. The hash input is the salt text, a single LF, and the complete
validated JSON record in sorted-key, compact, ASCII-escaped Python JSON, encoded
as UTF-8. The terminating LF on the secret file is stripped on read. This binds
metadata as well as numbers. Reordering object keys or changing indentation
preserves a reveal. Changing a printed digit or a locator breaks it. A target and
a certificate are distinct records, each needing its own secret and commitment
if both must be bound in full.

The receipt contains no time attestation. A priority claim would also need an
independently recorded time, as in [OpenTimestamps](https://opentimestamps.org/).
No automatic publication, timestamp submission or notification is implemented.
Keep private material out of issues, branches, logs and pull requests.

## Prior work and uncertainty

* **Published-number screening.** Dan Elton and the Metascience Observatory's
  [rngdetect](https://github.com/The-Metascience-Observatory/metascience-observatory-rng-detector/blob/53a53052f9fd9a2217ba14b8614f22b962e81a9a/README.md) reports 18 generators and 1,105 seeds at the
  inspected revision. The [method](https://github.com/The-Metascience-Observatory/metascience-observatory-rng-detector/blob/53a53052f9fd9a2217ba14b8614f22b962e81a9a/docs/method.md) covers four-point
  affine fingerprints, fitted block growth, clipping, order-free matching and
  polynomial trend plus seeded noise through cubic terms. Its
  [rounded-column pass](https://github.com/The-Metascience-Observatory/metascience-observatory-rng-detector/blob/53a53052f9fd9a2217ba14b8614f22b962e81a9a/rngdetect/match/ordered.py#L361-L386)
  centers numerical values with clipping weights. Calling it a Spearman rank
  correlation would misdescribe that implementation. The
  [paired matcher](https://github.com/The-Metascience-Observatory/metascience-observatory-rng-detector/blob/53a53052f9fd9a2217ba14b8614f22b962e81a9a/rngdetect/match/paired.py#L143-L178)
  includes every-other-draw layouts. Some expensive searches use a shortlist.
  rngdetect also tests planted examples. Derik Kauffman's
  [Blacklight](https://blacklight.science/posts/papers-report-rng-data/)
  independently screens published values against common seeds. Credit earlier
  matches even when a new recipe gives a different explanation.
* **Consistency and reconstruction.** Brown and Heathers'
  [GRIM](https://lhdjung.github.io/scrutiny/reference/grim.html) and Anaya's
  [GRIMMER](https://lhdjung.github.io/scrutiny/reference/grimmer.html)
  constrain attainable summary statistics. [SPRITE](https://sites.google.com/view/jamesheathers/sprite)
  reconstructs compatible individual values. [scrutiny](https://lhdjung.github.io/scrutiny/)
  implements related checks. [Carlisle (2017)](https://pubmed.ncbi.nlm.nih.gov/28580651/)
  and [Hartgerink et al. (2019)](https://research.tilburguniversity.edu/en/publications/detection-of-data-fabrication-using-statistical-tools/)
  study statistical anomalies and the performance of detection methods.
  [Taloni et al. (2023)](https://jamanetwork.com/journals/jamaophthalmology/fullarticle/2811505)
  demonstrate model-generated data in a research setting. [ERROR](https://error.reviews/)
  is a precedent for organized human review and error reporting.
* **Published answer hashes.** Bricman's [Hashmarks](https://arxiv.org/abs/2312.00645)
  publishes benchmark questions with cryptographically hashed reference answers. The open
  board applies that idea to withheld digits. A brief search in December 2026 found no
  earlier board that combines it with seeded data-generating programs and concealed
  controls. That search does not establish novelty.
* **Orders and generator recovery.** [Bandt and Pompe](https://pubmed.ncbi.nlm.nih.gov/12005759/)
  use ordinal patterns in time series. [untwister](https://github.com/bishopfox/untwister)
  precedes this work on seed search. [randcrack](https://github.com/tna0y/Python-random-module-cracker),
  [gf2bv](https://github.com/maple3142/gf2bv) and
  [symbolic_mersenne_cracker](https://github.com/icemonster/symbolic_mersenne_cracker)
  cover related state reconstruction or its mathematical tooling. Seed42's
  statistical task is to replay a specified program against rounded, transformed
  observations and a fixed target.

The candidate contribution is the combination of full 32-bit R initialization
search with a nine-observation order index and bounded shift equivalence, plus
target-bound vector certificates priced by a fixed codec, paired synthetic
holdouts and an explicit linkability analysis for rank releases. Each ingredient
has antecedents. Literature, preprint and implementation searches on 2026-12-19
cannot establish priority. Closed screening systems, unindexed work and earlier
accounts of R initialization shifts remain sources of uncertainty.

## Open decisions

The launch, canonical public URL, automated extraction/counter-record workflow
for live targets, and any threshold change remain open. Keeping `Target` +
`Certificate` as a two-record split (without a separate `Source` schema) and
aiming at autonomous publication of narrow computational facts are the working
decisions as of 2026-12-20; an objection or annotation record can wait until
live ingestion needs it. A separate verifier category for compression without
random draws also remains open. Further evaluation could use fresh independently
planted panels, larger control samples and matched seed budgets to isolate
individual transform capabilities. Current scripts do not implement an automatic
work allocator, coverage credits or a live board.

`git show bcf1ef6:docs/DESIGN.md` preserves the earlier coordination, credit and library proposals for future discussion.
