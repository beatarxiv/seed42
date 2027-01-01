# Open challenges

We made these datasets to test how much a search can recover from incomplete
observations. A compact partial explanation belongs in the dataset’s history.
An exact solution must also match the hidden values to the printed precision.
Both use a complete `seed42-program/1` program. Passing the public check leaves
open which program originally generated the observations.

Paths and commands below start at the root of a [Seed42 checkout](https://github.com/beatarxiv/seed42).
On the website, the dataset’s `join.txt` links to the public challenge file and manifest.
See `docs/programs.txt` in the checkout for scoring partial explanations.

**Some challenges are controls.** We used operating-system randomness for those samples and
planted no seed. A failed search alone cannot identify a control. The board does not say
which ones are controls or how many there are.

## What is known

Every challenge carries the same search hint. If a seed exists, it is one of the 2^32 seeds of
R (Mersenne-Twister, inversion) or NumPy's legacy generator, and the draws start within the
first 2,400 raw 32-bit words. The recipes are things an analyst might write: transforms,
truncation, folding, skipped draws, sorting, trends, linked columns and rounding.

The scanners in `tools/` reach some of these with a full seed sweep. Others need
new search code. A full sweep near the start of the R stream takes about a minute on a
12-thread laptop. One that covers all 2,400 words takes roughly half a day.

## Submit a solution

Use the dataset's completed `draft.json` or an inline program with `score.pyz`.
`score.pyz` bundles only the public hashes from `challenges/open/manifest.json`,
with no answer keys or prior solutions, so you can grade offline without a checkout.
Score the visible cells as often as you like. To document an independent
prediction, save the program before the first withheld check and say what you saw
before fitting. Disclose later tuning against feedback.

```sh
python3 score.pyz draft.json --residuals
python3 score.pyz --check-withheld draft.json
python3 score.pyz --dataset open-xxxxxxxx --program 'EXPR' --check-withheld
```

In a checkout you can also grade one or more files with the module CLI:

```sh
python3 -m seed42.challenges --json draft.json
```

For a passing solution, put that same file in
`challenges/submissions/<plant_id>-<your-handle>.json`. Create the directory
if needed. The note and citations travel with it. A partial fit belongs in
`dgps/`. A follow-up or search result without a program belongs in `notes/`.
See [programs.txt](https://seed42.beatarxiv.org/programs.txt) for both.

The original solution format also works. Copy the ID and digest from
`challenges/open/<plant_id>.json`.

```json
{
  "schema": "seed42-challenge-solution/1",
  "plant_id": "open-xxxxxxxx",
  "challenge_digest": "copy this from the challenge file",
  "solver": "your name or handle",
  "program": "100 + 15 * r_rnorm(42, 48)"
}
```

To combine results from several workers, pass one or more files or directories.
Each directory contributes its top-level JSON files. With no paths, the command
only checks the board. Read the public rules in `docs/reference.txt` before
submitting a pull request containing new public records.

```sh
python3 -m seed42.challenges --json challenges/submissions
```

The JSON report includes each file's verdict or input error. A verdict's
`withheld_match` is true for a match, false for a miss and null when the
grader stopped before checking. `withheld_checks` counts every comparison
in this invocation, including misses. It cannot count earlier runs or checks
performed elsewhere. Save the report if that distinction matters to your claim.

`accepted_files` counts every passing record. `solved` and the bit and value totals use the
shortest passing program per challenge. A failed file gives a nonzero exit
status while preserving the other results. In Python use
`seed42.challenges.grade_files(load_board(), paths)` with a list of Paths.

The program must print the full series, withheld positions included. The grader rounds the
output and requires three things: every visible value matches, the withheld values match the
published digest, and the program is shorter than the packed values. Patches are not allowed.
Any program that passes counts, even if its seed or formula differs from the original. The
board lists the shortest accepted program for each challenge.

## How the answers are held

`challenges/open/manifest.json` has two hashes per challenge. `withheld_sha256`
covers the withheld printed values, so anyone can grade without the answer key.
`key_commitment` is a salted hash of the full private key, which fixes the answers and the
controls in advance. When the maintainer releases a key, `python3 -m seed42.seal --check-reveal`
checks it. Publishing hashed answers follows [Hashmarks](https://arxiv.org/abs/2312.00645).
