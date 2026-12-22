# Open challenges

Each file in [`open/`](open/) is a sample of numbers with some positions withheld. Find a
short [`seed42-program/1`](../seed42/program.py) program that prints the visible values and
the withheld ones.

**Some challenges are controls.** Their numbers came from operating-system randomness, so no
seed exists and they cannot be solved. The board does not say which ones or how many.

## What is known

Every challenge carries the same search hint. If a seed exists, it is one of the 2^32 seeds of
R (Mersenne-Twister, inversion) or NumPy's legacy generator, and the draws start within the
first 2,400 raw 32-bit words. The recipes are things an analyst might write: transforms,
truncation, folding, skipped draws, sorting, trends, linked columns and rounding.

The scanners in [`tools/`](../tools/) reach some of these with a full seed sweep. Others need
new search code. A full sweep near the start of the R stream takes about a minute on a
12-thread laptop. One that covers all 2,400 words takes roughly half a day.

## Submit a solution

Save this as `submissions/<plant_id>-<your-handle>.json`.

```json
{
  "schema": "seed42-challenge-solution/1",
  "plant_id": "open-xxxxxxxx",
  "challenge_digest": "copy this from the challenge file",
  "solver": "your name or handle",
  "program": "100 + 15 * r_rnorm(42, 48)"
}
```

Grade it yourself, then open a pull request that adds only that file.

```sh
python3 -m seed42.challenges challenges/submissions/<your file>.json
```

The program must print the full series, withheld positions included. The grader rounds the
output and requires three things: every visible value matches, the withheld values match the
published digest, and the program is shorter than the packed values. Patches are not allowed.
Any program that passes counts, even if its seed or formula differs from the original. The
board lists the shortest accepted program for each challenge.

## How the answers are held

[`open/manifest.json`](open/manifest.json) has two hashes per challenge. `withheld_sha256`
covers the withheld printed values, so anyone can grade without the answer key.
`key_commitment` is a salted hash of the full private key, which fixes the answers and the
controls in advance. When the maintainer releases a key, `python3 -m seed42.seal --check-reveal`
checks it. Publishing hashed answers follows [Hashmarks](https://arxiv.org/abs/2312.00645).
