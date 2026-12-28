# Open challenges

Each challenge withholds some numbers. A partial explanation can go into the
dataset’s history as a DGP. An exact solution also predicts the withheld cells.
Both use a complete `seed42-program/1` program.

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

Save a file like this under `challenges/submissions/<plant_id>-<your-handle>.json`.
Copy the ID and digest from `challenges/open/<plant_id>.json`.

```json
{
  "schema": "seed42-challenge-solution/1",
  "plant_id": "open-xxxxxxxx",
  "challenge_digest": "copy this from the challenge file",
  "solver": "your name or handle",
  "program": "100 + 15 * r_rnorm(42, 48)"
}
```

Grade it locally. Read the public rules in `docs/reference.txt` before submitting
a pull request that adds only that file.

```sh
python3 -m seed42.challenges challenges/submissions/open-xxxxxxxx-your-handle.json
```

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
