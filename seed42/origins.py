"""Other seeds that give the same R numbers at a different stream position.

Usage:  python3 -m seed42.origins <seed> <words_in_block> [skip_words=0]

R fills its Mersenne-Twister state with the recurrence x <- 69069 x + 1, starting from the
seed, and the first 227 outputs each depend on only three state words. So stepping the seed
once through that recurrence shifts the early stream by exactly one 32-bit word:

    set.seed(2900899); runif(226)   ==   set.seed(42); runif(227)[-1]      (2900899 = 69069*42 + 1)

Two consequences for a search:
- Sweeping every seed at position 0 already covers every starting position inside the first
  227 words. No separate offset search is needed there.
- A seed found that way is one of a family. The seed a person typed is the member that looks
  typed: small, round, a year. This module lists the family, most plausible first.
"""

from __future__ import annotations

import sys

MASK32 = 0xFFFFFFFF
FIRST_BLOCK_WORDS = 227  # outputs 0..226 depend on the seeding recurrence alone
_A = 69069
_A_INVERSE = pow(_A, -1, 2**32)


def step(seed: int, steps: int) -> int:
    """Move a seed `steps` places along x <- 69069 x + 1 (negative: backwards). Unsigned result."""
    x = seed & MASK32
    for _ in range(abs(steps)):
        x = (_A * x + 1) & MASK32 if steps > 0 else (_A_INVERSE * (x - 1)) & MASK32
    return x


def as_set_seed(seed: int) -> int:
    """The signed value to pass to set.seed()."""
    return seed - 2**32 if seed >= 2**31 else seed


def equivalent_origins(seed: int, words: int, skip_words: int = 0) -> list[tuple[int, int]]:
    """Every (seed, skip_words) whose block of `words` raw words equals the given one.

    Only blocks inside the first 227 words have such a family; others return just themselves.
    Sorted by |seed as typed|, so a typed-looking seed comes first.
    """
    if skip_words + words > FIRST_BLOCK_WORDS:
        return [(seed & MASK32, skip_words)]
    family = [
        (step(seed, skip_words - position), position)
        for position in range(FIRST_BLOCK_WORDS - words + 1)
    ]
    return sorted(family, key=lambda origin: abs(as_set_seed(origin[0])))


def main(argv: list[str]) -> int:
    if len(argv) not in (2, 3):
        print(__doc__.strip().splitlines()[2], file=sys.stderr)
        return 2
    seed, words = int(argv[0]), int(argv[1])
    skip_words = int(argv[2]) if len(argv) == 3 else 0
    family = equivalent_origins(seed, words, skip_words)
    print(f"{len(family)} equivalent origins; smallest seeds first:")
    for origin_seed, position in family[:10]:
        print(f"  set.seed({as_set_seed(origin_seed)}) then skip {position} words")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
