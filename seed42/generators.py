"""Exact replays of seeded generators, using only the Python standard library.

Python's own `random.Random` is MT19937, and `setstate` accepts any 624-word state.
So R's and NumPy's Mersenne-Twister streams can be replayed by building their initial
state the way each program does and reading raw 32-bit words from the stdlib engine.

Every stream is described by a `StreamSpec` in `STREAMS`. The verifier reads the spec
(seed width, peak density of the standard draw) and never branches on a stream's name.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from itertools import islice
from statistics import NormalDist
from typing import Callable, Iterator

MASK32 = 0xFFFFFFFF
MAX_SKIP_WORDS = 250_000
_STD_NORMAL = NormalDist()
_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)

WordSource = Callable[[], int]


def _engine(words: list[int]) -> WordSource:
    """A source of tempered 32-bit outputs from the given 624-word state."""
    rng = random.Random()
    rng.setstate((3, tuple(words) + (624,), None))
    return lambda: rng.getrandbits(32)


# --- R: set.seed(seed), RNGkind("Mersenne-Twister", "Inversion") -------------------------


def r_initial_state(seed: int) -> list[int]:
    """State after RNG_Init(MERSENNE_TWISTER, seed) in R's src/main/RNG.c.

    Fifty scrambling steps of x <- 69069 x + 1, one more for the slot that holds the
    position, then one per state word. An unseeded session calls the same routine with
    TimeToSeed(), an unsigned int, so it also starts in one of these 2^32 states.
    """
    x = seed & MASK32
    for _ in range(51):
        x = (69069 * x + 1) & MASK32
    words = []
    for _ in range(624):
        x = (69069 * x + 1) & MASK32
        words.append(x)
    return words


def _r_unif(word: WordSource) -> float:
    value = word() * 2.3283064365386963e-10
    if value <= 0.0:  # R's fixup(): never return exactly 0 or 1
        return 0.5 * 2.328306437080797e-10
    if 1.0 - value <= 0.0:
        return 1.0 - 0.5 * 2.328306437080797e-10
    return value


def _r_runif(word: WordSource) -> Iterator[float]:
    while True:
        yield _r_unif(word)


def _r_rnorm(word: WordSource) -> Iterator[float]:
    big = 134217728  # 2^27: inversion uses two uniforms for 59 bits of resolution
    while True:
        u = int(big * _r_unif(word)) + _r_unif(word)
        yield _STD_NORMAL.inv_cdf(u / big)


# --- NumPy legacy: np.random.seed(seed) / RandomState(seed) ------------------------------


def numpy_legacy_initial_state(seed: int) -> list[int]:
    """State after init_genrand(seed), which is what an integer seed gets."""
    words = [seed & MASK32]
    for i in range(1, 624):
        prev = words[-1]
        words.append((1812433253 * (prev ^ (prev >> 30)) + i) & MASK32)
    return words


def _np_double(word: WordSource) -> float:
    a, b = word() >> 5, word() >> 6
    return (a * 67108864.0 + b) / 9007199254740992.0


def _np_random_sample(word: WordSource) -> Iterator[float]:
    while True:
        yield _np_double(word)


def _np_standard_normal(word: WordSource) -> Iterator[float]:
    """Legacy polar method. Each accepted pair yields f*x2 first, then the cached f*x1."""
    while True:
        while True:
            x1 = 2.0 * _np_double(word) - 1.0
            x2 = 2.0 * _np_double(word) - 1.0
            r2 = x1 * x1 + x2 * x2
            if 0.0 < r2 < 1.0:
                break
        f = math.sqrt(-2.0 * math.log(r2) / r2)
        yield f * x2
        yield f * x1


# --- Registry -----------------------------------------------------------------------------


@dataclass(frozen=True)
class StreamSpec:
    """One family of standard draws.

    family:       the distribution of one standard draw; the name used in program shapes.
    seed_bits:    log2 of the number of distinct starting states the program can reach.
                  The verifier charges all of them, whatever the witness says it searched.
    peak_density: largest density of one standard draw; bounds the chance that an
                  unrelated value lands in a tolerance window.
    """

    initial_state: Callable[[int], list[int]]
    draws: Callable[[WordSource], Iterator[float]]
    family: str
    seed_bits: int
    peak_density: float
    replay_hint: str


STREAMS: dict[str, StreamSpec] = {
    "r_mt:runif": StreamSpec(r_initial_state, _r_runif, "uniform", 32, 1.0, "set.seed({seed}); runif(n)"),
    "r_mt:rnorm": StreamSpec(r_initial_state, _r_rnorm, "normal", 32, _INV_SQRT_2PI, "set.seed({seed}); rnorm(n)"),
    "numpy_legacy:random_sample": StreamSpec(
        numpy_legacy_initial_state, _np_random_sample, "uniform", 32, 1.0,
        "np.random.seed({seed}); np.random.random_sample(n)"),
    "numpy_legacy:standard_normal": StreamSpec(
        numpy_legacy_initial_state, _np_standard_normal, "normal", 32, _INV_SQRT_2PI,
        "np.random.seed({seed}); np.random.standard_normal(n)"),
}


def draws(stream: str, seed: int, n: int, skip_words: int = 0) -> list[float]:
    """The first n standard draws of `stream` after discarding `skip_words` raw 32-bit words.

    `skip_words` places a block anywhere in a program: earlier calls consume words, and a
    count in words also covers blocks that start at an odd position.
    """
    spec = STREAMS[stream]
    word = _engine(spec.initial_state(seed))
    for _ in range(skip_words):
        word()
    return list(islice(spec.draws(word), n))
