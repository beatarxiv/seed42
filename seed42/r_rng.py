"""Bit-exact R Mersenne-Twister RNG, core distributions, sampling, and rounding.

Pure Python 3.10+ standard library plus internal reuse of `seed42.generators`.
Designed to be exposed to `seed42-program/2` submissions as `seed42_r` without
requiring an R runtime or `libRmath`, while tracking exact 32-bit MT19937 words
consumed for deterministic speed-prior work accounting.
"""

from __future__ import annotations

import math
from decimal import Decimal, ROUND_HALF_UP, localcontext
from enum import Enum
from typing import Any, Iterator, Sequence, TypeVar, overload

from .generators import (
    _STD_NORMAL,
    _engine,
    _r_rnorm,
    _r_unif,
    r_initial_state,
)

T = TypeVar("T")

ALLOWED_EXPORTS: tuple[str, ...] = (
    "RRng",
    "RStream",
    "NormalKind",
    "SampleKind",
    "r_round_even",
    "r_round_half_up",
)

__all__ = [*ALLOWED_EXPORTS, "ALLOWED_EXPORTS"]

# R src/nmath/sexp.c (Ahrens & Dieter 1972) exponential lookup table.
_EXP_Q: tuple[float, ...] = (
    0.6931471805599453,
    0.9333736875190459,
    0.9888777961838675,
    0.9984959252914960,
    0.9998292811061389,
    0.9999833164100727,
    0.9999985691438767,
    0.9999998906925558,
    0.9999999924734159,
    0.9999999995283275,
    0.9999999999728814,
    0.9999999999985598,
    0.9999999999999289,
    0.9999999999999968,
    0.9999999999999999,
    1.0000000000000000,
)

# R src/nmath/rgamma.c (Ahrens & Dieter 1982) constants.
_GAMMA_SQRT32 = 5.656854
_GAMMA_EXP_M1 = 0.36787944117144232159
_GAMMA_Q = (
    0.04166669,
    0.02083148,
    0.00801191,
    0.00144121,
    -7.388e-5,
    2.4511e-4,
    2.424e-4,
)
_GAMMA_A = (
    0.3333333,
    -0.250003,
    0.2000062,
    -0.1662921,
    0.1423657,
    -0.1367177,
    0.1233795,
)

# R src/nmath/rbeta.c (Cheng 1978) overflow guard: DBL_MAX_EXP * ln(2).
_BETA_EXPMAX = 709.78271289338397

# Threshold above which every binary64 float is already an exact integer.
_EXACT_INT_FLOAT = float(1 << 53)


class NormalKind(str, Enum):
    """R's `RNGkind(normal.kind = ...)` algorithms."""

    INVERSION = "Inversion"
    BOX_MULLER = "Box-Muller"
    KINDERMAN_RAMAGE = "Kinderman-Ramage"


class SampleKind(str, Enum):
    """R's `RNGkind(sample.kind = ...)` integer-index algorithms."""

    REJECTION = "Rejection"  # R >= 3.6 default (bit-masked R_unif_index)
    ROUNDING = "Rounding"  # R < 3.6 default (floor(n * unif_rand()))


def _parse_normal_kind(value: NormalKind | str) -> NormalKind:
    if isinstance(value, NormalKind):
        return value
    if not isinstance(value, str):
        raise ValueError(f"normal_kind must be a NormalKind or str, got {type(value).__name__}")
    try:
        return NormalKind(value)
    except ValueError as exc:
        valid = ", ".join(k.value for k in NormalKind)
        raise ValueError(f"unsupported normal_kind {value!r}; expected one of: {valid}") from exc


def _parse_sample_kind(value: SampleKind | str) -> SampleKind:
    if isinstance(value, SampleKind):
        return value
    if not isinstance(value, str):
        raise ValueError(f"sample_kind must be a SampleKind or str, got {type(value).__name__}")
    try:
        return SampleKind(value)
    except ValueError as exc:
        valid = ", ".join(k.value for k in SampleKind)
        raise ValueError(f"unsupported sample_kind {value!r}; expected one of: {valid}") from exc


def _require_int(value: int, name: str, *, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {type(value).__name__}")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _require_number(
    value: float,
    name: str,
    *,
    allow_inf: bool = False,
    min_inclusive: float | None = None,
    min_exclusive: float | None = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number, got {type(value).__name__}")
    val = float(value)
    if math.isnan(val) or (not allow_inf and math.isinf(val)):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if min_inclusive is not None and val < min_inclusive:
        raise ValueError(f"{name} must be >= {min_inclusive}, got {val}")
    if min_exclusive is not None and val <= min_exclusive:
        raise ValueError(f"{name} must be > {min_exclusive}, got {val}")
    return val


def _revsort(values: list[float], perm: list[int]) -> None:
    """In-place R `src/main/sort.c` `revsort()` (1-based heapsort descending on `values`).

    Moves `perm` in lockstep with `values`, preserving R's exact tie ordering for
    `ProbSampleReplace`.
    """
    n = len(values)
    if n <= 1:
        return
    a = [0.0, *values]
    ib = [0, *perm]
    left = (n >> 1) + 1
    ir = n
    while True:
        if left > 1:
            left -= 1
            ra = a[left]
            ii = ib[left]
        else:
            ra = a[ir]
            ii = ib[ir]
            a[ir] = a[1]
            ib[ir] = ib[1]
            ir -= 1
            if ir == 1:
                a[1] = ra
                ib[1] = ii
                break
        i = left
        j = left << 1
        while j <= ir:
            if j < ir and a[j] > a[j + 1]:
                j += 1
            if ra > a[j]:
                a[i] = a[j]
                ib[i] = ib[j]
                i = j
                j += i
            else:
                j = ir + 1
        a[i] = ra
        ib[i] = ii
    values[:] = a[1:]
    perm[:] = ib[1:]


def _require_float_any(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number, got {type(value).__name__}")
    return float(value)


def r_round_even(x: float, digits: int = 0) -> float:
    """Exact R 4.0+ `round(x, digits)` (`fround.c`: nearest binary64 decimal, ties to even).

    Unlike Python's built-in `round()`, which compares `x` against exact decimal
    gridpoints, R 4.0+ selects whichever IEEE-754 binary64 representable decimal
    multiple of `10^-digits` is closer to `x`, breaking exact ties to the even digit.
    """
    d = _require_int(digits, "digits")
    val = _require_float_any(x, "x")
    if not math.isfinite(val) or val == 0.0:
        return val
    if d == 0:
        return math.copysign(float(round(val)), val)
    ax = abs(val)
    if d > 0 and ax >= _EXACT_INT_FLOAT:
        return val
    if d > 308:
        return val
    if d < -308:
        return math.copysign(0.0, val)

    with localcontext() as ctx:
        ctx.prec = max(1200, abs(d) + 360)
        dx = Decimal(ax)
        if d > 0:
            k = int(dx * (Decimal(10) ** d))
            lo_f = float(f"{k}e{-d}")
            hi_f = float(f"{k + 1}e{-d}")
            if lo_f > ax:
                k -= 1
                hi_f = lo_f
                lo_f = float(f"{k}e{-d}")
            elif hi_f < ax:
                k += 1
                lo_f = hi_f
                hi_f = float(f"{k + 1}e{-d}")
        else:
            scale = Decimal(10) ** (-d)
            k = int(dx // scale)
            lo_f = float(Decimal(k) * scale)
            hi_f = float(Decimal(k + 1) * scale)
            if lo_f == hi_f:
                return val
            if lo_f > ax:
                k -= 1
                hi_f = lo_f
                lo_f = float(Decimal(k) * scale)
            elif hi_f < ax:
                k += 1
                lo_f = hi_f
                hi_f = float(Decimal(k + 1) * scale)

        d_lo = dx - Decimal(lo_f)
        d_hi = Decimal(hi_f) - dx
        if d_lo < d_hi:
            return math.copysign(lo_f, val)
        if d_hi < d_lo:
            return math.copysign(hi_f, val)
        return math.copysign(lo_f if (k % 2 == 0) else hi_f, val)


def r_round_half_up(x: float, digits: int = 0) -> float:
    """Decimal half-away-from-zero rounding (matches spreadsheet/SPSS post-processing)."""
    d = _require_int(digits, "digits")
    val = _require_float_any(x, "x")
    if not math.isfinite(val) or val == 0.0:
        return val
    if d >= 0 and abs(val) >= _EXACT_INT_FLOAT:
        return val
    if d > 308:
        return val
    if d < -308:
        return math.copysign(0.0, val)
    with localcontext() as ctx:
        ctx.prec = max(1200, abs(d) + 360)
        quantum = Decimal(1).scaleb(-d)
        rounded = Decimal(str(val)).quantize(quantum, rounding=ROUND_HALF_UP)
        result = float(rounded)
    return math.copysign(0.0, val) if result == 0.0 else result


class RRng:
    """Pure-Python stdlib implementation of R's MT19937 RNG and core `nmath` samplers."""

    __slots__ = (
        "_normal_kind",
        "_sample_kind",
        "_raw_word",
        "_words_consumed",
        "_inv_normal",
        "_bm_cached",
    )

    def __init__(
        self,
        seed: int,
        *,
        skip_words: int = 0,
        normal_kind: NormalKind | str = NormalKind.INVERSION,
        sample_kind: SampleKind | str = SampleKind.REJECTION,
    ) -> None:
        _require_int(seed, "seed")
        skip_n = _require_int(skip_words, "skip_words", minimum=0)
        self._normal_kind = _parse_normal_kind(normal_kind)
        self._sample_kind = _parse_sample_kind(sample_kind)
        self._raw_word = _engine(r_initial_state(seed))
        self._words_consumed = 0
        self._inv_normal: Iterator[float] = _r_rnorm(self._next_word)
        self._bm_cached: float | None = None
        if skip_n:
            self.skip(skip_n)

    def _next_word(self) -> int:
        self._words_consumed += 1
        return self._raw_word()

    @property
    def words_consumed(self) -> int:
        """Exact total 32-bit MT19937 words drawn since initialization."""
        return self._words_consumed

    @property
    def normal_kind(self) -> NormalKind:
        return self._normal_kind

    @property
    def sample_kind(self) -> SampleKind:
        return self._sample_kind

    def skip(self, words: int) -> None:
        """Advance the underlying 32-bit MT19937 stream by `words` outputs."""
        n = _require_int(words, "words", minimum=0)
        raw = self._raw_word
        for _ in range(n):
            raw()
        self._words_consumed += n

    def unif_raw(self) -> float:
        """Draw one raw R `unif_rand()` uniform in (0, 1) with R's `fixup()`."""
        return _r_unif(self._next_word)

    def _norm_raw(self) -> float:
        if self._normal_kind is NormalKind.INVERSION:
            return next(self._inv_normal)
        if self._normal_kind is NormalKind.BOX_MULLER:
            if self._bm_cached is not None:
                val = self._bm_cached
                self._bm_cached = None
                return val
            theta = 2.0 * math.pi * self.unif_raw()
            radius = math.sqrt(-2.0 * math.log(self.unif_raw()))
            self._bm_cached = radius * math.sin(theta)
            return radius * math.cos(theta)
        return self._norm_kinderman_ramage()

    def _norm_kinderman_ramage(self) -> float:
        # R src/nmath/snorm.c Kinderman_Ramage (with 2003 bugfix).
        a_const = 2.216035867166471
        c1 = 0.3989422804014327
        c2 = 0.180025191068563
        u = self.unif_raw()
        if u < 0.884070402298758:
            v = self.unif_raw()
            return a_const * (1.131131635444180 * u + v - 1.0)
        if u >= 0.973310954173898:
            half_a2 = a_const * a_const / 2.0
            while True:
                v = self.unif_raw()
                w = self.unif_raw()
                t = half_a2 - math.log(w)
                if v * v * t <= half_a2:
                    val = math.sqrt(2.0 * t)
                    return val if u < 0.986655477086949 else -val
        if u >= 0.958720824790463:
            while True:
                v = self.unif_raw()
                w = self.unif_raw()
                z = v - w
                t = a_const - 0.630834801921960 * min(v, w)
                if max(v, w) <= 0.755591531667601 or (
                    0.034240503750111 * abs(z) <= c1 * math.exp(-t * t / 2.0) - c2 * (a_const - t)
                ):
                    return t if z < 0.0 else -t
        if u >= 0.911312780288703:
            while True:
                v = self.unif_raw()
                w = self.unif_raw()
                z = v - w
                t = 0.479727404222441 + 1.105473661022070 * min(v, w)
                if max(v, w) <= 0.872834976671790 or (
                    0.049264496373128 * abs(z) <= c1 * math.exp(-t * t / 2.0) - c2 * (a_const - t)
                ):
                    return t if z < 0.0 else -t
        while True:
            v = self.unif_raw()
            w = self.unif_raw()
            z = v - w
            t = 0.479727404222441 - 0.595507138015940 * min(v, w)
            if t < 0.0:
                continue
            if max(v, w) <= 0.805577924423817 or (
                0.053377549506886 * abs(z) <= c1 * math.exp(-t * t / 2.0) - c2 * (a_const - t)
            ):
                return t if z < 0.0 else -t

    def _exp_raw(self) -> float:
        # R src/nmath/sexp.c (Ahrens & Dieter 1972).
        a = 0.0
        u = self.unif_raw()
        q0 = _EXP_Q[0]
        while True:
            u += u
            if u > 1.0:
                break
            a += q0
        u -= 1.0
        if u <= q0:
            return a + u
        i = 0
        ustar = self.unif_raw()
        umin = ustar
        while True:
            ustar = self.unif_raw()
            if umin > ustar:
                umin = ustar
            i += 1
            if u <= _EXP_Q[i]:
                break
        return a + umin * q0

    def _gamma_raw(self, a: float, scale: float) -> float:
        # R src/nmath/rgamma.c (Ahrens & Dieter 1982: GS for a < 1, GD for a >= 1).
        if a == 0.0 or scale == 0.0:
            return 0.0
        if a < 1.0:
            e = 1.0 + _GAMMA_EXP_M1 * a
            while True:
                p = e * self.unif_raw()
                if p >= 1.0:
                    x = -math.log((e - p) / a)
                    if self._exp_raw() >= (1.0 - a) * math.log(x):
                        return scale * x
                else:
                    x = math.exp(math.log(p) / a)
                    if self._exp_raw() >= x:
                        return scale * x

        q1, q2, q3, q4, q5, q6, q7 = _GAMMA_Q
        a1, a2, a3, a4, a5, a6, a7 = _GAMMA_A
        s2 = a - 0.5
        s = math.sqrt(s2)
        d = _GAMMA_SQRT32 - s * 12.0
        t = self._norm_raw()
        x = s + 0.5 * t
        ret_val = x * x
        if t >= 0.0:
            return scale * ret_val
        u = self.unif_raw()
        if d * u <= t * t * t:
            return scale * ret_val

        r = 1.0 / a
        q0 = ((((((q7 * r + q6) * r + q5) * r + q4) * r + q3) * r + q2) * r + q1) * r
        if a <= 3.686:
            b = 0.463 + s + 0.178 * s2
            si = 1.235
            c = 0.195 / s - 0.079 + 0.16 * s
        elif a <= 13.022:
            b = 1.654 + 0.0076 * s2
            si = 1.68 / s + 0.275
            c = 0.062 / s + 0.024
        else:
            b = 1.77
            si = 0.75
            c = 0.1515 / s

        if x > 0.0:
            v = t / (s + s)
            if abs(v) <= 0.25:
                q = q0 + 0.5 * t * t * (
                    ((((((a7 * v + a6) * v + a5) * v + a4) * v + a3) * v + a2) * v + a1) * v
                )
            else:
                q = q0 - s * t + 0.25 * t * t + (s2 + s2) * math.log(1.0 + v)
            if math.log(1.0 - u) <= q:
                return scale * ret_val

        while True:
            e = self._exp_raw()
            u = self.unif_raw()
            u = u + u - 1.0
            t = (b - si * e) if u < 0.0 else (b + si * e)
            if t >= -0.71874483771719:
                v = t / (s + s)
                if abs(v) <= 0.25:
                    q = q0 + 0.5 * t * t * (
                        ((((((a7 * v + a6) * v + a5) * v + a4) * v + a3) * v + a2) * v + a1) * v
                    )
                else:
                    q = q0 - s * t + 0.25 * t * t + (s2 + s2) * math.log(1.0 + v)
                if q > 0.0:
                    w = math.expm1(q)
                    if c * abs(u) <= w * math.exp(e - 0.5 * t * t):
                        x = s + 0.5 * t
                        return scale * x * x

    def _beta_raw(self, aa: float, bb: float) -> float:
        # R src/nmath/rbeta.c (Cheng 1978: BC for min <= 1, BB for min > 1).
        a = min(aa, bb)
        b = max(aa, bb)
        if a <= 1.0:
            alpha = a + b
            beta = 1.0 / a
            delta = 1.0 + b - a
            k1 = delta * (0.0138889 + 0.0416667 * a) / (b * beta - 0.777778)
            k2 = 0.25 + (0.5 + 0.25 / delta) * a
            while True:
                u1 = self.unif_raw()
                u2 = self.unif_raw()
                if u1 < 0.5:
                    y = u1 * u2
                    z = u1 * y
                    if 0.25 * u2 + z - y >= k1:
                        continue
                else:
                    z = u1 * u1 * u2
                    if z <= 0.25:
                        v = beta * math.log(u1 / (1.0 - u1))
                        w = math.inf if v > _BETA_EXPMAX else b * math.exp(v)
                        break
                    if z >= k2:
                        continue
                v = beta * math.log(u1 / (1.0 - u1))
                w = math.inf if v > _BETA_EXPMAX else b * math.exp(v)
                if alpha * (math.log(alpha / (a + w)) + v) - 1.3862944 >= math.log(z):
                    break
            return (w / (a + w)) if aa != a else (a / (a + w))

        alpha = a + b
        beta = math.sqrt((alpha - 2.0) / (2.0 * a * b - alpha))
        gamma = a + 1.0 / beta
        while True:
            u1 = self.unif_raw()
            u2 = self.unif_raw()
            v = beta * math.log(u1 / (1.0 - u1))
            w = math.inf if v > _BETA_EXPMAX else a * math.exp(v)
            z = u1 * u1 * u2
            r = gamma * v - 1.3862944
            s = a + r - w
            if s + 2.609438 >= 5.0 * z:
                break
            t = math.log(z)
            if s > t or r + alpha * math.log(alpha / (b + w)) >= t:
                break
        return (w / (b + w)) if aa == a else (b / (b + w))

    def _rbits(self, bits: int) -> int:
        # R src/main/RNG.c: `for (n = 0; n <= bits; n += 16)` (bits == 16 uses 2 chunks).
        v = 0
        for _ in range(0, bits + 1, 16):
            v1 = int(math.floor(self.unif_raw() * 65536.0))
            v = 65536 * v + v1
        return v & ((1 << bits) - 1)

    def _unif_index(self, dn: int) -> int:
        if self._sample_kind is SampleKind.ROUNDING:
            return int(math.floor(dn * self.unif_raw()))
        if dn <= 0:
            return 0
        bits = int(math.ceil(math.log2(dn)))
        while True:
            dv = self._rbits(bits)
            if dv < dn:
                return dv

    # --- Public distribution methods -------------------------------------------------------

    def runif(self, n: int, min: float = 0.0, max: float = 1.0) -> list[float]:
        count = _require_int(n, "n", minimum=0)
        lo = _require_number(min, "min")
        hi = _require_number(max, "max")
        if lo > hi:
            raise ValueError(f"min ({lo}) must be <= max ({hi})")
        if count == 0:
            return []
        if lo == hi:
            return [lo] * count
        span = hi - lo
        return [lo + span * self.unif_raw() for _ in range(count)]

    def rnorm(self, n: int, mean: float = 0.0, sd: float = 1.0) -> list[float]:
        count = _require_int(n, "n", minimum=0)
        mu = _require_number(mean, "mean")
        sigma = _require_number(sd, "sd", min_inclusive=0.0)
        if count == 0:
            return []
        if sigma == 0.0:
            return [mu] * count
        return [mu + sigma * self._norm_raw() for _ in range(count)]

    @staticmethod
    def qnorm(p: float, mean: float = 0.0, sd: float = 1.0) -> float:
        prob = _require_number(p, "p")
        if not (0.0 < prob < 1.0):
            raise ValueError(f"p must be in (0, 1), got {prob}")
        mu = _require_number(mean, "mean")
        sigma = _require_number(sd, "sd", min_inclusive=0.0)
        if sigma == 0.0:
            return mu
        return mu + sigma * _STD_NORMAL.inv_cdf(prob)

    def rexp(self, n: int, rate: float = 1.0) -> list[float]:
        count = _require_int(n, "n", minimum=0)
        r = _require_number(rate, "rate", allow_inf=True, min_exclusive=0.0)
        if count == 0:
            return []
        if math.isinf(r):
            return [0.0] * count
        scale = 1.0 / r
        return [scale * self._exp_raw() for _ in range(count)]

    def rgamma(
        self,
        n: int,
        shape: float,
        rate: float | None = None,
        scale: float | None = None,
    ) -> list[float]:
        count = _require_int(n, "n", minimum=0)
        a = _require_number(shape, "shape", min_inclusive=0.0)
        if rate is not None and scale is not None:
            raise ValueError("specify either 'rate' or 'scale', not both")
        if scale is not None:
            sc = _require_number(scale, "scale", min_inclusive=0.0)
        elif rate is not None:
            r = _require_number(rate, "rate", allow_inf=True, min_exclusive=0.0)
            sc = 0.0 if math.isinf(r) else 1.0 / r
        else:
            sc = 1.0
        if count == 0:
            return []
        if a == 0.0 or sc == 0.0:
            return [0.0] * count
        return [self._gamma_raw(a, sc) for _ in range(count)]

    def rchisq(self, n: int, df: float) -> list[float]:
        count = _require_int(n, "n", minimum=0)
        dof = _require_number(df, "df", min_inclusive=0.0)
        return self.rgamma(count, dof / 2.0, scale=2.0)

    def rt(self, n: int, df: float) -> list[float]:
        count = _require_int(n, "n", minimum=0)
        dof = _require_number(df, "df", allow_inf=True, min_exclusive=0.0)
        if count == 0:
            return []
        if math.isinf(dof):
            return [self._norm_raw() for _ in range(count)]
        half_df = dof / 2.0
        out: list[float] = []
        for _ in range(count):
            num = self._norm_raw()
            out.append(num / math.sqrt(self._gamma_raw(half_df, 2.0) / dof))
        return out

    def rbeta(self, n: int, shape1: float, shape2: float) -> list[float]:
        count = _require_int(n, "n", minimum=0)
        a = _require_number(shape1, "shape1", min_exclusive=0.0)
        b = _require_number(shape2, "shape2", min_exclusive=0.0)
        if count == 0:
            return []
        return [self._beta_raw(a, b) for _ in range(count)]

    def rlnorm(self, n: int, meanlog: float = 0.0, sdlog: float = 1.0) -> list[float]:
        count = _require_int(n, "n", minimum=0)
        mu = _require_number(meanlog, "meanlog")
        sigma = _require_number(sdlog, "sdlog", min_inclusive=0.0)
        if count == 0:
            return []
        if sigma == 0.0:
            return [math.exp(mu)] * count
        return [math.exp(mu + sigma * self._norm_raw()) for _ in range(count)]

    def rweibull(self, n: int, shape: float, scale: float = 1.0) -> list[float]:
        count = _require_int(n, "n", minimum=0)
        a = _require_number(shape, "shape", min_exclusive=0.0)
        sc = _require_number(scale, "scale", min_inclusive=0.0)
        if count == 0:
            return []
        if sc == 0.0:
            return [0.0] * count
        inv_shape = 1.0 / a
        return [sc * ((-math.log(self.unif_raw())) ** inv_shape) for _ in range(count)]

    def rcauchy(self, n: int, location: float = 0.0, scale: float = 1.0) -> list[float]:
        count = _require_int(n, "n", minimum=0)
        loc = _require_number(location, "location")
        sc = _require_number(scale, "scale", min_inclusive=0.0)
        if count == 0:
            return []
        if sc == 0.0:
            return [loc] * count
        return [loc + sc * math.tan(math.pi * self.unif_raw()) for _ in range(count)]

    def rlogis(self, n: int, location: float = 0.0, scale: float = 1.0) -> list[float]:
        count = _require_int(n, "n", minimum=0)
        loc = _require_number(location, "location")
        sc = _require_number(scale, "scale", min_inclusive=0.0)
        if count == 0:
            return []
        if sc == 0.0:
            return [loc] * count
        out: list[float] = []
        for _ in range(count):
            u = self.unif_raw()
            out.append(loc + sc * math.log(u / (1.0 - u)))
        return out

    @overload
    def sample(
        self,
        x: int,
        size: int | None = None,
        replace: bool = False,
        prob: Sequence[float] | None = None,
    ) -> list[int]: ...

    @overload
    def sample(
        self,
        x: Sequence[T],
        size: int | None = None,
        replace: bool = False,
        prob: Sequence[float] | None = None,
    ) -> list[T]: ...

    def sample(
        self,
        x: Sequence[Any] | int,
        size: int | None = None,
        replace: bool = False,
        prob: Sequence[float] | None = None,
    ) -> list[Any]:
        """Exact R `sample(x, size, replace, prob)`.

        If `x` is a positive integer, samples from `1..x` (matching R's `sample(n)`).
        """
        if isinstance(x, bool):
            raise ValueError("x must be a sequence or positive integer, not bool")
        seq: Sequence[Any] = range(1, _require_int(x, "x", minimum=1) + 1) if isinstance(x, int) else x
        n = len(seq)
        k = n if size is None else _require_int(size, "size", minimum=0)
        if not isinstance(replace, bool):
            raise ValueError(f"replace must be a bool, got {type(replace).__name__}")
        if k > 0 and n == 0:
            raise ValueError("cannot take a positive sample from an empty population")
        if not replace and k > n:
            raise ValueError(f"cannot take a sample larger than the population ({k} > {n}) when replace=False")

        if prob is not None:
            if len(prob) != n:
                raise ValueError(f"prob length ({len(prob)}) must equal population length ({n})")
            weights = [_require_number(v, "prob", min_inclusive=0.0) for v in prob]
            total = sum(weights)
            if total <= 0.0:
                raise ValueError("prob must contain at least one positive weight")
            if not replace:
                raise NotImplementedError("weighted sample without replacement is not implemented")
            p = [v / total for v in weights]
            if sum(1 for v in p if n * v > 0.1) > 200:
                raise NotImplementedError(
                    "R switches to Walker's alias method when sum(n * p > 0.1) > 200"
                )
            if k == 0:
                return []
            perm = list(range(n))
            _revsort(p, perm)
            for i in range(1, n):
                p[i] += p[i - 1]
            out: list[Any] = []
            for _ in range(k):
                ru = self.unif_raw()
                j = 0
                while j < n - 1 and ru > p[j]:
                    j += 1
                out.append(seq[perm[j]])
            return out

        if k == 0:
            return []
        if replace:
            return [seq[self._unif_index(n)] for _ in range(k)]
        pool = list(seq)
        m = n
        out = []
        for _ in range(k):
            j = self._unif_index(m)
            out.append(pool[j])
            m -= 1
            pool[j] = pool[m]
        return out


RStream = RRng
