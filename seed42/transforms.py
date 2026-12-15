"""Transforms from a standard draw z to a published value: x = forward(a + b*z).

Each entry gives the forward map and its inverse. The inverse puts a published value and
its rounding interval back on the linear scale, where the evidence is counted.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class Transform:
    forward: Callable[[float], float]
    inverse: Callable[[float], float]  # may raise ValueError outside the transform's range
    example: str


def _log(x: float) -> float:
    if x <= 0.0:
        raise ValueError("log of a non-positive value")
    return math.log(x)


def _exp(y: float) -> float:
    try:
        return math.exp(y)
    except OverflowError:
        return math.inf


TRANSFORMS: dict[str, Transform] = {
    "affine": Transform(lambda y: y, lambda x: x, "a + b*z"),
    "exp_affine": Transform(_exp, _log, "exp(a + b*z)"),
}
