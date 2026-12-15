"""Normalised shapes of data-generating programs, and how often each has been seen.

Usage:  python3 -m seed42.shapes witnesses/

A shape is what is left of a program once everything incidental is removed: language,
variable names, comments, parameter values, sample sizes and the number of groups.
`rnorm(n, m, s)`, `np.random.normal(m, s, n)` and `m + s*randn(n, 1)` are all

    normal>affine

Shapes are never typed in by hand for a finding. They are derived from verified witnesses,
so two people who write the same program differently cannot create two catalogue entries,
and the counts are a record of what has been proved, not of what was guessed.

Grammar (canonical text):
    program := ["reseeded:"] block (" | " block)*
    block   := family (">" transform)+ ["+"]        "+" means: repeated back to back
    family  := the stream's draw family (generators.STREAMS[...].family)
    transform := a key of transforms.TRANSFORMS, or "monotone" for a rank claim
"""

from __future__ import annotations

import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from .generators import STREAMS
from .transforms import TRANSFORMS
from .witness import ClaimKind, Witness, WitnessError, load_witness

MONOTONE = "monotone"
RESEEDED = "reseeded:"


@dataclass(frozen=True)
class Block:
    family: str
    transforms: tuple[str, ...]
    repeated: bool = False

    def text(self) -> str:
        return ">".join((self.family, *self.transforms)) + ("+" if self.repeated else "")


@dataclass(frozen=True)
class Shape:
    blocks: tuple[Block, ...]
    reseeded: bool = False  # every block restarts from the same stream position

    def text(self) -> str:
        return (RESEEDED if self.reseeded else "") + " | ".join(b.text() for b in self.blocks)


def _families() -> set[str]:
    return {spec.family for spec in STREAMS.values()}


def parse_shape(text: str) -> Shape:
    """Read canonical text back into a Shape. Raises ValueError on anything else."""
    reseeded = text.startswith(RESEEDED)
    blocks = []
    for part in text.removeprefix(RESEEDED).split(" | "):
        repeated = part.endswith("+")
        family, *transforms = part.removesuffix("+").split(">")
        if family not in _families():
            raise ValueError(f"unknown draw family {family!r} in shape {text!r}")
        if not transforms or any(t != MONOTONE and t not in TRANSFORMS for t in transforms):
            raise ValueError(f"unknown or missing transform in shape {text!r}")
        blocks.append(Block(family, tuple(transforms), repeated))
    shape = Shape(tuple(blocks), reseeded)
    if shape != _collapse(shape.blocks, reseeded):
        raise ValueError(f"shape {text!r} is not in canonical form")
    return shape


def _collapse(blocks: Iterable[Block], reseeded: bool) -> Shape:
    """Merge runs of identical blocks, so two groups and twenty groups are one shape."""
    out: list[Block] = []
    for block in blocks:
        if out and (out[-1].family, out[-1].transforms) == (block.family, block.transforms):
            out[-1] = Block(block.family, block.transforms, True)
        else:
            out.append(block)
    return Shape(tuple(out), reseeded)


def block_of(witness: Witness) -> Block:
    claim = witness.claim
    transform = MONOTONE if claim.kind is ClaimKind.RANK else claim.transform
    assert transform is not None
    return Block(STREAMS[claim.stream].family, (transform,))


def shape_of(program: list[Witness]) -> Shape:
    """Shape of the witnesses that make up one program, in stream order."""
    ordered = sorted(program, key=lambda w: w.claim.skip_words)
    positions = {(w.claim.seed, w.claim.skip_words) for w in ordered}
    reseeded = len(ordered) > 1 and len(positions) == 1
    return _collapse((block_of(w) for w in ordered), reseeded)


def tally(witnesses: Iterable[Witness]) -> Counter[str]:
    """How many programs have each shape. Witnesses sharing source and `program` are one program."""
    programs: dict[tuple[str, str], list[Witness]] = defaultdict(list)
    for witness in witnesses:
        programs[(witness.citation, witness.program)].append(witness)
    return Counter(shape_of(group).text() for group in programs.values())


def main(argv: list[str]) -> int:
    if not argv:
        print("usage: python3 -m seed42.shapes <witness folder or file> ...", file=sys.stderr)
        return 2
    paths = [p for arg in argv for p in (sorted(Path(arg).rglob("*.json")) if Path(arg).is_dir() else [Path(arg)])]
    witnesses = []
    for path in paths:
        try:
            witnesses.append(load_witness(path))
        except WitnessError as exc:
            print(f"skipped {path}: {exc}", file=sys.stderr)
    for shape, count in tally(witnesses).most_common():
        print(f"{count:6d}  {shape}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
