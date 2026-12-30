"""Normalised shapes of data-generating programs, and how often each has been seen.

Usage:  python3 -m seed42.shapes witnesses/synthetic/ certificates/synthetic/

A shape is what is left of a program once everything incidental is removed: language,
variable names, comments, parameter values, sample sizes and the number of groups.
`rnorm(n, m, s)`, `np.random.normal(m, s, n)` and `m + s*randn(n, 1)` are all

    normal>affine

Shapes are never typed in by hand for a finding. They are derived from verified witnesses
or target-bound certificates (including `seed42-program/1` DSL programs), so two people
who write the same program differently cannot create two catalogue entries, and the counts
are a record of what has been proved, not of what was guessed.

Grammar (canonical text):
    program   := ["reseeded:"] block (" | " block)*
    block     := family (">" transform)+ ["+"]      "+" means: repeated back to back
    family    := the stream's draw family (generators.STREAMS[...].family)
    transform := a key of transforms.TRANSFORMS, "monotone" for a rank claim, or a
                 canonical DSL shape transform ("clip", "filter", "fold", "joint",
                 "patch", "program", "qnorm", "sort", "trend")
"""

from __future__ import annotations

import ast
import json
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

from .certificate import (
    CERTIFICATE_SCHEMA,
    Certificate,
    CertificateError,
    ProgramClaim,
    parse_certificate,
)
from .generators import STREAMS
from .program import ProgramError, parse_program
from .transforms import TRANSFORMS
from .witness import SCHEMA as WITNESS_SCHEMA
from .witness import Claim, ClaimKind, Witness, WitnessError, parse_witness, unique_fields

MONOTONE = "monotone"
RESEEDED = "reseeded:"
PROGRAM_TRANSFORMS: frozenset[str] = frozenset(
    {"clip", "filter", "fold", "joint", "patch", "program", "qnorm", "sort", "trend"}
)

Record = Witness | Certificate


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


def _valid_transforms() -> set[str]:
    return set(TRANSFORMS) | {MONOTONE} | set(PROGRAM_TRANSFORMS)


def parse_shape(text: str) -> Shape:
    """Read canonical text back into a Shape. Raises ValueError on anything else."""
    reseeded = text.startswith(RESEEDED)
    valid_transforms = _valid_transforms()
    blocks = []
    for part in text.removeprefix(RESEEDED).split(" | "):
        repeated = part.endswith("+")
        family, *transforms = part.removesuffix("+").split(">")
        if family not in _families():
            raise ValueError(f"unknown draw family {family!r} in shape {text!r}")
        if not transforms or any(t not in valid_transforms for t in transforms):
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


def _program_blocks(claim: ProgramClaim) -> tuple[Block, ...]:
    """Derive canonical shape block(s) from a validated `seed42-program/1` claim."""
    parsed = parse_program(claim.source)
    tree = ast.parse(parsed.source, mode="exec")

    draw_families: list[str] = []
    calls: set[str] = set()
    has_inline_patch = False

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if isinstance(node.func, ast.Name):
            fn = node.func.id
            calls.add(fn)
            if fn in ("r_rnorm", "np_normal"):
                draw_families.append("normal")
            elif fn in ("r_runif", "np_uniform"):
                draw_families.append("uniform")
            elif fn == "patch":
                has_inline_patch = True
        elif isinstance(node.func, ast.Attribute):
            attr = node.func.attr
            if attr in ("rnorm", "normal"):
                draw_families.append("normal")
            elif attr in ("runif", "uniform"):
                draw_families.append("uniform")

    if not draw_families:
        raise ValueError("program claim contains no PRNG draw calls")

    transforms: list[str] = []
    has_trend = bool(calls & {"arange", "sin", "cos"})
    has_joint = bool(calls & {"columns", "rows", "orthogonalize"})
    has_filter = bool(calls & {"filter_gt", "filter_lt", "filter_between"})
    has_sort = "sort" in calls
    has_clip = "clip" in calls
    has_fold = "abs" in calls
    has_exp = "exp" in calls
    has_other_nonlinear = bool(calls & {"log", "sqrt", "qnorm"})
    has_patch = has_inline_patch or bool(claim.patches)

    if has_joint:
        transforms.append("joint")
    if has_trend:
        transforms.append("trend")
    if "qnorm" in calls:
        transforms.append("qnorm")
    if has_exp and not (has_joint or has_trend or has_other_nonlinear):
        transforms.append("exp_affine")
    if has_fold:
        transforms.append("fold")
    if has_filter:
        transforms.append("filter")
    if has_sort:
        transforms.append("sort")
    if has_clip:
        if not transforms:
            transforms.append("affine")
        transforms.append("clip")
    if not transforms:
        transforms.append("program" if has_other_nonlinear else "affine")
    if has_patch:
        transforms.append("patch")

    t_tuple = tuple(transforms)
    return tuple(Block(family, t_tuple) for family in draw_families)


def _blocks_of_claim(claim: Claim | ProgramClaim) -> tuple[Block, ...]:
    if isinstance(claim, ProgramClaim):
        return _program_blocks(claim)
    transform = MONOTONE if claim.kind is ClaimKind.RANK else claim.transform
    assert transform is not None
    return (Block(STREAMS[claim.stream].family, (transform,)),)


def block_of(record: Record) -> Block:
    """Return the primary block for a single-block witness or certificate."""
    blocks = _blocks_of_claim(record.claim)
    collapsed = _collapse(blocks, reseeded=False)
    return collapsed.blocks[0]


def shape_of(program: Sequence[Record]) -> Shape:
    """Shape of the witnesses or certificates that make up one program, in stream order."""
    if not program:
        raise ValueError("program must contain at least one witness or certificate")

    def _order_key(rec: Record) -> tuple[int, int, str]:
        if isinstance(rec.claim, Claim):
            return (0, rec.claim.skip_words, rec.id)
        return (1, 0, rec.id)

    ordered = sorted(program, key=_order_key)
    all_classic = all(isinstance(rec.claim, Claim) for rec in ordered)
    reseeded = False
    if all_classic and len(ordered) > 1:
        positions = {
            (rec.claim.seed, rec.claim.skip_words)
            for rec in ordered
            if isinstance(rec.claim, Claim)
        }
        reseeded = len(positions) == 1

    blocks: list[Block] = []
    for rec in ordered:
        blocks.extend(_blocks_of_claim(rec.claim))
    return _collapse(blocks, reseeded)


def _group_key(record: Record) -> tuple[str, str]:
    if isinstance(record, Witness):
        return (record.citation, record.program)
    return (f"{record.target.id}@v{record.target.version}", record.program)


def tally(records: Iterable[Record]) -> Counter[str]:
    """How many programs have each shape. Records sharing source/target and `program` are one program."""
    programs: dict[tuple[str, str], list[Record]] = defaultdict(list)
    for record in records:
        programs[_group_key(record)].append(record)
    return Counter(shape_of(group).text() for group in programs.values())


def _load_record(path: Path) -> Record:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_fields)
    except json.JSONDecodeError as exc:
        raise WitnessError(f"{path}: not valid JSON ({exc})") from exc
    if not isinstance(raw, dict):
        raise WitnessError(f"{path}: the top level must be an object")
    schema = raw.get("schema")
    if schema == CERTIFICATE_SCHEMA:
        return parse_certificate(raw)
    if schema == WITNESS_SCHEMA:
        return parse_witness(raw)
    raise WitnessError(f"schema must be {WITNESS_SCHEMA!r} or {CERTIFICATE_SCHEMA!r}")


def main(argv: list[str] | None = None) -> int:
    if argv is None:
        argv = sys.argv[1:]
    if not argv:
        print(
            "usage: python3 -m seed42.shapes <witness or certificate folder or file> ...",
            file=sys.stderr,
        )
        return 2
    paths = [
        p
        for arg in argv
        for p in (sorted(Path(arg).rglob("*.json")) if Path(arg).is_dir() else [Path(arg)])
    ]
    records: list[Record] = []
    for path in paths:
        try:
            rec = _load_record(path)
            _blocks_of_claim(rec.claim)
            records.append(rec)
        except (WitnessError, CertificateError, ProgramError, ValueError) as exc:
            print(f"skipped {path}: {exc}", file=sys.stderr)
    for shape, count in tally(records).most_common():
        print(f"{count:6d}  {shape}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
