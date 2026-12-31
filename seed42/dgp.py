"""Replay a self-contained DGP against the visible cells of a pinned dataset.

A contribution has no observations, scores or executable dependencies. Credit is
carried along as data. The same code runs at site build time and in the offline
scorer. A local target is separate from the proposed program and bound to it by digest.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from functools import cached_property, lru_cache
from hashlib import sha256
from importlib.resources import files
from pathlib import Path
from typing import TypeGuard

from .archive import ARCHIVE_SCHEMA, Archive, Coding, pack, unpack
from .program import MAX_VECTOR_LEN, Program, ProgramError, parse_program, run_program
from .score import (
    ResidualFamily,
    compute_baseline_bits,
    compute_residual_code,
    grid_residual_step,
    matches_target_value,
)
from .storage import Storage, store
from .target import TARGET_SCHEMA, RoundingRule, Target, TargetError, load_target, parse_target
from .witness import Value

DGP_SCHEMA = "seed42-dgp/1"
NOTE_SCHEMA = "seed42-note/1"
SCORER_MODULES = ("__init__", "archive", "dgp", "generators", "program", "score", "storage", "target", "transforms", "witness")
MAX_RECORD_BYTES = 32_768
_DIGEST = re.compile(r"[0-9a-f]{64}")


class DGPError(ValueError):
    """Invalid contribution or dataset binding."""


@lru_cache(maxsize=1)
def scorer_sha256() -> str:
    """Identify the visible scorer's sources, independent of the bundled datasets."""
    digest = sha256()
    for module in SCORER_MODULES:
        source = files("seed42").joinpath(f"{module}.py").read_bytes()
        digest.update(sha256(source).digest())
    return digest.hexdigest()


@dataclass(frozen=True)
class Dataset:
    """Pin the full target or challenge, including the positions of any gaps."""

    digest: str
    target: Target
    shape: tuple[int, ...]
    visible: tuple[int, ...]

    def __post_init__(self) -> None:
        n = math.prod(self.shape)
        if not _DIGEST.fullmatch(self.digest) or not self.shape or any(k < 1 for k in self.shape):
            raise DGPError("invalid pin or shape")
        if (
            len(self.visible) != len(self.target.values)
            or len(set(self.visible)) != len(self.visible)
            or any(not 0 <= i < n for i in self.visible)
        ):
            raise DGPError("invalid positions for the visible observations")

    @classmethod
    def from_target(cls, target: Target) -> Dataset:
        """Use a complete target. For challenges, use BoardEntry.dataset to keep the gaps."""
        return cls(target.digest, target, target.shape, tuple(range(len(target.values))))

    complete = from_target  # Original spelling.

    @cached_property
    def storage(self) -> Storage:
        return store(self.target)

    def draft(self) -> DGP:
        """A blank contribution bound to exactly this selection and its printed values."""
        if self.target.rounding is RoundingRule.INTERVAL:
            raise DGPError("a program needs a single rounding rule")
        return DGP(self.digest, "", "", (), "")

    def observations(self) -> dict[str, object]:
        """Project only numbers and their interpretation. Even source IDs can give away a DGP."""
        values: list[str | None] = [None] * math.prod(self.shape)
        for i, value in zip(self.visible, self.target.values, strict=True):
            values[i] = value.text
        return {
            "dataset": self.digest,
            "kind": self.target.source.kind.value,
            "version": self.target.version,
            "shape": list(self.shape),
            "precision": self.target.precision.to_dict(),
            "rounding": self.target.rounding.value,
            "values": values,
        }

    @classmethod
    def from_observations(cls, data: Mapping[str, object]) -> Dataset:
        """Read the numeric view embedded in a release of the scorer."""
        shape, values, digest = data.get("shape"), data.get("values"), data.get("dataset")
        if (
            not isinstance(shape, list) or not shape or any(type(n) is not int or n < 1 for n in shape)
            or not isinstance(values, list) or math.prod(shape) != len(values)
            or not isinstance(digest, str) or not _DIGEST.fullmatch(digest)
        ):
            raise DGPError("invalid observations")
        visible = tuple(i for i, v in enumerate(values) if v is not None)
        target = parse_target({
            "schema": TARGET_SCHEMA, "id": digest, "version": data.get("version"),
            "source": {"kind": data.get("kind"), "citation": "", "locator": ""},
            "selection": "visible cells", "shape": [len(visible)],
            "values": [values[i] for i in visible],
            "precision": data.get("precision"), "rounding": data.get("rounding"),
        })
        return cls(digest, target, tuple(shape), visible)


@dataclass(frozen=True)
class Note:
    """A dataset-bound observation or follow-up with no claim to a score."""

    dataset: str
    author: str
    based_on: tuple[str, ...]
    note: str

    def record(self) -> dict[str, object]:
        return {"schema": NOTE_SCHEMA, **asdict(self), "based_on": list(self.based_on)}


@dataclass(frozen=True)
class DGP:
    dataset: str
    author: str
    program: str
    based_on: tuple[str, ...]
    note: str

    def record(self) -> dict[str, object]:
        return {"schema": DGP_SCHEMA, **asdict(self), "based_on": list(self.based_on)}


@dataclass(frozen=True)
class LegacyScore:
    """Original probability-based score, kept for comparing previous reports."""

    family: ResidualFamily
    residual_bits: float
    total_bits: float


@dataclass(frozen=True)
class Score:
    visible: int
    exact: int
    exact_before_patches: int | None
    program_bits: int
    inline_patch_bits: int
    baseline_bits: float
    residual_steps: tuple[int | None, ...]
    archive: Archive = field(repr=False)
    legacy: LegacyScore

    @property
    def family(self) -> Coding:
        return self.archive.coding

    @property
    def total_bits(self) -> int:
        return self.archive.bits

    @property
    def residual_bits(self) -> int:
        """All remaining paid bits, including the format, grid and final byte padding."""
        return self.total_bits - self.program_bits

    def report(self, *, residuals: bool = False) -> dict[str, object]:
        result: dict[str, object] = {
            "scoring": ARCHIVE_SCHEMA, "visible": self.visible, "exact": self.exact,
            "exact_before_patches": self.exact_before_patches, "program_bits": self.program_bits,
            "inline_patch_bits": self.inline_patch_bits, "baseline_bits": self.baseline_bits,
            "family": self.family, "residual_bits": self.residual_bits, "total_bits": self.total_bits,
            "reconstruction": self.archive.report(), "legacy": asdict(self.legacy),
        }
        if residuals:
            result["residual_steps"] = self.residual_steps
        return result


def _text(value: object, limit: int) -> TypeGuard[str]:
    return isinstance(value, str) and bool(value.strip()) and len(value) <= limit and value.isprintable()


def _unique_fields(pairs: list[tuple[str, object]]) -> dict[str, object]:
    fields = dict(pairs)
    if len(pairs) != len(fields):
        raise DGPError("duplicate JSON field")
    return fields


def read_record(path: Path) -> dict[str, object]:
    """Read a bounded contribution without following symlinks or accepting duplicate keys."""
    if path.is_symlink() or not path.is_file():
        raise DGPError("expected a regular JSON file")
    with path.open("rb") as file:
        data = file.read(MAX_RECORD_BYTES + 1)
    if len(data) > MAX_RECORD_BYTES:
        raise DGPError("record exceeds byte limit")
    try:
        raw = json.loads(data.decode("utf-8"), object_pairs_hook=_unique_fields)
    except (ValueError, RecursionError) as exc:
        raise DGPError(f"invalid JSON: {exc}") from exc
    if not isinstance(raw, dict):
        raise DGPError("expected a JSON object")
    return raw


def _credit(raw: Mapping[str, object], schema: str) -> Note:
    fields = {"schema", "dataset", "author", "based_on", "note"}
    if schema == DGP_SCHEMA:
        fields.add("program")
    if set(raw) != fields or raw["schema"] != schema:
        raise DGPError(f"expected {schema} with exactly {sorted(fields)}")
    digest, author, note = raw["dataset"], raw["author"], raw["note"]
    if not isinstance(digest, str) or not _DIGEST.fullmatch(digest):
        raise DGPError("expected the full dataset digest")
    if not _text(author, 100) or not isinstance(note, str):
        raise DGPError("supply an author and a note")
    # Standalone notes may separate the finding, method and limitations into paragraphs.
    text = note.replace("\n", " ") if schema == NOTE_SCHEMA else note
    if not _text(text, 1200):
        raise DGPError("supply a note of up to 1,200 printable characters")
    refs = raw["based_on"]
    if not isinstance(refs, list) or any(not _text(ref, 240) for ref in refs) or len(set(refs)) != len(refs):
        raise DGPError("based_on must be a list of distinct references")
    return Note(digest, author, tuple(refs), note)


def load_note(path: Path) -> Note:
    return _credit(read_record(path), NOTE_SCHEMA)


def parse_dgp(raw: Mapping[str, object]) -> DGP:
    credit = _credit(raw, DGP_SCHEMA)
    source = raw["program"]
    if not isinstance(source, str):
        raise DGPError("expected seed42-program/1 source")
    return DGP(credit.dataset, credit.author, source, credit.based_on, credit.note)


def load_dgp(path: Path) -> DGP:
    return parse_dgp(read_record(path))


def score_dgp(dataset: Dataset, program: DGP | Program | str) -> Score:
    """Score a bound record, compiled program or source. residual_steps keeps gaps as None."""
    if isinstance(program, DGP):
        if program.dataset != dataset.digest:
            raise DGPError("wrong dataset digest")
        program = program.program
    if isinstance(program, str):
        program = parse_program(program)
    if dataset.target.rounding is RoundingRule.INTERVAL:
        raise DGPError("a program needs a single rounding rule")
    if math.prod(dataset.shape) > MAX_VECTOR_LEN:
        raise DGPError("dataset exceeds the interpreter's output limit")
    output = run_program(program)
    if output.shape not in (dataset.shape, (math.prod(dataset.shape),)):
        raise DGPError(f"expected shape {dataset.shape} or its flat values including withheld positions")
    predictions = [output.values[i] for i in dataset.visible]
    residual = compute_residual_code(predictions, dataset.target)
    steps: list[int | None] = [None] * len(output.values)
    cells: list[Value | None] = [None] * len(output.values)
    for i, value in zip(dataset.visible, dataset.target.values, strict=True):
        cells[i] = value
        steps[i] = grid_residual_step(output.values[i], value, dataset.target.rounding)
    exact = steps.count(0)
    before: int | None = exact
    if program.patch_byte_count:
        # A patch can affect a later operation or even the resulting vector's length.
        before = None
        try:
            raw = run_program(program, apply_patches=False)
        except ProgramError:
            pass
        else:
            if raw.shape == output.shape:
                before = sum(
                    matches_target_value(raw.values[i], value, dataset.target.rounding)
                    for i, value in zip(dataset.visible, dataset.target.values, strict=True)
                )
    corrections = tuple(steps)
    return Score(
        archive=pack(program, dataset.target.rounding, tuple(cells), corrections),
        visible=len(predictions), exact=exact, exact_before_patches=before,
        program_bits=int(program.bit_length), inline_patch_bits=int(program.inline_patch_bits),
        baseline_bits=compute_baseline_bits(dataset.target), residual_steps=corrections,
        legacy=LegacyScore(residual.family, residual.total_bits, program.bit_length + residual.total_bits),
    )


def main(
    argv: Sequence[str] | None = None, *, read: Callable[[str], bytes] | None = None
) -> int:
    parser = argparse.ArgumentParser(description="Score a DGP against published or local observations.")
    parser.add_argument("record", type=Path, nargs="?", help="seed42-dgp/1 JSON file")
    parser.add_argument("--target", type=Path, metavar="FILE", help=(
        "use a local seed42-target/1 file. Omit the DGP for storage costs and a blank draft"))
    parser.add_argument("--pack", type=Path, help="save a checked reconstruction in a new .s42 file")
    parser.add_argument("--unpack", type=Path, help="recover the values from a .s42 file alone")
    parser.add_argument("--residuals", action="store_true", help="include signed errors in printed units")
    args = parser.parse_args(argv)
    if args.unpack is not None and (args.record or args.target or args.pack or args.residuals):
        parser.error("--unpack takes only the reconstruction file")
    if not (args.record or args.target or args.unpack):
        parser.error("provide a DGP, --target FILE or --unpack FILE")
    if not args.record and (args.pack or args.residuals):
        parser.error("--pack and --residuals require a DGP")
    try:
        if args.unpack:
            values = unpack(args.unpack.read_bytes())
            print(json.dumps({"values": values}))
            return 0
        local = Dataset.from_target(load_target(args.target)) if args.target else None
        if local and not args.record:
            print(json.dumps({"dataset": local.digest, "shape": local.shape, "draft": local.draft().record(),
                              "storage": local.storage.report()}, allow_nan=False))
            return 0
        dgp = load_dgp(args.record)
        if local:
            dataset = local
        else:
            name = f"datasets/{dgp.dataset[:16]}/observations.json"
            data = read(name) if read else (Path("site") / name).read_bytes()
            dataset = Dataset.from_observations(json.loads(data))
        result = score_dgp(dataset, dgp)
        if args.pack:
            with args.pack.open("xb") as target:
                target.write(result.archive.data)
        print(json.dumps({"dataset": dgp.dataset, "scorer_sha256": scorer_sha256(),
                          **result.report(residuals=args.residuals), "storage": dataset.storage.report()},
                         allow_nan=False))
    except TargetError as exc:
        print(f"Invalid target: {exc}", file=sys.stderr)
        return 1
    except (KeyError, FileNotFoundError) as exc:
        print(f"Missing file or unknown dataset in this build: {exc}", file=sys.stderr)
        return 1
    except (OSError, ValueError, ArithmeticError, RecursionError) as exc:
        print(f"Invalid DGP: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
