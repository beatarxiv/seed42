"""Replay a self-contained Python DGP against the visible cells of a pinned dataset.

A contribution has no observations, scores or executable dependencies. Credit is
carried along as data. The same code runs at site build time and in the offline
scorer. A local target is separate from the proposed program and bound to it by digest.
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import re
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from decimal import Decimal, localcontext
from enum import Enum
from functools import cached_property, lru_cache
from hashlib import sha256
from importlib.resources import files
from pathlib import Path
from typing import TypeGuard

from .archive import (
    ARCHIVE_SCHEMA,
    ARCHIVE_V2_SCHEMA,
    Archive,
    Coding,
    PythonArchive,
    pack,
    pack_python,
    unpack,
)
from .program import MAX_VECTOR_LEN, Program, ProgramError, parse_program, run_program
from .py_runner import ProgramRunError, RunConfig
from .py_scorer import DEFAULT_MAX_SOURCE_BYTES, ProgramMode, PythonProgramError
from .score import (
    ResidualFamily,
    compute_residual_code,
    grid_residual_step,
    matches_target_value,
)
from .storage import (
    Quantum,
    ResidualMode,
    Storage,
    StorageV2Summary,
    describe_storage_v2,
    store,
)
from .target import TARGET_SCHEMA, RoundingRule, Target, TargetError, load_target, parse_target
from .witness import Value

DGP_SCHEMA = "seed42-dgp/2"
DGP_V1_SCHEMA = "seed42-dgp/1"
PROGRAM_SCHEMA = "seed42-program/2"
PROGRAM_V1_SCHEMA = "seed42-program/1"
NOTE_SCHEMA = "seed42-note/1"
CATALOG_SCHEMA = "seed42-catalog/1"
NOTE_CHECK_SCHEMA = "seed42-note-check/1"
WITHHELD_CHECK_SCHEMA = "seed42-withheld-check/1"
SCORER_MODULES = (
    "archive",
    "confinement",
    "dgp",
    "py313",
    "py_runner",
    "py_scorer",
    "r_rng",
    "storage",
)
OFFLINE_MODULES = tuple(
    sorted(
        (
            *SCORER_MODULES,
            "__init__",
            "certificate",
            "challenges",
            "generators",
            "plant",
            "program",
            "score",
            "seal",
            "target",
            "transforms",
            "witness",
        )
    )
)
MAX_RECORD_BYTES = 131_072
MAX_V1_RECORD_BYTES = 32_768
_DIGEST = re.compile(r"[0-9a-f]{64}")
_SLUG = re.compile(r"[0-9a-f]{16}")
_PARAM_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]*")


class NoteErrorKind(str, Enum):
    """Typed failure categories for standalone seed42-note/1 validation."""

    INVALID_FILE = "invalid_file"
    INVALID_SCHEMA = "invalid_schema"
    INVALID_DATASET_DIGEST = "invalid_dataset_digest"
    UNKNOWN_DATASET = "unknown_dataset"
    DATASET_MISMATCH = "dataset_mismatch"
    INVALID_TARGET = "invalid_target"


class DGPError(ValueError):
    """Invalid contribution or dataset binding."""

    def __init__(self, message: str, *, kind: NoteErrorKind | None = None) -> None:
        super().__init__(message)
        self.kind = kind


@lru_cache(maxsize=1)
def scorer_sha256() -> str:
    """Identify the active v2 scorer's sources, independent of the bundled datasets."""
    digest = sha256()
    for module in SCORER_MODULES:
        source = files("seed42").joinpath(f"{module}.py").read_bytes()
        digest.update(sha256(source).digest())
    return digest.hexdigest()


def storage_v2_report(summary: StorageV2Summary) -> dict[str, object]:
    """Serialize a v2 automatic-baseline summary with full per-baseline metadata."""
    return {
        "method": summary.best.id.removeprefix("baseline/"),
        "best_id": summary.best.id,
        "direct_bits": summary.direct.bits,
        "default_bits": summary.best.bits,
        "default_bytes": summary.best.bits // 8,
        "baselines": [
            {
                "id": b.id,
                "label": b.label,
                "bits": b.bits,
                "file_bytes": len(b.archive),
                "mask_bytes": b.mask_bytes,
                "quantum": {"q": b.quantum.q, "r": b.quantum.r},
                "residual_mode": (
                    b.residual_mode.name.lower() if b.residual_mode is not None else None
                ),
            }
            for b in summary.baselines
        ],
    }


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

    @cached_property
    def storage_v2(self) -> StorageV2Summary:
        values: list[str | None] = [None] * math.prod(self.shape)
        for i, value in zip(self.visible, self.target.values, strict=True):
            values[i] = value.text
        return describe_storage_v2(values, shape=self.shape)

    def draft(self) -> DGP:
        """A blank seed42-dgp/2 contribution bound to this selection and its printed values."""
        if self.target.rounding is RoundingRule.INTERVAL:
            raise DGPError("a program needs a single rounding rule")
        return DGP(self.digest, "", "", (), "", program_schema=PROGRAM_SCHEMA)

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
            not isinstance(shape, list)
            or not shape
            or any(type(n) is not int or n < 1 for n in shape)
            or not isinstance(values, list)
            or math.prod(shape) != len(values)
            or not isinstance(digest, str)
            or not _DIGEST.fullmatch(digest)
        ):
            raise DGPError("invalid observations")
        visible = tuple(i for i, v in enumerate(values) if v is not None)
        target = parse_target({
            "schema": TARGET_SCHEMA,
            "id": digest,
            "version": data.get("version"),
            "source": {"kind": data.get("kind"), "citation": "", "locator": ""},
            "selection": "visible cells",
            "shape": [len(visible)],
            "values": [values[i] for i in visible],
            "precision": data.get("precision"),
            "rounding": data.get("rounding"),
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
    program_schema: str = PROGRAM_SCHEMA

    def record(self) -> dict[str, object]:
        if self.program_schema == PROGRAM_V1_SCHEMA:
            return {
                "schema": DGP_V1_SCHEMA,
                "dataset": self.dataset,
                "author": self.author,
                "program": self.program,
                "based_on": list(self.based_on),
                "note": self.note,
            }
        return {
            "schema": DGP_SCHEMA,
            "program_schema": self.program_schema,
            "dataset": self.dataset,
            "author": self.author,
            "program": self.program,
            "based_on": list(self.based_on),
            "note": self.note,
        }


@dataclass(frozen=True)
class LegacyScore:
    """Original probability-based score, kept for comparing legacy v1 records."""

    family: ResidualFamily
    residual_bits: float
    total_bits: float


@dataclass(frozen=True)
class Score:
    visible: int
    exact: int
    program_bits: int
    settings_bits: int
    spelling_bits: int
    correction_bits: int
    padding_bits: int
    residual_bits: int
    mdl_bits: int
    work_units: int
    speed_bits: int
    total_bits: int
    mode: ProgramMode | None
    quantum: Quantum
    residual_mode: ResidualMode | None
    baseline_bits: int
    predictions: tuple[float, ...]
    erased_source: str
    source_sha256: str
    rmse: float
    mae: float
    max_abs_error: float
    residual_steps: tuple[int | None, ...]
    archive: PythonArchive | Archive = field(repr=False)
    baselines: StorageV2Summary = field(repr=False)
    program_schema: str = PROGRAM_SCHEMA
    exact_before_patches: int | None = None
    inline_patch_bits: int = 0
    legacy: LegacyScore | None = None

    @property
    def score_bits(self) -> int:
        return self.total_bits

    @property
    def family(self) -> Coding:
        return Coding.EXACT if self.correction_bits == 0 and self.exact == self.visible else Coding.RICE

    @property
    def bits_saved_vs_baseline(self) -> int:
        return self.baseline_bits - self.total_bits

    @property
    def beats_baseline(self) -> bool:
        return self.total_bits < self.baseline_bits

    def report(self, *, residuals: bool = False) -> dict[str, object]:
        is_v2 = self.program_schema == PROGRAM_SCHEMA
        result: dict[str, object] = {
            "scoring": ARCHIVE_V2_SCHEMA if is_v2 else ARCHIVE_SCHEMA,
            "program_schema": self.program_schema,
            "visible": self.visible,
            "exact": self.exact,
            "program_bits": self.program_bits,
            "settings_bits": self.settings_bits,
            "spelling_bits": self.spelling_bits,
            "correction_bits": self.correction_bits,
            "padding_bits": self.padding_bits,
            "residual_bits": self.residual_bits,
            "mdl_bits": self.mdl_bits,
            "work_units": self.work_units,
            "speed_bits": self.speed_bits,
            "total_bits": self.total_bits,
            "score_bits": self.total_bits,
            "mode": self.mode.name.lower() if self.mode is not None else None,
            "quantum": {"q": self.quantum.q, "r": self.quantum.r},
            "residual_mode": (
                self.residual_mode.name.lower() if self.residual_mode is not None else None
            ),
            "family": self.family,
            "baseline_bits": self.baseline_bits,
            "baseline_id": self.baselines.best.id,
            "bits_saved_vs_baseline": self.bits_saved_vs_baseline,
            "beats_baseline": self.beats_baseline,
            "source_sha256": self.source_sha256,
            "rmse": self.rmse,
            "mae": self.mae,
            "max_abs_error": self.max_abs_error,
            "reconstruction": self.archive.report(),
        }
        if not is_v2:
            result["exact_before_patches"] = self.exact_before_patches
            result["inline_patch_bits"] = self.inline_patch_bits
            if self.legacy is not None:
                result["legacy"] = asdict(self.legacy)
        if residuals:
            result["residual_steps"] = self.residual_steps
        return result


@dataclass(frozen=True)
class CatalogEntry:
    """Spoiler-free summary of one dataset bundled in the offline scorer."""

    slug: str
    dataset: str
    title: str
    shape: tuple[int, ...]
    visible: int
    hidden: int
    storage_method: str
    direct_bits: int
    default_bits: int
    challenge_id: str | None = None
    storage_baselines: tuple[dict[str, object], ...] = ()

    @property
    def default_bytes(self) -> int:
        return self.default_bits // 8

    @property
    def best_baseline_id(self) -> str:
        return f"baseline/{self.storage_method}"

    def to_dict(self) -> dict[str, object]:
        storage: dict[str, object] = {
            "method": self.storage_method,
            "best_id": self.best_baseline_id,
            "direct_bits": self.direct_bits,
            "default_bits": self.default_bits,
            "default_bytes": self.default_bytes,
        }
        if self.storage_baselines:
            storage["baselines"] = list(self.storage_baselines)
        return {
            "slug": self.slug,
            "dataset": self.dataset,
            "title": self.title,
            "shape": list(self.shape),
            "visible": self.visible,
            "hidden": self.hidden,
            "storage": storage,
            "challenge_id": self.challenge_id,
        }


@dataclass(frozen=True)
class NoteCheckResult:
    """Typed outcome of validating a standalone seed42-note/1 record."""

    ok: bool
    dataset: str | None = None
    author: str | None = None
    based_on: tuple[str, ...] = ()
    note_chars: int | None = None
    error_kind: NoteErrorKind | None = None
    error: str | None = None

    def report(self) -> dict[str, object]:
        result: dict[str, object] = {"schema": NOTE_CHECK_SCHEMA, "ok": self.ok}
        if self.ok:
            result.update(
                dataset=self.dataset,
                author=self.author,
                based_on=list(self.based_on),
                note_chars=self.note_chars,
            )
            return result
        result["error_kind"] = self.error_kind.value if self.error_kind is not None else None
        result["error"] = self.error
        if self.dataset is not None:
            result["dataset"] = self.dataset
        return result


@dataclass(frozen=True)
class WithheldCheckResult:
    """Typed outcome of grading a candidate against bundled challenge hashes."""

    solved: bool
    plant_id: str | None = None
    dataset: str | None = None
    rejection: str | None = None
    visible_exact: int | None = None
    visible_total: int | None = None
    withheld_total: int | None = None
    withheld_match: bool | None = None
    program_bits: float | None = None
    bits_saved: float | None = None
    program_schema: str | None = None
    work_units: int | None = None
    speed_bits: int | None = None
    mode: str | None = None
    error: str | None = None

    def report(self) -> dict[str, object]:
        if self.error is not None:
            return {"schema": WITHHELD_CHECK_SCHEMA, "solved": False, "error": self.error}
        result: dict[str, object] = {
            "schema": WITHHELD_CHECK_SCHEMA,
            "solved": self.solved,
            "plant_id": self.plant_id,
            "dataset": self.dataset,
            "rejection": self.rejection,
            "visible_exact": self.visible_exact,
            "visible_total": self.visible_total,
            "withheld_total": self.withheld_total,
            "withheld_match": self.withheld_match,
            "program_bits": self.program_bits,
            "bits_saved": self.bits_saved,
        }
        if self.program_schema is not None:
            result["program_schema"] = self.program_schema
        if self.work_units is not None:
            result["work_units"] = self.work_units
        if self.speed_bits is not None:
            result["speed_bits"] = self.speed_bits
        if self.mode is not None:
            result["mode"] = self.mode
        return result


def parse_catalog(raw: Mapping[str, object]) -> tuple[CatalogEntry, ...]:
    """Parse a bundled spoiler-free catalog index."""
    if raw.get("schema") != CATALOG_SCHEMA or not isinstance(raw.get("datasets"), list):
        raise DGPError(f"expected {CATALOG_SCHEMA} with a datasets list")
    entries: list[CatalogEntry] = []
    for item in raw["datasets"]:
        if not isinstance(item, Mapping):
            raise DGPError("catalog dataset entry must be an object")
        slug, digest, title = item.get("slug"), item.get("dataset"), item.get("title")
        shape, visible, hidden = item.get("shape"), item.get("visible"), item.get("hidden")
        storage, challenge_id = item.get("storage"), item.get("challenge_id")
        if (
            not isinstance(slug, str)
            or not _SLUG.fullmatch(slug)
            or not isinstance(digest, str)
            or not _DIGEST.fullmatch(digest)
            or digest[:16] != slug
            or not isinstance(title, str)
            or not title.strip()
            or not isinstance(shape, list)
            or not shape
            or any(type(d) is not int or d < 1 for d in shape)
            or type(visible) is not int
            or visible < 0
            or type(hidden) is not int
            or hidden < 0
            or visible + hidden != math.prod(shape)
            or not isinstance(storage, Mapping)
            or not isinstance(storage.get("method"), str)
            or type(storage.get("direct_bits")) is not int
            or storage["direct_bits"] < 0
            or type(storage.get("default_bits")) is not int
            or storage["default_bits"] < 0
            or (challenge_id is not None and (not isinstance(challenge_id, str) or not challenge_id.strip()))
        ):
            raise DGPError("invalid catalog entry")
        raw_baselines = storage.get("baselines")
        baselines_tuple: tuple[dict[str, object], ...] = ()
        if raw_baselines is not None:
            if not isinstance(raw_baselines, list) or any(not isinstance(b, dict) for b in raw_baselines):
                raise DGPError("invalid catalog storage baselines")
            baselines_tuple = tuple(raw_baselines)
        entries.append(
            CatalogEntry(
                slug=slug,
                dataset=digest,
                title=title,
                shape=tuple(shape),
                visible=visible,
                hidden=hidden,
                storage_method=storage["method"],
                direct_bits=storage["direct_bits"],
                default_bits=storage["default_bits"],
                challenge_id=challenge_id,
                storage_baselines=baselines_tuple,
            )
        )
    return tuple(entries)


def parse_params(raw: str) -> dict[str, int | float | tuple[int | float, ...]]:
    """Parse a JSON object of finite numeric scalar or list bindings for --program."""

    def _reject_constant(token: str) -> object:
        raise DGPError(f"non-finite numeric constant in --params: {token}")

    try:
        parsed = json.loads(raw, object_pairs_hook=_unique_fields, parse_constant=_reject_constant)
    except (ValueError, RecursionError) as exc:
        raise DGPError(f"invalid --params JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise DGPError("--params must be a JSON object")
    params: dict[str, int | float | tuple[int | float, ...]] = {}
    for name, value in parsed.items():
        if not isinstance(name, str) or not _PARAM_NAME.fullmatch(name):
            raise DGPError(f"invalid parameter name {name!r}")
        if isinstance(value, bool):
            raise DGPError(f"parameter {name!r} must be a finite number or numeric list")
        if isinstance(value, (int, float)):
            if isinstance(value, float) and not math.isfinite(value):
                raise DGPError(f"parameter {name!r} must be finite")
            params[name] = value
        elif isinstance(value, list):
            if not value:
                raise DGPError(f"parameter {name!r} list must be non-empty")
            items: list[int | float] = []
            for item in value:
                if isinstance(item, bool) or not isinstance(item, (int, float)):
                    raise DGPError(f"parameter {name!r} list elements must be finite numbers")
                if isinstance(item, float) and not math.isfinite(item):
                    raise DGPError(f"parameter {name!r} list elements must be finite")
                items.append(item)
            params[name] = tuple(items)
        else:
            raise DGPError(f"parameter {name!r} must be a finite number or numeric list")
    return params


def bind_program_params(
    source: str, params: Mapping[str, int | float | tuple[int | float, ...]]
) -> str:
    """Prepend validated parameter assignments to a program source string."""
    if not params:
        return source
    lines: list[str] = []
    for name, value in params.items():
        if isinstance(value, tuple):
            literal = "[" + ", ".join(repr(v) for v in value) + "]"
        else:
            literal = repr(value)
        lines.append(f"{name} = {literal}")
    lines.append(source)
    return "\n".join(lines)


def _text(value: object, limit: int) -> TypeGuard[str]:
    return isinstance(value, str) and bool(value.strip()) and len(value) <= limit and value.isprintable()


def _unique_fields(pairs: list[tuple[str, object]]) -> dict[str, object]:
    fields = dict(pairs)
    if len(pairs) != len(fields):
        raise DGPError("duplicate JSON field", kind=NoteErrorKind.INVALID_FILE)
    return fields


def read_record(path: Path, *, max_bytes: int = MAX_RECORD_BYTES) -> dict[str, object]:
    """Read a bounded JSON contribution without following symlinks or accepting duplicate keys."""
    if path.is_symlink() or not path.is_file():
        raise DGPError("expected a regular JSON file", kind=NoteErrorKind.INVALID_FILE)
    try:
        with path.open("rb") as file:
            data = file.read(max_bytes + 1)
    except OSError as exc:
        raise DGPError(f"could not read file: {exc}", kind=NoteErrorKind.INVALID_FILE) from exc
    if len(data) > max_bytes:
        raise DGPError("record exceeds byte limit", kind=NoteErrorKind.INVALID_FILE)
    try:
        raw = json.loads(data.decode("utf-8"), object_pairs_hook=_unique_fields)
    except (ValueError, RecursionError) as exc:
        raise DGPError(f"invalid JSON: {exc}", kind=NoteErrorKind.INVALID_FILE) from exc
    if not isinstance(raw, dict):
        raise DGPError("expected a JSON object", kind=NoteErrorKind.INVALID_FILE)
    return raw


def _read_python_file(path: Path) -> str:
    """Read a bounded Python source file without following symlinks."""
    if path.is_symlink() or not path.is_file():
        raise DGPError("expected a regular Python file")
    try:
        with path.open("rb") as file:
            data = file.read(DEFAULT_MAX_SOURCE_BYTES + 1)
    except OSError as exc:
        raise DGPError(f"could not read Python file: {exc}") from exc
    if len(data) > DEFAULT_MAX_SOURCE_BYTES:
        raise DGPError(f"Python source exceeds {DEFAULT_MAX_SOURCE_BYTES} UTF-8 bytes")
    try:
        source = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise DGPError(f"invalid UTF-8 in Python file: {exc}") from exc
    if not source.strip():
        raise DGPError("Python source file is empty")
    return source


def _credit(raw: Mapping[str, object], schema: str) -> Note:
    fields = {"schema", "dataset", "author", "based_on", "note"}
    if schema == DGP_SCHEMA:
        fields.update({"program_schema", "program"})
    elif schema == DGP_V1_SCHEMA:
        fields.add("program")
    if set(raw) != fields or raw["schema"] != schema:
        raise DGPError(f"expected {schema} with exactly {sorted(fields)}", kind=NoteErrorKind.INVALID_SCHEMA)
    digest, author, note = raw["dataset"], raw["author"], raw["note"]
    if not isinstance(digest, str) or not _DIGEST.fullmatch(digest):
        raise DGPError("expected the full dataset digest", kind=NoteErrorKind.INVALID_DATASET_DIGEST)
    if not _text(author, 100) or not isinstance(note, str):
        raise DGPError("supply an author and a note", kind=NoteErrorKind.INVALID_SCHEMA)
    # Standalone notes may separate the finding, method and limitations into paragraphs.
    text = note.replace("\n", " ") if schema == NOTE_SCHEMA else note
    if not _text(text, 1200):
        raise DGPError("supply a note of up to 1,200 printable characters", kind=NoteErrorKind.INVALID_SCHEMA)
    refs = raw["based_on"]
    if not isinstance(refs, list) or any(not _text(ref, 240) for ref in refs) or len(set(refs)) != len(refs):
        raise DGPError("based_on must be a list of distinct references", kind=NoteErrorKind.INVALID_SCHEMA)
    return Note(digest, author, tuple(refs), note)


def parse_note(raw: Mapping[str, object]) -> Note:
    return _credit(raw, NOTE_SCHEMA)


def load_note(path: Path) -> Note:
    return parse_note(read_record(path))


def check_note(
    path: Path,
    *,
    target: Dataset | None = None,
    load_dataset: Callable[[str], Dataset] | None = None,
) -> NoteCheckResult:
    """Validate a standalone seed42-note/1 file and check its dataset binding."""
    try:
        note = load_note(path)
    except DGPError as exc:
        return NoteCheckResult(
            ok=False,
            error_kind=exc.kind or NoteErrorKind.INVALID_SCHEMA,
            error=str(exc),
        )
    if target is not None:
        if note.dataset != target.digest:
            return NoteCheckResult(
                ok=False,
                dataset=note.dataset,
                error_kind=NoteErrorKind.DATASET_MISMATCH,
                error="note dataset digest does not match --target",
            )
    elif load_dataset is not None:
        try:
            dataset = load_dataset(note.dataset)
        except (KeyError, FileNotFoundError):
            return NoteCheckResult(
                ok=False,
                dataset=note.dataset,
                error_kind=NoteErrorKind.UNKNOWN_DATASET,
                error=f"unknown dataset {note.dataset}",
            )
        except DGPError as exc:
            return NoteCheckResult(
                ok=False,
                dataset=note.dataset,
                error_kind=exc.kind or NoteErrorKind.DATASET_MISMATCH,
                error=str(exc),
            )
        if dataset.digest != note.dataset:
            return NoteCheckResult(
                ok=False,
                dataset=note.dataset,
                error_kind=NoteErrorKind.DATASET_MISMATCH,
                error="note dataset digest does not match bundled observations",
            )
    return NoteCheckResult(
        ok=True,
        dataset=note.dataset,
        author=note.author,
        based_on=note.based_on,
        note_chars=len(note.note),
    )


def parse_dgp(raw: Mapping[str, object]) -> DGP:
    """Parse a strict `seed42-dgp/2` record carrying a `seed42-program/2` Python module."""
    credit = _credit(raw, DGP_SCHEMA)
    if raw["program_schema"] != PROGRAM_SCHEMA:
        raise DGPError(f"expected program_schema {PROGRAM_SCHEMA!r}", kind=NoteErrorKind.INVALID_SCHEMA)
    source = raw["program"]
    if not isinstance(source, str) or not source.strip():
        raise DGPError(f"expected non-empty {PROGRAM_SCHEMA} source", kind=NoteErrorKind.INVALID_SCHEMA)
    try:
        raw_bytes = source.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise DGPError("program must be valid UTF-8", kind=NoteErrorKind.INVALID_SCHEMA) from exc
    if len(raw_bytes) > DEFAULT_MAX_SOURCE_BYTES:
        raise DGPError(
            f"program exceeds {DEFAULT_MAX_SOURCE_BYTES} UTF-8 bytes",
            kind=NoteErrorKind.INVALID_SCHEMA,
        )
    return DGP(credit.dataset, credit.author, source, credit.based_on, credit.note, program_schema=PROGRAM_SCHEMA)


def parse_dgp_v1(raw: Mapping[str, object]) -> DGP:
    """Parse a legacy `seed42-dgp/1` record (kept for legacy challenge solution compatibility)."""
    credit = _credit(raw, DGP_V1_SCHEMA)
    source = raw["program"]
    if not isinstance(source, str):
        raise DGPError(f"expected {PROGRAM_V1_SCHEMA} source", kind=NoteErrorKind.INVALID_SCHEMA)
    return DGP(credit.dataset, credit.author, source, credit.based_on, credit.note, program_schema=PROGRAM_V1_SCHEMA)


def load_dgp(path: Path) -> DGP:
    return parse_dgp(read_record(path))


def _error_metrics(
    dataset: Dataset,
    predictions: Sequence[float],
) -> tuple[float, float, float]:
    """Compute finite (rmse, mae, max_abs_error) across visible observations."""
    abs_errs: list[float] = []
    for i, val in zip(dataset.visible, dataset.target.values, strict=True):
        diff = abs(float(val.decimal) - predictions[i])
        if not math.isfinite(diff):
            diff = float(min(abs(val.decimal - Decimal.from_float(predictions[i])), Decimal("1e308")))
        abs_errs.append(diff)
    if not abs_errs:
        return 0.0, 0.0, 0.0
    max_abs = max(abs_errs)
    if max_abs == 0.0:
        return 0.0, 0.0, 0.0
    scaled = [e / max_abs for e in abs_errs]
    mae = max_abs * (sum(scaled) / len(scaled))
    rmse = max_abs * math.sqrt(sum(s * s for s in scaled) / len(scaled))
    return rmse, mae, max_abs


def score_dgp(
    dataset: Dataset,
    program: DGP | str,
    *,
    config: RunConfig | None = None,
) -> Score:
    """Score a Python `seed42-program/2` DGP via `archive.pack_python` and `storage.describe_storage_v2`."""
    if isinstance(program, DGP):
        if program.dataset != dataset.digest:
            raise DGPError("wrong dataset digest")
        if program.program_schema != PROGRAM_SCHEMA:
            raise DGPError(f"expected {PROGRAM_SCHEMA} DGP, got {program.program_schema!r}")
        source = program.program
    elif isinstance(program, str):
        source = program
    else:
        raise DGPError("expected a seed42-dgp/2 record or Python source string")

    if dataset.target.rounding is RoundingRule.INTERVAL:
        raise DGPError("a program needs a single rounding rule")

    n = math.prod(dataset.shape)
    cells: list[Value | None] = [None] * n
    for i, value in zip(dataset.visible, dataset.target.values, strict=True):
        cells[i] = value

    arc = pack_python(
        cells,
        source,
        shape=dataset.shape,
        rounding=dataset.target.rounding,
        config=config,
    )
    baselines = dataset.storage_v2

    steps: list[int | None] = [None] * n
    with localcontext() as ctx:
        for i, value in zip(dataset.visible, dataset.target.values, strict=True):
            qdec = Decimal(arc.quantized_predictions[i])
            ctx.prec = max(64, abs(value.exponent) + len(value.decimal.as_tuple().digits) + 340)
            steps[i] = int((value.decimal - qdec).scaleb(-value.exponent))

    rmse, mae, max_abs_error = _error_metrics(dataset, arc.predictions)
    erased_sha256 = sha256(arc.erased_source.encode("utf-8")).hexdigest()
    return Score(
        visible=arc.visible,
        exact=arc.exact,
        program_bits=arc.program_bits,
        settings_bits=arc.settings_bits,
        spelling_bits=arc.spelling_bits,
        correction_bits=arc.correction_bits,
        padding_bits=arc.padding_bits,
        residual_bits=arc.residual_bits,
        mdl_bits=arc.mdl_bits,
        work_units=arc.work_units,
        speed_bits=arc.speed_bits,
        total_bits=arc.score_bits,
        mode=arc.mode,
        quantum=arc.quantum,
        residual_mode=arc.residual_mode,
        baseline_bits=baselines.best.bits,
        predictions=arc.predictions,
        erased_source=arc.erased_source,
        source_sha256=erased_sha256,
        rmse=rmse,
        mae=mae,
        max_abs_error=max_abs_error,
        residual_steps=tuple(steps),
        archive=arc,
        baselines=baselines,
        program_schema=PROGRAM_SCHEMA,
        exact_before_patches=arc.exact,
        inline_patch_bits=0,
        legacy=None,
    )


def score_dgp_v1(dataset: Dataset, program: DGP | Program | str) -> Score:
    """Score a legacy `seed42-program/1` DSL record (for imported v1 challenges/certificates/showcase)."""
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
    arc = pack(program, dataset.target.rounding, tuple(cells), corrections)
    baselines = dataset.storage_v2
    program_bits = int(program.bit_length)
    residual_bits = arc.bits - program_bits
    rmse, mae, max_abs_error = _error_metrics(dataset, output.values)
    return Score(
        visible=len(predictions),
        exact=exact,
        program_bits=program_bits,
        settings_bits=arc.settings_bits,
        spelling_bits=arc.spelling_bits,
        correction_bits=arc.correction_bits,
        padding_bits=arc.padding_bits,
        residual_bits=residual_bits,
        mdl_bits=arc.bits,
        work_units=0,
        speed_bits=0,
        total_bits=arc.bits,
        mode=None,
        quantum=Quantum(1, 0),
        residual_mode=None if arc.coding is Coding.EXACT else ResidualMode.GLOBAL_RICE,
        baseline_bits=baselines.best.bits,
        predictions=output.values,
        erased_source=program.source,
        source_sha256=sha256(program.bytecode).hexdigest(),
        rmse=rmse,
        mae=mae,
        max_abs_error=max_abs_error,
        residual_steps=corrections,
        archive=arc,
        baselines=baselines,
        program_schema=PROGRAM_V1_SCHEMA,
        exact_before_patches=before,
        inline_patch_bits=int(program.inline_patch_bits),
        legacy=LegacyScore(residual.family, residual.total_bits, program.bit_length + residual.total_bits),
    )


def _read_asset(name: str, read: Callable[[str], bytes] | None) -> bytes:
    if read is not None:
        return read(name)
    if name == "challenges/open/manifest.json":
        direct = Path(name)
        if direct.is_file():
            return direct.read_bytes()
        return (Path("site") / "data" / "challenges" / "manifest.json").read_bytes()
    return (Path("site") / name).read_bytes()


def _load_bundled_dataset(digest_or_slug: str, read: Callable[[str], bytes] | None) -> Dataset:
    name = f"datasets/{digest_or_slug[:16]}/observations.json"
    dataset = Dataset.from_observations(json.loads(_read_asset(name, read)))
    if len(digest_or_slug) == 64 and dataset.digest != digest_or_slug:
        raise DGPError("wrong dataset digest", kind=NoteErrorKind.DATASET_MISMATCH)
    return dataset


def _load_catalog(read: Callable[[str], bytes] | None) -> tuple[CatalogEntry, ...]:
    if read is not None:
        return parse_catalog(json.loads(read("datasets/catalog.json")))
    raw = json.loads((Path("site") / "datasets.json").read_text(encoding="utf-8"))
    challenge_by_digest: dict[str, str] = {}
    try:
        manifest = json.loads(_read_asset("challenges/open/manifest.json", None))
    except (FileNotFoundError, OSError, ValueError):
        manifest = None
    if isinstance(manifest, dict) and isinstance(manifest.get("challenges"), list):
        for item in manifest["challenges"]:
            if (
                isinstance(item, dict)
                and isinstance(item.get("challenge_digest"), str)
                and isinstance(item.get("plant_id"), str)
            ):
                challenge_by_digest[item["challenge_digest"]] = item["plant_id"]
    entries: list[CatalogEntry] = []
    for item in raw.get("datasets", []):
        digest = item["dataset"]
        values = item["values"]
        visible = sum(v is not None for v in values)
        storage = item["storage"]
        raw_baselines = storage.get("baselines")
        baselines_tuple = tuple(raw_baselines) if isinstance(raw_baselines, list) else ()
        entries.append(
            CatalogEntry(
                slug=digest[:16],
                dataset=digest,
                title=item["title"],
                shape=tuple(item["shape"]),
                visible=visible,
                hidden=len(values) - visible,
                storage_method=storage["method"],
                direct_bits=storage["direct_bits"],
                default_bits=storage["default_bits"],
                challenge_id=challenge_by_digest.get(digest),
                storage_baselines=baselines_tuple,
            )
        )
    return tuple(entries)


def _resolve_dataset(ref: str, read: Callable[[str], bytes] | None) -> Dataset:
    if _DIGEST.fullmatch(ref) or _SLUG.fullmatch(ref):
        return _load_bundled_dataset(ref, read)
    for entry in _load_catalog(read):
        if entry.challenge_id == ref:
            return _load_bundled_dataset(entry.dataset, read)
    raise KeyError(f"unknown dataset {ref!r}")


def _looks_like_python_v2(source: str) -> bool:
    """Return True when source defines a top-level `generate` or `predict` function."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return False
    return any(
        isinstance(node, ast.FunctionDef) and node.name in ("generate", "predict")
        for node in tree.body
    )


def _check_withheld(
    *,
    record: Path | None,
    dataset_ref: str | None,
    program_source: str | None,
    force_v2: bool,
    run_config: RunConfig | None,
    read: Callable[[str], bytes] | None,
) -> WithheldCheckResult:
    from .challenges import ChallengeError, Solution, grade_solution, load_board_from_manifest, load_solution

    try:
        manifest_raw = json.loads(
            _read_asset("challenges/open/manifest.json", read).decode("utf-8"),
            object_pairs_hook=_unique_fields,
        )
        if not isinstance(manifest_raw, dict):
            raise ChallengeError("manifest: top level must be an object")
        board = load_board_from_manifest(manifest_raw, lambda digest: _load_bundled_dataset(digest, read))
        if record is not None and not force_v2:
            solution = load_solution(record, board=board)
        else:
            assert dataset_ref is not None and program_source is not None
            dataset = _resolve_dataset(dataset_ref, read)
            matched = next(
                (item for item in board.values() if item.challenge.challenge_digest == dataset.digest),
                None,
            )
            if matched is None:
                raise ChallengeError("dataset digest does not match an open challenge")
            schema = PROGRAM_SCHEMA if (force_v2 or _looks_like_python_v2(program_source)) else PROGRAM_V1_SCHEMA
            solution = Solution(
                plant_id=matched.challenge.plant_id,
                challenge_digest=matched.challenge.challenge_digest,
                solver="inline",
                program=program_source,
                program_schema=schema,
            )
        entry = board.get(solution.plant_id)
        if entry is None:
            raise ChallengeError("solution names a challenge that is not on the board")
        verdict = grade_solution(entry, solution, run_config=run_config)
    except (
        ChallengeError,
        DGPError,
        KeyError,
        FileNotFoundError,
        OSError,
        ValueError,
        ArithmeticError,
        RecursionError,
        ProgramRunError,
    ) as exc:
        return WithheldCheckResult(solved=False, error=str(exc))
    return WithheldCheckResult(
        solved=verdict.solved,
        plant_id=verdict.plant_id,
        dataset=entry.challenge.challenge_digest,
        rejection=verdict.rejection.value if verdict.rejection is not None else None,
        visible_exact=verdict.visible_exact,
        visible_total=verdict.visible_total,
        withheld_total=entry.challenge.n_withheld,
        withheld_match=verdict.withheld_match,
        program_bits=verdict.program_bits,
        bits_saved=verdict.bits_saved,
        program_schema=verdict.program_schema,
        work_units=verdict.work_units,
        speed_bits=verdict.speed_bits,
        mode=verdict.mode,
    )


def main(
    argv: Sequence[str] | None = None, *, read: Callable[[str], bytes] | None = None
) -> int:
    parser = argparse.ArgumentParser(
        description="Score a Python seed42-dgp/2 DGP against published or local observations."
    )
    parser.add_argument(
        "record",
        type=Path,
        nargs="?",
        help="seed42-dgp/2 JSON file, or a Python .py file (with --dataset or --target)",
    )
    parser.add_argument("--list", action="store_true", help="list bundled datasets and v2 storage baselines as JSON")
    parser.add_argument(
        "--dataset",
        metavar="ID",
        help="bundled dataset slug, full digest or challenge ID (use with .py, --program, --draft, or alone)",
    )
    parser.add_argument("--program", metavar="CODE", help="inline Python seed42-program/2 source to score")
    parser.add_argument("--params", metavar="JSON", help="JSON object of parameter assignments prepended to --program")
    parser.add_argument(
        "--target",
        type=Path,
        metavar="FILE",
        help="use a local seed42-target/1 file. Omit the DGP for storage baselines and a blank draft",
    )
    parser.add_argument("--draft", action="store_true", help="print a blank seed42-dgp/2 JSON draft for --dataset or --target")
    parser.add_argument(
        "--check-determinism",
        action="store_true",
        help="run the program twice with distinct PYTHONHASHSEED values and verify identical outputs",
    )
    parser.add_argument("--check-note", type=Path, metavar="FILE", help="validate a standalone seed42-note/1 JSON file")
    parser.add_argument(
        "--check-withheld",
        action="store_true",
        help="grade a draft, solution file, .py file, or inline --dataset/--program against bundled challenge hashes",
    )
    parser.add_argument("--pack", type=Path, help="save a checked reconstruction in a new .s42 file")
    parser.add_argument("--unpack", type=Path, help="recover the values from a .s42 file alone")
    parser.add_argument("--residuals", action="store_true", help="include signed errors in printed units")
    args = parser.parse_args(argv)

    has_record = args.record is not None
    is_py_file = has_record and args.record.suffix.lower() == ".py"
    has_dataset = args.dataset is not None
    has_program = args.program is not None
    has_params = args.params is not None
    has_target = args.target is not None
    has_draft = bool(args.draft)
    has_pack = args.pack is not None
    has_unpack = args.unpack is not None
    has_check_note = args.check_note is not None

    if args.list:
        if any(
            (
                has_record,
                has_dataset,
                has_program,
                has_params,
                has_target,
                has_draft,
                has_check_note,
                args.check_withheld,
                args.check_determinism,
                has_pack,
                has_unpack,
                args.residuals,
            )
        ):
            parser.error("--list takes no other arguments")
    elif has_unpack:
        if any(
            (
                has_record,
                has_dataset,
                has_program,
                has_params,
                has_target,
                has_draft,
                has_check_note,
                args.check_withheld,
                args.check_determinism,
                has_pack,
                args.residuals,
            )
        ):
            parser.error("--unpack takes only the reconstruction file")
    elif has_check_note:
        if any(
            (
                has_record,
                has_dataset,
                has_program,
                has_params,
                has_draft,
                args.check_withheld,
                args.check_determinism,
                has_pack,
                args.residuals,
            )
        ):
            parser.error("--check-note accepts only an optional --target FILE")
    elif has_draft:
        if not (has_dataset or has_target):
            parser.error("--draft requires --dataset or --target")
        if any(
            (
                has_record,
                has_program,
                has_params,
                args.check_withheld,
                args.check_determinism,
                has_pack,
                args.residuals,
            )
        ):
            parser.error("--draft accepts only --dataset or --target")
    elif args.check_withheld:
        if any((has_target, has_pack, args.residuals)):
            parser.error("--check-withheld cannot be combined with --target, --pack or --residuals")
        if is_py_file:
            if not has_dataset or has_program or has_params:
                parser.error("--check-withheld with a .py file requires --dataset (and no --program/--params)")
        elif has_record and (has_dataset or has_program or has_params):
            parser.error("use --check-withheld with either a JSON file or --dataset with --program, not both")
        elif not has_record and not (has_dataset and has_program):
            parser.error("--check-withheld requires a file or --dataset with --program")
    else:
        if has_record and (has_program or has_params):
            parser.error("provide either a file or --program, not both")
        if is_py_file and not (has_dataset or has_target):
            parser.error("a .py program file requires --dataset or --target")
        if has_params and not has_program:
            parser.error("--params requires --program")
        if has_program and not (has_dataset or has_target):
            parser.error("--program requires --dataset or --target")
        if not (has_record or has_target or has_dataset):
            parser.error(
                "provide a DGP/Python file, --dataset ID, --target FILE, --list, --draft, --check-note, --check-withheld or --unpack FILE"
            )
        if not (has_record or has_program) and (has_pack or args.residuals or args.check_determinism):
            parser.error("--pack, --residuals and --check-determinism require a DGP, .py file or --program")

    run_config = RunConfig(check_determinism=True) if args.check_determinism else None

    try:
        if args.list:
            catalog = _load_catalog(read)
            print(
                json.dumps(
                    {"schema": CATALOG_SCHEMA, "datasets": [entry.to_dict() for entry in catalog]},
                    allow_nan=False,
                )
            )
            return 0
        if has_unpack:
            assert args.unpack is not None
            values = unpack(args.unpack.read_bytes())
            print(json.dumps({"values": values}))
            return 0
        if has_check_note:
            assert args.check_note is not None
            local_target: Dataset | None = None
            if has_target:
                assert args.target is not None
                try:
                    local_target = Dataset.from_target(load_target(args.target))
                except (TargetError, DGPError, OSError) as exc:
                    print(
                        json.dumps(
                            NoteCheckResult(
                                ok=False, error_kind=NoteErrorKind.INVALID_TARGET, error=str(exc)
                            ).report(),
                            allow_nan=False,
                        )
                    )
                    return 1
            note_check = check_note(
                args.check_note,
                target=local_target,
                load_dataset=None if local_target is not None else (lambda d: _load_bundled_dataset(d, read)),
            )
            print(json.dumps(note_check.report(), allow_nan=False))
            return 0 if note_check.ok else 1
        if args.check_withheld:
            effective: str | None = None
            if is_py_file:
                assert args.record is not None
                try:
                    effective = _read_python_file(args.record)
                except DGPError as exc:
                    print(json.dumps(WithheldCheckResult(solved=False, error=str(exc)).report(), allow_nan=False))
                    return 1
            elif has_program:
                assert args.program is not None
                try:
                    params = parse_params(args.params) if has_params and args.params is not None else {}
                    effective = bind_program_params(args.program, params)
                except DGPError as exc:
                    print(json.dumps(WithheldCheckResult(solved=False, error=str(exc)).report(), allow_nan=False))
                    return 1
            withheld_result = _check_withheld(
                record=None if is_py_file else args.record,
                dataset_ref=args.dataset,
                program_source=effective,
                force_v2=is_py_file,
                run_config=run_config,
                read=read,
            )
            print(json.dumps(withheld_result.report(), allow_nan=False))
            return 0 if withheld_result.solved else 1

        local = Dataset.from_target(load_target(args.target)) if has_target and args.target is not None else None
        if has_draft:
            if local is not None:
                if has_dataset and args.dataset not in (local.digest, local.digest[:16]):
                    raise DGPError("wrong dataset digest")
                dataset = local
            else:
                assert args.dataset is not None
                dataset = _resolve_dataset(args.dataset, read)
            print(json.dumps(dataset.draft().record(), indent=2, allow_nan=False))
            return 0
        if local is not None and not has_record and not has_program:
            if has_dataset and args.dataset not in (local.digest, local.digest[:16]):
                raise DGPError("wrong dataset digest")
            print(
                json.dumps(
                    {
                        "dataset": local.digest,
                        "shape": local.shape,
                        "draft": local.draft().record(),
                        "storage": storage_v2_report(local.storage_v2),
                    },
                    allow_nan=False,
                )
            )
            return 0
        if has_dataset and not has_program and not has_record:
            assert args.dataset is not None
            dataset = _resolve_dataset(args.dataset, read)
            print(
                json.dumps(
                    {
                        "dataset": dataset.digest,
                        "shape": dataset.shape,
                        "draft": dataset.draft().record(),
                        "storage": storage_v2_report(dataset.storage_v2),
                        "observations": dataset.observations(),
                    },
                    allow_nan=False,
                )
            )
            return 0

        if is_py_file:
            assert args.record is not None
            if local is not None:
                if has_dataset and args.dataset not in (local.digest, local.digest[:16]):
                    raise DGPError("wrong dataset digest")
                dataset = local
            else:
                assert args.dataset is not None
                dataset = _resolve_dataset(args.dataset, read)
            source = _read_python_file(args.record)
            result = score_dgp(dataset, source, config=run_config)
            dataset_digest = dataset.digest
        elif has_program:
            assert args.program is not None
            if local is not None:
                if has_dataset and args.dataset not in (local.digest, local.digest[:16]):
                    raise DGPError("wrong dataset digest")
                dataset = local
            else:
                assert args.dataset is not None
                dataset = _resolve_dataset(args.dataset, read)
            params = parse_params(args.params) if has_params and args.params is not None else {}
            source = bind_program_params(args.program, params)
            result = score_dgp(dataset, source, config=run_config)
            dataset_digest = dataset.digest
        else:
            assert args.record is not None
            dgp = load_dgp(args.record)
            if local is not None:
                dataset = local
            else:
                dataset = _load_bundled_dataset(dgp.dataset, read)
            if has_dataset:
                assert args.dataset is not None
                resolved = _resolve_dataset(args.dataset, read) if local is None else local
                if resolved.digest != dgp.dataset or (
                    local is not None and args.dataset not in (local.digest, local.digest[:16])
                ):
                    raise DGPError("wrong dataset digest")
            result = score_dgp(dataset, dgp, config=run_config)
            dataset_digest = dgp.dataset

        if has_pack and args.pack is not None:
            with args.pack.open("xb") as target_file:
                target_file.write(result.archive.data)
        output: dict[str, object] = {
            "dataset": dataset_digest,
            "scorer_sha256": scorer_sha256(),
            **result.report(residuals=args.residuals),
            "storage": storage_v2_report(dataset.storage_v2),
        }
        if args.check_determinism:
            output["determinism_checked"] = True
        print(json.dumps(output, allow_nan=False))
    except TargetError as exc:
        print(f"Invalid target: {exc}", file=sys.stderr)
        return 1
    except (KeyError, FileNotFoundError) as exc:
        print(f"Missing file or unknown dataset in this build: {exc}", file=sys.stderr)
        return 1
    except (OSError, ValueError, ArithmeticError, RecursionError, ProgramRunError, PythonProgramError) as exc:
        print(f"Invalid DGP: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
