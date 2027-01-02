"""Open challenge board: self-grading unsolved plants with committed answer keys.

``challenges/open/`` holds unlabeled ``PlantChallenge`` files plus ``manifest.json``. For
each challenge the manifest publishes

- ``withheld_sha256``: a digest of the withheld printed values, bound to the challenge.
  Anyone can confirm a solution offline, with no answer key and no maintainer.
- ``key_commitment``: a salted commitment to the full private ``PlantKey``, checked at
  reveal with ``python3 -m seed42.seal --check-reveal``.

Some challenges are controls with no seed. The board says so and does not say which.
Publishing hashed answers follows Bricman's hashmarks (arXiv 2312.00645).

A solution is either a ``seed42-program/1`` DSL expression (``seed42-challenge-solution/1``)
or a Python 3.13 ``seed42-program/2`` module (``seed42-challenge-solution/2``) that prints
every visible value, prints the withheld values behind the digest, uses no patches, and is
shorter than the baseline storage cost. Python solutions execute strictly open-loop inside
the confined worker with zero access to visible or withheld values.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from decimal import Decimal, InvalidOperation
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping, Sequence, TypeGuard

from .dgp import DGP, DGPError, DGP_V1_SCHEMA, MAX_V1_RECORD_BYTES, Dataset, parse_dgp_v1
from .plant import (
    DEFAULT_GRAMMAR_VERSION,
    PlantChallenge,
    PlantError,
    SearchBudgetHint,
    load_plant_challenge,
    make_target,
    round_series,
)
from .program import PROGRAM_SCHEMA, ProgramError, mdl_breakdown, parse_program, run_program
from .seal import COMMITMENT_SCHEMA, Commitment
from .storage import describe_storage_v2
from .target import PrecisionKind, RoundingRule
from .witness import Value, WitnessError, parse_value, unique_fields

if TYPE_CHECKING:
    from .py_runner import RunConfig

BOARD_SCHEMA = "seed42-challenge-board/1"
SOLUTION_SCHEMA = "seed42-challenge-solution/1"
SOLUTION_V2_SCHEMA = "seed42-challenge-solution/2"
DGP_V2_SCHEMA = "seed42-dgp/2"
PROGRAM_V2_SCHEMA = "seed42-program/2"
MAX_PROGRAM_V2_BYTES = 65_536
MAX_V2_RECORD_BYTES = 262_144
MANIFEST_NAME = "manifest.json"
ROOT = Path(__file__).resolve().parent.parent
OPEN_DIR = ROOT / "challenges" / "open"
SUBMISSIONS_DIR = ROOT / "challenges" / "submissions"

_HEX64 = re.compile(r"[0-9a-f]{64}")
_PLANT_ID = re.compile(r"[a-z0-9][a-z0-9-]{2,80}")
_SOLVER = re.compile(r"[A-Za-z0-9][A-Za-z0-9 ._()@/+-]{0,79}")
_SOLUTION_V2_REQUIRED_KEYS = frozenset(
    {"schema", "program_schema", "plant_id", "challenge_digest", "solver", "program"}
)
_SOLUTION_V2_OPTIONAL_KEYS = frozenset({"based_on", "note"})
_DGP_V2_KEYS = frozenset(
    {"schema", "program_schema", "dataset", "author", "program", "based_on", "note"}
)


class ChallengeError(ValueError):
    """A board or solution record is malformed or inconsistent."""


class Rejection(str, Enum):
    """Why a well-formed solution does not solve its challenge."""

    WRONG_CHALLENGE = "wrong_challenge"
    INVALID_PROGRAM = "invalid_program"
    DISALLOWED_IMPORT = "disallowed_import"
    USES_PATCHES = "uses_patches"
    WRONG_LENGTH = "wrong_length"
    WRONG_SHAPE = "wrong_shape"
    WORK_LIMIT = "work_limit"
    TIMEOUT = "timeout"
    MEMORY_LIMIT = "memory_limit"
    CONFINEMENT_ERROR = "confinement_error"
    RUNTIME_ERROR = "runtime_error"
    NONDETERMINISTIC = "nondeterministic"
    VISIBLE_MISMATCH = "visible_mismatch"
    WITHHELD_MISMATCH = "withheld_mismatch"
    NOT_SHORTER = "not_shorter"


@dataclass(frozen=True)
class BoardEntry:
    challenge: PlantChallenge
    withheld_sha256: str
    key_commitment: str

    @property
    def dataset(self) -> Dataset:
        """The same visible cells and positions as in the public observations."""
        c = self.challenge
        return Dataset(c.challenge_digest, c.visible_target, c.total_shape, c.visible_indices)

    @property
    def commitment_record(self) -> Commitment:
        """The public half of ``seed42.seal --check-reveal``."""
        return {"schema": COMMITMENT_SCHEMA, "commitment": self.key_commitment}


@dataclass(frozen=True)
class Solution:
    plant_id: str
    challenge_digest: str
    solver: str
    program: str
    based_on: tuple[str, ...] = ()
    note: str = ""
    program_schema: str = PROGRAM_SCHEMA

    def __post_init__(self) -> None:
        if self.program_schema not in (PROGRAM_SCHEMA, PROGRAM_V2_SCHEMA):
            raise ChallengeError(f"solution: unsupported program_schema {self.program_schema!r}")

    @classmethod
    def from_dgp(cls, dgp: DGP, board: Mapping[str, BoardEntry]) -> Solution:
        for entry in board.values():
            if entry.challenge.challenge_digest == dgp.dataset:
                return cls(
                    entry.challenge.plant_id,
                    dgp.dataset,
                    dgp.author,
                    dgp.program,
                    dgp.based_on,
                    dgp.note,
                    program_schema=getattr(dgp, "program_schema", PROGRAM_SCHEMA),
                )
        raise ChallengeError("dataset digest does not match an open challenge")


@dataclass(frozen=True)
class SolutionVerdict:
    plant_id: str
    rejection: Rejection | None
    visible_exact: int
    visible_total: int
    program_bits: float | None = None
    bits_saved: float | None = None
    withheld_match: bool | None = None  # None if the grader stopped before checking.
    program_schema: str = PROGRAM_SCHEMA
    work_units: int | None = None
    speed_bits: int | None = None
    mode: str | None = None

    @property
    def solved(self) -> bool:
        return self.rejection is None

    @property
    def score_bits(self) -> float | None:
        if self.program_bits is None:
            return None
        return self.program_bits + (self.speed_bits or 0)


def withheld_digest(challenge_digest: str, values: Sequence[Value]) -> str:
    """Digest of printed withheld values. The challenge digest separates equal answers."""
    payload = [challenge_digest, [v.text for v in values]]
    return hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode("ascii")).hexdigest()


def _load_object(path: Path) -> dict[str, Any]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_fields)
    except (OSError, ValueError, RecursionError) as exc:
        raise ChallengeError(f"{path.name}: not readable JSON") from exc
    if not isinstance(raw, dict):
        raise ChallengeError(f"{path.name}: top level must be an object")
    return raw


def _text(raw: Mapping[str, Any], key: str, where: str, pattern: re.Pattern[str] | None = None) -> str:
    value = raw.get(key)
    if not isinstance(value, str) or not value or (pattern is not None and not pattern.fullmatch(value)):
        raise ChallengeError(f"{where}: '{key}' is missing or invalid")
    return value


def _only_keys(raw: Mapping[str, Any], allowed: set[str], where: str) -> None:
    if set(raw) != allowed:
        raise ChallengeError(f"{where}: expected exactly the fields {sorted(allowed)}")


def load_board(directory: str | Path = OPEN_DIR) -> dict[str, BoardEntry]:
    """Load and cross-check every challenge against the manifest."""
    root = Path(directory)
    manifest = _load_object(root / MANIFEST_NAME)
    _only_keys(manifest, {"schema", "challenges"}, "manifest")
    if manifest["schema"] != BOARD_SCHEMA or not isinstance(manifest["challenges"], list):
        raise ChallengeError(f"manifest: expected schema {BOARD_SCHEMA!r} with a challenge list")
    board: dict[str, BoardEntry] = {}
    for raw in manifest["challenges"]:
        if not isinstance(raw, dict):
            raise ChallengeError("manifest: each challenge must be an object")
        _only_keys(raw, {"plant_id", "challenge_digest", "withheld_sha256", "key_commitment"}, "manifest")
        plant_id = _text(raw, "plant_id", "manifest", _PLANT_ID)
        try:
            challenge = load_plant_challenge(root / f"{plant_id}.json")
        except (OSError, PlantError) as exc:
            raise ChallengeError(f"{plant_id}: {exc}") from exc
        if plant_id in board or challenge.plant_id != plant_id:
            raise ChallengeError(f"{plant_id}: duplicate or misnamed challenge")
        if challenge.challenge_digest != _text(raw, "challenge_digest", plant_id, _HEX64):
            raise ChallengeError(f"{plant_id}: challenge differs from the manifest")
        if challenge.visible_target.precision.kind is not PrecisionKind.FIXED_DECIMALS:
            raise ChallengeError(f"{plant_id}: board challenges need fixed decimals")
        board[plant_id] = BoardEntry(
            challenge=challenge,
            withheld_sha256=_text(raw, "withheld_sha256", plant_id, _HEX64),
            key_commitment=_text(raw, "key_commitment", plant_id, _HEX64),
        )
    if {p.name for p in root.iterdir()} != {f"{i}.json" for i in board} | {MANIFEST_NAME}:
        raise ChallengeError("board directory and manifest list different files")
    # A narrower hint on one challenge would point at its family or its controls.
    if len({entry.challenge.budget_hint for entry in board.values()}) > 1:
        raise ChallengeError("every challenge must carry the same search hint")
    return board


def load_board_from_manifest(
    manifest: Mapping[str, Any],
    load_dataset: Callable[[str], Dataset],
) -> dict[str, BoardEntry]:
    """Load and cross-check a public challenge board from a manifest and observations."""
    _only_keys(manifest, {"schema", "challenges"}, "manifest")
    if manifest["schema"] != BOARD_SCHEMA or not isinstance(manifest["challenges"], list):
        raise ChallengeError(f"manifest: expected schema {BOARD_SCHEMA!r} with a challenge list")
    board: dict[str, BoardEntry] = {}
    for raw in manifest["challenges"]:
        if not isinstance(raw, dict):
            raise ChallengeError("manifest: each challenge must be an object")
        _only_keys(raw, {"plant_id", "challenge_digest", "withheld_sha256", "key_commitment"}, "manifest")
        plant_id = _text(raw, "plant_id", "manifest", _PLANT_ID)
        challenge_digest = _text(raw, "challenge_digest", plant_id, _HEX64)
        withheld_sha256 = _text(raw, "withheld_sha256", plant_id, _HEX64)
        key_commitment = _text(raw, "key_commitment", plant_id, _HEX64)
        if plant_id in board:
            raise ChallengeError(f"{plant_id}: duplicate challenge")
        try:
            dataset = load_dataset(challenge_digest)
        except (DGPError, KeyError, FileNotFoundError, OSError, ValueError) as exc:
            raise ChallengeError(f"{plant_id}: {exc}") from exc
        if dataset.digest != challenge_digest:
            raise ChallengeError(f"{plant_id}: observations differ from the manifest")
        if dataset.target.precision.kind is not PrecisionKind.FIXED_DECIMALS:
            raise ChallengeError(f"{plant_id}: board challenges need fixed decimals")
        visible_set = set(dataset.visible)
        withheld_indices = tuple(i for i in range(math.prod(dataset.shape)) if i not in visible_set)
        challenge = PlantChallenge(
            plant_id=plant_id,
            visible_target=dataset.target,
            total_shape=dataset.shape,
            visible_indices=dataset.visible,
            withheld_indices=withheld_indices,
            derived_indices=(),
            grammar_version=DEFAULT_GRAMMAR_VERSION,
            budget_hint=SearchBudgetHint(),
            challenge_digest=challenge_digest,
        )
        board[plant_id] = BoardEntry(
            challenge=challenge,
            withheld_sha256=withheld_sha256,
            key_commitment=key_commitment,
        )
    return board


def _printable_text(value: Any, limit: int) -> TypeGuard[str]:
    return isinstance(value, str) and bool(value.strip()) and len(value) <= limit and value.isprintable()


def _validate_program_v2_source(program: Any, where: str) -> str:
    if not isinstance(program, str) or not program or not program.strip():
        raise ChallengeError(f"{where}: 'program' is missing or invalid")
    try:
        raw_bytes = program.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ChallengeError(f"{where}: 'program' must be valid UTF-8") from exc
    if len(raw_bytes) > MAX_PROGRAM_V2_BYTES:
        raise ChallengeError(
            f"{where}: 'program' exceeds {MAX_PROGRAM_V2_BYTES} bytes UTF-8"
        )
    return program


def _parse_based_on(raw_value: Any, where: str) -> tuple[str, ...]:
    if not isinstance(raw_value, list):
        raise ChallengeError(f"{where}: 'based_on' must be a list of distinct references")
    refs: list[str] = []
    for ref in raw_value:
        if not _printable_text(ref, 240):
            raise ChallengeError(f"{where}: 'based_on' must be a list of distinct references")
        refs.append(ref)
    if len(set(refs)) != len(refs):
        raise ChallengeError(f"{where}: 'based_on' must be a list of distinct references")
    return tuple(refs)


def _parse_optional_note(raw_value: Any, where: str) -> str:
    if not isinstance(raw_value, str):
        raise ChallengeError(f"{where}: 'note' must be a string")
    if raw_value and not _printable_text(raw_value, 1200):
        raise ChallengeError(f"{where}: 'note' must be up to 1,200 printable characters")
    return raw_value


def parse_solution(raw: Mapping[str, Any]) -> Solution:
    schema = raw.get("schema")
    if schema == SOLUTION_SCHEMA:
        _only_keys(raw, {"schema", "plant_id", "challenge_digest", "solver", "program"}, "solution")
        return Solution(
            plant_id=_text(raw, "plant_id", "solution"),
            challenge_digest=_text(raw, "challenge_digest", "solution", _HEX64),
            solver=_text(raw, "solver", "solution", _SOLVER),
            program=_text(raw, "program", "solution"),
            program_schema=PROGRAM_SCHEMA,
        )
    if schema == SOLUTION_V2_SCHEMA:
        keys = set(raw)
        missing = _SOLUTION_V2_REQUIRED_KEYS - keys
        extra = keys - (_SOLUTION_V2_REQUIRED_KEYS | _SOLUTION_V2_OPTIONAL_KEYS)
        if missing or extra:
            raise ChallengeError(
                f"solution: unexpected fields (missing={sorted(missing)}, extra={sorted(extra)})"
            )
        if raw["program_schema"] != PROGRAM_V2_SCHEMA:
            raise ChallengeError(f"solution: program_schema must be {PROGRAM_V2_SCHEMA!r}")
        based_on = _parse_based_on(raw["based_on"], "solution") if "based_on" in raw else ()
        note = _parse_optional_note(raw["note"], "solution") if "note" in raw else ""
        return Solution(
            plant_id=_text(raw, "plant_id", "solution"),
            challenge_digest=_text(raw, "challenge_digest", "solution", _HEX64),
            solver=_text(raw, "solver", "solution", _SOLVER),
            program=_validate_program_v2_source(raw.get("program"), "solution"),
            based_on=based_on,
            note=note,
            program_schema=PROGRAM_V2_SCHEMA,
        )
    raise ChallengeError(
        f"solution: schema must be {SOLUTION_SCHEMA!r} or {SOLUTION_V2_SCHEMA!r}"
    )


def _parse_dgp_v2_solution(raw: Mapping[str, Any], board: Mapping[str, BoardEntry]) -> Solution:
    _only_keys(raw, set(_DGP_V2_KEYS), "dgp")
    if raw["program_schema"] != PROGRAM_V2_SCHEMA:
        raise ChallengeError(f"dgp: program_schema must be {PROGRAM_V2_SCHEMA!r}")
    dataset = _text(raw, "dataset", "dgp", _HEX64)
    author = raw.get("author")
    note = raw.get("note")
    if not _printable_text(author, 100):
        raise ChallengeError("dgp: 'author' is missing or invalid")
    if not _printable_text(note, 1200):
        raise ChallengeError("dgp: 'note' must be up to 1,200 printable characters")
    based_on = _parse_based_on(raw.get("based_on"), "dgp")
    program = _validate_program_v2_source(raw.get("program"), "dgp")
    for entry in board.values():
        if entry.challenge.challenge_digest == dataset:
            return Solution(
                entry.challenge.plant_id,
                dataset,
                author,
                program,
                based_on,
                note,
                program_schema=PROGRAM_V2_SCHEMA,
            )
    raise ChallengeError("dataset digest does not match an open challenge")


def _read_solution_record(path: Path) -> tuple[dict[str, Any], int]:
    """Read a bounded JSON solution or DGP record without following symlinks."""
    if path.is_symlink() or not path.is_file():
        raise ChallengeError(f"{path.name}: expected a regular JSON file")
    try:
        with path.open("rb") as fh:
            data = fh.read(MAX_V2_RECORD_BYTES + 1)
    except OSError as exc:
        raise ChallengeError(f"{path.name}: could not read file: {exc}") from exc
    if len(data) > MAX_V2_RECORD_BYTES:
        raise ChallengeError(f"{path.name}: record exceeds byte limit")
    try:
        raw = json.loads(data.decode("utf-8"), object_pairs_hook=unique_fields)
    except (UnicodeDecodeError, ValueError, RecursionError) as exc:
        raise ChallengeError(f"{path.name}: invalid JSON: {exc}") from exc
    if not isinstance(raw, dict):
        raise ChallengeError(f"{path.name}: expected a JSON object")
    return raw, len(data)


def load_solution(path: str | Path, *, board: Mapping[str, BoardEntry] | None = None) -> Solution:
    """Load a v1/v2 solution or DGP draft; a DGP identifies its challenge by full digest."""
    file_path = Path(path)
    raw, byte_len = _read_solution_record(file_path)
    schema = raw.get("schema")
    if schema in (DGP_V1_SCHEMA, SOLUTION_SCHEMA) and byte_len > MAX_V1_RECORD_BYTES:
        raise ChallengeError(f"{file_path.name}: record exceeds byte limit")
    try:
        if schema == DGP_V1_SCHEMA:
            return Solution.from_dgp(parse_dgp_v1(raw), board if board is not None else load_board())
        if schema == DGP_V2_SCHEMA:
            return _parse_dgp_v2_solution(raw, board if board is not None else load_board())
        return parse_solution(raw)
    except (DGPError, OSError) as exc:
        raise ChallengeError(f"{file_path.name}: {exc}") from exc


def _printed_values_from_quantized(
    quantized: Sequence[str],
    *,
    exp: int,
    fixed_decimals: int,
) -> tuple[Value, ...]:
    out: list[Value] = []
    for raw in quantized:
        dec = Decimal(raw)
        if not dec.is_finite():
            raise ValueError("non-finite quantized value")
        if dec == 0:
            dec = Decimal(0).scaleb(exp)
        text = format(dec, "f") if exp <= 0 else str(dec)
        out.append(parse_value(text, fixed_decimals=fixed_decimals))
    return tuple(out)


def _grade_v2_solution(
    entry: BoardEntry,
    solution: Solution,
    *,
    run_config: RunConfig | None = None,
) -> SolutionVerdict:
    challenge = entry.challenge
    visible = challenge.visible_target
    total = challenge.n_visible

    if visible.precision.kind is not PrecisionKind.FIXED_DECIMALS or visible.precision.decimals is None:
        raise ChallengeError(f"{challenge.plant_id}: board challenges need fixed decimals")
    if visible.rounding not in (RoundingRule.HALF_EVEN, RoundingRule.HALF_UP):
        raise ChallengeError(
            f"{challenge.plant_id}: seed42-program/2 requires half_even or half_up rounding"
        )

    def reject(
        reason: Rejection,
        exact: int = 0,
        *,
        mode: str | None = None,
        work_units: int | None = None,
        speed_bits: int | None = None,
        withheld_match: bool | None = None,
    ) -> SolutionVerdict:
        return SolutionVerdict(
            plant_id=challenge.plant_id,
            rejection=reason,
            visible_exact=exact,
            visible_total=total,
            withheld_match=withheld_match,
            program_schema=PROGRAM_V2_SCHEMA,
            work_units=work_units,
            speed_bits=speed_bits,
            mode=mode,
        )

    try:
        from .py_runner import ProgramRunError, RunConfig as _RunConfig, RunErrorKind, RunMode, run_python_program
        from .py_scorer import ProgramErrorKind, ProgramMode, PythonProgramError, score_python_program
    except ImportError as exc:
        raise ChallengeError(
            "seed42-program/2 grading requires seed42.py_scorer and seed42.py_runner"
        ) from exc

    try:
        scored = score_python_program(solution.program, max_bytes=MAX_PROGRAM_V2_BYTES)
    except PythonProgramError as exc:
        reason = (
            Rejection.DISALLOWED_IMPORT
            if exc.kind is ProgramErrorKind.DISALLOWED_IMPORT
            else Rejection.INVALID_PROGRAM
        )
        return reject(reason)

    run_mode = RunMode.BATCH if scored.mode is ProgramMode.BATCH else RunMode.SEQUENTIAL
    mode_str = run_mode.value
    decimals = visible.precision.decimals
    exp = -decimals
    exponents = (exp,) * challenge.total_length

    # Hard zero-leakage invariant: exact-challenge grading always runs strictly open-loop
    # with observed_values=None, giving neither batch nor sequential programs any access
    # to visible or withheld values.
    effective_config = (
        replace(run_config, open_loop=True)
        if run_config is not None
        else _RunConfig(open_loop=True)
    )

    run_error_map: dict[RunErrorKind, Rejection] = {
        RunErrorKind.IMPORT_BLOCKED: Rejection.DISALLOWED_IMPORT,
        RunErrorKind.WORK_LIMIT: Rejection.WORK_LIMIT,
        RunErrorKind.TIMEOUT: Rejection.TIMEOUT,
        RunErrorKind.MEMORY_LIMIT: Rejection.MEMORY_LIMIT,
        RunErrorKind.CONFINEMENT: Rejection.CONFINEMENT_ERROR,
        RunErrorKind.NONDETERMINISTIC: Rejection.NONDETERMINISTIC,
        RunErrorKind.BAD_RETURN: Rejection.INVALID_PROGRAM,
        RunErrorKind.RUNTIME: Rejection.RUNTIME_ERROR,
    }

    try:
        run_res = run_python_program(
            scored.erased_source,
            mode=mode_str,
            entrypoint_name=scored.entrypoint_name,
            arity=scored.entrypoint_arity,
            n=challenge.total_length,
            shape=challenge.total_shape,
            observed_values=None,
            exponents=exponents,
            rounding=visible.rounding.value,
            config=effective_config,
        )
    except ProgramRunError as exc:
        return reject(run_error_map[exc.kind], mode=mode_str)

    if (
        len(run_res.predictions) != challenge.total_length
        or run_res.quantized_predictions is None
        or len(run_res.quantized_predictions) != challenge.total_length
    ):
        return reject(
            Rejection.WRONG_LENGTH,
            mode=mode_str,
            work_units=run_res.work_units,
            speed_bits=run_res.speed_bits,
        )

    try:
        printed = _printed_values_from_quantized(
            run_res.quantized_predictions,
            exp=exp,
            fixed_decimals=decimals,
        )
    except (ValueError, InvalidOperation, WitnessError):
        return reject(
            Rejection.INVALID_PROGRAM,
            mode=mode_str,
            work_units=run_res.work_units,
            speed_bits=run_res.speed_bits,
        )

    exact = sum(printed[i].text == v.text for i, v in zip(challenge.visible_indices, visible.values))
    if exact != total:
        return reject(
            Rejection.VISIBLE_MISMATCH,
            exact,
            mode=mode_str,
            work_units=run_res.work_units,
            speed_bits=run_res.speed_bits,
        )

    withheld = [printed[i] for i in challenge.withheld_indices]
    if withheld_digest(challenge.challenge_digest, withheld) != entry.withheld_sha256:
        return reject(
            Rejection.WITHHELD_MISMATCH,
            exact,
            mode=mode_str,
            work_units=run_res.work_units,
            speed_bits=run_res.speed_bits,
            withheld_match=False,
        )

    storage_summary = describe_storage_v2(
        tuple(v.text for v in printed),
        shape=challenge.total_shape,
    )
    total_score_bits = scored.program_bits + run_res.speed_bits
    bits_saved = storage_summary.best.bits - total_score_bits
    return SolutionVerdict(
        plant_id=challenge.plant_id,
        rejection=None if bits_saved > 0 else Rejection.NOT_SHORTER,
        visible_exact=exact,
        visible_total=total,
        program_bits=scored.program_bits,
        bits_saved=bits_saved,
        withheld_match=True,
        program_schema=PROGRAM_V2_SCHEMA,
        work_units=run_res.work_units,
        speed_bits=run_res.speed_bits,
        mode=mode_str,
    )


def grade_solution(
    entry: BoardEntry,
    solution: Solution,
    *,
    run_config: RunConfig | None = None,
) -> SolutionVerdict:
    """Run a solution and check it against public data only."""
    challenge = entry.challenge
    visible = challenge.visible_target
    total = challenge.n_visible

    def reject(reason: Rejection, exact: int = 0) -> SolutionVerdict:
        return SolutionVerdict(
            challenge.plant_id,
            reason,
            exact,
            total,
            program_schema=solution.program_schema,
        )

    if (solution.plant_id, solution.challenge_digest) != (challenge.plant_id, challenge.challenge_digest):
        return reject(Rejection.WRONG_CHALLENGE)
    if solution.program_schema == PROGRAM_V2_SCHEMA:
        return _grade_v2_solution(entry, solution, run_config=run_config)

    try:
        program = parse_program(solution.program)
        output = run_program(program)
    except ProgramError:
        return reject(Rejection.INVALID_PROGRAM)
    if program.patch_byte_count or output.patch_indices:
        return reject(Rejection.USES_PATCHES)
    if len(output.values) != challenge.total_length:
        return reject(Rejection.WRONG_LENGTH)
    if output.shape not in (challenge.total_shape, (challenge.total_length,)):
        return reject(Rejection.WRONG_SHAPE)
    try:
        printed = round_series(output.values, visible.precision, visible.rounding)
    except (PlantError, ValueError):
        return reject(Rejection.INVALID_PROGRAM)

    exact = sum(printed[i].text == v.text for i, v in zip(challenge.visible_indices, visible.values))
    if exact != total:
        return reject(Rejection.VISIBLE_MISMATCH, exact)
    withheld = [printed[i] for i in challenge.withheld_indices]
    if withheld_digest(challenge.challenge_digest, withheld) != entry.withheld_sha256:
        return SolutionVerdict(challenge.plant_id, Rejection.WITHHELD_MISMATCH, exact, total, withheld_match=False)

    full = make_target(
        target_id=challenge.plant_id,
        shape=(math.prod(challenge.total_shape),),
        selection="visible and confirmed withheld values",
        precision=visible.precision,
        rounding=visible.rounding,
        values=printed,
    )
    mdl = mdl_breakdown(program, full)
    return SolutionVerdict(
        plant_id=challenge.plant_id,
        rejection=None if mdl.bits_saved > 0 else Rejection.NOT_SHORTER,
        visible_exact=exact,
        visible_total=total,
        program_bits=mdl.total_bits,
        bits_saved=mdl.bits_saved,
        withheld_match=True,
    )


@dataclass(frozen=True)
class SolvedRow:
    solution: Solution
    verdict: SolutionVerdict


def _keep_shortest(best: dict[str, SolvedRow], row: SolvedRow) -> None:
    verdict = row.verdict
    score = verdict.score_bits
    assert verdict.solved and score is not None
    held = best.get(verdict.plant_id)
    held_score = held.verdict.score_bits if held is not None else None
    if held is None or score < (held_score if held_score is not None else math.inf):
        best[verdict.plant_id] = row


def best_solutions(
    board: Mapping[str, BoardEntry],
    solutions: Sequence[Solution],
    *,
    run_config: RunConfig | None = None,
) -> dict[str, SolvedRow]:
    """Shortest accepted program per challenge. Invalid entries raise."""
    best: dict[str, SolvedRow] = {}
    for solution in solutions:
        if solution.plant_id not in board:
            raise ChallengeError("solution names a challenge that is not on the board")
        verdict = grade_solution(board[solution.plant_id], solution, run_config=run_config)
        if verdict.rejection is not None:
            raise ChallengeError(f"{solution.plant_id}: {verdict.rejection.value}")
        _keep_shortest(best, SolvedRow(solution, verdict))
    return best


@dataclass(frozen=True)
class FileGrade:
    path: str
    verdict: SolutionVerdict | None
    error: str | None = None


@dataclass(frozen=True)
class GradeReport:
    """Count every check in this batch, but only the shortest success for value and bit totals."""

    board_size: int
    accepted_files: int
    withheld_checks: int
    solved: int
    visible_matched: int
    withheld_matched: int
    program_bits: float
    bits_saved: float
    files: tuple[FileGrade, ...]

    @property
    def ok(self) -> bool:
        return self.accepted_files == len(self.files)


def grade_files(
    board: Mapping[str, BoardEntry],
    paths: Sequence[Path],
    *,
    run_config: RunConfig | None = None,
) -> GradeReport:
    """Check files or flat directories of JSON records, keeping failures alongside successes."""
    best: dict[str, SolvedRow] = {}
    files: list[FileGrade] = []
    accepted = 0
    for path in paths:
        candidates = sorted(path.glob("*.json")) if path.is_dir() else [path]
        if not candidates:
            files.append(FileGrade(str(path), None, "no JSON submissions in directory"))
        for candidate in candidates:
            try:
                solution = load_solution(candidate, board=board)
                entry = board.get(solution.plant_id)
                if entry is None:
                    raise ChallengeError("solution names a challenge that is not on the board")
                verdict = grade_solution(entry, solution, run_config=run_config)
            except ChallengeError as exc:
                files.append(FileGrade(str(candidate), None, str(exc)))
                continue
            files.append(FileGrade(str(candidate), verdict))
            if verdict.solved:
                accepted += 1
                _keep_shortest(best, SolvedRow(solution, verdict))
    return GradeReport(
        board_size=len(board), accepted_files=accepted, solved=len(best),
        withheld_checks=sum(f.verdict is not None and f.verdict.withheld_match is not None for f in files),
        visible_matched=sum(r.verdict.visible_exact for r in best.values()),
        withheld_matched=sum(board[key].challenge.n_withheld for key in best),
        program_bits=sum(r.verdict.program_bits or 0 for r in best.values()),
        bits_saved=sum(r.verdict.bits_saved or 0 for r in best.values()), files=tuple(files),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check the open board, or grade solution files against it.")
    parser.add_argument("--board", type=Path, default=OPEN_DIR, help="board directory")
    parser.add_argument("--json", action="store_true", help="emit per-file verdicts and totals as JSON")
    parser.add_argument(
        "--check-determinism",
        action="store_true",
        help="run Python v2 solutions twice across PYTHONHASHSEED=0 and 42",
    )
    parser.add_argument("solutions", type=Path, nargs="*", help="DGPs, solutions or directories of JSON files")
    args = parser.parse_args(argv)
    try:
        board = load_board(args.board)
    except ChallengeError as exc:
        print(f"board error: {exc}", file=sys.stderr)
        return 2
    run_config: RunConfig | None = None
    if args.check_determinism:
        from .py_runner import RunConfig as _RunConfig

        run_config = _RunConfig(open_loop=True, check_determinism=True)
    report = grade_files(board, args.solutions, run_config=run_config)
    if args.json:
        print(json.dumps({"schema": "seed42-grades/1", **asdict(report)}, allow_nan=False))
        return int(not report.ok)
    if not report.files:
        print(f"board OK: {report.board_size} challenges. No solutions graded.")
        return 0
    for item in report.files:
        verdict = item.verdict
        if verdict is None:
            print(f"INVALID   {item.path}: {item.error}")
        elif verdict.rejection is None:
            if verdict.program_schema == PROGRAM_V2_SCHEMA:
                speed = verdict.speed_bits or 0
                mode_tag = f", {verdict.mode}" if verdict.mode else ""
                print(
                    f"SOLVED    {verdict.plant_id}: program {verdict.program_bits:.0f} bits "
                    f"(+{speed} speed{mode_tag}), saves {verdict.bits_saved:.0f}"
                )
            else:
                print(f"SOLVED    {verdict.plant_id}: program {verdict.program_bits:.0f} bits, saves {verdict.bits_saved:.0f}")
        else:
            print(f"REJECTED  {verdict.plant_id}: {verdict.rejection.value} "
                  f"({verdict.visible_exact}/{verdict.visible_total} visible exact)")
    print(f"{report.accepted_files}/{len(report.files)} files passed. {report.withheld_checks} withheld checks this run. "
          f"{report.solved}/{report.board_size} challenges solved. "
          f"Shortest per challenge: {report.program_bits:.0f} program bits, {report.bits_saved:.0f} bits saved.")
    return int(not report.ok)


if __name__ == "__main__":
    sys.exit(main())
