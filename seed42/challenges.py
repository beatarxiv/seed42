"""Open challenge board: self-grading unsolved plants with committed answer keys.

``challenges/open/`` holds unlabeled ``PlantChallenge`` files plus ``manifest.json``. For
each challenge the manifest publishes

- ``withheld_sha256``: a digest of the withheld printed values, bound to the challenge.
  Anyone can confirm a solution offline, with no answer key and no maintainer.
- ``key_commitment``: a salted commitment to the full private ``PlantKey``, checked at
  reveal with ``python3 -m seed42.seal --check-reveal``.

Some challenges are controls with no seed. The board says so and does not say which.
Publishing hashed answers follows Bricman's hashmarks (arXiv 2312.00645).

A solution is a ``seed42-program/1`` program that prints every visible value, prints the
withheld values behind the digest, uses no patches, and is shorter than the packed values.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from collections.abc import Callable
from dataclasses import asdict, dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Mapping, Sequence

from .dgp import DGP, DGPError, DGP_SCHEMA, Dataset, parse_dgp, read_record
from .plant import (
    DEFAULT_GRAMMAR_VERSION,
    PlantChallenge,
    PlantError,
    SearchBudgetHint,
    load_plant_challenge,
    make_target,
    round_series,
)
from .program import ProgramError, mdl_breakdown, parse_program, run_program
from .seal import COMMITMENT_SCHEMA, Commitment
from .target import PrecisionKind
from .witness import Value, unique_fields

BOARD_SCHEMA = "seed42-challenge-board/1"
SOLUTION_SCHEMA = "seed42-challenge-solution/1"
MANIFEST_NAME = "manifest.json"
ROOT = Path(__file__).resolve().parent.parent
OPEN_DIR = ROOT / "challenges" / "open"
SUBMISSIONS_DIR = ROOT / "challenges" / "submissions"

_HEX64 = re.compile(r"[0-9a-f]{64}")
_PLANT_ID = re.compile(r"[a-z0-9][a-z0-9-]{2,80}")
_SOLVER = re.compile(r"[A-Za-z0-9][A-Za-z0-9 ._()@/+-]{0,79}")


class ChallengeError(ValueError):
    """A board or solution record is malformed or inconsistent."""


class Rejection(str, Enum):
    """Why a well-formed solution does not solve its challenge."""

    WRONG_CHALLENGE = "wrong_challenge"
    INVALID_PROGRAM = "invalid_program"
    USES_PATCHES = "uses_patches"
    WRONG_LENGTH = "wrong_length"
    WRONG_SHAPE = "wrong_shape"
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

    @classmethod
    def from_dgp(cls, dgp: DGP, board: Mapping[str, BoardEntry]) -> Solution:
        for entry in board.values():
            if entry.challenge.challenge_digest == dgp.dataset:
                return cls(entry.challenge.plant_id, dgp.dataset, dgp.author, dgp.program, dgp.based_on, dgp.note)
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

    @property
    def solved(self) -> bool:
        return self.rejection is None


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


def parse_solution(raw: Mapping[str, Any]) -> Solution:
    _only_keys(raw, {"schema", "plant_id", "challenge_digest", "solver", "program"}, "solution")
    if raw["schema"] != SOLUTION_SCHEMA:
        raise ChallengeError(f"solution: schema must be {SOLUTION_SCHEMA!r}")
    return Solution(
        plant_id=_text(raw, "plant_id", "solution"),
        challenge_digest=_text(raw, "challenge_digest", "solution", _HEX64),
        solver=_text(raw, "solver", "solution", _SOLVER),
        program=_text(raw, "program", "solution"),
    )


def load_solution(path: str | Path, *, board: Mapping[str, BoardEntry] | None = None) -> Solution:
    """A DGP draft identifies its challenge by the full digest, independent of its filename."""
    try:
        raw = read_record(Path(path))
        if raw.get("schema") == DGP_SCHEMA:
            return Solution.from_dgp(parse_dgp(raw), board if board is not None else load_board())
        return parse_solution(raw)
    except (DGPError, OSError) as exc:
        raise ChallengeError(f"{Path(path).name}: {exc}") from exc


def grade_solution(entry: BoardEntry, solution: Solution) -> SolutionVerdict:
    """Run a solution and check it against public data only."""
    challenge = entry.challenge
    visible = challenge.visible_target
    total = challenge.n_visible

    def reject(reason: Rejection, exact: int = 0) -> SolutionVerdict:
        return SolutionVerdict(challenge.plant_id, reason, exact, total)

    if (solution.plant_id, solution.challenge_digest) != (challenge.plant_id, challenge.challenge_digest):
        return reject(Rejection.WRONG_CHALLENGE)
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
    assert verdict.solved and verdict.program_bits is not None
    held = best.get(verdict.plant_id)
    if held is None or verdict.program_bits < (held.verdict.program_bits or math.inf):
        best[verdict.plant_id] = row


def best_solutions(board: Mapping[str, BoardEntry], solutions: Sequence[Solution]) -> dict[str, SolvedRow]:
    """Shortest accepted program per challenge. Invalid entries raise."""
    best: dict[str, SolvedRow] = {}
    for solution in solutions:
        if solution.plant_id not in board:
            raise ChallengeError("solution names a challenge that is not on the board")
        verdict = grade_solution(board[solution.plant_id], solution)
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


def grade_files(board: Mapping[str, BoardEntry], paths: Sequence[Path]) -> GradeReport:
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
            except ChallengeError as exc:
                files.append(FileGrade(str(candidate), None, str(exc)))
                continue
            verdict = grade_solution(entry, solution)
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
    parser.add_argument("solutions", type=Path, nargs="*", help="DGPs, solutions or directories of JSON files")
    args = parser.parse_args(argv)
    try:
        board = load_board(args.board)
    except ChallengeError as exc:
        print(f"board error: {exc}", file=sys.stderr)
        return 2
    report = grade_files(board, args.solutions)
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
