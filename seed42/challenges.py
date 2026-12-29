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
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Mapping, Sequence

from .plant import PlantChallenge, PlantError, load_plant_challenge, make_target, round_series
from .program import ProgramError, mdl_breakdown, parse_program, run_program
from .seal import COMMITMENT_SCHEMA, Commitment
from .target import PrecisionKind
from .witness import Value

BOARD_SCHEMA = "seed42-challenge-board/1"
SOLUTION_SCHEMA = "seed42-challenge-solution/1"
MANIFEST_NAME = "manifest.json"
ROOT = Path(__file__).resolve().parent.parent
OPEN_DIR = ROOT / "challenges" / "open"
SUBMISSIONS_DIR = ROOT / "challenges" / "submissions"

_HEX64 = re.compile(r"[0-9a-f]{64}")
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
    def commitment_record(self) -> Commitment:
        """The public half of ``seed42.seal --check-reveal``."""
        return {"schema": COMMITMENT_SCHEMA, "commitment": self.key_commitment}


@dataclass(frozen=True)
class Solution:
    plant_id: str
    challenge_digest: str
    solver: str
    program: str


@dataclass(frozen=True)
class SolutionVerdict:
    plant_id: str
    rejection: Rejection | None
    visible_exact: int
    visible_total: int
    program_bits: float | None = None
    bits_saved: float | None = None

    @property
    def solved(self) -> bool:
        return self.rejection is None


def withheld_digest(challenge_digest: str, values: Sequence[Value]) -> str:
    """Digest of printed withheld values. The challenge digest separates equal answers."""
    payload = [challenge_digest, [v.text for v in values]]
    return hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode("ascii")).hexdigest()


def _load_object(path: Path) -> dict[str, Any]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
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
        plant_id = _text(raw, "plant_id", "manifest", re.compile(r"[a-z0-9][a-z0-9-]{2,80}"))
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


def load_solution(path: str | Path) -> Solution:
    return parse_solution(_load_object(Path(path)))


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
        return reject(Rejection.WITHHELD_MISMATCH, exact)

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
    )


@dataclass(frozen=True)
class SolvedRow:
    solution: Solution
    verdict: SolutionVerdict


def best_solutions(board: Mapping[str, BoardEntry], solutions: Sequence[Solution]) -> dict[str, SolvedRow]:
    """Shortest accepted program per challenge. Invalid entries raise."""
    best: dict[str, SolvedRow] = {}
    for solution in solutions:
        if solution.plant_id not in board:
            raise ChallengeError("solution names a challenge that is not on the board")
        verdict = grade_solution(board[solution.plant_id], solution)
        if verdict.rejection is not None:
            raise ChallengeError(f"{solution.plant_id}: {verdict.rejection.value}")
        assert verdict.program_bits is not None
        held = best.get(solution.plant_id)
        if held is None or verdict.program_bits < (held.verdict.program_bits or math.inf):
            best[solution.plant_id] = SolvedRow(solution, verdict)
    return best


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check the open board, or grade solution files against it.")
    parser.add_argument("--board", type=Path, default=OPEN_DIR, help="board directory")
    parser.add_argument("solutions", type=Path, nargs="*", help="solution JSON files")
    args = parser.parse_args(argv)
    try:
        board = load_board(args.board)
    except ChallengeError as exc:
        print(f"board error: {exc}", file=sys.stderr)
        return 2
    if not args.solutions:
        print(f"board OK: {len(board)} challenges")
        return 0
    failed = False
    for path in args.solutions:
        try:
            solution = load_solution(path)
            entry = board.get(solution.plant_id)
            if entry is None:
                raise ChallengeError("solution names a challenge that is not on the board")
        except ChallengeError as exc:
            print(f"INVALID   {path.name}: {exc}")
            failed = True
            continue
        verdict = grade_solution(entry, solution)
        if verdict.rejection is None:
            print(f"SOLVED    {verdict.plant_id}: program {verdict.program_bits:.0f} bits, saves {verdict.bits_saved:.0f}")
        else:
            print(f"REJECTED  {verdict.plant_id}: {verdict.rejection.value} "
                  f"({verdict.visible_exact}/{verdict.visible_total} visible exact)")
            failed = True
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
