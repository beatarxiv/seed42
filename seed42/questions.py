"""Find follow-up observations that distinguish programs on a pinned target.

Each program specifies a joint distribution over a finite record and a later
outcome. Sum out the later outcome to encode the data already in hand. Compare
a fresh record with a follow-up on each distinct, still available record.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any

from .certificate import TargetRef
from .disagreement import Comparison, ComparisonError, Model, Question, rank_questions
from .program import MAX_VECTOR_LEN, PROGRAM_SCHEMA, Program, parse_program, run_program
from .target import Target, load_target

SCHEMA = "seed42-questions/1"
NEW_RECORD = "New record"


@dataclass(frozen=True)
class Record:
    name: str
    values: tuple[str, ...]


@dataclass(frozen=True)
class Proposal:
    name: str
    program: Program


@dataclass(frozen=True)
class Observation:
    row: int  # one-based in the pinned target
    outcome: str


@dataclass(frozen=True)
class Study:
    target: TargetRef
    records: tuple[Record, ...]
    outcomes: tuple[str, ...]
    programs: tuple[Proposal, ...]


@dataclass(frozen=True)
class Report:
    target: TargetRef
    study_digest: str
    observations: tuple[Observation, ...]
    available_rows: Mapping[str, tuple[int, ...]]
    excluded: tuple[str, ...]  # zero probability for the evidence
    comparison: Comparison


def _strings(raw: object, where: str) -> tuple[str, ...]:
    if (
        not isinstance(raw, list)
        or not raw
        or any(not isinstance(s, str) or not s.strip() for s in raw)
    ):
        raise ComparisonError(f"{where} must be a nonempty list of strings")
    return tuple(raw)


def _entries(raw: object, field: str) -> list[dict[str, Any]]:
    if (
        not isinstance(raw, list)
        or not raw
        or any(
            not isinstance(item, dict)
            or set(item) != {"name", field}
            or not isinstance(item["name"], str)
            or not item["name"].strip()
            for item in raw
        )
    ):
        raise ComparisonError(f"expected a list of named entries with {field}")
    if len({item["name"] for item in raw}) != len(raw):
        raise ComparisonError(f"duplicate name in {field} entries")
    return raw


def parse_study(raw: Mapping[str, Any], target: Target) -> Study:
    """Parse only a shared design and DSL sources. All scores are recomputed."""
    if (
        set(raw) != {"schema", "grammar", "target", "records", "outcomes", "programs"}
        or raw["schema"] != SCHEMA
        or raw["grammar"] != PROGRAM_SCHEMA
    ):
        raise ComparisonError(f"expected {SCHEMA} and {PROGRAM_SCHEMA}")
    ref = TargetRef(target.id, target.version, target.digest)
    if raw["target"] != asdict(ref) or type(raw["target"]["version"]) is not int:
        raise ComparisonError("study is for a different target")
    records = tuple(
        Record(r["name"], _strings(r["values"], "record values"))
        for r in _entries(raw["records"], "values")
    )
    outcomes = _strings(raw["outcomes"], "outcomes")
    if any(len(r.values) != math.prod(target.shape[1:]) for r in records):
        raise ComparisonError("expected one record per target row")
    if (
        len(set(outcomes)) != len(outcomes)
        or len({r.values for r in records}) != len(records)
        or any(r.name == NEW_RECORD for r in records)
    ):
        raise ComparisonError("ambiguous record or outcome")
    if len(records) * len(outcomes) > MAX_VECTOR_LEN:
        raise ComparisonError("joint distribution exceeds the DSL vector limit")
    programs = tuple(
        Proposal(p["name"], parse_program(p["source"])) for p in _entries(raw["programs"], "source")
    )
    return Study(ref, records, outcomes, programs)


def load_study(path: str | Path, target: Target) -> Study:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ComparisonError("expected a study object")
    return parse_study(raw, target)


def _joint(proposal: Proposal, n: int, k: int) -> tuple[tuple[int, ...], ...]:
    output = run_program(proposal.program)
    if output.shape not in ((n * k,), (n, k)) or any(
        not math.isfinite(x) or x < 0 for x in output.values
    ):
        raise ComparisonError(f"{proposal.name}: expected {n} by {k} nonnegative masses")
    # Binary floats have power-of-two denominators. Use a common unit so
    # summing large unnormalized masses cannot overflow or lose small cells.
    ratios = [x.as_integer_ratio() for x in output.values]
    unit = max(denominator for _, denominator in ratios)
    masses = tuple(numerator * (unit // denominator) for numerator, denominator in ratios)
    return tuple(masses[i : i + k] for i in range(0, n * k, k))


def _surprisal(mass: int, total: int) -> float:
    probability = mass / total
    if probability:
        return -math.log2(probability)
    # The positive ratio may be smaller than the least subnormal float.
    return math.log2(total) - math.log2(mass)


def compare(target: Target, study: Study, observations: Sequence[Observation] = ()) -> Report:
    """Score independent records, then condition on any additional observations."""
    if study.target != TargetRef(target.id, target.version, target.digest):
        raise ComparisonError("target binding mismatch")
    if len({p.program.bytecode for p in study.programs}) != len(study.programs):
        raise ComparisonError("a program can vote only once")
    width = math.prod(target.shape[1:])
    lookup = {r.values: i for i, r in enumerate(study.records)}
    rows: list[int] = []
    for pos in range(0, len(target.values), width):
        values = tuple(v.text for v in target.values[pos : pos + width])
        if values not in lookup:
            raise ComparisonError(f"undeclared record in row {len(rows) + 1}")
        rows.append(lookup[values])

    # Count each row once. For a revealed row encode its joint outcome in
    # place of its marginal, avoiding a second charge for the visible record.
    revealed: Counter[tuple[int, int]] = Counter()
    seen: set[int] = set()
    for obs in observations:
        if (
            type(obs.row) is not int
            or not 1 <= obs.row <= len(rows)
            or obs.row in seen
            or obs.outcome not in study.outcomes
        ):
            raise ComparisonError("expected a distinct row and a declared outcome")
        seen.add(obs.row)
        i = rows[obs.row - 1]
        revealed[i, study.outcomes.index(obs.outcome)] += 1
    remaining: dict[int, list[int]] = {}
    for number, index in enumerate(rows, start=1):
        if number not in seen:
            remaining.setdefault(index, []).append(number)

    fresh: dict[str, tuple[float, ...]] = {}
    followups: dict[str, dict[str, tuple[float, ...]]] = {
        record.name: {} for i, record in enumerate(study.records) if i in remaining
    }
    models = []
    excluded = []
    for proposal in study.programs:
        joint = _joint(proposal, len(study.records), len(study.outcomes))
        margins = tuple(sum(row) for row in joint)
        total = sum(margins)
        if not total:
            raise ComparisonError(f"{proposal.name}: no probability mass")
        evidence = [(len(numbers), margins[i]) for i, numbers in remaining.items()]
        evidence.extend((count, joint[i][j]) for (i, j), count in revealed.items())
        if any(mass == 0 for _, mass in evidence):
            excluded.append(proposal.name)
            continue
        bits = math.fsum(count * _surprisal(mass, total) for count, mass in evidence)
        models.append(Model(proposal.name, proposal.program.bit_length, bits))
        fresh[proposal.name] = tuple(mass / total for mass in margins)
        for i, record in enumerate(study.records):
            if i in remaining:
                followups[record.name][proposal.name] = tuple(x / margins[i] for x in joint[i])

    if not models:
        raise ComparisonError("every proposed program rules out the evidence")
    questions = [Question(NEW_RECORD, tuple(r.name for r in study.records), fresh)]
    questions.extend(Question(name, study.outcomes, forecasts) for name, forecasts in followups.items())
    # Commit to the shared record order, possible outcomes and exact programs.
    payload = [
        SCHEMA,
        asdict(study.target),
        [asdict(r) for r in study.records],
        study.outcomes,
        [(p.name, p.program.bytecode.hex()) for p in study.programs],
    ]
    digest = sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    available = {study.records[i].name: tuple(numbers) for i, numbers in remaining.items()}
    return Report(
        study.target,
        digest,
        tuple(observations),
        available,
        tuple(excluded),
        rank_questions(models, questions),
    )


def _print_report(report: Report) -> None:
    result = report.comparison
    print(f"{report.target.id} v{report.target.version}  {report.target.digest[:12]}")
    for model, weight in zip(result.models, result.weights, strict=True):
        print(
            f"{model.name}  {model.program_bits:g} program + {model.data_bits:.4f} data bits"
            f"  weight {weight:.2%}"
        )
    for name in report.excluded:
        print(f"{name}  zero probability for the evidence")
    print("\nExpected information about the program, in bits")
    for q in result.questions:
        label = q.name if q.name == NEW_RECORD else f"Follow up after {q.name}"
        rows = report.available_rows.get(q.name)
        hint = f"  (e.g. --reveal {rows[0]} OUTCOME)" if rows else ""
        print(f"{q.gain_bits:.6f}  {label}{hint}")
        for answer in q.answers:
            values = "  ".join(
                f"{model.name} {p:.2%}"
                for model, p in zip(result.models, answer.probabilities, strict=True)
            )
            print(f"    {answer.outcome}  {values}  pooled {answer.pooled:.2%}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path)
    parser.add_argument("study", type=Path)
    parser.add_argument(
        "--reveal",
        nargs=2,
        action="append",
        default=[],
        metavar=("ROW", "OUTCOME"),
        help="add a follow-up for a one-based target row (repeatable)",
    )
    parser.add_argument(
        "--json", action="store_true", help="include weights after each possible answer"
    )
    args = parser.parse_args(argv)
    try:
        target = load_target(args.target)
        study = load_study(args.study, target)
        observations = tuple(Observation(int(row), outcome) for row, outcome in args.reveal)
        report = compare(target, study, observations)
    except (ValueError, OSError, ArithmeticError, RecursionError) as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(asdict(report), allow_nan=False, indent=2))
    else:
        _print_report(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
