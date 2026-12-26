"""Pool predictions and rank proposed observations by information about the DGP.

The costs must describe the same observations under the same coding rules.
The caller supplies a finite distribution per model for each proposed observation.
All output vectors use the order of the models in the comparison.
"""

from __future__ import annotations

import math
import sys
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from .attempts import AttemptLog
from .program import parse_program
from .score import score_program


class ComparisonError(ValueError):
    """Incompatible descriptions, incomplete forecasts or invalid probabilities."""


@dataclass(frozen=True)
class Model:
    name: str
    program_bits: float
    data_bits: float

    @property
    def total_bits(self) -> float:
        return self.program_bits + self.data_bits


@dataclass(frozen=True)
class Question:
    """An observation with the same mutually exclusive outcomes for every model."""

    name: str
    outcomes: tuple[str, ...]
    probabilities: Mapping[str, tuple[float, ...]]


@dataclass(frozen=True)
class Answer:
    outcome: str
    probabilities: tuple[float, ...]
    pooled: float
    weights_after: tuple[float, ...] | None  # None if impossible under every model


@dataclass(frozen=True)
class RankedQuestion:
    name: str
    gain_bits: float
    answers: tuple[Answer, ...]


@dataclass(frozen=True)
class Comparison:
    models: tuple[Model, ...]
    weights: tuple[float, ...]
    questions: tuple[RankedQuestion, ...]


def models_from_attempts(log: AttemptLog) -> tuple[Model, ...]:
    """Rescore each distinct, replayable source on the log's pinned target.

    A source-free attempt cannot be replayed. Identify a program by the first
    attempt containing its canonical bytecode. Predictions for new observations
    must be supplied separately, keyed by these names.
    """
    seen: set[bytes] = set()
    models: list[Model] = []
    for record in log:
        if record.program_source is None:
            continue
        program = parse_program(record.program_source)
        if program.bytecode in seen:
            continue
        seen.add(program.bytecode)
        score = score_program(program, log.target)
        assert score.residual_code is not None
        models.append(
            Model(str(record.attempt_index), score.mdl.program_bits, score.residual_code.total_bits)
        )
    return tuple(models)


def _weights(costs: tuple[float, ...]) -> tuple[float, ...]:
    # Subtract before exponentiating. A typical table costs thousands of bits.
    best = min(costs)
    masses = [2.0 ** (best - cost) for cost in costs]
    total = math.fsum(masses)
    return tuple(mass / total for mass in masses)


def _valid_number(value: float) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and 0 <= value <= sys.float_info.max
    )


def _check_labels(labels: tuple[str, ...]) -> None:
    if (
        not labels
        or any(not isinstance(s, str) or not s.strip() for s in labels)
        or len(set(labels)) != len(labels)
    ):
        raise ComparisonError("expected unique non-empty labels")


def _divergence_bits(p: float, q: float) -> float:
    """Nonnegative contribution (p log(p/q) - p + q) / log(2) for q > 0.

    The linear terms cancel across the distribution. Keeping them here lets
    us resolve tiny gains without subtracting two nearly equal entropies.
    """
    if p == 0:
        return q / math.log(2)
    delta = (p - q) / q
    if abs(delta) < 0.001:
        # (1+d) log(1+d) - d starts at d^2 / 2.
        factor = 0.5 + delta * (-1 / 6 + delta * (1 / 12 - delta / 20))
        return (p - q) * delta * factor / math.log(2)
    log_ratio = math.log1p(delta) if abs(delta) < 0.5 else math.log(p) - math.log(q)
    return (p * log_ratio - (p - q)) / math.log(2)


def _rank_one(
    question: Question, names: tuple[str, ...], costs: tuple[float, ...], weights: tuple[float, ...]
) -> RankedQuestion:
    _check_labels(question.outcomes)
    if set(question.probabilities) != set(names):
        raise ComparisonError(f"{question.name}: need one forecast from each model")
    rows = []
    for name in names:
        row = question.probabilities[name]
        if (
            len(row) != len(question.outcomes)
            or any(not _valid_number(p) or p > 1 for p in row)
            or not math.isclose(math.fsum(row), 1.0, rel_tol=0, abs_tol=1e-12)
        ):
            raise ComparisonError(f"{question.name}: invalid distribution for {name}")
        rows.append(row)

    answers = []
    terms: list[float] = []
    for outcome, probs in zip(question.outcomes, zip(*rows, strict=True), strict=True):
        # Shared predictions convey zero information, even for a noisy outcome.
        if min(probs) == max(probs):
            answers.append(Answer(outcome, probs, probs[0], weights if probs[0] else None))
            continue
        pooled = math.fsum(w * p for w, p in zip(weights, probs, strict=True))
        # Work from the code lengths, not rounded weights. Even a model whose
        # weight underflows can be the only one that predicts this outcome.
        after = _weights(
            tuple(c - math.log2(p) if p else math.inf for c, p in zip(costs, probs, strict=True))
        )
        answers.append(Answer(outcome, probs, pooled, after))
        if pooled > 0:
            terms.extend(w * _divergence_bits(p, pooled) for w, p in zip(weights, probs, strict=True))
    return RankedQuestion(question.name, math.fsum(terms), tuple(answers))


def rank_questions(models: Iterable[Model], questions: Iterable[Question]) -> Comparison:
    """Weight each model by 2**(-total_bits), then rank by mutual information.

    For each observation, gain = sum_m w_m KL(P_m || sum_j w_j P_j) in bits.
    Ties preserve input order. This ranks single observations at equal cost.
    """
    candidates = tuple(models)
    names = tuple(m.name for m in candidates)
    _check_labels(names)
    if any(
        not _valid_number(m.program_bits)
        or not _valid_number(m.data_bits)
        or not _valid_number(m.total_bits)
        for m in candidates
    ):
        raise ComparisonError("need finite nonnegative program and data lengths")
    best = min(m.total_bits for m in candidates)
    costs = tuple(m.total_bits - best for m in candidates)
    weights = _weights(costs)
    proposed = tuple(questions)
    _check_labels(tuple(q.name for q in proposed))
    ranked = [_rank_one(q, names, costs, weights) for q in proposed]
    ranked.sort(key=lambda q: q.gain_bits, reverse=True)
    return Comparison(candidates, weights, tuple(ranked))
