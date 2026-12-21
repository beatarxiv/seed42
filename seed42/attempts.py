"""Target-bound attempt logging (`seed42-attempts/1` JSONL) and progress frontiers.

Records every search/modeling attempt against a pinned `(target.id, target.version, target.digest)`,
rejects target-binding mismatches, computes monotone best-loss and best-MDL frontiers, and
exports a compact JSON summary for dashboard rendering.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence

from .score import (
    EvaluationScore,
    ScoreError,
    compute_baseline_bits,
    parse_evaluation_score,
)
from .target import Target

ATTEMPTS_SCHEMA = "seed42-attempts/1"
ATTEMPT_SUMMARY_SCHEMA = "seed42-attempt-summary/1"


class AttemptLogError(ValueError):
    """Raised when an attempt record or attempt log file is malformed."""


class TargetBindingError(AttemptLogError):
    """Raised when an attempt does not match the log's pinned `(id, version, digest)`."""


@dataclass(frozen=True)
class AttemptRecord:
    """One scored candidate attempt bound to a pinned versioned target."""

    schema: str
    attempt_index: int
    target_id: str
    target_version: int
    target_digest: str
    stage: str
    solver_id: str
    program_source: str | None
    score: EvaluationScore
    created_at: str = ""
    notes: str = ""
    predictions: tuple[float, ...] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "attempt_index": self.attempt_index,
            "target_id": self.target_id,
            "target_version": self.target_version,
            "target_digest": self.target_digest,
            "stage": self.stage,
            "solver_id": self.solver_id,
            "program_source": self.program_source,
            "score": self.score.to_dict(),
            "created_at": self.created_at,
            "notes": self.notes,
            "predictions": list(self.predictions) if self.predictions is not None else None,
        }


@dataclass(frozen=True)
class FrontierPoint:
    """One point along a monotone best-so-far frontier over attempt index."""

    attempt_index: int
    best_attempt_index: int
    stage: str
    value: float
    improved: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "attempt_index": self.attempt_index,
            "best_attempt_index": self.best_attempt_index,
            "stage": self.stage,
            "value": self.value,
            "improved": self.improved,
        }


def _require_key(obj: Mapping[str, Any], key: str, kind: type | tuple[type, ...], where: str) -> Any:
    if key not in obj:
        raise AttemptLogError(f"{where}: missing '{key}'")
    value = obj[key]
    if isinstance(value, bool) or not isinstance(value, kind):
        raise AttemptLogError(f"{where}: '{key}' has wrong type")
    return value


def _normalize_predictions(
    predictions: Sequence[float] | None,
    expected_len: int | None = None,
) -> tuple[float, ...] | None:
    if predictions is None:
        return None
    if expected_len is not None and len(predictions) != expected_len:
        raise AttemptLogError(
            f"predictions length ({len(predictions)}) must match target length ({expected_len})"
        )
    out: list[float] = []
    for i, x in enumerate(predictions):
        if isinstance(x, bool) or not isinstance(x, (int, float)):
            raise AttemptLogError(f"predictions[{i}] must be a number")
        val = float(x)
        if not math.isfinite(val):
            raise AttemptLogError(f"predictions[{i}] must be finite")
        out.append(0.0 if val == 0.0 else val)
    return tuple(out)


def parse_attempt_record(raw: Mapping[str, Any]) -> AttemptRecord:
    """Parse and validate a serialized `seed42-attempts/1` record."""
    if raw.get("schema") != ATTEMPTS_SCHEMA:
        raise AttemptLogError(f"schema must be {ATTEMPTS_SCHEMA!r}")
    attempt_index = _require_key(raw, "attempt_index", int, "attempt")
    if attempt_index < 1:
        raise AttemptLogError("attempt: 'attempt_index' must be >= 1")
    target_id = _require_key(raw, "target_id", str, "attempt")
    if not target_id:
        raise AttemptLogError("attempt: 'target_id' must be non-empty")
    target_version = _require_key(raw, "target_version", int, "attempt")
    if target_version < 1:
        raise AttemptLogError("attempt: 'target_version' must be >= 1")
    target_digest = _require_key(raw, "target_digest", str, "attempt")
    if len(target_digest) != 64 or any(c not in "0123456789abcdef" for c in target_digest):
        raise AttemptLogError("attempt: 'target_digest' must be 64 lowercase hex digits")

    stage = raw.get("stage", "")
    solver_id = raw.get("solver_id", "")
    program_source = raw.get("program_source")
    created_at = raw.get("created_at", "")
    notes = raw.get("notes", "")
    if not isinstance(stage, str) or not isinstance(solver_id, str):
        raise AttemptLogError("attempt: 'stage' and 'solver_id' must be strings")
    if not isinstance(created_at, str) or not isinstance(notes, str):
        raise AttemptLogError("attempt: 'created_at' and 'notes' must be strings")
    if program_source is not None and not isinstance(program_source, str):
        raise AttemptLogError("attempt: 'program_source' must be a string or null")

    score_raw = _require_key(raw, "score", dict, "attempt")
    try:
        score = parse_evaluation_score(score_raw)
    except ScoreError as exc:
        raise AttemptLogError(f"attempt.score: {exc}") from exc

    if (
        score.target_id != target_id
        or score.target_version != target_version
        or score.target_digest != target_digest
    ):
        raise TargetBindingError(
            "attempt record target binding does not match nested score target binding"
        )

    raw_preds = raw.get("predictions")
    if raw_preds is not None and not isinstance(raw_preds, list):
        raise AttemptLogError("attempt: 'predictions' must be a list or null")
    predictions = _normalize_predictions(raw_preds)

    return AttemptRecord(
        schema=ATTEMPTS_SCHEMA,
        attempt_index=attempt_index,
        target_id=target_id,
        target_version=target_version,
        target_digest=target_digest,
        stage=stage,
        solver_id=solver_id,
        program_source=program_source,
        score=score,
        created_at=created_at,
        notes=notes,
        predictions=predictions,
    )


class AttemptLog:
    """Append-only, target-bound JSONL log of scored search attempts and progress frontiers."""

    def __init__(
        self,
        target: Target,
        path: str | Path | None = None,
        records: Iterable[AttemptRecord] = (),
    ) -> None:
        self._target = target
        self._path = Path(path) if path is not None else None
        self._records: list[AttemptRecord] = []
        for record in records:
            self._validate_binding(record)
            expected_index = len(self._records) + 1
            if record.attempt_index != expected_index:
                raise AttemptLogError(
                    f"attempt_index must be sequential: expected {expected_index}, got {record.attempt_index}"
                )
            self._records.append(record)

    @property
    def target(self) -> Target:
        return self._target

    @property
    def path(self) -> Path | None:
        return self._path

    @property
    def records(self) -> tuple[AttemptRecord, ...]:
        return tuple(self._records)

    def __len__(self) -> int:
        return len(self._records)

    def __iter__(self) -> Iterator[AttemptRecord]:
        return iter(self._records)

    def _validate_target_tuple(self, target_id: str, target_version: int, target_digest: str) -> None:
        if (target_id, target_version, target_digest) != (
            self._target.id,
            self._target.version,
            self._target.digest,
        ):
            raise TargetBindingError(
                f"attempt targets ({target_id}@v{target_version}, {target_digest[:12]}), "
                f"but log is bound to ({self._target.id}@v{self._target.version}, {self._target.digest[:12]})"
            )

    def _validate_binding(self, record: AttemptRecord) -> None:
        if record.schema != ATTEMPTS_SCHEMA:
            raise AttemptLogError(f"schema must be {ATTEMPTS_SCHEMA!r}")
        self._validate_target_tuple(record.target_id, record.target_version, record.target_digest)
        self._validate_target_tuple(
            record.score.target_id,
            record.score.target_version,
            record.score.target_digest,
        )
        if record.predictions is not None and len(record.predictions) != len(self._target.values):
            raise AttemptLogError(
                f"predictions length ({len(record.predictions)}) does not match target length "
                f"({len(self._target.values)})"
            )

    def _write_line(self, record: AttemptRecord) -> None:
        if self._path is None:
            return
        self._path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(record.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False)
        with self._path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    def append(
        self,
        score: EvaluationScore,
        *,
        stage: str = "",
        solver_id: str = "",
        program_source: str | None = None,
        created_at: str = "",
        notes: str = "",
        predictions: Sequence[float] | None = None,
    ) -> AttemptRecord:
        """Validate target binding, append a new attempt record, and persist to JSONL if configured."""
        self._validate_target_tuple(score.target_id, score.target_version, score.target_digest)
        if not isinstance(stage, str) or not isinstance(solver_id, str):
            raise AttemptLogError("stage and solver_id must be strings")
        if not isinstance(created_at, str) or not isinstance(notes, str):
            raise AttemptLogError("created_at and notes must be strings")
        if program_source is not None and not isinstance(program_source, str):
            raise AttemptLogError("program_source must be a string or None")
        norm_preds = _normalize_predictions(predictions, expected_len=len(self._target.values))

        record = AttemptRecord(
            schema=ATTEMPTS_SCHEMA,
            attempt_index=len(self._records) + 1,
            target_id=self._target.id,
            target_version=self._target.version,
            target_digest=self._target.digest,
            stage=stage,
            solver_id=solver_id,
            program_source=program_source,
            score=score,
            created_at=created_at,
            notes=notes,
            predictions=norm_preds,
        )
        self._records.append(record)
        self._write_line(record)
        return record

    def append_record(self, record: AttemptRecord) -> AttemptRecord:
        """Append a pre-built `AttemptRecord` after verifying binding and sequential index."""
        self._validate_binding(record)
        expected_index = len(self._records) + 1
        if record.attempt_index != expected_index:
            raise AttemptLogError(
                f"attempt_index must be sequential: expected {expected_index}, got {record.attempt_index}"
            )
        self._records.append(record)
        self._write_line(record)
        return record

    def save(self, path: str | Path | None = None) -> Path:
        """Write all attempt records to a JSONL file."""
        target_path = Path(path) if path is not None else self._path
        if target_path is None:
            raise AttemptLogError("no path configured for AttemptLog.save()")
        target_path.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            json.dumps(rec.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False)
            for rec in self._records
        ]
        target_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        return target_path

    @classmethod
    def load(cls, path: str | Path, target: Target) -> AttemptLog:
        """Load a `seed42-attempts/1` JSONL file and verify every entry binds to `target`."""
        log_path = Path(path)
        records: list[AttemptRecord] = []
        for line_no, raw_line in enumerate(log_path.read_text(encoding="utf-8").splitlines(), start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise AttemptLogError(f"{log_path}:{line_no}: invalid JSON ({exc})") from exc
            if not isinstance(parsed, dict):
                raise AttemptLogError(f"{log_path}:{line_no}: expected a JSON object")
            record = parse_attempt_record(parsed)
            records.append(record)
        return cls(target=target, path=log_path, records=records)

    def _loss_metric_name(self) -> str:
        if any(rec.score.loss.normalized_mse is None for rec in self._records):
            return "rmse"
        return "normalized_mse"

    def _loss_value(self, record: AttemptRecord, metric: str) -> float:
        if metric == "normalized_mse":
            val = record.score.loss.normalized_mse
            if val is not None:
                return val
        return record.score.loss.rmse

    def loss_frontier(self) -> tuple[FrontierPoint, ...]:
        """Monotonically non-increasing best-loss curve over attempt index."""
        if not self._records:
            return ()
        metric = self._loss_metric_name()
        points: list[FrontierPoint] = []
        best_val = math.inf
        best_idx = 1
        for rec in self._records:
            val = self._loss_value(rec, metric)
            improved = val < best_val
            if improved:
                best_val = val
                best_idx = rec.attempt_index
            points.append(
                FrontierPoint(
                    attempt_index=rec.attempt_index,
                    best_attempt_index=best_idx,
                    stage=rec.stage,
                    value=best_val,
                    improved=improved,
                )
            )
        return tuple(points)

    def mdl_frontier(self) -> tuple[FrontierPoint, ...]:
        """Monotonically non-increasing best-MDL (`total_bits`) curve over attempt index."""
        if not self._records:
            return ()
        points: list[FrontierPoint] = []
        best_bits = math.inf
        best_idx = 1
        for rec in self._records:
            bits = rec.score.mdl.total_bits
            improved = bits < best_bits
            if improved:
                best_bits = bits
                best_idx = rec.attempt_index
            points.append(
                FrontierPoint(
                    attempt_index=rec.attempt_index,
                    best_attempt_index=best_idx,
                    stage=rec.stage,
                    value=best_bits,
                    improved=improved,
                )
            )
        return tuple(points)

    def two_part_mdl_frontier(self) -> tuple[FrontierPoint, ...]:
        """Monotonically non-increasing two-part residual MDL (`program_bits + residual_bits`) curve."""
        if not self._records:
            return ()
        points: list[FrontierPoint] = []
        best_bits = math.inf
        best_idx = 1
        for rec in self._records:
            two_part = rec.score.two_part_mdl_bits
            bits = two_part if two_part is not None else rec.score.mdl.total_bits
            improved = bits < best_bits
            if improved:
                best_bits = bits
                best_idx = rec.attempt_index
            points.append(
                FrontierPoint(
                    attempt_index=rec.attempt_index,
                    best_attempt_index=best_idx,
                    stage=rec.stage,
                    value=best_bits,
                    improved=improved,
                )
            )
        return tuple(points)

    def best_by_loss(self) -> AttemptRecord | None:
        """Return the earliest attempt achieving the minimum loss."""
        if not self._records:
            return None
        metric = self._loss_metric_name()
        return min(self._records, key=lambda r: (self._loss_value(r, metric), r.attempt_index))

    def best_by_mdl(self) -> AttemptRecord | None:
        """Return the earliest attempt achieving the minimum `total_bits`."""
        if not self._records:
            return None
        return min(self._records, key=lambda r: (r.score.mdl.total_bits, r.attempt_index))

    def _summarize_record(self, rec: AttemptRecord, *, include_residuals: bool) -> dict[str, Any]:
        out: dict[str, Any] = {
            "attempt_index": rec.attempt_index,
            "stage": rec.stage,
            "solver_id": rec.solver_id,
            "program_source": rec.program_source,
            "replay_kind": rec.score.replay.replay_kind.value,
            "exact_before_patches": rec.score.replay.exact_before_patches,
            "exact_after_patches": rec.score.replay.exact_after_patches,
            "total": rec.score.replay.total,
            "rmse": rec.score.loss.rmse,
            "normalized_mse": rec.score.loss.normalized_mse,
            "max_abs_error": rec.score.loss.max_abs_error,
            "program_bits": rec.score.mdl.program_bits,
            "patch_bits": rec.score.mdl.patch_bits,
            "total_bits": rec.score.mdl.total_bits,
            "baseline_bits": rec.score.mdl.baseline_bits,
            "bits_saved": rec.score.mdl.bits_saved,
            "compression_ratio": rec.score.mdl.compression_ratio,
        }
        if rec.score.residual_code is not None and rec.score.two_part_mdl_bits is not None:
            out["residual_family"] = rec.score.residual_code.family.value
            out["residual_bits"] = round(rec.score.residual_code.total_bits, 2)
            out["two_part_mdl_bits"] = round(rec.score.two_part_mdl_bits, 2)
            out["two_part_bits_saved"] = round(
                rec.score.mdl.baseline_bits - rec.score.two_part_mdl_bits, 2
            )
        if include_residuals:
            out["residuals"] = list(rec.score.loss.residuals)
        if rec.predictions is not None:
            out["predictions"] = list(rec.predictions)
        return out

    def export_dashboard_json(
        self,
        path: str | Path | None = None,
        *,
        include_residuals: bool = True,
    ) -> dict[str, Any]:
        """Export a compact dashboard summary with monotone loss/MDL frontiers and attempt series."""
        loss_metric = self._loss_metric_name() if self._records else "normalized_mse"
        baseline_bits = (
            self._records[0].score.mdl.baseline_bits
            if self._records
            else compute_baseline_bits(self._target)
        )
        best_loss_rec = self.best_by_loss()
        best_mdl_rec = self.best_by_mdl()

        summary: dict[str, Any] = {
            "schema": ATTEMPT_SUMMARY_SCHEMA,
            "target": {
                "id": self._target.id,
                "version": self._target.version,
                "digest": self._target.digest,
                "shape": list(self._target.shape),
                "length": len(self._target.values),
                "rounding": self._target.rounding.value,
                "precision": self._target.precision.to_dict(),
                "values": [v.number for v in self._target.values],
            },
            "attempt_count": len(self._records),
            "loss_metric": loss_metric,
            "baseline_bits": baseline_bits,
            "best_loss": (
                self._summarize_record(best_loss_rec, include_residuals=include_residuals)
                if best_loss_rec is not None
                else None
            ),
            "best_mdl": (
                self._summarize_record(best_mdl_rec, include_residuals=include_residuals)
                if best_mdl_rec is not None
                else None
            ),
            "loss_frontier": [pt.to_dict() for pt in self.loss_frontier()],
            "mdl_frontier": [pt.to_dict() for pt in self.mdl_frontier()],
            "two_part_mdl_frontier": [pt.to_dict() for pt in self.two_part_mdl_frontier()],
            "attempts": [
                {
                    "attempt_index": r.attempt_index,
                    "stage": r.stage,
                    "solver_id": r.solver_id,
                    "replay_kind": r.score.replay.replay_kind.value,
                    "exact_before_patches": r.score.replay.exact_before_patches,
                    "exact_after_patches": r.score.replay.exact_after_patches,
                    "total": r.score.replay.total,
                    "rmse": r.score.loss.rmse,
                    "normalized_mse": r.score.loss.normalized_mse,
                    "max_abs_error": r.score.loss.max_abs_error,
                    "program_bits": r.score.mdl.program_bits,
                    "patch_bits": r.score.mdl.patch_bits,
                    "total_bits": r.score.mdl.total_bits,
                    "baseline_bits": r.score.mdl.baseline_bits,
                    "bits_saved": r.score.mdl.bits_saved,
                    "compression_ratio": r.score.mdl.compression_ratio,
                    **(
                        {
                            "residual_family": r.score.residual_code.family.value,
                            "residual_bits": round(r.score.residual_code.total_bits, 2),
                            "two_part_mdl_bits": round(r.score.two_part_mdl_bits, 2),
                            "two_part_bits_saved": round(
                                r.score.mdl.baseline_bits - r.score.two_part_mdl_bits, 2
                            ),
                        }
                        if r.score.residual_code is not None and r.score.two_part_mdl_bits is not None
                        else {}
                    ),
                }
                for r in self._records
            ],
        }
        if path is not None:
            out_path = Path(path)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(
                json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n",
                encoding="utf-8",
            )
        return summary
