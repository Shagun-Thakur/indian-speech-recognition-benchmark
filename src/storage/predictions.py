"""Append-safe JSONL persistence for predictions and experiment metadata."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

VALID_PREDICTION_STATUSES = {"ok", "unsupported", "failed"}


@dataclass(frozen=True)
class PredictionRecord:
    """Persisted per-sample ASR prediction, timing, and condition metadata."""

    model_id: str
    sample_id: str
    language: str
    condition: str
    target_snr_db: float | None
    achieved_snr_db: float | None
    audio_duration_s: float
    raw_prediction: str
    status: str
    error_message: str | None = None
    inference_time_s: float | None = None
    rtf: float | None = None
    precision: str = "unknown"
    device: str = "unknown"
    decoding_settings: dict[str, Any] = field(default_factory=dict)

    def key(self) -> tuple[str, str, str]:
        """Return the unique checkpoint key (model_id, sample_id, condition)."""
        return (self.model_id, self.sample_id, self.condition)


def append_prediction_jsonl(record: PredictionRecord, path: str | Path) -> Path:
    """Append and flush a single PredictionRecord to a UTF-8 JSONL file."""
    if record.status not in VALID_PREDICTION_STATUSES:
        raise ValueError(f"Invalid prediction status '{record.status}'.")

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")
        fh.flush()
    return out_path


def load_predictions_jsonl(path: str | Path) -> list[PredictionRecord]:
    """Load PredictionRecord entries from a JSONL file (empty list if missing)."""
    in_path = Path(path)
    if not in_path.exists():
        return []

    records: list[PredictionRecord] = []
    with in_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            records.append(PredictionRecord(**json.loads(line)))
    return records


def get_completed_keys(path: str | Path) -> set[tuple[str, str, str]]:
    """Return the set of (model_id, sample_id, condition) already saved on disk."""
    return {rec.key() for rec in load_predictions_jsonl(path)}


def save_run_metadata(metadata: dict[str, Any], path: str | Path) -> Path:
    """Write experiment run metadata (models, hardware, packages) to JSON."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2, ensure_ascii=False)
    return out_path
