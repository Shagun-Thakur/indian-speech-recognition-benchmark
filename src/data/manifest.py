"""Fixed dataset manifest schema, validation, and JSONL persistence."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

VALID_STATUSES = {"valid", "excluded"}


@dataclass(frozen=True)
class ManifestRecord:
    """Single dataset entry in the benchmark manifest."""

    sample_id: str
    dataset: str
    language: str
    split: str
    source_id: str
    audio_path: str | None
    sample_rate: int | None
    duration_s: float | None
    raw_transcription: str
    transcription: str
    status: str = "valid"
    exclusion_reason: str | None = None


def validate_record(
    record: ManifestRecord,
    min_duration_s: float = 0.2,
    max_duration_s: float = 30.0,
) -> list[str]:
    """Return a list of schema/integrity errors for a single ManifestRecord."""
    errors: list[str] = []
    prefix = f"[{record.sample_id or '<missing_id>'}]"

    for field_name in ("sample_id", "dataset", "language", "split", "source_id"):
        if not str(getattr(record, field_name)).strip():
            errors.append(f"{prefix} '{field_name}' must be non-empty.")

    if record.status not in VALID_STATUSES:
        errors.append(f"{prefix} invalid status '{record.status}'; expected one of {sorted(VALID_STATUSES)}.")
        return errors

    if record.status == "excluded":
        if not record.exclusion_reason or not record.exclusion_reason.strip():
            errors.append(f"{prefix} excluded record must specify a non-empty 'exclusion_reason'.")
        return errors

    # Valid-record invariants
    if record.exclusion_reason is not None:
        errors.append(f"{prefix} valid record must not have an 'exclusion_reason'.")
    if not record.audio_path or not record.audio_path.strip():
        errors.append(f"{prefix} valid record must specify 'audio_path'.")
    if record.sample_rate is None or record.sample_rate <= 0:
        errors.append(f"{prefix} valid record must have a positive 'sample_rate'.")
    if record.duration_s is None or not (min_duration_s <= record.duration_s <= max_duration_s):
        errors.append(
            f"{prefix} duration_s={record.duration_s} outside [{min_duration_s}, {max_duration_s}]."
        )
    if not record.raw_transcription.strip() and not record.transcription.strip():
        errors.append(f"{prefix} valid record must have a non-empty reference transcript.")

    return errors


def validate_manifest(
    records: Iterable[ManifestRecord],
    min_duration_s: float = 0.2,
    max_duration_s: float = 30.0,
) -> None:
    """Validate all manifest records and check for duplicate sample_ids."""
    seen_ids: set[str] = set()
    all_errors: list[str] = []

    for record in records:
        if record.sample_id in seen_ids:
            all_errors.append(f"[{record.sample_id}] duplicate sample_id.")
        seen_ids.add(record.sample_id)
        all_errors.extend(
            validate_record(record, min_duration_s=min_duration_s, max_duration_s=max_duration_s)
        )

    if all_errors:
        raise ValueError("Manifest validation failed:\n" + "\n".join(all_errors))


def save_manifest_jsonl(records: Iterable[ManifestRecord], path: str | Path) -> Path:
    """Write manifest records to a UTF-8 JSONL file after validation."""
    record_list = list(records)
    validate_manifest(record_list)

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for record in record_list:
            fh.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")
    return out_path


def load_manifest_jsonl(path: str | Path) -> list[ManifestRecord]:
    """Load and validate manifest records from a UTF-8 JSONL file."""
    in_path = Path(path)
    records: list[ManifestRecord] = []
    with in_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            records.append(ManifestRecord(**json.loads(line)))
    validate_manifest(records)
    return records


def summarize_manifest(records: Iterable[ManifestRecord]) -> dict[str, dict[str, int]]:
    """Summarize valid, excluded, and total record counts per language."""
    summary: dict[str, dict[str, int]] = {}
    for record in records:
        lang_stats = summary.setdefault(record.language, {"valid": 0, "excluded": 0, "total": 0})
        lang_stats[record.status] += 1
        lang_stats["total"] += 1
    return summary
