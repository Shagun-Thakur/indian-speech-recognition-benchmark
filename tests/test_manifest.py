"""Unit tests for dataset manifest schema, validation, and serialization."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.data.manifest import (
    ManifestRecord,
    load_manifest_jsonl,
    save_manifest_jsonl,
    summarize_manifest,
    validate_manifest,
    validate_record,
)


def _make_valid_record(sample_id: str = "fleurs_hi_in_test_00001", language: str = "hi_in") -> ManifestRecord:
    return ManifestRecord(
        sample_id=sample_id,
        dataset="google/fleurs",
        language=language,
        split="test",
        source_id="101",
        audio_path="data/pilot/hi_in/00001.wav",
        sample_rate=16000,
        duration_s=4.5,
        raw_transcription="नमस्ते दुनिया।",
        transcription="नमस्ते दुनिया",
        status="valid",
        exclusion_reason=None,
    )


def test_valid_record_passes_validation() -> None:
    record = _make_valid_record()
    assert validate_record(record) == []


def test_excluded_record_requires_reason() -> None:
    bad_excluded = ManifestRecord(
        sample_id="fleurs_ta_in_test_00002",
        dataset="google/fleurs",
        language="ta_in",
        split="test",
        source_id="102",
        audio_path=None,
        sample_rate=None,
        duration_s=None,
        raw_transcription="",
        transcription="",
        status="excluded",
        exclusion_reason=None,
    )
    errors = validate_record(bad_excluded)
    assert any("exclusion_reason" in err for err in errors)


def test_duplicate_sample_id_rejected() -> None:
    r1 = _make_valid_record("dup_1")
    r2 = _make_valid_record("dup_1")
    with pytest.raises(ValueError, match="duplicate sample_id"):
        validate_manifest([r1, r2])


def test_missing_transcript_rejected_for_valid_record() -> None:
    bad = ManifestRecord(
        sample_id="fleurs_en_us_test_00003",
        dataset="google/fleurs",
        language="en_us",
        split="test",
        source_id="103",
        audio_path="data/pilot/en_us/00003.wav",
        sample_rate=16000,
        duration_s=2.0,
        raw_transcription="   ",
        transcription="",
        status="valid",
        exclusion_reason=None,
    )
    errors = validate_record(bad)
    assert any("reference transcript" in err for err in errors)


def test_save_load_and_summarize_roundtrip(tmp_path: Path) -> None:
    valid_hi = _make_valid_record("hi_1", "hi_in")
    excluded_ta = ManifestRecord(
        sample_id="ta_1",
        dataset="google/fleurs",
        language="ta_in",
        split="test",
        source_id="202",
        audio_path=None,
        sample_rate=None,
        duration_s=0.05,
        raw_transcription="",
        transcription="",
        status="excluded",
        exclusion_reason="duration_below_minimum",
    )
    out_file = tmp_path / "manifest.jsonl"
    save_manifest_jsonl([valid_hi, excluded_ta], out_file)

    loaded = load_manifest_jsonl(out_file)
    assert loaded == [valid_hi, excluded_ta]
    assert summarize_manifest(loaded) == {
        "hi_in": {"valid": 1, "excluded": 0, "total": 1},
        "ta_in": {"valid": 0, "excluded": 1, "total": 1},
    }
