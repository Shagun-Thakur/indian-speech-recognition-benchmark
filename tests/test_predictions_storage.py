"""Unit tests for prediction JSONL persistence and checkpoint/resume keys."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.storage.predictions import (
    PredictionRecord,
    append_prediction_jsonl,
    get_completed_keys,
    load_predictions_jsonl,
    save_run_metadata,
)


def test_append_load_and_completed_keys_roundtrip(tmp_path: Path) -> None:
    pred_file = tmp_path / "predictions.jsonl"
    assert load_predictions_jsonl(pred_file) == []
    assert get_completed_keys(pred_file) == set()

    r1 = PredictionRecord(
        model_id="openai/whisper-small",
        sample_id="fleurs_hi_in_test_00000",
        language="hi_in",
        condition="clean",
        target_snr_db=None,
        achieved_snr_db=None,
        audio_duration_s=5.0,
        raw_prediction="नमस्ते",
        status="ok",
        inference_time_s=1.0,
        rtf=0.2,
        precision="fp16",
        device="cuda",
        decoding_settings={"num_beams": 1},
    )
    r2 = PredictionRecord(
        model_id="openai/whisper-small",
        sample_id="fleurs_hi_in_test_00001",
        language="hi_in",
        condition="snr_10",
        target_snr_db=10.0,
        achieved_snr_db=10.0,
        audio_duration_s=4.0,
        raw_prediction="",
        status="failed",
        error_message="RuntimeError: simulated OOM",
        precision="fp16",
        device="cuda",
    )

    append_prediction_jsonl(r1, pred_file)
    append_prediction_jsonl(r2, pred_file)

    loaded = load_predictions_jsonl(pred_file)
    assert loaded == [r1, r2]
    assert get_completed_keys(pred_file) == {
        ("openai/whisper-small", "fleurs_hi_in_test_00000", "clean"),
        ("openai/whisper-small", "fleurs_hi_in_test_00001", "snr_10"),
    }


def test_invalid_status_rejected(tmp_path: Path) -> None:
    bad = PredictionRecord(
        model_id="m",
        sample_id="s",
        language="en_us",
        condition="clean",
        target_snr_db=None,
        achieved_snr_db=None,
        audio_duration_s=1.0,
        raw_prediction="",
        status="unknown_status",
    )
    with pytest.raises(ValueError, match="Invalid prediction status"):
        append_prediction_jsonl(bad, tmp_path / "preds.jsonl")


def test_save_run_metadata(tmp_path: Path) -> None:
    meta_file = tmp_path / "run_metadata.json"
    save_run_metadata({"seed": 42, "gpu": "Tesla T4"}, meta_file)
    assert '"seed": 42' in meta_file.read_text(encoding="utf-8")
