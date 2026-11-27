"""Offline unit tests for the Google FLEURS dataset adapter."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.data.fleurs_adapter import build_fleurs_manifest_from_rows
from src.data.manifest import save_manifest_jsonl, summarize_manifest


def _sine(sr: int = 16000, duration_s: float = 1.0) -> np.ndarray:
    t = np.linspace(0.0, duration_s, int(sr * duration_s), endpoint=False, dtype=np.float32)
    return (0.25 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)


def test_build_fleurs_manifest_handles_valid_and_excluded_samples(tmp_path: Path) -> None:
    fake_rows = {
        "hi_in": [
            {
                "id": 10,
                "audio": {"array": _sine(sr=48000, duration_s=1.0), "sampling_rate": 48000},
                "raw_transcription": "नमस्ते दुनिया।",
                "transcription": "नमस्ते दुनिया",
            },
            {
                "id": 11,
                "audio": {"array": np.zeros(16000, dtype=np.float32), "sampling_rate": 16000},
                "raw_transcription": "मौन ऑडियो",
                "transcription": "मौन ऑडियो",
            },
            {
                "id": 12,
                "audio": {"array": _sine(sr=16000, duration_s=1.2), "sampling_rate": 16000},
                "raw_transcription": "   ",
                "transcription": "",
            },
            {
                "id": 13,
                "audio": {"array": _sine(sr=16000, duration_s=0.8), "sampling_rate": 16000},
                "raw_transcription": "दूसरा वैध वाक्य।",
                "transcription": "दूसरा वैध वाक्य",
            },
        ]
    }

    records = build_fleurs_manifest_from_rows(
        language_rows=fake_rows,
        output_audio_dir=tmp_path / "audio",
        max_valid_per_language=2,
    )

    assert len(records) == 4
    assert records[0].status == "valid"
    assert records[0].sample_rate == 16000
    assert Path(records[0].audio_path).exists()

    assert records[1].status == "excluded"
    assert records[1].exclusion_reason == "silent_audio"

    assert records[2].status == "excluded"
    assert records[2].exclusion_reason == "empty_reference_transcript"

    assert records[3].status == "valid"

    manifest_file = tmp_path / "manifest.jsonl"
    save_manifest_jsonl(records, manifest_file)
    assert manifest_file.exists()
    assert summarize_manifest(records) == {"hi_in": {"valid": 2, "excluded": 2, "total": 4}}
