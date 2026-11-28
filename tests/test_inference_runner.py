"""Offline unit tests for the ASR inference runner, RTF, failures, and resume."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.audio.preprocess import save_wav_file
from src.data.manifest import ManifestRecord
from src.inference.runner import build_conditions, compute_rtf, run_inference_experiment
from src.models.base import ASRModelAdapter, ModelRuntimeInfo, TranscriptionOutput
from src.storage.predictions import load_predictions_jsonl


class FakeASRAdapter(ASRModelAdapter):
    """Deterministic in-memory mock adapter for offline contract and runner tests."""

    def __init__(
        self,
        model_id: str,
        supported_languages: frozenset[str],
        fail_on_sample_id: str | None = None,
    ) -> None:
        self.model_id = model_id
        self.supported_languages = supported_languages
        self.fail_on_sample_id = fail_on_sample_id
        self.load_calls = 0
        self.unload_calls = 0
        self.transcribe_calls = 0

    def load(self) -> ModelRuntimeInfo:
        self.load_calls += 1
        return ModelRuntimeInfo(
            model_id=self.model_id,
            revision="fake-rev",
            framework="mock",
            precision="fp32",
            device="cpu",
            load_time_s=0.01,
        )

    def unload(self) -> None:
        self.unload_calls += 1

    def transcribe(self, audio: np.ndarray, sample_rate: int, language: str) -> TranscriptionOutput:
        self.transcribe_calls += 1
        if self.fail_on_sample_id and self.transcribe_calls == 1 and self.fail_on_sample_id == "fail_first":
            raise RuntimeError("Simulated CUDA out of memory")
        return TranscriptionOutput(
            text=f"mock_{language}_{len(audio)}",
            inference_time_s=0.25,
            decoding_settings={"mock": True},
        )


def _make_sample(tmp_path: Path, sample_id: str, language: str) -> ManifestRecord:
    sr = 16000
    t = np.linspace(0.0, 1.0, sr, endpoint=False, dtype=np.float32)
    wav = (0.2 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    wav_path = save_wav_file(tmp_path / "audio" / f"{sample_id}.wav", wav, sr)
    return ManifestRecord(
        sample_id=sample_id,
        dataset="google/fleurs",
        language=language,
        split="test",
        source_id="1",
        audio_path=wav_path.as_posix(),
        sample_rate=sr,
        duration_s=1.0,
        raw_transcription="hello",
        transcription="hello",
        status="valid",
        exclusion_reason=None,
    )


def test_compute_rtf_and_conditions() -> None:
    assert compute_rtf(0.5, 2.0) == pytest.approx(0.25)
    assert build_conditions([20.0, 10.0]) == [("clean", None), ("snr_20", 20.0), ("snr_10", 10.0)]
    with pytest.raises(ValueError):
        compute_rtf(1.0, 0.0)


def test_runner_handles_ok_unsupported_failed_and_resume(tmp_path: Path) -> None:
    hi_rec = _make_sample(tmp_path, "s_hi", "hi_in")
    ta_rec = _make_sample(tmp_path, "s_ta", "ta_in")
    excluded_rec = ManifestRecord(
        sample_id="s_bad",
        dataset="google/fleurs",
        language="en_us",
        split="test",
        source_id="99",
        audio_path=None,
        sample_rate=None,
        duration_s=None,
        raw_transcription="",
        transcription="",
        status="excluded",
        exclusion_reason="silent_audio",
    )

    preds_path = tmp_path / "predictions.jsonl"
    meta_path = tmp_path / "run_metadata.json"

    # Model A supports hi_in only (ta_in -> unsupported), fails on first call, succeeds on second
    model_a = FakeASRAdapter("mock/model-a", frozenset({"hi_in"}), fail_on_sample_id="fail_first")
    counts = run_inference_experiment(
        manifest_records=[hi_rec, ta_rec, excluded_rec],
        adapters=[model_a],
        predictions_path=preds_path,
        metadata_path=meta_path,
        snr_levels_db=[20.0],
        base_seed=42,
    )

    assert counts == {"ok": 1, "unsupported": 2, "failed": 1, "skipped_resumed": 0}
    assert model_a.load_calls == 1
    assert model_a.unload_calls == 1
    assert meta_path.exists()

    saved = load_predictions_jsonl(preds_path)
    assert len(saved) == 4
    assert saved[0].status == "failed" and "Simulated CUDA out of memory" in (saved[0].error_message or "")
    assert saved[1].status == "ok" and saved[1].rtf == pytest.approx(0.25)
    assert saved[1].achieved_snr_db == pytest.approx(20.0, abs=1e-4)
    assert saved[2].status == "unsupported" and saved[3].status == "unsupported"

    # Re-running with the same predictions_path should resume and skip loading weights
    model_a_resume = FakeASRAdapter("mock/model-a", frozenset({"hi_in"}))
    resume_counts = run_inference_experiment(
        manifest_records=[hi_rec, ta_rec],
        adapters=[model_a_resume],
        predictions_path=preds_path,
        metadata_path=meta_path,
        snr_levels_db=[20.0],
        base_seed=42,
    )
    assert resume_counts["skipped_resumed"] == 4
    assert model_a_resume.load_calls == 0
