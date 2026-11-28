"""Kaggle orchestration script for the real-data FLEURS pilot inference run.

Run inside a Kaggle Notebook (with GPU T4 x2 and HF_TOKEN secret enabled)
after cloning/uploading this repository.
"""

from __future__ import annotations

import os
from pathlib import Path

from src.data.fleurs_adapter import prepare_fleurs_pilot
from src.inference.runner import run_inference_experiment
from src.models.indic_transcribe_adapter import IndicTranscribeAdapter
from src.models.whisper_adapter import WhisperAdapter


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    data_dir = repo_root / "data" / "pilot"
    results_dir = repo_root / "results" / "raw"

    manifest_path = data_dir / "manifest.jsonl"
    predictions_path = results_dir / "pilot_predictions.jsonl"
    metadata_path = results_dir / "pilot_run_metadata.json"

    hf_token = os.environ.get("HF_TOKEN")
    if not hf_token:
        try:
            from kaggle_secrets import UserSecretsClient  # type: ignore[import-not-found]

            hf_token = UserSecretsClient().get_secret("hf_token")
        except Exception:
            hf_token = None

    records, manifest_summary = prepare_fleurs_pilot(
        languages=["en_us", "hi_in", "ta_in"],
        manifest_path=manifest_path,
        output_audio_dir=data_dir / "audio",
        split="test",
        target_sample_rate=16000,
        max_valid_per_language=20,
    )
    print("Pilot manifest summary:", manifest_summary)

    adapters = [
        WhisperAdapter(model_id="openai/whisper-small", num_beams=1),
        IndicTranscribeAdapter(model_id="bodhan-ai/indic-transcribe-core", token=hf_token),
    ]
    counts = run_inference_experiment(
        manifest_records=records,
        adapters=adapters,
        predictions_path=predictions_path,
        metadata_path=metadata_path,
        snr_levels_db=[20.0, 10.0, 5.0],
        base_seed=42,
    )
    print("Pilot inference summary:", counts)


if __name__ == "__main__":
    main()
