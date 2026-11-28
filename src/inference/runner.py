"""Sequential ASR experiment runner with deterministic noise and checkpoint/resume."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any, Iterable

from src.audio.noise import mix_at_snr
from src.audio.preprocess import load_audio_file
from src.data.manifest import ManifestRecord
from src.models.base import ASRModelAdapter
from src.storage.predictions import (
    PredictionRecord,
    append_prediction_jsonl,
    get_completed_keys,
    save_run_metadata,
)


def build_conditions(snr_levels_db: Iterable[float]) -> list[tuple[str, float | None]]:
    """Build ordered evaluation conditions starting with 'clean'."""
    conditions: list[tuple[str, float | None]] = [("clean", None)]
    for snr in snr_levels_db:
        label = f"snr_{int(snr)}" if float(snr).is_integer() else f"snr_{snr}"
        conditions.append((label, float(snr)))
    return conditions


def compute_rtf(inference_time_s: float, audio_duration_s: float) -> float:
    """Compute Real-Time Factor (inference_time_s / audio_duration_s)."""
    if audio_duration_s <= 0.0:
        raise ValueError(f"audio_duration_s must be positive, got {audio_duration_s}.")
    if inference_time_s < 0.0:
        raise ValueError(f"inference_time_s must be non-negative, got {inference_time_s}.")
    return float(inference_time_s) / float(audio_duration_s)


def _clear_cuda_cache_if_available() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def run_inference_experiment(
    manifest_records: Iterable[ManifestRecord],
    adapters: Iterable[ASRModelAdapter],
    predictions_path: str | Path,
    metadata_path: str | Path,
    snr_levels_db: Iterable[float] = (20.0, 10.0, 5.0),
    base_seed: int = 42,
    noise_type: str = "gaussian_white",
) -> dict[str, int]:
    """Run all adapters sequentially across valid manifest samples and SNR conditions.

    Saves each prediction immediately to ``predictions_path`` and skips any
    ``(model_id, sample_id, condition)`` already present on disk.
    """
    valid_records = [rec for rec in manifest_records if rec.status == "valid"]
    conditions = build_conditions(snr_levels_db)
    completed = get_completed_keys(predictions_path)

    counts = {"ok": 0, "unsupported": 0, "failed": 0, "skipped_resumed": 0}
    run_metadata: dict[str, Any] = {
        "base_seed": base_seed,
        "noise_type": noise_type,
        "conditions": [name for name, _ in conditions],
        "valid_sample_count": len(valid_records),
        "models": {},
    }

    for adapter in adapters:
        pending_for_model = any(
            (adapter.model_id, rec.sample_id, cond_name) not in completed
            for rec in valid_records
            for cond_name, _ in conditions
        )
        if not pending_for_model:
            counts["skipped_resumed"] += len(valid_records) * len(conditions)
            continue

        runtime_info = adapter.load()
        run_metadata["models"][adapter.model_id] = asdict(runtime_info)

        try:
            for rec in valid_records:
                if rec.audio_path is None or rec.duration_s is None:
                    continue

                # Check if all conditions for this sample are already completed
                if all((adapter.model_id, rec.sample_id, c_name) in completed for c_name, _ in conditions):
                    counts["skipped_resumed"] += len(conditions)
                    continue

                clean_audio: Any = None
                sample_sr: int | None = None
                audio_load_error: str | None = None

                for cond_name, target_snr in conditions:
                    key = (adapter.model_id, rec.sample_id, cond_name)
                    if key in completed:
                        counts["skipped_resumed"] += 1
                        continue

                    if not adapter.supports_language(rec.language):
                        pred = PredictionRecord(
                            model_id=adapter.model_id,
                            sample_id=rec.sample_id,
                            language=rec.language,
                            condition=cond_name,
                            target_snr_db=target_snr,
                            achieved_snr_db=None,
                            audio_duration_s=rec.duration_s,
                            raw_prediction="",
                            status="unsupported",
                            error_message=f"Language '{rec.language}' not supported by '{adapter.model_id}'.",
                            precision=runtime_info.precision,
                            device=runtime_info.device,
                        )
                        append_prediction_jsonl(pred, predictions_path)
                        completed.add(key)
                        counts["unsupported"] += 1
                        continue

                    if clean_audio is None and audio_load_error is None:
                        try:
                            clean_audio, sample_sr = load_audio_file(rec.audio_path)
                        except Exception as exc:
                            audio_load_error = f"{type(exc).__name__}: {exc}"

                    if audio_load_error is not None or clean_audio is None or sample_sr is None:
                        pred = PredictionRecord(
                            model_id=adapter.model_id,
                            sample_id=rec.sample_id,
                            language=rec.language,
                            condition=cond_name,
                            target_snr_db=target_snr,
                            achieved_snr_db=None,
                            audio_duration_s=rec.duration_s,
                            raw_prediction="",
                            status="failed",
                            error_message=audio_load_error or "Audio load failed.",
                            precision=runtime_info.precision,
                            device=runtime_info.device,
                        )
                        append_prediction_jsonl(pred, predictions_path)
                        completed.add(key)
                        counts["failed"] += 1
                        continue

                    try:
                        if target_snr is None:
                            eval_audio = clean_audio
                            achieved_snr: float | None = None
                        else:
                            mix_res = mix_at_snr(
                                clean_speech=clean_audio,
                                snr_db=target_snr,
                                base_seed=base_seed,
                                sample_id=rec.sample_id,
                                noise_type=noise_type,
                            )
                            eval_audio = mix_res.mixed_audio
                            achieved_snr = mix_res.achieved_snr_db

                        out = adapter.transcribe(eval_audio, sample_rate=sample_sr, language=rec.language)
                        rtf = compute_rtf(out.inference_time_s, rec.duration_s)
                        pred = PredictionRecord(
                            model_id=adapter.model_id,
                            sample_id=rec.sample_id,
                            language=rec.language,
                            condition=cond_name,
                            target_snr_db=target_snr,
                            achieved_snr_db=achieved_snr,
                            audio_duration_s=rec.duration_s,
                            raw_prediction=out.text,
                            status="ok",
                            inference_time_s=out.inference_time_s,
                            rtf=rtf,
                            precision=runtime_info.precision,
                            device=runtime_info.device,
                            decoding_settings=out.decoding_settings,
                        )
                        counts["ok"] += 1
                    except Exception as exc:
                        _clear_cuda_cache_if_available()
                        pred = PredictionRecord(
                            model_id=adapter.model_id,
                            sample_id=rec.sample_id,
                            language=rec.language,
                            condition=cond_name,
                            target_snr_db=target_snr,
                            achieved_snr_db=None,
                            audio_duration_s=rec.duration_s,
                            raw_prediction="",
                            status="failed",
                            error_message=f"{type(exc).__name__}: {exc}",
                            precision=runtime_info.precision,
                            device=runtime_info.device,
                        )
                        counts["failed"] += 1

                    append_prediction_jsonl(pred, predictions_path)
                    completed.add(key)
        finally:
            adapter.unload()

    save_run_metadata(run_metadata, metadata_path)
    return counts
