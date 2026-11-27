"""Google FLEURS dataset adapter and deterministic pilot manifest builder."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Mapping

from src.audio.preprocess import AudioValidationError, preprocess_waveform, save_wav_file
from src.data.manifest import ManifestRecord, save_manifest_jsonl, summarize_manifest


def load_fleurs_split(language: str, split: str = "test") -> Any:
    """Load a Google FLEURS language split via Hugging Face datasets."""
    from datasets import load_dataset  # Lazy import so offline unit tests need no HF install

    try:
        return load_dataset("google/fleurs", language, split=split)
    except RuntimeError:
        return load_dataset(
            "google/fleurs",
            language,
            split=split,
            revision="refs/convert/parquet",
        )


def build_fleurs_manifest_from_rows(
    language_rows: Mapping[str, Iterable[Mapping[str, Any]]],
    output_audio_dir: str | Path,
    split: str = "test",
    target_sample_rate: int = 16000,
    min_duration_s: float = 0.2,
    max_duration_s: float = 30.0,
    max_valid_per_language: int | None = None,
) -> list[ManifestRecord]:
    """Validate, canonicalize, and index FLEURS rows into ManifestRecord objects.

    Invalid samples are never silently omitted; they are recorded with
    ``status='excluded'`` and a descriptive ``exclusion_reason``.
    """
    audio_root = Path(output_audio_dir)
    records: list[ManifestRecord] = []

    for language, rows in language_rows.items():
        valid_count = 0
        for idx, row in enumerate(rows):
            if max_valid_per_language is not None and valid_count >= max_valid_per_language:
                break

            sample_id = f"fleurs_{language}_{split}_{idx:05d}"
            source_id = str(row.get("id", idx))
            raw_text = str(row.get("raw_transcription") or "")
            norm_text = str(row.get("transcription") or "")

            if not raw_text.strip() and not norm_text.strip():
                records.append(
                    ManifestRecord(
                        sample_id=sample_id,
                        dataset="google/fleurs",
                        language=language,
                        split=split,
                        source_id=source_id,
                        audio_path=None,
                        sample_rate=None,
                        duration_s=None,
                        raw_transcription=raw_text,
                        transcription=norm_text,
                        status="excluded",
                        exclusion_reason="empty_reference_transcript",
                    )
                )
                continue

            try:
                audio_obj = row["audio"]
                canonical_wav, sr = preprocess_waveform(
                    audio_obj["array"],
                    orig_sr=int(audio_obj["sampling_rate"]),
                    target_sr=target_sample_rate,
                    min_duration_s=min_duration_s,
                    max_duration_s=max_duration_s,
                )
            except (KeyError, TypeError, AudioValidationError) as exc:
                records.append(
                    ManifestRecord(
                        sample_id=sample_id,
                        dataset="google/fleurs",
                        language=language,
                        split=split,
                        source_id=source_id,
                        audio_path=None,
                        sample_rate=None,
                        duration_s=None,
                        raw_transcription=raw_text,
                        transcription=norm_text,
                        status="excluded",
                        exclusion_reason=str(exc),
                    )
                )
                continue

            wav_path = save_wav_file(audio_root / language / f"{sample_id}.wav", canonical_wav, sr)
            duration_s = round(len(canonical_wav) / float(sr), 4)
            records.append(
                ManifestRecord(
                    sample_id=sample_id,
                    dataset="google/fleurs",
                    language=language,
                    split=split,
                    source_id=source_id,
                    audio_path=wav_path.as_posix(),
                    sample_rate=sr,
                    duration_s=duration_s,
                    raw_transcription=raw_text,
                    transcription=norm_text,
                    status="valid",
                    exclusion_reason=None,
                )
            )
            valid_count += 1

    return records


def prepare_fleurs_pilot(
    languages: Iterable[str],
    manifest_path: str | Path,
    output_audio_dir: str | Path,
    split: str = "test",
    target_sample_rate: int = 16000,
    min_duration_s: float = 0.2,
    max_duration_s: float = 30.0,
    max_valid_per_language: int | None = 20,
) -> tuple[list[ManifestRecord], dict[str, dict[str, int]]]:
    """Load FLEURS splits, export canonical WAVs, save manifest, and return summary."""
    language_rows = {lang: load_fleurs_split(lang, split=split) for lang in languages}
    records = build_fleurs_manifest_from_rows(
        language_rows=language_rows,
        output_audio_dir=output_audio_dir,
        split=split,
        target_sample_rate=target_sample_rate,
        min_duration_s=min_duration_s,
        max_duration_s=max_duration_s,
        max_valid_per_language=max_valid_per_language,
    )
    save_manifest_jsonl(records, manifest_path)
    return records, summarize_manifest(records)
