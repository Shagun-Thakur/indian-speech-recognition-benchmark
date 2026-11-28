"""Unit tests for text normalisation, WER/CER metrics, and benchmark aggregation."""

from __future__ import annotations

import unicodedata
from pathlib import Path

import pytest

from src.data.manifest import ManifestRecord
from src.evaluation.aggregator import evaluate_predictions, save_evaluation_outputs
from src.evaluation.metrics import compute_cer, compute_wer
from src.evaluation.normalizer import normalize_text
from src.storage.predictions import PredictionRecord


def test_normalizer_preserves_indic_matras_and_strips_punctuation() -> None:
    hi = "नमस्ते, दुनिया। कैसे हैं?"
    assert normalize_text(hi, "hi_in") == "नमस्ते दुनिया कैसे हैं"

    ta = "இது வேதியியல் pH! நீங்கள்..."
    assert normalize_text(ta, "ta_in") == "இது வேதியியல் pH நீங்கள்"

    en = "Styles in the West, lag behind!"
    assert normalize_text(en, "en_us") == "styles in the west lag behind"


def test_normalizer_applies_unicode_nfc() -> None:
    nfd = unicodedata.normalize("NFD", "नमस्ते")
    nfc = unicodedata.normalize("NFC", "नमस्ते")
    assert normalize_text(nfd, "hi_in") == normalize_text(nfc, "hi_in")


def test_wer_can_exceed_one_and_handles_empty_cases() -> None:
    _, _, res = compute_wer("Is he?", "who was she?", "en_us")
    assert res.ref_length == 2
    assert res.substitutions + res.deletions + res.insertions == 3
    assert res.error_rate == pytest.approx(1.5)

    _, _, empty_hyp = compute_wer("hello world", "", "en_us")
    assert empty_hyp.deletions == 2
    assert empty_hyp.error_rate == pytest.approx(1.0)

    _, _, empty_ref = compute_wer("...", "hello", "en_us")
    assert empty_ref.ref_length == 0
    assert empty_ref.error_rate is None


def test_cer_computes_character_edits() -> None:
    _, _, res = compute_cer("cat", "cut", "en_us")
    assert res.substitutions == 1
    assert res.error_rate == pytest.approx(1 / 3)


def test_aggregator_computes_corpus_wer_and_tracks_unsupported_failed(tmp_path: Path) -> None:
    manifest = [
        ManifestRecord(
            sample_id="s1",
            dataset="google/fleurs",
            language="hi_in",
            split="test",
            source_id="1",
            audio_path="a.wav",
            sample_rate=16000,
            duration_s=2.0,
            raw_transcription="एक दो तीन चार पांच छह सात आठ नौ दस",
            transcription="एक दो तीन चार पांच छह सात आठ नौ दस",
        ),
        ManifestRecord(
            sample_id="s2",
            dataset="google/fleurs",
            language="hi_in",
            split="test",
            source_id="2",
            audio_path="b.wav",
            sample_rate=16000,
            duration_s=1.0,
            raw_transcription="अ ब",
            transcription="अ ब",
        ),
        ManifestRecord(
            sample_id="s3",
            dataset="google/fleurs",
            language="ta_in",
            split="test",
            source_id="3",
            audio_path="c.wav",
            sample_rate=16000,
            duration_s=1.5,
            raw_transcription="தமிழ்",
            transcription="தமிழ்",
        ),
    ]

    preds = [
        PredictionRecord(
            model_id="m1",
            sample_id="s1",
            language="hi_in",
            condition="clean",
            target_snr_db=None,
            achieved_snr_db=None,
            audio_duration_s=2.0,
            raw_prediction="एक दो तीन चार पांच छह सात आठ नौ गलत",  # 1/10 = 10%
            status="ok",
            inference_time_s=0.4,
            rtf=0.2,
        ),
        PredictionRecord(
            model_id="m1",
            sample_id="s2",
            language="hi_in",
            condition="clean",
            target_snr_db=None,
            achieved_snr_db=None,
            audio_duration_s=1.0,
            raw_prediction="गलत गलत",  # 2/2 = 100%
            status="ok",
            inference_time_s=0.4,
            rtf=0.4,
        ),
        PredictionRecord(
            model_id="m1",
            sample_id="s3",
            language="ta_in",
            condition="clean",
            target_snr_db=None,
            achieved_snr_db=None,
            audio_duration_s=1.5,
            raw_prediction="",
            status="unsupported",
            error_message="unsupported",
        ),
    ]

    sample_evals, aggregates = evaluate_predictions(manifest, preds)
    assert len(sample_evals) == 3
    hi_agg = [a for a in aggregates if a.language == "hi_in"][0]
    assert hi_agg.n_total == 2
    assert hi_agg.n_ok == 2
    assert hi_agg.corpus_wer == pytest.approx(3 / 12)  # 0.25
    assert hi_agg.mean_sample_wer == pytest.approx(0.55)
    assert hi_agg.mean_rtf == pytest.approx(0.3)

    ta_agg = [a for a in aggregates if a.language == "ta_in"][0]
    assert ta_agg.n_unsupported == 1
    assert ta_agg.corpus_wer is None

    s_path, csv_path, json_path = save_evaluation_outputs(sample_evals, aggregates, tmp_path / "eval")
    assert s_path.exists() and csv_path.exists() and json_path.exists()
