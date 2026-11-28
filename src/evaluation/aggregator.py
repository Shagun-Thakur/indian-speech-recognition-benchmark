"""Aggregate sample-level ASR evaluations by model, language, and condition."""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

from src.data.manifest import ManifestRecord
from src.evaluation.metrics import compute_cer, compute_wer
from src.storage.predictions import PredictionRecord


@dataclass(frozen=True)
class SampleEvaluation:
    """Evaluated prediction joined with its manifest reference and edit counts."""

    model_id: str
    sample_id: str
    language: str
    condition: str
    target_snr_db: float | None
    achieved_snr_db: float | None
    status: str
    error_message: str | None
    raw_reference: str
    raw_prediction: str
    norm_reference: str
    norm_prediction: str
    wer: float | None
    cer: float | None
    word_subs: int
    word_dels: int
    word_ins: int
    ref_words: int
    char_subs: int
    char_dels: int
    char_ins: int
    ref_chars: int
    inference_time_s: float | None
    rtf: float | None


@dataclass(frozen=True)
class AggregateMetricRow:
    """Aggregated benchmark metrics for a (model_id, language, condition) slice."""

    model_id: str
    language: str
    condition: str
    n_total: int
    n_ok: int
    n_scored_wer: int
    n_unsupported: int
    n_failed: int
    corpus_wer: float | None
    corpus_cer: float | None
    mean_sample_wer: float | None
    mean_rtf: float | None
    mean_achieved_snr_db: float | None


def evaluate_predictions(
    manifest_records: Iterable[ManifestRecord],
    prediction_records: Iterable[PredictionRecord],
    use_raw_reference: bool = True,
) -> tuple[list[SampleEvaluation], list[AggregateMetricRow]]:
    """Compute sample-level WER/CER and group aggregates without silent omissions."""
    manifest_by_id = {rec.sample_id: rec for rec in manifest_records}
    sample_evals: list[SampleEvaluation] = []

    for pred in prediction_records:
        ref_rec = manifest_by_id.get(pred.sample_id)
        if ref_rec is None:
            raise KeyError(f"Prediction references unknown sample_id '{pred.sample_id}'.")

        raw_ref = (
            ref_rec.raw_transcription
            if (use_raw_reference and ref_rec.raw_transcription.strip())
            else ref_rec.transcription
        )

        if pred.status != "ok":
            sample_evals.append(
                SampleEvaluation(
                    model_id=pred.model_id,
                    sample_id=pred.sample_id,
                    language=pred.language,
                    condition=pred.condition,
                    target_snr_db=pred.target_snr_db,
                    achieved_snr_db=pred.achieved_snr_db,
                    status=pred.status,
                    error_message=pred.error_message,
                    raw_reference=raw_ref,
                    raw_prediction=pred.raw_prediction,
                    norm_reference="",
                    norm_prediction="",
                    wer=None,
                    cer=None,
                    word_subs=0,
                    word_dels=0,
                    word_ins=0,
                    ref_words=0,
                    char_subs=0,
                    char_dels=0,
                    char_ins=0,
                    ref_chars=0,
                    inference_time_s=pred.inference_time_s,
                    rtf=pred.rtf,
                )
            )
            continue

        norm_ref, norm_hyp, wer_res = compute_wer(raw_ref, pred.raw_prediction, pred.language)
        _, _, cer_res = compute_cer(raw_ref, pred.raw_prediction, pred.language)

        sample_evals.append(
            SampleEvaluation(
                model_id=pred.model_id,
                sample_id=pred.sample_id,
                language=pred.language,
                condition=pred.condition,
                target_snr_db=pred.target_snr_db,
                achieved_snr_db=pred.achieved_snr_db,
                status=pred.status,
                error_message=pred.error_message,
                raw_reference=raw_ref,
                raw_prediction=pred.raw_prediction,
                norm_reference=norm_ref,
                norm_prediction=norm_hyp,
                wer=wer_res.error_rate,
                cer=cer_res.error_rate,
                word_subs=wer_res.substitutions,
                word_dels=wer_res.deletions,
                word_ins=wer_res.insertions,
                ref_words=wer_res.ref_length,
                char_subs=cer_res.substitutions,
                char_dels=cer_res.deletions,
                char_ins=cer_res.insertions,
                ref_chars=cer_res.ref_length,
                inference_time_s=pred.inference_time_s,
                rtf=pred.rtf,
            )
        )

    grouped: dict[tuple[str, str, str], list[SampleEvaluation]] = {}
    for item in sample_evals:
        grouped.setdefault((item.model_id, item.language, item.condition), []).append(item)

    aggregates: list[AggregateMetricRow] = []
    for (model_id, language, condition), items in sorted(grouped.items()):
        ok_items = [x for x in items if x.status == "ok"]
        wer_scored = [x for x in ok_items if x.wer is not None and x.ref_words > 0]
        cer_scored = [x for x in ok_items if x.cer is not None and x.ref_chars > 0]

        total_word_edits = sum(x.word_subs + x.word_dels + x.word_ins for x in wer_scored)
        total_ref_words = sum(x.ref_words for x in wer_scored)
        corpus_wer = (total_word_edits / float(total_ref_words)) if total_ref_words > 0 else None

        total_char_edits = sum(x.char_subs + x.char_dels + x.char_ins for x in cer_scored)
        total_ref_chars = sum(x.ref_chars for x in cer_scored)
        corpus_cer = (total_char_edits / float(total_ref_chars)) if total_ref_chars > 0 else None

        mean_sample_wer = (
            sum(x.wer for x in wer_scored if x.wer is not None) / len(wer_scored)
            if wer_scored
            else None
        )

        rtf_vals = [x.rtf for x in ok_items if x.rtf is not None]
        mean_rtf = (sum(rtf_vals) / len(rtf_vals)) if rtf_vals else None

        snr_vals = [x.achieved_snr_db for x in ok_items if x.achieved_snr_db is not None]
        mean_snr = (sum(snr_vals) / len(snr_vals)) if snr_vals else None

        aggregates.append(
            AggregateMetricRow(
                model_id=model_id,
                language=language,
                condition=condition,
                n_total=len(items),
                n_ok=len(ok_items),
                n_scored_wer=len(wer_scored),
                n_unsupported=sum(1 for x in items if x.status == "unsupported"),
                n_failed=sum(1 for x in items if x.status == "failed"),
                corpus_wer=corpus_wer,
                corpus_cer=corpus_cer,
                mean_sample_wer=mean_sample_wer,
                mean_rtf=mean_rtf,
                mean_achieved_snr_db=mean_snr,
            )
        )

    return sample_evals, aggregates


def save_evaluation_outputs(
    sample_evals: Iterable[SampleEvaluation],
    aggregates: Iterable[AggregateMetricRow],
    output_dir: str | Path,
) -> tuple[Path, Path, Path]:
    """Persist sample-level evaluations (JSONL) and aggregate tables (CSV + JSON)."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    samples_path = out_dir / "sample_evaluations.jsonl"
    with samples_path.open("w", encoding="utf-8") as fh:
        for item in sample_evals:
            fh.write(json.dumps(asdict(item), ensure_ascii=False) + "\n")

    agg_list = [asdict(row) for row in aggregates]
    agg_json_path = out_dir / "aggregate_metrics.json"
    with agg_json_path.open("w", encoding="utf-8") as fh:
        json.dump(agg_list, fh, indent=2, ensure_ascii=False)

    agg_csv_path = out_dir / "aggregate_metrics.csv"
    fieldnames = list(AggregateMetricRow.__dataclass_fields__.keys())
    with agg_csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(agg_list)

    return samples_path, agg_csv_path, agg_json_path
