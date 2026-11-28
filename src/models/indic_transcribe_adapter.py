"""Bodhan AI / AI4Bharat Indic-Transcribe model adapter."""

from __future__ import annotations

import os
import sys
import tempfile
import time
from typing import Any

import numpy as np

from src.audio.preprocess import save_wav_file
from src.models.base import ASRModelAdapter, ModelRuntimeInfo, TranscriptionOutput

INDIC_TRANSCRIBE_LANGUAGE_MAP: dict[str, str] = {
    "en_us": "en",
    "hi_in": "hi",
    "ta_in": "ta",
}


class IndicTranscribeAdapter(ASRModelAdapter):
    """Adapter for bodhan-ai/indic-transcribe-core via its HF custom wrapper."""

    supported_languages = frozenset(INDIC_TRANSCRIBE_LANGUAGE_MAP.keys())

    def __init__(
        self,
        model_id: str = "bodhan-ai/indic-transcribe-core",
        revision: str | None = None,
        token: str | None = None,
    ) -> None:
        self.model_id = model_id
        self.revision = revision
        self._token = token
        self._device = "unknown"
        self._precision = "fp32"
        self._model: Any = None
        self._torch: Any = None

    def load(self) -> ModelRuntimeInfo:
        import torch
        from huggingface_hub import snapshot_download

        self._torch = torch
        self._device = "cuda" if torch.cuda.is_available() else "cpu"

        t0 = time.perf_counter()
        model_dir = snapshot_download(self.model_id, revision=self.revision, token=self._token)
        if model_dir not in sys.path:
            sys.path.insert(0, model_dir)
        from indic_transcribe import IndicTranscribe  # type: ignore[import-not-found]

        self._model = IndicTranscribe.from_pretrained(model_dir)
        load_time_s = time.perf_counter() - t0

        return ModelRuntimeInfo(
            model_id=self.model_id,
            revision=self.revision,
            framework="indic_transcribe",
            precision=self._precision,
            device=self._device,
            load_time_s=load_time_s,
        )

    def unload(self) -> None:
        self._model = None
        if self._torch is not None and self._torch.cuda.is_available():
            self._torch.cuda.empty_cache()

    def transcribe(self, audio: np.ndarray, sample_rate: int, language: str) -> TranscriptionOutput:
        if self._model is None:
            raise RuntimeError("IndicTranscribeAdapter must be loaded before calling transcribe().")
        if language not in INDIC_TRANSCRIBE_LANGUAGE_MAP:
            raise ValueError(f"Unsupported language '{language}' for {self.model_id}.")
        if sample_rate != 16000:
            raise ValueError(f"Indic-Transcribe expects 16000 Hz audio, got {sample_rate} Hz.")

        lang_code = INDIC_TRANSCRIBE_LANGUAGE_MAP[language]
        tmp_fd, tmp_path = tempfile.mkstemp(suffix=".wav")
        os.close(tmp_fd)
        try:
            save_wav_file(tmp_path, audio, sample_rate)
            if self._torch is not None and self._torch.cuda.is_available():
                self._torch.cuda.synchronize()
            t0 = time.perf_counter()
            raw_out = self._model(tmp_path, lang=lang_code)
            if self._torch is not None and self._torch.cuda.is_available():
                self._torch.cuda.synchronize()
            inference_time_s = time.perf_counter() - t0
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

        text = str(raw_out).strip()
        return TranscriptionOutput(
            text=text,
            inference_time_s=inference_time_s,
            decoding_settings={"lang": lang_code},
        )
