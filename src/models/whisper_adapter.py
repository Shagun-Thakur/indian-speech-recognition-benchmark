"""Hugging Face Whisper ASR model adapter."""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from src.models.base import ASRModelAdapter, ModelRuntimeInfo, TranscriptionOutput

WHISPER_LANGUAGE_MAP: dict[str, str] = {
    "en_us": "english",
    "hi_in": "hindi",
    "ta_in": "tamil",
}


class WhisperAdapter(ASRModelAdapter):
    """Adapter for OpenAI Whisper checkpoints via Hugging Face transformers."""

    supported_languages = frozenset(WHISPER_LANGUAGE_MAP.keys())

    def __init__(
        self,
        model_id: str = "openai/whisper-small",
        revision: str | None = None,
        num_beams: int = 1,
        device: str | None = None,
    ) -> None:
        self.model_id = model_id
        self.revision = revision
        self.num_beams = num_beams
        self._requested_device = device
        self._device = "cpu"
        self._precision = "fp32"
        self._processor: Any = None
        self._model: Any = None
        self._torch: Any = None

    def load(self) -> ModelRuntimeInfo:
        import torch
        from transformers import AutoProcessor, WhisperForConditionalGeneration

        self._torch = torch
        self._device = self._requested_device or ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.float16 if self._device == "cuda" else torch.float32
        self._precision = "fp16" if self._device == "cuda" else "fp32"

        t0 = time.perf_counter()
        self._processor = AutoProcessor.from_pretrained(self.model_id, revision=self.revision)
        self._model = (
            WhisperForConditionalGeneration.from_pretrained(
                self.model_id,
                revision=self.revision,
                torch_dtype=dtype,
            )
            .to(self._device)
            .eval()
        )
        load_time_s = time.perf_counter() - t0

        return ModelRuntimeInfo(
            model_id=self.model_id,
            revision=self.revision,
            framework="transformers",
            precision=self._precision,
            device=self._device,
            load_time_s=load_time_s,
        )

    def unload(self) -> None:
        self._model = None
        self._processor = None
        if self._torch is not None and self._torch.cuda.is_available():
            self._torch.cuda.empty_cache()

    def transcribe(self, audio: np.ndarray, sample_rate: int, language: str) -> TranscriptionOutput:
        if self._model is None or self._processor is None:
            raise RuntimeError("WhisperAdapter must be loaded before calling transcribe().")
        if language not in WHISPER_LANGUAGE_MAP:
            raise ValueError(f"Unsupported language '{language}' for {self.model_id}.")
        if sample_rate != 16000:
            raise ValueError(f"Whisper expects 16000 Hz audio, got {sample_rate} Hz.")

        torch = self._torch
        dtype = torch.float16 if self._device == "cuda" else torch.float32
        whisper_lang = WHISPER_LANGUAGE_MAP[language]

        inputs = self._processor(audio, sampling_rate=sample_rate, return_tensors="pt")
        input_features = inputs.input_features.to(self._device, dtype=dtype)

        if self._device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            predicted_ids = self._model.generate(
                input_features,
                language=whisper_lang,
                task="transcribe",
                num_beams=self.num_beams,
            )
        if self._device == "cuda":
            torch.cuda.synchronize()
        inference_time_s = time.perf_counter() - t0

        text = self._processor.batch_decode(predicted_ids, skip_special_tokens=True)[0].strip()
        return TranscriptionOutput(
            text=text,
            inference_time_s=inference_time_s,
            decoding_settings={"task": "transcribe", "num_beams": self.num_beams, "language": whisper_lang},
        )
