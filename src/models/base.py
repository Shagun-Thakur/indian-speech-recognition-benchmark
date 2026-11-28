"""Common interface and data structures for ASR model adapters."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(frozen=True)
class TranscriptionOutput:
    """Single transcription result returned by an ASRModelAdapter."""

    text: str
    inference_time_s: float
    decoding_settings: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ModelRuntimeInfo:
    """Runtime environment and load metadata recorded when a model is loaded."""

    model_id: str
    revision: str | None
    framework: str
    precision: str
    device: str
    load_time_s: float


class ASRModelAdapter(ABC):
    """Minimal common interface implemented by every pretrained ASR model adapter."""

    model_id: str
    supported_languages: frozenset[str]

    def supports_language(self, language: str) -> bool:
        """Return True if this model supports the given dataset language code."""
        return language in self.supported_languages

    @abstractmethod
    def load(self) -> ModelRuntimeInfo:
        """Load model weights into memory and return runtime metadata."""

    @abstractmethod
    def unload(self) -> None:
        """Release model weights and GPU memory after inference completes."""

    @abstractmethod
    def transcribe(self, audio: np.ndarray, sample_rate: int, language: str) -> TranscriptionOutput:
        """Transcribe a 1D float32 mono waveform and return text + timing."""
