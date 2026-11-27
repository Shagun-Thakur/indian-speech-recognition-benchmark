"""Deterministic controlled additive noise mixing and achieved-SNR verification."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass

import numpy as np

from src.audio.preprocess import AudioValidationError


@dataclass(frozen=True)
class NoiseMixResult:
    """Output and metadata from mixing clean speech with controlled noise."""

    mixed_audio: np.ndarray
    target_snr_db: float
    achieved_snr_db: float
    seed: int
    noise_type: str
    clipping_prevented: bool
    scale_factor: float


def derive_seed(base_seed: int, sample_id: str, snr_db: float) -> int:
    """Derive a deterministic 64-bit integer seed from experiment and sample keys."""
    payload = f"{base_seed}:{sample_id}:{snr_db:.4f}".encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], byteorder="big", signed=False)


def compute_power(signal: np.ndarray) -> float:
    """Compute mean-square signal power in float64 precision."""
    arr = np.asarray(signal, dtype=np.float64)
    if arr.size == 0:
        raise AudioValidationError("Cannot compute power of an empty signal.")
    return float(np.mean(arr ** 2))


def measure_snr_db(speech: np.ndarray, noise: np.ndarray) -> float:
    """Measure SNR in dB from paired speech and noise signals."""
    p_speech = compute_power(speech)
    p_noise = compute_power(noise)
    if p_speech <= 0.0 or p_noise <= 0.0:
        raise AudioValidationError("Speech and noise power must both be positive to measure SNR.")
    return 10.0 * math.log10(p_speech / p_noise)


def mix_at_snr(
    clean_speech: np.ndarray,
    snr_db: float,
    base_seed: int,
    sample_id: str,
    noise_type: str = "gaussian_white",
) -> NoiseMixResult:
    """Mix clean 1D speech with deterministic additive noise at a target SNR (dB).

    If mixing causes peaks above 1.0, both speech and noise are scaled down
    together so clipping is avoided without changing the achieved SNR.
    """
    if noise_type != "gaussian_white":
        raise ValueError(f"Unsupported noise_type '{noise_type}'; only 'gaussian_white' is implemented.")

    speech = np.asarray(clean_speech, dtype=np.float64)
    if speech.ndim != 1 or speech.size == 0:
        raise AudioValidationError("clean_speech must be a non-empty 1D array.")
    if not np.all(np.isfinite(speech)):
        raise AudioValidationError("clean_speech contains non-finite values.")

    p_speech = compute_power(speech)
    if p_speech < 1e-14:
        raise AudioValidationError("clean_speech is silent; cannot mix at target SNR.")

    seed = derive_seed(base_seed=base_seed, sample_id=sample_id, snr_db=snr_db)
    rng = np.random.default_rng(seed)
    raw_noise = rng.standard_normal(speech.shape[0])
    p_noise = compute_power(raw_noise)

    # Solve P_speech / (alpha^2 * P_noise) = 10^(snr_db / 10)
    alpha = math.sqrt(p_speech / (p_noise * (10.0 ** (snr_db / 10.0))))
    scaled_noise = alpha * raw_noise
    mixed = speech + scaled_noise

    max_abs = float(np.max(np.abs(mixed)))
    clipping_prevented = max_abs > 1.0
    scale_factor = (0.999 / max_abs) if clipping_prevented else 1.0

    if clipping_prevented:
        mixed = mixed * scale_factor
        speech_ref = speech * scale_factor
        noise_ref = scaled_noise * scale_factor
    else:
        speech_ref = speech
        noise_ref = scaled_noise

    achieved_snr_db = measure_snr_db(speech_ref, noise_ref)

    return NoiseMixResult(
        mixed_audio=mixed.astype(np.float32),
        target_snr_db=float(snr_db),
        achieved_snr_db=float(achieved_snr_db),
        seed=seed,
        noise_type=noise_type,
        clipping_prevented=clipping_prevented,
        scale_factor=float(scale_factor),
    )
