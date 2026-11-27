"""Unit tests for deterministic additive noise mixing and achieved SNR."""

from __future__ import annotations

import numpy as np
import pytest

from src.audio.noise import mix_at_snr
from src.audio.preprocess import AudioValidationError


def _clean_speech_proxy(sr: int = 16000, duration_s: float = 2.0, amp: float = 0.2) -> np.ndarray:
    t = np.linspace(0.0, duration_s, int(sr * duration_s), endpoint=False, dtype=np.float32)
    return (amp * np.sin(2.0 * np.pi * 300.0 * t)).astype(np.float32)


@pytest.mark.parametrize("target_snr", [20.0, 10.0, 5.0])
def test_achieved_snr_matches_target_within_tolerance(target_snr: float) -> None:
    clean = _clean_speech_proxy(amp=0.15)
    result = mix_at_snr(clean, snr_db=target_snr, base_seed=42, sample_id="fleurs_hi_in_test_00001")
    assert result.mixed_audio.dtype == np.float32
    assert result.mixed_audio.shape == clean.shape
    assert abs(result.achieved_snr_db - target_snr) < 1e-6


def test_noise_mixing_is_deterministic_per_sample_and_snr() -> None:
    clean = _clean_speech_proxy()
    r1 = mix_at_snr(clean, snr_db=10.0, base_seed=42, sample_id="sample_a")
    r2 = mix_at_snr(clean, snr_db=10.0, base_seed=42, sample_id="sample_a")
    r3 = mix_at_snr(clean, snr_db=10.0, base_seed=42, sample_id="sample_b")

    assert np.array_equal(r1.mixed_audio, r2.mixed_audio)
    assert r1.seed == r2.seed
    assert not np.array_equal(r1.mixed_audio, r3.mixed_audio)


def test_clipping_prevention_preserves_snr_and_bounds_amplitude() -> None:
    loud_clean = _clean_speech_proxy(amp=0.95)
    result = mix_at_snr(loud_clean, snr_db=5.0, base_seed=42, sample_id="loud_sample")
    assert result.clipping_prevented is True
    assert result.scale_factor < 1.0
    assert float(np.max(np.abs(result.mixed_audio))) <= 1.0
    assert abs(result.achieved_snr_db - 5.0) < 1e-6


def test_silent_speech_rejected() -> None:
    with pytest.raises(AudioValidationError, match="silent"):
        mix_at_snr(np.zeros(16000, dtype=np.float32), snr_db=10.0, base_seed=42, sample_id="s0")
