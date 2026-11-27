"""Unit tests for audio loading, validation, channel conversion, and resampling."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.audio.preprocess import (
    AudioValidationError,
    load_audio_file,
    preprocess_waveform,
    resample_waveform,
    save_wav_file,
    to_mono,
    validate_waveform,
)


def _sine_wave(freq_hz: float = 440.0, sr: int = 16000, duration_s: float = 1.0, amp: float = 0.5) -> np.ndarray:
    t = np.linspace(0.0, duration_s, int(sr * duration_s), endpoint=False, dtype=np.float32)
    return (amp * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)


def test_stereo_to_mono_averages_channels() -> None:
    left = np.ones(100, dtype=np.float32) * 0.2
    right = np.ones(100, dtype=np.float32) * 0.6
    stereo = np.stack([left, right], axis=1)  # (100, 2)
    mono = to_mono(stereo)
    assert mono.shape == (100,)
    assert np.allclose(mono, 0.4, atol=1e-6)


def test_resample_48k_to_16k_preserves_duration() -> None:
    wav_48k = _sine_wave(sr=48000, duration_s=1.5)
    wav_16k = resample_waveform(wav_48k, orig_sr=48000, target_sr=16000)
    assert wav_16k.dtype == np.float32
    assert len(wav_16k) == 24000


def test_preprocess_rejects_silent_nan_and_short_audio() -> None:
    with pytest.raises(AudioValidationError, match="silent_audio"):
        validate_waveform(np.zeros(16000, dtype=np.float32), sample_rate=16000)

    bad_nan = _sine_wave()
    bad_nan[10] = np.nan
    with pytest.raises(AudioValidationError, match="non_finite_values"):
        validate_waveform(bad_nan, sample_rate=16000)

    short = _sine_wave(duration_s=0.05)
    with pytest.raises(AudioValidationError, match="duration_below_minimum"):
        preprocess_waveform(short, orig_sr=16000, min_duration_s=0.2)


def test_save_and_load_wav_roundtrip(tmp_path: Path) -> None:
    wav = _sine_wave(sr=16000, duration_s=0.5, amp=0.4)
    wav_path = tmp_path / "sample.wav"
    save_wav_file(wav_path, wav, sample_rate=16000)

    loaded, sr = load_audio_file(wav_path)
    assert sr == 16000
    assert loaded.shape == wav.shape
    assert np.allclose(loaded, wav, atol=1e-3)


def test_load_missing_file_raises_validation_error(tmp_path: Path) -> None:
    with pytest.raises(AudioValidationError, match="missing_file"):
        load_audio_file(tmp_path / "does_not_exist.wav")
