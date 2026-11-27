"""Audio I/O, validation, channel conversion, and resampling utilities."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

try:
    import soundfile as sf
except ImportError:  # pragma: no cover - optional locally, standard in cloud notebooks
    sf = None


class AudioValidationError(ValueError):
    """Raised when an audio signal or file fails integrity checks."""


def to_mono(waveform: np.ndarray, channels_first: bool = False) -> np.ndarray:
    """Convert a 1D or 2D audio array to 1D mono float32."""
    arr = np.asarray(waveform, dtype=np.float32)
    if arr.ndim == 1:
        return arr
    if arr.ndim == 2:
        axis = 0 if channels_first else 1
        return np.mean(arr, axis=axis, dtype=np.float32)
    raise AudioValidationError(f"Expected 1D or 2D audio array, got shape {arr.shape}.")


def validate_waveform(
    waveform: np.ndarray,
    sample_rate: int,
    min_duration_s: float = 0.2,
    max_duration_s: float = 30.0,
) -> None:
    """Validate sample rate, finiteness, non-silence, and duration bounds."""
    if sample_rate <= 0:
        raise AudioValidationError(f"invalid_sample_rate:{sample_rate}")

    arr = np.asarray(waveform)
    if arr.size == 0:
        raise AudioValidationError("empty_audio")
    if not np.all(np.isfinite(arr)):
        raise AudioValidationError("non_finite_values")

    mono = to_mono(arr)
    duration_s = len(mono) / float(sample_rate)
    if duration_s < min_duration_s:
        raise AudioValidationError(f"duration_below_minimum:{duration_s:.3f}s")
    if duration_s > max_duration_s:
        raise AudioValidationError(f"duration_above_maximum:{duration_s:.3f}s")

    rms = float(np.sqrt(np.mean(mono.astype(np.float64) ** 2)))
    if rms < 1e-7:
        raise AudioValidationError("silent_audio")


def resample_waveform(waveform: np.ndarray, orig_sr: int, target_sr: int = 16000) -> np.ndarray:
    """Resample a 1D waveform from orig_sr to target_sr using polyphase filtering."""
    if orig_sr <= 0 or target_sr <= 0:
        raise AudioValidationError(f"Sample rates must be positive (got {orig_sr} -> {target_sr}).")

    mono = to_mono(waveform)
    if orig_sr == target_sr:
        return mono.astype(np.float32, copy=False)

    divisor = math.gcd(int(orig_sr), int(target_sr))
    up = int(target_sr) // divisor
    down = int(orig_sr) // divisor
    resampled = resample_poly(mono.astype(np.float64), up=up, down=down)
    return resampled.astype(np.float32)


def preprocess_waveform(
    waveform: np.ndarray,
    orig_sr: int,
    target_sr: int = 16000,
    min_duration_s: float = 0.2,
    max_duration_s: float = 30.0,
    channels_first: bool = False,
) -> tuple[np.ndarray, int]:
    """Validate, convert to mono, and resample an audio array to canonical float32."""
    mono = to_mono(waveform, channels_first=channels_first)
    validate_waveform(mono, orig_sr, min_duration_s=min_duration_s, max_duration_s=max_duration_s)
    canonical = resample_waveform(mono, orig_sr=orig_sr, target_sr=target_sr)
    return canonical, target_sr


def load_audio_file(path: str | Path) -> tuple[np.ndarray, int]:
    """Load an audio file as float32 waveform and integer sample rate."""
    in_path = Path(path)
    if not in_path.exists():
        raise AudioValidationError(f"missing_file:{in_path}")

    try:
        if sf is not None:
            data, sr = sf.read(in_path, dtype="float32", always_2d=False)
            return np.asarray(data, dtype=np.float32), int(sr)

        sr, data = wavfile.read(in_path)
        arr = np.asarray(data)
        if np.issubdtype(arr.dtype, np.integer):
            max_val = float(np.iinfo(arr.dtype).max)
            arr = arr.astype(np.float32) / max_val
        else:
            arr = arr.astype(np.float32)
        return arr, int(sr)
    except Exception as exc:  # pragma: no cover - defensive corrupt file wrapper
        raise AudioValidationError(f"corrupt_audio:{in_path.name}:{exc}") from exc


def save_wav_file(path: str | Path, waveform: np.ndarray, sample_rate: int) -> Path:
    """Save a 1D float32 waveform to a PCM-16 WAV file."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    mono = np.clip(to_mono(waveform), -1.0, 1.0)

    if sf is not None:
        sf.write(out_path, mono, sample_rate, subtype="PCM_16")
    else:
        pcm16 = (mono * 32767.0).astype(np.int16)
        wavfile.write(out_path, sample_rate, pcm16)
    return out_path
