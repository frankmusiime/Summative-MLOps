from __future__ import annotations

from io import BytesIO
from os import PathLike
from typing import BinaryIO

import librosa
import numpy as np

from src.config import CHANNELS, SAMPLE_RATE, SAMPLES_PER_TRACK


AudioInput = str | PathLike[str] | BinaryIO | BytesIO


def load_audio(source: AudioInput) -> tuple[np.ndarray, int]:
    """Load audio at the training sample rate without downmixing its channels."""
    try:
        audio, sample_rate = librosa.load(
            source,
            sr=SAMPLE_RATE,
            mono=False,
        )
    except (OSError, RuntimeError, ValueError) as exc:
        raise ValueError(f"Unable to decode audio: {exc}") from exc

    return np.asarray(audio), sample_rate


def ensure_stereo(audio: np.ndarray) -> np.ndarray:
    """Match the notebook policy: duplicate mono and preserve the first two channels."""
    audio = np.asarray(audio)
    if audio.ndim == 1:
        channels = np.stack((audio, audio), axis=0)
    elif audio.ndim == 2 and audio.shape[0] == 1:
        channels = np.repeat(audio, CHANNELS, axis=0)
    elif audio.ndim == 2 and audio.shape[0] >= CHANNELS:
        channels = audio[:CHANNELS]
    else:
        raise ValueError(f"Unsupported audio shape: {audio.shape}")

    if channels.shape[1] == 0:
        raise ValueError("Audio contains no samples.")
    if not np.isfinite(channels).all():
        raise ValueError("Audio contains non-finite samples.")
    return channels


def standardize_audio_length(audio: np.ndarray) -> np.ndarray:
    """Pad or trim channel-first audio to the notebook's four-second duration."""
    stereo = ensure_stereo(audio)
    standardized = librosa.util.fix_length(
        stereo,
        size=SAMPLES_PER_TRACK,
        axis=-1,
    )
    return np.asarray(standardized, dtype=np.float32)


def preprocess_audio(source: AudioInput) -> tuple[np.ndarray, int]:
    """Load, resample, stereo-align, and standardize an audio recording."""
    audio, sample_rate = load_audio(source)
    audio = standardize_audio_length(audio)
    expected_shape = (CHANNELS, SAMPLES_PER_TRACK)
    if audio.shape != expected_shape:
        raise ValueError(f"Expected audio shape {expected_shape}, got {audio.shape}")
    return audio, sample_rate
