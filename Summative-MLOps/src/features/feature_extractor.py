import librosa
import numpy as np

from src.config import (
    CHANNELS,
    FEATURE_SHAPE,
    HOP_LENGTH,
    N_FFT,
    N_MELS,
    POWER,
    SAMPLE_RATE,
    SAMPLES_PER_TRACK,
)


def extract_log_mel(audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Extract the notebook's channels-last, stereo log-Mel tensor."""
    audio = np.asarray(audio)
    if sample_rate != SAMPLE_RATE:
        raise ValueError(f"Expected {SAMPLE_RATE} Hz, received {sample_rate} Hz")
    expected_audio_shape = (CHANNELS, SAMPLES_PER_TRACK)
    if audio.shape != expected_audio_shape:
        raise ValueError(
            f"Expected audio shape {expected_audio_shape}, got {audio.shape}"
        )
    if not np.isfinite(audio).all():
        raise ValueError("Audio contains non-finite samples.")

    mel = librosa.feature.melspectrogram(
        y=audio,
        sr=sample_rate,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS,
        power=POWER,
    )
    log_mel = librosa.power_to_db(mel, ref=np.max)
    features = np.moveaxis(log_mel, 0, -1).astype(np.float32)
    if features.shape != FEATURE_SHAPE:
        raise ValueError(f"Expected feature shape {FEATURE_SHAPE}, got {features.shape}")
    if not np.isfinite(features).all():
        raise ValueError("Log-Mel features contain non-finite values.")
    return features
