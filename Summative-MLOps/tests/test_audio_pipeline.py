from io import BytesIO

import numpy as np
import pytest
import soundfile as sf

from src.config import FEATURE_SHAPE, SAMPLE_RATE, SAMPLES_PER_TRACK
from src.features.feature_extractor import extract_log_mel
from src.preprocessing.audio_processor import ensure_stereo, preprocess_audio


def wav_bytes(audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> BytesIO:
    buffer = BytesIO()
    sf.write(buffer, audio, sample_rate, format="WAV", subtype="FLOAT")
    buffer.seek(0)
    return buffer


def test_mono_is_duplicated_before_duration_padding():
    mono = np.linspace(-0.5, 0.5, SAMPLE_RATE, dtype=np.float32)
    stereo, sample_rate = preprocess_audio(wav_bytes(mono))

    assert sample_rate == SAMPLE_RATE
    assert stereo.shape == (2, SAMPLES_PER_TRACK)
    assert stereo.dtype == np.float32
    np.testing.assert_array_equal(stereo[0], stereo[1])
    np.testing.assert_allclose(stereo[0, : len(mono)], mono, atol=1e-6)
    assert np.count_nonzero(stereo[:, len(mono) :]) == 0


def test_stereo_channels_are_preserved_and_long_audio_is_trimmed():
    left = np.full(SAMPLES_PER_TRACK + 200, 0.2, dtype=np.float32)
    right = np.full(SAMPLES_PER_TRACK + 200, -0.3, dtype=np.float32)
    source = np.stack((left, right), axis=1)
    stereo, _ = preprocess_audio(wav_bytes(source))

    assert stereo.shape == (2, SAMPLES_PER_TRACK)
    np.testing.assert_allclose(stereo[0], 0.2, atol=1e-6)
    np.testing.assert_allclose(stereo[1], -0.3, atol=1e-6)


def test_extra_channels_are_truncated_to_the_first_two():
    source = np.stack(
        [np.full(20, value, dtype=np.float32) for value in (0.1, 0.2, 0.3)]
    )
    stereo = ensure_stereo(source)

    assert stereo.shape == (2, 20)
    np.testing.assert_allclose(stereo[:, 0], [0.1, 0.2], atol=1e-6)


def test_log_mel_has_saved_model_input_shape():
    silence = np.zeros((2, SAMPLES_PER_TRACK), dtype=np.float32)

    features = extract_log_mel(silence)

    assert features.shape == FEATURE_SHAPE
    assert features.dtype == np.float32
    assert np.isfinite(features).all()


def test_invalid_audio_is_reported():
    with pytest.raises(ValueError, match="Unable to decode audio"):
        preprocess_audio(BytesIO(b"not a wav file"))
