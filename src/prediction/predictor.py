from __future__ import annotations

from time import perf_counter
from typing import Any

import numpy as np

from src.features.feature_extractor import extract_log_mel
from src.model.model_manager import ModelManager
from src.preprocessing.audio_processor import AudioInput, preprocess_audio


class PredictionService:
    def __init__(self, model_manager: ModelManager | None = None) -> None:
        self.model_manager = model_manager or ModelManager()

    def predict(self, source: AudioInput) -> dict[str, Any]:
        started = perf_counter()
        audio, sample_rate = preprocess_audio(source)
        features = extract_log_mel(audio, sample_rate)
        model = self.model_manager.get_model()
        probabilities = np.asarray(
            model(np.expand_dims(features, axis=0), training=False)
        )[0]
        if probabilities.shape != (len(self.model_manager.get_class_names()),):
            raise RuntimeError(f"Unexpected model output shape: {probabilities.shape}")
        if not np.isfinite(probabilities).all():
            raise RuntimeError("Model produced non-finite probabilities.")
        if np.any(probabilities < 0) or not np.isclose(probabilities.sum(), 1.0, atol=1e-4):
            raise RuntimeError("Model output is not a valid probability distribution.")

        class_names = self.model_manager.get_class_names()
        top_indices = np.argsort(probabilities)[::-1]
        return {
            "predicted_class": class_names[int(top_indices[0])],
            "confidence": float(probabilities[top_indices[0]]),
            "class_probabilities": [
                {
                    "class_name": class_names[int(index)],
                    "probability": float(probabilities[index]),
                }
                for index in top_indices
            ],
            "processing_time_ms": (perf_counter() - started) * 1000.0,
        }
