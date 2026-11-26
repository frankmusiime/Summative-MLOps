import hashlib
import json
import os
import threading
from pathlib import Path
from typing import Any

import tensorflow as tf

from src.config import (
    CLASS_NAMES_PATH,
    FEATURE_SHAPE,
    MODEL_NAME,
    MODEL_PATH,
    NUM_CLASSES,
    PREPROCESSING_CONFIG_PATH,
)


class ModelManager:
    """Lazily load the production model and safely switch promoted candidates."""

    def __init__(
        self,
        model_path: Path = MODEL_PATH,
        class_names_path: Path = CLASS_NAMES_PATH,
    ) -> None:
        self.model_path = model_path
        self.class_names_path = class_names_path
        self._lock = threading.RLock()
        self._model: tf.keras.Model | None = None
        self._class_names: list[str] | None = None

    def get_class_names(self) -> list[str]:
        with self._lock:
            if self._class_names is None:
                try:
                    mapping = json.loads(self.class_names_path.read_text(encoding="utf-8"))
                    names = [mapping[str(index)] for index in range(NUM_CLASSES)]
                except (OSError, KeyError, json.JSONDecodeError, TypeError) as exc:
                    raise RuntimeError(
                        f"Unable to read class mapping from {self.class_names_path}"
                    ) from exc
                if len(set(names)) != NUM_CLASSES:
                    raise RuntimeError("Class mapping contains duplicate class names.")
                self._class_names = names
            return self._class_names.copy()

    def get_model(self) -> tf.keras.Model:
        with self._lock:
            if self._model is None:
                if not self.model_path.is_file():
                    raise FileNotFoundError(f"Model artifact not found: {self.model_path}")
                self._model = tf.keras.models.load_model(self.model_path)
                self._validate_model(self._model)
            return self._model

    @staticmethod
    def _validate_model(model: tf.keras.Model) -> None:
        input_shape = tuple(model.input_shape[1:])
        output_shape = tuple(model.output_shape[1:])
        if input_shape != FEATURE_SHAPE:
            raise RuntimeError(
                f"Model expects {input_shape}; configured features are {FEATURE_SHAPE}."
            )
        if output_shape != (NUM_CLASSES,):
            raise RuntimeError(
                f"Model outputs {output_shape}; expected ({NUM_CLASSES},)."
            )

    def promote(self, candidate_path: Path, candidate_model: tf.keras.Model) -> None:
        """Atomically replace the artifact after validating the in-memory candidate."""
        self._validate_model(candidate_model)
        if not candidate_path.is_file():
            raise FileNotFoundError(f"Candidate model not found: {candidate_path}")
        with self._lock:
            os.replace(candidate_path, self.model_path)
            self._model = candidate_model

    def info(self) -> dict[str, Any]:
        model = self.get_model()
        self.get_class_names()
        digest = hashlib.sha256(self.model_path.read_bytes()).hexdigest()
        try:
            preprocessing = json.loads(
                PREPROCESSING_CONFIG_PATH.read_text(encoding="utf-8")
            )
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(
                f"Unable to read preprocessing metadata from {PREPROCESSING_CONFIG_PATH}"
            ) from exc
        return {
            "model_name": MODEL_NAME,
            "model_version": digest[:12],
            "model_available": True,
            "num_classes": NUM_CLASSES,
            "class_names": self.get_class_names(),
            "input_shape": list(model.input_shape[1:]),
            "output_shape": list(model.output_shape[1:]),
            "sample_rate": preprocessing["sample_rate"],
            "duration_seconds": preprocessing["duration_seconds"],
            "channels": FEATURE_SHAPE[-1],
        }
