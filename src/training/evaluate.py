from typing import Any

import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    log_loss,
    precision_recall_fscore_support,
)

from src.config import NUM_CLASSES


def evaluate_model(
    model: tf.keras.Model,
    features: np.ndarray,
    labels: np.ndarray,
) -> dict[str, Any]:
    """Evaluate class probabilities with the notebook's classification metrics."""
    labels = np.asarray(labels, dtype=np.int64)
    probabilities = np.asarray(model(features, training=False))
    if probabilities.shape != (len(labels), NUM_CLASSES):
        raise ValueError(f"Unexpected probability shape: {probabilities.shape}")
    if not np.isfinite(probabilities).all():
        raise ValueError("Model produced non-finite probabilities.")
    if not np.isclose(probabilities.sum(axis=1), 1.0, atol=1e-4).all():
        raise ValueError("Model output is not a valid probability distribution.")

    predictions = probabilities.argmax(axis=1)
    macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(
        labels,
        predictions,
        average="macro",
        zero_division=0,
    )
    weighted_f1 = f1_score(
        labels,
        predictions,
        average="weighted",
        zero_division=0,
    )
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_precision": float(macro_precision),
        "macro_recall": float(macro_recall),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "log_loss": float(log_loss(labels, probabilities, labels=np.arange(NUM_CLASSES))),
    }
