import numpy as np
import tensorflow as tf
from sklearn.utils.class_weight import compute_class_weight

from src.config import (
    BATCH_SIZE,
    FINE_TUNING_LEARNING_RATE,
    NUM_CLASSES,
    RETRAIN_EPOCHS,
)
from src.model.architecture import build_cnn


def _validate_compatible_models(
    candidate: tf.keras.Model,
    pretrained: tf.keras.Model,
) -> None:
    if candidate is pretrained:
        raise ValueError("Candidate model must be separate from the production model.")
    if tuple(candidate.input_shape) != tuple(pretrained.input_shape):
        raise ValueError(
            "Candidate and pretrained model input shapes differ: "
            f"{candidate.input_shape} != {pretrained.input_shape}."
        )
    if tuple(candidate.output_shape) != tuple(pretrained.output_shape):
        raise ValueError(
            "Candidate and pretrained model output shapes differ: "
            f"{candidate.output_shape} != {pretrained.output_shape}."
        )
    if len(candidate.layers) != len(pretrained.layers):
        raise ValueError(
            "Candidate and pretrained model layer counts differ: "
            f"{len(candidate.layers)} != {len(pretrained.layers)}."
        )

    for index, (candidate_layer, pretrained_layer) in enumerate(
        zip(candidate.layers, pretrained.layers)
    ):
        candidate_name = f"{candidate_layer.name} ({candidate_layer.__class__.__name__})"
        pretrained_name = (
            f"{pretrained_layer.name} ({pretrained_layer.__class__.__name__})"
        )
        if candidate_name != pretrained_name:
            raise ValueError(
                f"Candidate and pretrained layer {index} differ: "
                f"{candidate_name} != {pretrained_name}."
            )
        candidate_weights = candidate_layer.get_weights()
        pretrained_weights = pretrained_layer.get_weights()
        if len(candidate_weights) != len(pretrained_weights):
            raise ValueError(
                f"Weight count differs for layer {candidate_layer.name!r}."
            )
        for weight_index, (candidate_weight, pretrained_weight) in enumerate(
            zip(candidate_weights, pretrained_weights)
        ):
            if candidate_weight.shape != pretrained_weight.shape:
                raise ValueError(
                    f"Weight shape differs for layer {candidate_layer.name!r}, "
                    f"weight {weight_index}: {candidate_weight.shape} != "
                    f"{pretrained_weight.shape}."
                )
        if candidate_layer.get_config() != pretrained_layer.get_config():
            raise ValueError(
                f"Layer configuration differs for {candidate_layer.name!r}."
            )


def train_model(
    features: np.ndarray,
    labels: np.ndarray,
    validation_data: tuple[np.ndarray, np.ndarray],
    *,
    pretrained_model: tf.keras.Model,
    epochs: int = RETRAIN_EPOCHS,
    batch_size: int = BATCH_SIZE,
    seed: int = 42,
) -> tuple[tf.keras.Model, tf.keras.callbacks.History]:
    """Fine-tune a separate CNN initialized from the deployed model's weights."""
    labels = np.asarray(labels, dtype=np.int64)
    validation_features, validation_labels = validation_data
    validation_labels = np.asarray(validation_labels, dtype=np.int64)
    if len(features) != len(labels) or not len(labels):
        raise ValueError("Training features and labels must be non-empty and aligned.")
    if len(validation_features) != len(validation_labels) or not len(validation_labels):
        raise ValueError("Validation features and labels must be non-empty and aligned.")
    if np.any(labels < 0) or np.any(labels >= NUM_CLASSES):
        raise ValueError("Training labels must be class indices from 0 to 9.")

    tf.keras.utils.set_random_seed(seed)
    if pretrained_model is None:
        raise ValueError("A pretrained production model is required for fine-tuning.")
    if tuple(pretrained_model.input_shape[1:]) != (128, 173, 2):
        raise ValueError(
            "Pretrained model input shape must be (None, 128, 173, 2); "
            f"received {pretrained_model.input_shape}."
        )
    if tuple(pretrained_model.output_shape[1:]) != (NUM_CLASSES,):
        raise ValueError(
            f"Pretrained model output shape must be (None, {NUM_CLASSES}); "
            f"received {pretrained_model.output_shape}."
        )

    class_weights = compute_class_weight(
        class_weight="balanced",
        classes=np.arange(NUM_CLASSES),
        y=labels,
    )
    model = build_cnn(learning_rate=FINE_TUNING_LEARNING_RATE)
    _validate_compatible_models(model, pretrained_model)
    model.set_weights(
        [np.array(weight, copy=True) for weight in pretrained_model.get_weights()]
    )

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-6,
        ),
        tf.keras.callbacks.TerminateOnNaN(),
    ]
    history = model.fit(
        features,
        labels,
        sample_weight=class_weights[labels],
        validation_data=(validation_features, validation_labels),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=0,
    )
    return model, history
