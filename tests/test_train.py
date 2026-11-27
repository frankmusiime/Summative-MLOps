import numpy as np
import pytest
import tensorflow as tf

import src.training.train as train_module
from src.config import (
    FEATURE_SHAPE,
    FINE_TUNING_LEARNING_RATE,
    INITIAL_LEARNING_RATE,
    NUM_CLASSES,
)


def tiny_model(hidden_units: int = 8, learning_rate: float = INITIAL_LEARNING_RATE):
    inputs = tf.keras.layers.Input(shape=FEATURE_SHAPE, name="log_mel_input")
    x = tf.keras.layers.Rescaling(1.0 / 80.0, offset=1.0, name="feature_rescaling")(
        inputs
    )
    x = tf.keras.layers.GlobalAveragePooling2D(name="pool")(x)
    x = tf.keras.layers.Dense(hidden_units, activation="relu", name="features")(x)
    outputs = tf.keras.layers.Dense(
        NUM_CLASSES,
        activation="softmax",
        name="class_probabilities",
    )(x)
    model = tf.keras.Model(inputs, outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
    )
    return model


def training_arrays():
    features = np.zeros((NUM_CLASSES, *FEATURE_SHAPE), dtype=np.float32)
    labels = np.arange(NUM_CLASSES, dtype=np.int64)
    return features, labels


def test_candidate_copies_pretrained_weights_before_fit_without_mutating_production(
    monkeypatch,
):
    pretrained = tiny_model()
    pretrained_weights = [weight.copy() for weight in pretrained.get_weights()]
    candidate = tiny_model(learning_rate=FINE_TUNING_LEARNING_RATE)
    monkeypatch.setattr(
        train_module,
        "build_cnn",
        lambda *, learning_rate: candidate,
    )
    fit_calls = []

    def fake_fit(*args, **kwargs):
        fit_calls.append(True)
        for actual, expected in zip(candidate.get_weights(), pretrained_weights):
            np.testing.assert_array_equal(actual, expected)
        changed_weights = [weight.copy() for weight in candidate.get_weights()]
        changed_weights[-1] += 1.0
        candidate.set_weights(changed_weights)
        return "history"

    monkeypatch.setattr(candidate, "fit", fake_fit)
    features, labels = training_arrays()

    returned_candidate, history = train_module.train_model(
        features,
        labels,
        (features, labels),
        pretrained_model=pretrained,
        epochs=1,
    )

    assert returned_candidate is candidate
    assert returned_candidate is not pretrained
    assert history == "history"
    assert fit_calls == [True]
    for actual, expected in zip(pretrained.get_weights(), pretrained_weights):
        np.testing.assert_array_equal(actual, expected)
    assert any(
        not np.array_equal(candidate_weight, pretrained_weight)
        for candidate_weight, pretrained_weight in zip(
            candidate.get_weights(),
            pretrained_weights,
        )
    )
    assert float(tf.keras.backend.get_value(candidate.optimizer.learning_rate)) == pytest.approx(
        FINE_TUNING_LEARNING_RATE
    )


def test_incompatible_layer_weight_shapes_fail_before_training(monkeypatch):
    pretrained = tiny_model(hidden_units=8)
    candidate = tiny_model(hidden_units=7)
    monkeypatch.setattr(
        train_module,
        "build_cnn",
        lambda *, learning_rate: candidate,
    )
    features, labels = training_arrays()

    with pytest.raises(ValueError, match="Weight shape differs"):
        train_module.train_model(
            features,
            labels,
            (features, labels),
            pretrained_model=pretrained,
            epochs=1,
        )


@pytest.mark.parametrize("input_shape,output_units", [((64, 173, 2), 10), (FEATURE_SHAPE, 9)])
def test_incompatible_pretrained_io_shapes_are_rejected(input_shape, output_units):
    inputs = tf.keras.layers.Input(shape=input_shape)
    outputs = tf.keras.layers.Dense(output_units, activation="softmax")(
        tf.keras.layers.GlobalAveragePooling2D()(inputs)
    )
    incompatible_model = tf.keras.Model(inputs, outputs)
    features, labels = training_arrays()

    with pytest.raises(ValueError, match="Pretrained model (input|output) shape"):
        train_module.train_model(
            features,
            labels,
            (features, labels),
            pretrained_model=incompatible_model,
            epochs=1,
        )
