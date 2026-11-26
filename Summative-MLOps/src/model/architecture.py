import tensorflow as tf
from tensorflow.keras import layers, regularizers

from src.config import (
    FEATURE_SHAPE,
    INITIAL_LEARNING_RATE,
    L2_STRENGTH,
    NUM_CLASSES,
)


def build_cnn(
    input_shape: tuple[int, int, int] = FEATURE_SHAPE,
    num_classes: int = NUM_CLASSES,
    learning_rate: float = INITIAL_LEARNING_RATE,
) -> tf.keras.Model:
    """Recreate the CNN defined in the training notebook."""
    inputs = layers.Input(shape=input_shape, name="log_mel_input")
    x = layers.Rescaling(
        scale=1.0 / 80.0,
        offset=1.0,
        name="feature_rescaling",
    )(inputs)

    for block, filters in enumerate((32, 64, 128), start=1):
        for conv_number in (1, 2):
            x = layers.Conv2D(
                filters,
                kernel_size=3,
                padding="same",
                use_bias=False,
                kernel_initializer="he_normal",
                kernel_regularizer=regularizers.l2(L2_STRENGTH),
                name=f"block{block}_conv{conv_number}",
            )(x)
            x = layers.BatchNormalization(name=f"block{block}_bn{conv_number}")(x)
            x = layers.Activation("relu", name=f"block{block}_relu{conv_number}")(x)
        x = layers.MaxPooling2D(pool_size=2, name=f"block{block}_pool")(x)
        x = layers.Dropout(
            (0.15, 0.20, 0.25)[block - 1],
            name=f"block{block}_dropout",
        )(x)

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(
        128,
        activation="relu",
        kernel_regularizer=regularizers.l2(L2_STRENGTH),
        name="dense_features",
    )(x)
    x = layers.Dropout(0.40)(x)
    outputs = layers.Dense(
        num_classes,
        activation="softmax",
        name="class_probabilities",
    )(x)

    model = tf.keras.Model(inputs, outputs, name="UrbanSound8K_CNN")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        weighted_metrics=[
            tf.keras.metrics.SparseCategoricalAccuracy(name="accuracy")
        ],
    )
    return model
