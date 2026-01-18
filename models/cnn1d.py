"""
1D CNN model for time-series regression.

CNN learns local temporal patterns in sensor data.
"""

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv1D,
    MaxPooling1D,
    Flatten,
    Dense,
    Dropout
)
from tensorflow.keras.optimizers import Adam


def build_cnn1d(
    input_shape,
    filters=32,
    kernel_size=3,
    dropout=0.2,
    learning_rate=0.001
):
    """
    input_shape: (timesteps, features)
    """

    model = Sequential()

    # Convolution layer extracts local patterns
    model.add(
        Conv1D(
            filters=filters,
            kernel_size=kernel_size,
            activation="relu",
            input_shape=input_shape
        )
    )

    # Pooling reduces dimensionality
    model.add(MaxPooling1D(pool_size=2))

    # Dropout prevents overfitting
    model.add(Dropout(dropout))

    # Flatten before dense layers
    model.add(Flatten())

    # Dense layer learns high-level features
    model.add(Dense(64, activation="relu"))

    # Output layer predicts a single value
    model.add(Dense(1))

    # Compile model
    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss="mse"
    )

    return model
