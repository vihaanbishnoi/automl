"""
GRU model for time-series regression.

GRU is similar to LSTM but faster and simpler.
"""

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import GRU, Dense, Dropout
from tensorflow.keras.optimizers import Adam


def build_gru(
    input_shape,
    units=64,
    dropout=0.2,
    learning_rate=0.001
):
    """
    input_shape: (timesteps, features)
    """

    model = Sequential()

    # GRU layer learns temporal patterns
    model.add(
        GRU(
            units=units,
            input_shape=input_shape
        )
    )

    # Dropout prevents overfitting
    model.add(Dropout(dropout))

    # Output layer predicts a single value
    model.add(Dense(1))

    # Compile model
    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss="mse"
    )

    return model
