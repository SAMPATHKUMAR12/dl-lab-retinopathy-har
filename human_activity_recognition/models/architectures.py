import gin
import tensorflow as tf

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense

from tensorflow.keras import layers, models


@gin.configurable
def lstm_model(input_shape, sequence_length=100, n_classes=12):
    model = Sequential(
        [
            LSTM(64, input_shape=(100, 6), return_sequences=False),
            Dense(32, activation="relu"),
            Dense(12, activation="softmax"),
        ]
    )

    return model
