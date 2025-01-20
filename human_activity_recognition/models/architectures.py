import gin
<<<<<<< HEAD
from tensorflow.keras import Sequential
from tensorflow.keras.layers import LSTM, Dense

@gin.configurable
def lstm_model(input_shape, n_classes):
    model = Sequential([
        LSTM(64, input_shape=input_shape, return_sequences=False),
        Dense(32, activation='relu'),
        Dense(n_classes)
    ])
    return model

# @gin.configurable
# def lstm_model(input_shape, n_classes):
#     model = Sequential([
#         LSTM(128, input_shape=input_shape, return_sequences=True),
#         LSTM(64, return_sequences=False),
#         Dense(64, activation='relu'),
#         Dense(32, activation='relu'),
#         Dense(n_classes)
#     ])
#     return model




=======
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
>>>>>>> REMOVED_KEY
