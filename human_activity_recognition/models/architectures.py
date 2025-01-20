import gin
import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import LSTM, Dense

@gin.configurable
def lstm_model(input_shape, n_classes=12):
    model = Sequential([
        LSTM(64, input_shape=(250, 6), return_sequences=False),
        Dense(32, activation='relu'),
        Dense(13)
    ])
    return model

# @gin.configurable
# def lstm_model(input_shape,sequence_length=100, n_classes=12):
#     model = Sequential([
#         LSTM(128, input_shape=(250, 6), return_sequences=True),
#         LSTM(64, return_sequences=False),
#         Dense(64, activation='relu'),
#         Dense(32, activation='relu'),
#         Dense(12, activation='softmax')
#     ])
#     return model




