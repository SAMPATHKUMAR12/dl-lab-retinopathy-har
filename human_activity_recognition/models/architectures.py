import gin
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




