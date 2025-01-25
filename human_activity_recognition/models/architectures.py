import gin
from tensorflow.keras import Sequential
from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization



@gin.configurable
def lstm_model(input_shape, n_classes, dropout_rate):

    model = Sequential([

        LSTM(128, input_shape=input_shape, return_sequences=True, activation='tanh'),
        BatchNormalization(),  
        Dropout(dropout_rate), 
        
        LSTM(64, return_sequences=True, activation='tanh'),
        BatchNormalization(),
        Dropout(dropout_rate),
        
        # LSTM layer (final hidden state only)
        LSTM(32, return_sequences=False, activation='tanh'),
        BatchNormalization(),
        Dropout(dropout_rate),
        
        Dense(64, activation='relu'),
        Dropout(0.2),
        
        Dense(n_classes)
    ])
    return model
    


# @gin.configurable
# def lstm_model(input_shape, n_classes):
#     model = Sequential([
#         LSTM(64, input_shape=input_shape, return_sequences=False),
#         Dense(32, activation='relu'),
#         Dense(n_classes)
#     ])
#     return model