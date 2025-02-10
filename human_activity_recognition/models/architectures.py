import gin
from tensorflow.keras import Sequential
from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization



@gin.configurable
def lstm_model(input_shape, n_classes, dropout_rate):
    """
    Constructs an LSTM-based neural network model for sequence classification.

    Args:
        input_shape (tuple): Shape of the input data (window length, features).
        n_classes (int): Number of output classes.
        dropout_rate (float): Dropout rate for regularization.

    Returns:
        model (tf.keras.Sequential): Compiled LSTM model.
    """
    model = Sequential([
        # First LSTM layer with return_sequences=True to output full sequence
        LSTM(128, input_shape=input_shape, return_sequences=True, activation='tanh'),
        BatchNormalization(),  
        Dropout(dropout_rate), 
        
        # Second LSTM layer
        LSTM(64, return_sequences=True, activation='tanh'),
        BatchNormalization(),
        Dropout(dropout_rate),
        
        # Third LSTM layer (final hidden state only)
        LSTM(32, return_sequences=False, activation='tanh'),
        BatchNormalization(),
        Dropout(dropout_rate),
        
        # Fully connected dense layer
        Dense(64, activation='relu'),
        Dropout(0.2),
        
        # Output layer with n_classes units
        Dense(n_classes)
    ])
    model._name = 'custom_lstm_model'
    return model


