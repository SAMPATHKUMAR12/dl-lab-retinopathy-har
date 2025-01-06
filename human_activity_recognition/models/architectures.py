import gin
import tensorflow as tf

from models.layers import vgg_block

from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras import regularizers

from tensorflow.keras import layers, models

from tensorflow.keras import Sequential
from tensorflow.keras.layers import LSTM, Dense

@gin.configurable
def vgg16_model(input_shape,sequence_length=100, n_classes=12):
    model = Sequential([
        LSTM(64, input_shape=(100, 6), return_sequences=False),
        Dense(32, activation='relu'),
        Dense(12, activation='softmax')
    ])

    return model



