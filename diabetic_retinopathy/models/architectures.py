import gin
import tensorflow as tf
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.models import Model
from tensorflow.keras import regularizers
from tensorflow.keras import layers, models


#84
@gin.configurable
def custom_model(input_shape, n_classes, kernel_size, dropout_rate, dense_units, regularization):

    model = models.Sequential([
        layers.Conv2D(32, kernel_size, activation='relu', padding='same',
                      kernel_regularizer=regularizers.l2(regularization), input_shape=input_shape),
        layers.BatchNormalization(),
        layers.Conv2D(32, kernel_size, activation='relu', padding='same',
                      kernel_regularizer=regularizers.l2(regularization)),
        layers.MaxPooling2D((2, 2)),

        layers.Conv2D(64, kernel_size, activation='relu', padding='same',
                      kernel_regularizer=regularizers.l2(regularization)),
        layers.BatchNormalization(),
        layers.Conv2D(64, kernel_size, activation='relu', padding='same',
                      kernel_regularizer=regularizers.l2(regularization)),
        layers.MaxPooling2D((2, 2)),

        layers.Conv2D(128, kernel_size, activation='relu', padding='same',
                      kernel_regularizer=regularizers.l2(regularization)),
        layers.BatchNormalization(),
        layers.Conv2D(128, kernel_size, activation='relu', padding='same',
                      kernel_regularizer=regularizers.l2(regularization)),
        layers.MaxPooling2D((2, 2)),

        layers.GlobalAveragePooling2D(),
        layers.Dense(dense_units, activation='relu', kernel_regularizer=regularizers.l2(regularization)),
        layers.Dropout(dropout_rate),

        layers.Dense(n_classes)
    ])

    model._name = 'custom_model'
    return model




# 79%
@gin.configurable
def vgg16_model(input_shape, n_classes, dense_units, dropout_rate):
    inputs = tf.keras.Input(input_shape)
    base_model = tf.keras.applications.vgg16.VGG16(
        include_top=False, weights="imagenet", input_tensor=inputs
    )
    base_model.trainable = False

    out = tf.keras.layers.GlobalAveragePooling2D()(base_model.output)
    out = tf.keras.layers.Dense(dense_units, activation=tf.nn.relu)(out)
    out = tf.keras.layers.Dropout(dropout_rate)(out)
    outputs = tf.keras.layers.Dense(n_classes)(out)

    model = tf.keras.Model(inputs=base_model.input, outputs=outputs)
    model._name = "vgg16"

    return model

