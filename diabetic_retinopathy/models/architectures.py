import gin
import tensorflow as tf

from models.layers import vgg_block

from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras import regularizers

from tensorflow.keras import layers, models

# @gin.configurable
# def vgg_like(input_shape, n_classes, base_filters, n_blocks, dense_units, dropout_rate):

#     assert n_blocks > 0, 'Number of blocks has to be at least 1.'

#     inputs = tf.keras.Input(input_shape)
#     out = vgg_block(inputs, base_filters)
#     for i in range(2, n_blocks):
#         out = vgg_block(out, base_filters * 2 ** (i))
#     out = tf.keras.layers.GlobalAveragePooling2D()(out)
#     out = tf.keras.layers.Dense(dense_units, activation=tf.nn.relu)(out)
#     out = tf.keras.layers.Dropout(dropout_rate)(out)
#     outputs = tf.keras.layers.Dense(n_classes)(out)

#     return tf.keras.Model(inputs=inputs, outputs=outputs, name='vgg_like')

# 66%
# @gin.configurable
# def vgg16_model(input_shape, n_classes, dense_units, dropout_rate):
#     inputs = tf.keras.Input(input_shape)
#     base_model = tf.keras.applications.vgg16.VGG16(include_top=False,
#                                                    weights='imagenet',
#                                                    input_tensor=inputs)
#     # Fine-tune last few layers
#     base_model.trainable = True
#     for layer in base_model.layers[:-4]:
#         layer.trainable = False

#     # Custom head
#     x = tf.keras.layers.GlobalAveragePooling2D()(base_model.output)
#     x = tf.keras.layers.Dense(dense_units, activation=tf.nn.relu)(x)
#     x = tf.keras.layers.BatchNormalization()(x)
#     x = tf.keras.layers.Dropout(dropout_rate)(x)
#     outputs = tf.keras.layers.Dense(n_classes)(x)

#     model = tf.keras.Model(inputs=base_model.input, outputs=outputs)
#     model._name = 'vgg16_idrid'
    
#     return model



# 79%
@gin.configurable
def vgg16_model(input_shape, n_classes, dense_units, dropout_rate):
    inputs = tf.keras.Input(input_shape)
    base_model = tf.keras.applications.vgg16.VGG16(include_top=False,
                                                   weights='imagenet',
                                                   input_tensor=inputs)
    base_model.trainable = False

    out = tf.keras.layers.GlobalAveragePooling2D()(base_model.output)
    out = tf.keras.layers.Dense(dense_units, activation=tf.nn.relu)(out)
    out = tf.keras.layers.Dropout(dropout_rate)(out)
    outputs = tf.keras.layers.Dense(n_classes)(out)

    model = tf.keras.Model(inputs=base_model.input, outputs=outputs)
    model._name = 'modified_vgg16'

    return model



# 66
@gin.configurable
def vgg_like(input_shape, n_classes, base_filters, n_blocks, dense_units, dropout_rate):

    model = models.Sequential([
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=input_shape, padding='same',
                            kernel_regularizer=regularizers.l2(0.01)),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation='relu', padding='same', kernel_regularizer=regularizers.l2(0.01)),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(128, (3, 3), activation='relu', padding='same', kernel_regularizer=regularizers.l2(0.01)),
        # layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Flatten(),
        layers.Dense(128, activation='relu', kernel_regularizer=regularizers.l2(0.01)),
        layers.Dropout(0.5),
        # layers.Dense(1, activation='sigmoid')  
        layers.Dense(2)  # 2 classes for DR severity
    ])

    return model
