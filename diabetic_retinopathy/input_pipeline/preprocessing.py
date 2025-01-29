import gin
import tensorflow as tf
import cv2
import numpy as np

@gin.configurable
def preprocess(image, label, img_height, img_width):
    """Dataset preprocessing: Normalizing and resizing"""
    # Resize while preserving aspect ratio
    image = tf.image.resize(image, [img_height, img_width], preserve_aspect_ratio=True, antialias=True)
    # Ensure the image has the target size by padding or cropping
    image = tf.image.resize_with_crop_or_pad(image, img_height, img_width)
    # Normalize pixel values to [0, 1]
    image = tf.cast(image, tf.float32) / 255.0  
    return image, label



def augment(image, label):
    """Data augmentation for IDRiD dataset"""
    image = tf.image.random_flip_left_right(image)
    image = tf.image.random_brightness(image, max_delta=0.1)
    image = tf.image.random_saturation(image, lower=0.75, upper=1.5)
    image = tf.image.random_hue(image, max_delta=0.15)
    image = tf.image.random_contrast(image, lower=0.75, upper=1.5)
    k = tf.random.uniform(shape=[], minval=0, maxval=4, dtype=tf.int32)
    image = tf.image.rot90(image, k=k)
    # Random cropping 
    image = tf.image.central_crop(image, central_fraction=tf.random.uniform([], 0.7, 1.0))
    image = tf.image.resize(image, (256, 256)) 
    # Gaussian noise
    noise = tf.random.normal(shape=tf.shape(image), mean=0.0, stddev=0.02, dtype=tf.float32)
    image = tf.clip_by_value(image + noise, 0.0, 1.0)  
    # Random gamma correction (adjusts brightness and contrast)
    gamma = tf.random.uniform([], 0.8, 1.2)
    image = tf.image.adjust_gamma(image, gamma)

    return image, label