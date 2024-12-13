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
    """Data augmentation"""

    # Random left or right flip
    image = tf.image.random_flip_left_right(image)
    # Random brightness.
    image = tf.image.random_brightness(image, max_delta=0.1)
    # Random saturation
    image = tf.image.random_saturation(image, lower=0.75, upper=1.5)
    # Random hue
    image = tf.image.random_hue(image, max_delta=0.15)
    # Random contrast
    image = tf.image.random_contrast(image, lower=0.75, upper=1.5)
    # Random rotation by 90 degrees (0, 90, 180, or 270 degrees)
    k = tf.random.uniform(shape=[], minval=0, maxval=4, dtype=tf.int32)  # Random integer between 0 and 3
    image = tf.image.rot90(image, k=k)
    # # Clip image to the valid range for RGB
    # image = tf.clip_by_value(image, 0.0, 1.0)


    return image, label