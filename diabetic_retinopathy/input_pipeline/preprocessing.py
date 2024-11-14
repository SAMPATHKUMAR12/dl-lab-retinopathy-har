import gin
import tensorflow as tf


@gin.configurable
def preprocess(image, img_height, img_width):

    image = tf.image.resize(
        image, [img_height, img_width]
    )  # Resize to a fixed size, e.g., 224x224
    image = tf.cast(image, tf.float32) / 255.0  # Normalize pixel values to [0, 1]

    return image


import tensorflow as tf


def augment(image, label):
    # Randomly flip the image horizontally
    image = tf.image.random_flip_left_right(image)

    # Randomly flip the image vertically
    image = tf.image.random_flip_up_down(image)

    # Randomly adjust brightness
    image = tf.image.random_brightness(image, max_delta=0.2)

    # Randomly adjust contrast
    image = tf.image.random_contrast(image, lower=0.7, upper=1.3)

    # Randomly rotate the image
    image = tf.image.rot90(
        image, k=tf.random.uniform(shape=[], minval=0, maxval=4, dtype=tf.int32)
    )

    return image, label
