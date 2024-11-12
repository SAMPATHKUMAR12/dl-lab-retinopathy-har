import gin
import tensorflow as tf


@gin.configurable
def preprocess(image, image_resolution):
    """Dataset preprocessing: Normalizing and resizing"""
    image = tf.image.resize(image, image_resolution)
    image = image / 255.0  # Normalize pixel values

    return image


def augment(image):
    print("Random horizontal flip")
    image = tf.image.random_flip_left_right(image)

    # Random vertical flip
    image = tf.image.random_flip_up_down(image)

    # Random brightness adjustment
    image = tf.image.random_brightness(image, max_delta=0.2)

    # Random contrast adjustment
    image = tf.image.random_contrast(image, lower=0.8, upper=1.2)

    # Random rotation
    image = tf.image.rot90(
        image, k=tf.random.uniform(shape=[], minval=0, maxval=4, dtype=tf.int32)
    )

    # Optionally, you could add other transformations here such as cropping, scaling, etc.

    return image
