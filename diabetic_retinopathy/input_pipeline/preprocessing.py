import gin
import tensorflow as tf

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


    # # Random left or right flip
    # image = tf.image.random_flip_left_right(image)
    # # Random brightness.
    # image = tf.image.random_brightness(image, max_delta=0.1)
    # # Random saturation
    # image = tf.image.random_saturation(image, lower=0.75, upper=1.5)
    # # Random hue
    # image = tf.image.random_hue(image, max_delta=0.15)
    # # Random contrast
    # image = tf.image.random_contrast(image, lower=0.75, upper=1.5)

    return image, label
