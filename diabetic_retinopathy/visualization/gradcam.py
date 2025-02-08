import numpy as np
import tensorflow as tf
import matplotlib.cm as cm
from input_pipeline.preprocessing import preprocess
import matplotlib.pyplot as plt
import gin
import os


class GradCam(object):
    def __init__(self, model):
        """Initialize the GradCam object with a given model.
        Args:
            model (tf.keras.Model): The pre-trained model for which Grad-CAM will be applied.
        """
        self.model = model

    def get_img_array(self, img_path, size=(256, 256)):
        """Convert an image to a preprocessed numpy array.
        Args:
            img_path (str): Path to the input image.
            size (tuple): Target size to resize the image.
        Returns:
            tf.Tensor: Preprocessed image tensor with batch dimension.
        """
        img = tf.keras.preprocessing.image.load_img(img_path, target_size=size)
        array = tf.keras.preprocessing.image.img_to_array(img)
        label = 0
        image_preprocess, label = preprocess(array, label)
        image_preprocess = tf.expand_dims(image_preprocess, axis=0)
        return image_preprocess

    def make_gradcam_heatmap(self, img_array, last_conv_layer_name, pred_index=None):
        """Generate a Grad-CAM heatmap.
        Args:
            img_array (tf.Tensor): Preprocessed image tensor.
            last_conv_layer_name (str): Name of the last convolutional layer.
            pred_index (int, optional): Index of the predicted class. Defaults to None.
        Returns:
            np.ndarray: Normalized heatmap array.
        """
        grad_model = tf.keras.models.Model(
            [self.model.inputs],
            [self.model.get_layer(last_conv_layer_name).output, self.model.output],
        )
        with tf.GradientTape() as tape:
            last_conv_layer_output, preds = grad_model(img_array)
            if pred_index is None:
                pred_index = tf.argmax(preds[0])
            class_channel = preds[:, pred_index]
        grads = tape.gradient(class_channel, last_conv_layer_output)
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        last_conv_layer_output = last_conv_layer_output[0]
        heatmap = last_conv_layer_output @ pooled_grads[..., tf.newaxis]
        heatmap = tf.squeeze(heatmap)
        heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
        return heatmap.numpy()

    def save_gradcam(self, img_path, heatmap, cam_path, alpha=0.4):
        """Save the Grad-CAM result as an image.
        Args:
            img_path (str): Path to the original image.
            heatmap (np.ndarray): Generated heatmap array.
            cam_path (str): Path to save the Grad-CAM image.
            alpha (float, optional): Transparency level of the heatmap overlay. Defaults to 0.4.
        """
        img = tf.keras.preprocessing.image.load_img(img_path)
        img = tf.keras.preprocessing.image.img_to_array(img)
        heatmap = np.uint8(255 * heatmap)
        jet = cm.get_cmap("jet")
        jet_colors = jet(np.arange(256))[:, :3]
        jet_heatmap = jet_colors[heatmap]
        jet_heatmap = tf.keras.preprocessing.image.array_to_img(jet_heatmap)
        jet_heatmap = jet_heatmap.resize((img.shape[1], img.shape[0]))
        jet_heatmap = tf.keras.preprocessing.image.img_to_array(jet_heatmap)
        superimposed_img = jet_heatmap * alpha + img
        superimposed_img = tf.keras.preprocessing.image.array_to_img(superimposed_img)
        superimposed_img.save(cam_path)


@gin.configurable
def grad_cam_visualization(
    model, test_image_path_for_grad_cam_visualization, path_to_save_grad_cam_image
):
    """Generate and save a Grad-CAM visualization for a given image.
    Args:
        model (tf.keras.Model): Pre-trained model for Grad-CAM.
        test_image_path_for_grad_cam_visualization (str): Path to the image for Grad-CAM.
        path_to_save_grad_cam_image (str): Path to save the generated Grad-CAM image.
    """
    last_conv_layer = None
    for layer in reversed(model.layers):
        if isinstance(layer, tf.keras.layers.Conv2D):
            last_conv_layer = layer
            break
    last_conv_layer = last_conv_layer.name
    grad_cam = GradCam(model)
    img_array = grad_cam.get_img_array(test_image_path_for_grad_cam_visualization)
    heatmap = grad_cam.make_gradcam_heatmap(img_array, last_conv_layer)
    grad_cam.save_gradcam(
        test_image_path_for_grad_cam_visualization, heatmap, path_to_save_grad_cam_image
    )
