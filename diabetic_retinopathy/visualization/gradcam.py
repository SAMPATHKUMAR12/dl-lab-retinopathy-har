import numpy as np
import tensorflow as tf
import matplotlib.cm as cm
from input_pipeline.preprocessing import preprocess
import matplotlib.pyplot as plt
import gin
import os


class GradCam(object):
    def __init__(self, model):
        """the class activation map"""
        self.model = model

    def get_img_array(self, img_path, size=(256, 256)):
        """get numpy array from the image"""
        img = tf.keras.preprocessing.image.load_img(img_path, target_size=size)
        # convert image to array
        array = tf.keras.preprocessing.image.img_to_array(img)
        label = 0
        # preprocess the image array
        image_preprocess, label = preprocess(array, label)
        # Add batch dimension
        image_preprocess = tf.expand_dims(image_preprocess, axis=0)
        return image_preprocess

    def make_gradcam_heatmap(self, img_array, last_conv_layer_name, pred_index=None):
        """generate heatmap which will be used for grad cam"""
        grad_model = tf.keras.models.Model(
            [self.model.inputs],
            [self.model.get_layer(last_conv_layer_name).output, self.model.output],
        )
        # compute the gradient of the top predicted class for our input image with respect to the activations of the last conv layer
        with tf.GradientTape() as tape:
            last_conv_layer_output, preds = grad_model(img_array)
            if pred_index is None:
                pred_index = tf.argmax(preds[0])
            class_channel = preds[:, pred_index]
        # Get the gradient of the output neuron with regard to the output feature map of the last conv layer
        grads = tape.gradient(class_channel, last_conv_layer_output)
        # the vector where each entry is the mean intensity of the gradient over a specific feature map channel
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        # multiply each channel in the feature map array by "how important this channel is" with regard to the top predicted class then sum all the channels to obtain the heatmap class activation
        last_conv_layer_output = last_conv_layer_output[0]
        heatmap = last_conv_layer_output @ pooled_grads[..., tf.newaxis]
        heatmap = tf.squeeze(heatmap)
        # For visualization purpose, we will also normalize the heatmap between 0 & 1
        heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
        return heatmap.numpy()

    def save_gradcam(self, img_path, heatmap, cam_path, alpha=0.4):
        """function to save grad cam result"""
        # Load the original image
        img = tf.keras.preprocessing.image.load_img(img_path)
        img = tf.keras.preprocessing.image.img_to_array(img)
        # Rescale heatmap to a range 0-255
        heatmap = np.uint8(255 * heatmap)
        # Use jet colormap to colorize heatmap
        jet = cm.get_cmap("jet")
        # Use RGB values of the colormap
        jet_colors = jet(np.arange(256))[:, :3]
        jet_heatmap = jet_colors[heatmap]
        # Create an image with RGB colorized heatmap
        jet_heatmap = tf.keras.preprocessing.image.array_to_img(jet_heatmap)
        jet_heatmap = jet_heatmap.resize((img.shape[1], img.shape[0]))
        jet_heatmap = tf.keras.preprocessing.image.img_to_array(jet_heatmap)
        # Superimpose the heatmap on original image
        superimposed_img = jet_heatmap * alpha + img
        superimposed_img = tf.keras.preprocessing.image.array_to_img(superimposed_img)
        # save grad cam image to results folder
        superimposed_img.save(cam_path)


# Grad CAM Visualization
@gin.configurable
def grad_cam_visualization(
    model, test_image_path_for_grad_cam_visualization, path_to_save_grad_cam_image
):
    # Retrieve the last Conv2D layer
    last_conv_layer = None
    for layer in reversed(model.layers):
        if isinstance(layer, tf.keras.layers.Conv2D):
            last_conv_layer = layer
            break
    last_conv_layer = last_conv_layer.name
    # perform grad cam on the model
    grad_cam = GradCam(model)
    img_array = grad_cam.get_img_array(test_image_path_for_grad_cam_visualization)
    heatmap = grad_cam.make_gradcam_heatmap(img_array, last_conv_layer)
    # save grad cam result
    grad_cam.save_gradcam(
        test_image_path_for_grad_cam_visualization, heatmap, path_to_save_grad_cam_image
    )

    print(f"Saving grad cam image at {path_to_save_grad_cam_image}")
