import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="tensorflow")
import tensorflow as tf
tf.config.run_functions_eagerly(True)
import gin
import logging
from absl import app, flags
from train import Trainer
from evaluation.eval import evaluate
from input_pipeline import datasets
from utils import utils_params, utils_misc
from models.architectures import  vgg16_model
from visualization.gradcam import GradCam
import matplotlib.pyplot as plt
import numpy as np

FLAGS = flags.FLAGS
<<<<<<< HEAD
flags.DEFINE_boolean('train', False, 'Specify whether to train or evaluate a model.')
flags.DEFINE_string('checkpoint_dir', None, 'checkpoint folder path')
=======
flags.DEFINE_boolean('train', True, 'Specify whether to train or evaluate a model.')
>>>>>>> REMOVED_KEY

def main(argv):

    # generate folder structures
    run_paths = utils_params.gen_run_folder()
    # set loggers
    utils_misc.set_loggers(run_paths['path_logs_train'], logging.INFO)

    # gin-config
    gin.parse_config_files_and_bindings(['configs/config.gin'], [])
    utils_params.save_config(run_paths['path_gin'], gin.config_str())

    # setup pipeline
    ds_train, ds_val, ds_test, ds_info = datasets.load()

    # model
    model = vgg16_model(input_shape=ds_info['image_shape'], n_classes=ds_info['num_classes'])
    # model.summary()

    if FLAGS.train:
        trainer = Trainer(model, ds_train, ds_val, ds_info, run_paths)
        for _ in trainer.train():
            continue
    else:
        evaluate(model,
                 ds_test,
                 ds_info,
<<<<<<< HEAD
                 run_paths,
                 checkpoint_dir)
=======
                 run_paths)
>>>>>>> REMOVED_KEY

        grad_cam_visualization(model)


#Grad CAM Visualization
@gin.configurable
def grad_cam_visualization(model, test_image_path_for_grad_cam_visualization, path_to_save_grad_cam_image):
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
    grad_cam.save_gradcam(test_image_path_for_grad_cam_visualization,
                                        heatmap,
                                        path_to_save_grad_cam_image)
    logging.info(f"Saving grad cam image at {path_to_save_grad_cam_image}")



if __name__ == "__main__":
    app.run(main)