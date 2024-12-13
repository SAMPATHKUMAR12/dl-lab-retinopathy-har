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
from models.architectures import  vgg16_model, vgg_like
from visualization.gradcam import GradCam
import matplotlib.pyplot as plt
import numpy as np

FLAGS = flags.FLAGS
flags.DEFINE_boolean('train', False, 'Specify whether to train or evaluate a model.')

def main(argv):

    # generate folder structures
    run_paths = utils_params.gen_run_folder()
    print(run_paths)
    # set loggers
    utils_misc.set_loggers(run_paths['path_logs_train'], logging.INFO)

    # gin-config
    gin.parse_config_files_and_bindings(['configs/config.gin'], [])

    utils_params.save_config(run_paths['path_gin'], gin.config_str())

    # checkpoint = run_paths['path_ckpts_train']
    # checkpoint = r"C:\Users\Sampath\Desktop\DL lab\repo\dl-lab-24w-team03\experiments\hello\ckpts"
    checkpoint = r"/home/RUS_CIP/st190241/dl-lab-24w-team03/experiments/run_2024-12-13T03-20-27-416476/ckpts"
    print(checkpoint)

    # setup pipeline
    ds_train, ds_val, ds_test, ds_info = datasets.load()

    # model
    # model = vgg_like(input_shape=ds_info['image_shape'], n_classes=ds_info['num_classes'])
    model = vgg16_model(input_shape=ds_info['image_shape'], n_classes=ds_info['num_classes'])
    model.summary()



    if FLAGS.train:
        trainer = Trainer(model, ds_train, ds_val, ds_info, run_paths)
        for _ in trainer.train():
            continue
    else:
        evaluate(model,
                 checkpoint,
                 ds_test,
                 ds_info,
                 run_paths)

        # Retrieve the last Conv2D layer
        last_conv_layer = None
        for layer in reversed(model.layers):
            if isinstance(layer, tf.keras.layers.Conv2D):
                last_conv_layer = layer
                break

        print(f"Last Convolutional Layer: {last_conv_layer.name}")
        last_layer = last_conv_layer.name

        image_path = '/home/data/IDRID_dataset/images/test/IDRiD_001.jpg'
        grad_path = '/home/RUS_CIP/st190241/dl-lab-24w-team03'
        # perform grad cam on the selected model
        grad_cam = GradCam(model)
        img_array = grad_cam.get_img_array(image_path)
        predict = model.predict(img_array)
        logging.info(f"predicted class: {np.argmax(predict).tostring()}")
        heatmap = grad_cam.make_gradcam_heatmap(img_array=img_array, last_conv_layer_name=last_layer)
        # Display heatmap
        plt.matshow(heatmap)
        plt.show()
        name = "samp"
        grad_cam_path = '{}/IDRiD_001_{}.jpg'.format(grad_path, name)
        logging.info(f"Saving grad cam image at {grad_cam_path}")
        # save grad cam result
        grad_cam.save_and_display_gradcam(img_path=image_path,
                                          heatmap=heatmap,
                                          cam_path=grad_cam_path)

if __name__ == "__main__":
    app.run(main)