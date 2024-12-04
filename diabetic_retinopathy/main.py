import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import tensorflow as tf
tf.config.run_functions_eagerly(True)

import gin
import logging
from absl import app, flags

from train import Trainer
from evaluation.eval import evaluate
from input_pipeline import datasets
from utils import utils_params, utils_misc
from models.architectures import vgg_like

FLAGS = flags.FLAGS
flags.DEFINE_boolean('train', True, 'Specify whether to train or evaluate a model.')

def main(argv):

    # generate folder structures
    run_paths = utils_params.gen_run_folder()

    # set loggers
    utils_misc.set_loggers(run_paths['path_logs_train'], logging.INFO)

    # gin-config
    gin.parse_config_files_and_bindings(['configs/config.gin'], [])
    utils_params.save_config(run_paths['path_gin'], gin.config_str())

    checkpoint = run_paths['path_ckpts_train']
    print(f"heloooooooooooooooooooooooooo{checkpoint}")
    # print(1/0)

    # setup pipeline
    ds_train, ds_val, ds_test, ds_info = datasets.load()

    print(f"input shape of the neural network: {ds_info['image_shape']}")
    print(f"Number of classes: {ds_info['num_classes']}")
    # model
    model = vgg_like(input_shape=ds_info['image_shape'], n_classes=ds_info['num_classes'])
    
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

if __name__ == "__main__":
    app.run(main)
