import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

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
from models.architectures import  lstm_model
from visualization.test_sequence_plot import visualize_experiment

FLAGS = flags.FLAGS
flags.DEFINE_boolean('train', True, 'Specify whether to train or evaluate a model.')
flags.DEFINE_string('checkpoint_dir', None, 'checkpoint folder path')

def main(argv):

    # generate folder structures
    run_paths = utils_params.gen_run_folder()

    # set loggers
    utils_misc.set_loggers(run_paths['path_logs_train'], logging.INFO)

    # gin-config
    gin.parse_config_files_and_bindings(['configs/config.gin'], [])

    utils_params.save_config(run_paths['path_gin'], gin.config_str())

    checkpoint_dir = FLAGS.checkpoint_dir

    # setup pipeline
    ds_train, ds_val, ds_test, ds_info = datasets.load()

    # print(1/0)

    # model
    model = lstm_model(input_shape=ds_info['input_shape'], n_classes=ds_info['num_classes'])
    model.summary()

    if FLAGS.train:
        trainer = Trainer(model, ds_train, ds_val, run_paths)
        for _ in trainer.train():
            continue
    else:
        evaluate(model,
                 ds_test,
                 ds_info,
                 run_paths,
                 checkpoint_dir)
        
        # Visualize the result for a whole sequence from the test set.
        visualize_experiment()

if __name__ == "__main__":
    app.run(main)



