import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import tensorflow as tf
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
flags.DEFINE_boolean('train', True, 'Specify whether to (train) or (evaluate) a model.')
flags.DEFINE_string('checkpoint', None, 'checkpoint folder path')
flags.DEFINE_string("model_id", '', "path of model id, To continue the interrupted run of the training.")
flags.DEFINE_string("wandb_key", None, "for Weights and Biases (wandb).")

def main(argv):

    # generate folder structures
    run_paths = utils_params.gen_run_folder(FLAGS.model_id)

    # set loggers
    utils_misc.set_loggers(run_paths['path_logs_train'], logging.INFO)

    # gin-config
    gin.parse_config_files_and_bindings(['configs/config.gin'], [])
    utils_params.save_config(run_paths['path_gin'], gin.config_str())
    
    # checkpoint folder path and wandb key
    checkpoint_dir = FLAGS.checkpoint
    wandb_key = FLAGS.wandb_key

    # input pipeline
    ds_train, ds_val, ds_test, ds_info = datasets.load()


    # model
    model = lstm_model(input_shape=ds_info['input_shape'], n_classes=ds_info['num_classes'])
    

    # train or evaluation
    if FLAGS.train:
        model.summary()
        trainer = Trainer(model, ds_train, ds_val, run_paths, wandb_key)
        for _ in trainer.train():
            continue
    else:
        if checkpoint_dir != None:
            evaluate(model,
                    ds_test,
                    ds_info,
                    run_paths,
                    checkpoint_dir)
            
            # Visualize the result for a sequence from the test set.
            visualize_experiment()
        else:
            print("Kindly provide the path to the checkpoint.")


if __name__ == "__main__":
    app.run(main)



