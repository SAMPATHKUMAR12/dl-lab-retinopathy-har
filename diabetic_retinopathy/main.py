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
from models.architectures import vgg16_model,custom_model
from visualization.gradcam import grad_cam_visualization


FLAGS = flags.FLAGS
flags.DEFINE_string("model_type", "custom", "Specify (custom) or (vgg16) model.")
flags.DEFINE_boolean("train", True, "Specify whether to (train) or (evaluate) a model.")
flags.DEFINE_string("checkpoint", None, "checkpoint folder path, need for evaluation.")
flags.DEFINE_string("model_id", '', "path of model id, To continue the interrupted run of the training.")
flags.DEFINE_string("wandb_key", None, "for Weights and Biases (wandb).")

def main(argv):

    # generate folder structures
    run_paths = utils_params.gen_run_folder(FLAGS.model_id)
    # set loggers
    utils_misc.set_loggers(run_paths["path_logs_train"], logging.INFO)

    # gin-config
    gin.parse_config_files_and_bindings(["configs/config.gin"], [])
    utils_params.save_config(run_paths["path_gin"], gin.config_str())

    # command line arguments
    model_type = FLAGS.model_type
    checkpoint_dir = FLAGS.checkpoint
    wandb_key = FLAGS.wandb_key

    # setup pipeline
    ds_train, ds_val, ds_test, ds_info = datasets.load()

    # model
    if model_type =="custom":
        model = custom_model(input_shape=ds_info["image_shape"], n_classes=ds_info["num_classes"])
    elif model_type == "vgg16":
        model = vgg16_model(input_shape=ds_info["image_shape"], n_classes=ds_info["num_classes"])
    else:
        raise ValueError("Model not found. Please specify a valid model type.")


    # train/evaluation
    if FLAGS.train:

        # model information
        model_name = model._name
        model.summary()
        
        trainer = Trainer(model, model_name, ds_train, ds_val, ds_info, run_paths, wandb_key)
        for _ in trainer.train():
            continue
    else:
        if checkpoint_dir != None:
            evaluate(model, ds_test, ds_info, run_paths, checkpoint_dir)
            # Grad Cam visualization
            grad_cam_visualization(model)
        else:
            print("Kindly provide the path to the checkpoint.")


if __name__ == "__main__":
    app.run(main)