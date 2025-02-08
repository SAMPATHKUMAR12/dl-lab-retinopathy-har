import gin
import tensorflow as tf
import logging
import wandb
from wandb.integration.keras import WandbCallback
import numpy as np
import os

@gin.configurable
class Trainer(object):
    """
    Trainer class to manage the training process of a TensorFlow model with logging and checkpointing.

    Attributes:
        model (tf.keras.Model): The TensorFlow model to be trained.
        ds_train (tf.data.Dataset): Training dataset.
        ds_val (tf.data.Dataset): Validation dataset.
        run_paths (dict): Dictionary containing paths for logs and checkpoints.
        wandb_key (str): Weights & Biases API key for logging.
        total_steps (int): Total number of training steps.
        log_interval (int): Interval for logging metrics.
        ckpt_interval (int): Interval for saving model checkpoints.
        learning_rate (float): Learning rate for the optimizer.
        batch_size (int): Batch size for training.
    """
    def __init__(self, model, ds_train, ds_val, run_paths, wandb_key, total_steps, log_interval, ckpt_interval, learning_rate, batch_size):

        # Loss objective
        self.loss_object = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)

        # Optimizer
        self.optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)

        # Metrics
        self.train_loss = tf.keras.metrics.Mean(name='train_loss')
        self.train_accuracy = tf.keras.metrics.SparseCategoricalAccuracy(name='train_accuracy')
        self.val_loss = tf.keras.metrics.Mean(name='val_loss')
        self.val_accuracy = tf.keras.metrics.SparseCategoricalAccuracy(name='val_accuracy')

        # Initialization
        self.model = model
        self.ds_train = ds_train
        self.ds_val = ds_val
        self.run_paths = run_paths
        self.total_steps = total_steps
        self.log_interval = log_interval
        self.ckpt_interval = ckpt_interval
        self.wandb_key = wandb_key
        self.batch_size = batch_size

        # Checkpoint Manager
        self.checkpoint_path = run_paths["path_ckpts_train"]
        self.checkpoint = tf.train.Checkpoint(step=tf.Variable(1),
                                              optimizer=self.optimizer, model=self.model)
        self.checkpoint_manager = tf.train.CheckpointManager(
            self.checkpoint, directory=self.checkpoint_path, max_to_keep=3)

        # Restore checkpoint if available
        self.checkpoint.restore(self.checkpoint_manager.latest_checkpoint)
        if self.checkpoint_manager.latest_checkpoint:
            print("Restored from {}".format(self.checkpoint_manager.latest_checkpoint))
        else:
            print("Initializing from scratch.")
        
        # Configure Weights & Biases
        config = {
            "learning_rate": learning_rate,
            "epochs": total_steps,
            "batch_size": batch_size,
            "log_step": log_interval,
            "val_log_step": log_interval,
            "architecture": "lstm",
            "dataset": "HAPT",
        }
        if self.wandb_key != None:
            wandb.login(anonymous="allow", key=self.wandb_key)
            self.run = wandb.init(project="hapt-test", config=config)
        else:
            print("kindly provide the wandb API key")


    @tf.function
    def train_step(self, data, labels):
        """
        Performs a single training step.

        Args:
            data (tf.Tensor): Input data.
            labels (tf.Tensor): Ground truth labels.
        """
        with tf.GradientTape() as tape:
            predictions = self.model(data, training=True)
            # Mask labels where label == 0 to exclude them from loss computation
            mask = tf.not_equal(labels, 0)
            masked_labels = tf.boolean_mask(labels, mask)
            masked_predictions = tf.boolean_mask(predictions, mask)
            loss = self.loss_object(masked_labels, masked_predictions)
        gradients = tape.gradient(loss, self.model.trainable_variables)
        self.optimizer.apply_gradients(zip(gradients, self.model.trainable_variables))
        self.train_loss(loss)
        if tf.size(masked_labels) > 0:  # Update accuracy only if there are non-zero labels
            self.train_accuracy(masked_labels, masked_predictions)

    @tf.function
    def val_step(self, data, labels):
        """
        Performs a single validation step.

        Args:
            data (tf.Tensor): Input data.
            labels (tf.Tensor): Ground truth labels.
        """
        predictions = self.model(data, training=False)
        mask = tf.not_equal(labels, 0)
        masked_labels = tf.boolean_mask(labels, mask)
        masked_predictions = tf.boolean_mask(predictions, mask)
        t_loss = self.loss_object(masked_labels, masked_predictions)
        self.val_loss(t_loss)
        if tf.size(masked_labels) > 0:
            self.val_accuracy(masked_labels, masked_predictions)

    def train(self):
        """
        Executes the training loop, logging metrics and saving checkpoints at specified intervals.
        """
        for idx, (data, labels) in enumerate(self.ds_train):
            self.checkpoint.step.assign_add(1)
            self.train_step(data, labels)

            if int(self.checkpoint.step) % self.log_interval == 0:
                self.val_loss.reset_states()
                self.val_accuracy.reset_states()

                for val_data, val_labels in self.ds_val:
                    self.val_step(val_data, val_labels)

                template = 'Step {}, Loss: {}, Accuracy: {}, Validation Loss: {}, Validation Accuracy: {}'
                logging.info(template.format(int(self.checkpoint.step),
                                             self.train_loss.result(),
                                             self.train_accuracy.result() * 100,
                                             self.val_loss.result(),
                                             self.val_accuracy.result() * 100))
                
                # ⭐: log metrics using wandb.log
                log = {
                    "loss": np.mean(self.train_loss.result()),
                    "acc": float(self.train_accuracy.result()),
                    "val_loss": np.mean(self.val_loss.result()),
                    "val_acc": float(self.val_accuracy.result()),
                    "step": int(self.checkpoint.step),
                }
                
                if self.wandb_key != None:
                    wandb.log(log)

                # Reset train metrics
                self.train_loss.reset_states()
                self.train_accuracy.reset_states()

                yield self.val_accuracy.result().numpy()

            if int(self.checkpoint.step) % self.ckpt_interval == 0:
                logging.info(f'Saving checkpoint to {self.run_paths["path_ckpts_train"]}.')
                self.checkpoint_manager.save()

            if int(self.checkpoint.step) % self.total_steps == 0:
                logging.info(f'Finished training after {int(self.checkpoint.step)} steps.')
                self.checkpoint_manager.save()
                return self.val_accuracy.result().numpy()