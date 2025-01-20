import gin
import tensorflow as tf
import logging

<<<<<<< HEAD
@gin.configurable
class Trainer(object):
    def __init__(self, model, ds_train, ds_val, run_paths, total_steps, log_interval, ckpt_interval, learning_rate):

        # Loss objective
        self.loss_object = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)
=======

@gin.configurable
class Trainer(object):
    def __init__(
        self,
        model,
        ds_train,
        ds_val,
        run_paths,
        total_steps,
        log_interval,
        ckpt_interval,
        learning_rate,
    ):

        # Loss objective
        self.loss_object = tf.keras.losses.CategoricalCrossentropy(from_logits=True)
>>>>>>> REMOVED_KEY

        # Optimizer
        self.optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)

        # Metrics
<<<<<<< HEAD
        self.train_loss = tf.keras.metrics.Mean(name='train_loss')
        self.train_accuracy = tf.keras.metrics.SparseCategoricalAccuracy(name='train_accuracy')

        self.val_loss = tf.keras.metrics.Mean(name='val_loss')
        self.val_accuracy = tf.keras.metrics.SparseCategoricalAccuracy(name='val_accuracy')

=======
        self.train_loss = tf.keras.metrics.Mean(name="train_loss")
        self.train_accuracy = tf.keras.metrics.CategoricalAccuracy(
            name="train_accuracy"
        )

        self.val_loss = tf.keras.metrics.Mean(name="val_loss")
        self.val_accuracy = tf.keras.metrics.CategoricalAccuracy(name="val_accuracy")
>>>>>>> REMOVED_KEY

        self.model = model
        self.ds_train = ds_train
        self.ds_val = ds_val
        # self.ds_info = ds_info
        self.run_paths = run_paths
        self.total_steps = total_steps
        self.log_interval = log_interval
        self.ckpt_interval = ckpt_interval

        # Checkpoint Manager
<<<<<<< HEAD
        self.checkpoint_path = run_paths["path_ckpts_train"]
        self.checkpoint = tf.train.Checkpoint(step=tf.Variable(1),
                                              optimizer=self.optimizer, model=self.model)
        self.checkpoint_manager = tf.train.CheckpointManager(
            self.checkpoint, directory=self.checkpoint_path, max_to_keep=3)
=======
        # ...
        self.checkpoint_path = run_paths["path_ckpts_train"]
        self.checkpoint = tf.train.Checkpoint(
            step=tf.Variable(1), optimizer=self.optimizer, model=self.model
        )
        self.checkpoint_manager = tf.train.CheckpointManager(
            self.checkpoint, directory=self.checkpoint_path, max_to_keep=3
        )
>>>>>>> REMOVED_KEY

        self.checkpoint.restore(self.checkpoint_manager.latest_checkpoint)
        if self.checkpoint_manager.latest_checkpoint:
            print("Restored from {}".format(self.checkpoint_manager.latest_checkpoint))
        else:
            print("Initializing from scratch.")

    @tf.function
    def train_step(self, images, labels):
        with tf.GradientTape() as tape:
            # training=True is only needed if there are layers with different
            # behavior during training versus inference (e.g. Dropout).
            predictions = self.model(images, training=True)
<<<<<<< HEAD

            # Mask labels where label == 0 to exclude them from loss computation
            mask = tf.not_equal(labels, 0)
            masked_labels = tf.boolean_mask(labels, mask)
            masked_predictions = tf.boolean_mask(predictions, mask)

            loss = self.loss_object(masked_labels, masked_predictions)
=======
            loss = self.loss_object(labels, predictions)
>>>>>>> REMOVED_KEY
        gradients = tape.gradient(loss, self.model.trainable_variables)
        self.optimizer.apply_gradients(zip(gradients, self.model.trainable_variables))

        self.train_loss(loss)
<<<<<<< HEAD
        if tf.size(masked_labels) > 0:  # Update accuracy only if there are non-zero labels
            self.train_accuracy(masked_labels, masked_predictions)

    @tf.function
    def val_step(self, images, labels):
        predictions = self.model(images, training=False)
        
        mask = tf.not_equal(labels, 0)
        masked_labels = tf.boolean_mask(labels, mask)
        masked_predictions = tf.boolean_mask(predictions, mask)
        
        t_loss = self.loss_object(masked_labels, masked_predictions)
        self.val_loss(t_loss)
        if tf.size(masked_labels) > 0:
            self.val_accuracy(masked_labels, masked_predictions)
=======
        self.train_accuracy(labels, predictions)

    @tf.function
    def val_step(self, images, labels):
        # training=False is only needed if there are layers with different
        # behavior during training versus inference (e.g. Dropout).
        predictions = self.model(images, training=False)
        t_loss = self.loss_object(labels, predictions)

        self.val_loss(t_loss)
        self.val_accuracy(labels, predictions)
>>>>>>> REMOVED_KEY

    def train(self):
        for idx, (images, labels) in enumerate(self.ds_train):
            print("i am in for ")

            self.checkpoint.step.assign_add(1)
            self.train_step(images, labels)

            if int(self.checkpoint.step) % self.log_interval == 0:
                print("in if ")

                # Reset test metrics
                self.val_loss.reset_states()
                self.val_accuracy.reset_states()

                for val_images, val_labels in self.ds_val:
                    self.val_step(val_images, val_labels)

<<<<<<< HEAD
                template = 'Step {}, Loss: {}, Accuracy: {}, Validation Loss: {}, Validation Accuracy: {}'
                logging.info(template.format(int(self.checkpoint.step),
                                             self.train_loss.result(),
                                             self.train_accuracy.result() * 100,
                                             self.val_loss.result(),
                                             self.val_accuracy.result() * 100))
                
=======
                template = "Step {}, Loss: {}, Accuracy: {}, Validation Loss: {}, Validation Accuracy: {}"
                logging.info(
                    template.format(
                        int(self.checkpoint.step),
                        self.train_loss.result(),
                        self.train_accuracy.result() * 100,
                        self.val_loss.result(),
                        self.val_accuracy.result() * 100,
                    )
                )

                # Write summary to tensorboard
                # ...

>>>>>>> REMOVED_KEY
                # Reset train metrics
                self.train_loss.reset_states()
                self.train_accuracy.reset_states()

                yield self.val_accuracy.result().numpy()

            if int(self.checkpoint.step) % self.ckpt_interval == 0:
<<<<<<< HEAD
                logging.info(f'Saving checkpoint to {self.run_paths["path_ckpts_train"]}.')
                # Save checkpoint
                self.checkpoint_manager.save()

            if int(self.checkpoint.step) % self.total_steps == 0:
                logging.info(f'Finished training after {int(self.checkpoint.step)} steps.')
                # Save final checkpoint
                self.checkpoint_manager.save()
                return self.val_accuracy.result().numpy()
=======
                logging.info(
                    f'Saving checkpoint to {self.run_paths["path_ckpts_train"]}.'
                )
                # Save checkpoint
                # ...
                self.checkpoint_manager.save()

            if int(self.checkpoint.step) % self.total_steps == 0:
                logging.info(
                    f"Finished training after {int(self.checkpoint.step)} steps."
                )
                # Save final checkpoint
                # ...
                self.checkpoint_manager.save()
                return self.val_accuracy.result().numpy()
>>>>>>> REMOVED_KEY
