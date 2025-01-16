import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="tensorflow")

import tensorflow as tf
tf.config.run_functions_eagerly(True)
from matplotlib.patches import Patch

import gin
import logging
from absl import app, flags
from train import Trainer
from evaluation.eval import evaluate
from input_pipeline import datasets
from utils import utils_params, utils_misc
from models.architectures import  lstm_model
# from visualization.gradcam import GradCam
import matplotlib.pyplot as plt
import numpy as np

FLAGS = flags.FLAGS
flags.DEFINE_boolean('train', False, 'Specify whether to train or evaluate a model.')

def main(argv):

    # generate folder structures
    run_paths = utils_params.gen_run_folder()

    # set loggers
    utils_misc.set_loggers(run_paths['path_logs_train'], logging.INFO)

    # gin-config
    gin.parse_config_files_and_bindings(['configs/config.gin'], [])

    utils_params.save_config(run_paths['path_gin'], gin.config_str())

    checkpoint = r"/home/RUS_CIP/st190241/dl-lab-24w-team03/experiments/run_2025-01-16T22-34-39-399771/ckpts"

    # setup pipeline
    ds_train, ds_val, ds_test = datasets.load()


    # model
    model = lstm_model(input_shape=(100, 6),sequence_length=50, n_classes=12)
    model.summary()



    if FLAGS.train:
        trainer = Trainer(model, ds_train, ds_val, run_paths)
        for _ in trainer.train():
            continue
    else:
        evaluate(model,
                 checkpoint,
                 ds_test,
                 run_paths)
        print("heloooooooooooooooooooooooooooooooooooooooooooooooooooooooooooooooooooo")


        def visualize_sensor_data_with_labels(data, labels, sequence_length, output_path="sensor_visualization.png"):
            """
            Visualize accelerometer and gyroscope signals with activity labels.
            
            Args:
                data (numpy array): Sensor data with accelerometer (columns 0-2) and gyroscope (columns 3-5).
                labels (numpy array): Activity labels corresponding to the sequence.
                sequence_length (int): Length of the sequence for labeling and segmentation.
                output_path (str): Path to save the visualization image.
            """
            # Create time axis
            time = np.arange(0, data.shape[0])

            # Separate accelerometer and gyroscope data
            acc_data = data[:, :3]
            gyro_data = data[:, 3:6]

            # Define activity colors
            activity_colors = [
                "red", "green", "blue", "orange", "purple", "pink", "cyan", "lime", "brown", "yellow", "magenta", "grey"
            ]
            activity_names = [
                "WALKING", "WALKING_UPSTAIRS", "WALKING_DOWNSTAIRS", "SITTING", "STANDING", "LAYING",
                "STAND_TO_SIT", "SIT_TO_STAND", "SIT_TO_LIE", "LIE_TO_SIT", "STAND_TO_LIE", "LIE_TO_STAND"
            ]
            
            # Create legend elements
            legend_elements = [Patch(facecolor=color, label=activity) for color, activity in zip(activity_colors, activity_names)]

            # Plot accelerometer data
            plt.figure(figsize=(20, 12))
            plt.subplot(2, 1, 1)
            plt.plot(time, acc_data[:, 0], label='Acc X', color='blue', alpha=0.7)
            plt.plot(time, acc_data[:, 1], label='Acc Y', color='orange', alpha=0.7)
            plt.plot(time, acc_data[:, 2], label='Acc Z', color='green', alpha=0.7)
            plt.title("Accelerometer")
            plt.xlabel("Time")
            plt.ylabel("Acceleration")
            plt.legend()
            
            # Add activity labels as background
            for i, label in enumerate(labels):
                start = i * sequence_length
                end = start + sequence_length
                plt.axvspan(start, end, color=activity_colors[label], alpha=0.3)

            # Plot gyroscope data
            plt.subplot(2, 1, 2)
            plt.plot(time, gyro_data[:, 0], label='Gyro X', color='blue', alpha=0.7)
            plt.plot(time, gyro_data[:, 1], label='Gyro Y', color='orange', alpha=0.7)
            plt.plot(time, gyro_data[:, 2], label='Gyro Z', color='green', alpha=0.7)
            plt.title("Gyroscope")
            plt.xlabel("Time")
            plt.ylabel("Angular Velocity")
            plt.legend()

            # Add activity labels as background
            for i, label in enumerate(labels):
                start = i * sequence_length
                end = start + sequence_length
                plt.axvspan(start, end, color=activity_colors[label], alpha=0.3)

            # Add legend
            plt.figlegend(handles=legend_elements, loc='lower center', ncol=6, fontsize=10)

            # Save the plot
            plt.tight_layout(rect=[0, 0.1, 1, 0.95])  # Adjust layout to fit legend
            plt.savefig(output_path, dpi=300)
            plt.close()
            print(f"Visualization saved as {output_path}")



        def extract_data_from_tf_dataset(tf_dataset, num_samples=2000):
            """
            Extract data and labels from a TensorFlow dataset for visualization.
            
            Args:
                tf_dataset (tf.data.Dataset): The dataset to extract data from.
                num_samples (int): Number of samples to extract for visualization.
            
            Returns:
                X (numpy array): Sensor data with shape (num_samples, 6).
                y (numpy array): Corresponding activity labels with shape (num_samples / sequence_length, ).
            """
            X = []
            y = []
            
            for data, labels in tf_dataset.take(num_samples // 32):  # Assuming batch size = 32
                X.append(data.numpy())
                y.append(labels.numpy())
            
            # Flatten the lists into NumPy arrays
            X = np.concatenate(X, axis=0)
            y = np.argmax(np.concatenate(y, axis=0), axis=1)  # Convert one-hot labels to integers
            
            return X, y


        # Extract data from `ds_test`
        X_test_data, y_test_data = extract_data_from_tf_dataset(ds_test, num_samples=2000)
        print(X_test_data)
        print(y_test_data+1)
        print(y_test_data)
        print(X_test_data.shape)
        print(y_test_data.shape)

        # Visualize the data
        sequence_length = 50  # Assuming this is the sequence length in your dataset
        visualize_sensor_data_with_labels(
            X_test_data[:2000],  # Use first 2000 samples for visualization
            y_test_data[:2000 // sequence_length],  # Match the number of labels to sequences
            sequence_length=sequence_length,
            output_path="sensor_data_visualization_ds_test.png"
        )






if __name__ == "__main__":
    app.run(main)





