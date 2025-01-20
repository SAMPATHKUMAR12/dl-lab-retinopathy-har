<<<<<<< HEAD
import tensorflow as tf
import numpy as np
import os
import gin
import logging
from input_pipeline.preprocessing import normalize_data

@gin.configurable
def load(name, raw_data_dir, labels_file_path, window_length, window_shift, train_users, val_users, test_users):
    if name == "hapt":
        logging.info(f"Preparing dataset {name}...")

        # Load labels
        labels = np.loadtxt(labels_file_path, dtype=int)



        # load and map sensor data per experiment
        def load_experiment_data(exp_id, user_id):
            acc_file = f"acc_exp{exp_id:02d}_user{user_id:02d}.txt"
            gyro_file = f"gyro_exp{exp_id:02d}_user{user_id:02d}.txt"
            acc_path = os.path.join(raw_data_dir, acc_file)
            gyro_path = os.path.join(raw_data_dir, gyro_file)

            if os.path.exists(acc_path) and os.path.exists(gyro_path):
                acc_data = np.loadtxt(acc_path)
                gyro_data = np.loadtxt(gyro_path)
                # Combine into 6-channel data
                combined_data = np.hstack((acc_data, gyro_data))  
                # Normalize data
                return normalize_data(combined_data)
            else:
                return None

        # Organize data per user for train, validation, and test sets
        def split_data_by_users():
            train_data, val_data, test_data = {}, {}, {}
            train_labels, val_labels, test_labels = {}, {}, {}

            for exp_id, user_id, activity, start, end in labels:
                key = (user_id, exp_id)
                #TODO:add comment about the users
                if key not in train_data and user_id in train_users:
                    train_data[key] = load_experiment_data(exp_id, user_id)
                    train_labels[key] = np.zeros((train_data[key].shape[0],),dtype=int) if train_data[key] is not None else None

                if key not in val_data and user_id in val_users:
                    val_data[key] = load_experiment_data(exp_id, user_id)
                    val_labels[key] = np.zeros((val_data[key].shape[0],),dtype=int) if val_data[key] is not None else None
                
                if key not in test_data and user_id in test_users:
                    test_data[key] = load_experiment_data(exp_id, user_id)
                    test_labels[key] = np.zeros((test_data[key].shape[0],),dtype=int) if test_data[key] is not None else None
                
                # Update labels if data exists
                if user_id in train_users and train_labels.get(key) is not None:
                    train_labels[key][start-1:end] = activity
                elif user_id in val_users and val_labels.get(key) is not None:
                    val_labels[key][start-1:end] = activity
                elif user_id in test_users and test_labels.get(key) is not None:
                    test_labels[key][start-1:end] = activity

            return (
                flatten_data_labels(train_data, train_labels),
                flatten_data_labels(val_data, val_labels),
                flatten_data_labels(test_data, test_labels)
            )

        (train_data, train_labels), (val_data, val_labels), (test_data, test_labels) = split_data_by_users()


        # Create sliding windows
        train_windows, train_window_labels = create_sliding_windows(train_data, train_labels, window_length, window_shift)
        val_windows, val_window_labels = create_sliding_windows(val_data, val_labels, window_length, window_shift)
        test_windows, test_window_labels = create_sliding_windows(test_data, test_labels, window_length, window_shift)


        # Convert train, validation, and test sets to tf.data.Dataset
        train_dataset = tf.data.Dataset.from_tensor_slices((train_windows, train_window_labels))
        val_dataset = tf.data.Dataset.from_tensor_slices((val_windows, val_window_labels))
        test_dataset = tf.data.Dataset.from_tensor_slices((test_windows, test_window_labels))


        #print statments about datset info
        print(f"Min label: {test_window_labels.min()}, Max label: {test_window_labels.max()}")
        class_labels = np.unique(test_window_labels)
        print(class_labels)
        num_classes = len(class_labels)
        print(num_classes)
        unique, counts = np.unique(test_window_labels, return_counts=True)
        print(dict(zip(unique, counts)))


        # ds_info dict
        ds_info = create_ds_info(
            num_classes = num_classes,
            input_shape = (window_length, 6),
            class_labels = class_labels
        )
        print(ds_info)

        return prepare(train_dataset, val_dataset, test_dataset, ds_info)



# prepare dataset
@gin.configurable
def prepare(train_dataset, val_dataset, test_dataset, ds_info, batch_size):
    AUTOTUNE = tf.data.AUTOTUNE  
    train_dataset = (
        train_dataset
        .shuffle(buffer_size=1000)  
        .batch(batch_size)          
        .repeat()                   
        .prefetch(tf.data.AUTOTUNE)
    )
    val_dataset = (
        val_dataset
        .batch(batch_size)
        .prefetch(AUTOTUNE)
    )
    test_dataset = (
        test_dataset
        .batch(batch_size)
        .prefetch(AUTOTUNE)
    )
    return train_dataset, val_dataset, test_dataset, ds_info



# create sliding windows
def create_sliding_windows(data, labels, window_size, window_shift):
    """
    Create sliding windows and corresponding labels.
    """
    windows = []
    window_labels = []
    for start in range(0, len(data) - window_size + 1, window_shift):
        end = start + window_size
        windows.append(data[start:end])
        window_labels.append(np.bincount(labels[start:end].astype(int)).argmax())
    return np.array(windows), np.array(window_labels)



# Convert the dictionaries into flat lists for data and labels
def flatten_data_labels(data_dict, labels_dict):
    data = [data_dict[key] for key in data_dict if data_dict[key] is not None]
    labels = [labels_dict[key] for key in labels_dict if labels_dict[key] is not None]
    return np.vstack(data), np.hstack(labels)



# dataset information dict
def create_ds_info(**kwargs):
    return {key: value for key, value in kwargs.items()}



=======
import os
import logging
import gin
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report


@gin.configurable
def load(name, raw_data_dir, labels_file_path, sequence_length):
    if name == "hapt":
        logging.info(f"Preparing dataset {name}...")

        # Process raw data into segments and labels with user-based splits
        def process_all_files(raw_data_dir, labels_file_path, sequence_length):
            labels = pd.read_csv(
                labels_file_path,
                delim_whitespace=True,
                header=None,
                names=["Experiment", "User", "Activity", "Start", "End"],
            )

            # Splitting data based on user IDs
            train_users = list(range(1, 22))  # Users 1 to 21
            val_users = list(range(28, 31))  # Users 28 to 30
            test_users = list(range(22, 28))  # Users 22 to 27

            # Initialize containers
            X_train, y_train = [], []
            X_val, y_val = [], []
            X_test, y_test = [], []

            # Function to allocate segments based on user split
            def allocate_segments(user_id, segment, activity):
                if user_id in train_users:
                    X_train.append(segment)
                    y_train.append(activity)
                elif user_id in val_users:
                    X_val.append(segment)
                    y_val.append(activity)
                elif user_id in test_users:
                    X_test.append(segment)
                    y_test.append(activity)

            for experiment_id in labels["Experiment"].unique():
                for user_id in labels[labels["Experiment"] == experiment_id][
                    "User"
                ].unique():
                    print(f"Processing Experiment {experiment_id}, User {user_id}")

                    acc_file = f"{raw_data_dir}/acc_exp{experiment_id:02d}_user{user_id:02d}.txt"
                    gyro_file = f"{raw_data_dir}/gyro_exp{experiment_id:02d}_user{user_id:02d}.txt"

                    if not os.path.exists(acc_file) or not os.path.exists(gyro_file):
                        print(
                            f"Missing files for Experiment {experiment_id}, User {user_id}"
                        )
                        continue

                    acc_data = pd.read_csv(acc_file, delim_whitespace=True, header=None)
                    gyro_data = pd.read_csv(
                        gyro_file, delim_whitespace=True, header=None
                    )
                    combined_data = pd.concat([acc_data, gyro_data], axis=1)

                    # Filter labels for this experiment and user
                    experiment_labels = labels[
                        (labels["Experiment"] == experiment_id)
                        & (labels["User"] == user_id)
                    ]

                    for _, row in experiment_labels.iterrows():
                        activity = row["Activity"]
                        start_idx = row["Start"] - 1  # Adjust to zero-based indexing
                        end_idx = row["End"]

                        # Extract labeled window
                        window = combined_data.iloc[start_idx:end_idx]

                        # Split window into sequences
                        for i in range(
                            0, len(window) - sequence_length + 1, sequence_length
                        ):
                            segment = window.iloc[i : i + sequence_length].copy().values
                            allocate_segments(user_id, segment, activity)

            if not X_train or not X_val or not X_test:
                raise ValueError(
                    "No data segments were processed. Check your raw data and labels."
                )

            # Convert to NumPy arrays
            X_train, y_train = np.array(X_train), np.array(y_train)
            X_val, y_val = np.array(X_val), np.array(y_val)
            X_test, y_test = np.array(X_test), np.array(y_test)

            return X_train, y_train, X_val, y_val, X_test, y_test

        # Process dataset
        X_train, y_train, X_val, y_val, X_test, y_test = process_all_files(
            raw_data_dir, labels_file_path, sequence_length
        )

        print(X_train)
        print(y_train)
        print(len(X_train))
        print(X_train.shape)
        print(len(y_train))
        print(y_train.shape)

        # Normalize the training data and compute mean/std
        X_train, train_mean, train_std = normalize_data(X_train)
        # Normalize the validation and test data using the training mean/std
        X_val, _, _ = normalize_data(X_val, mean=train_mean, std=train_std)
        X_test, _, _ = normalize_data(X_test, mean=train_mean, std=train_std)

        # Adjust the labels to start from 0
        y_train = y_train - 1
        y_val = y_val - 1
        y_test = y_test - 1

        # One-hot encode labels
        y_train_onehot = to_categorical(y_train, num_classes=12)
        y_val_onehot = to_categorical(y_val, num_classes=12)
        y_test_onehot = to_categorical(y_test, num_classes=12)

        # Create TensorFlow datasets
        def create_tf_dataset(X, y):
            return (
                tf.data.Dataset.from_tensor_slices((X, y))
                .shuffle(buffer_size=1000)
                .batch(32)
                .prefetch(tf.data.AUTOTUNE)
            )

        train_dataset = create_tf_dataset(X_train, y_train_onehot)
        val_dataset = create_tf_dataset(X_val, y_val_onehot)
        test_dataset = create_tf_dataset(X_test, y_test_onehot)

        # Repeat the train dataset indefinitely
        train_dataset = train_dataset.repeat(-1)

        print("Unique labels in y_train:", np.unique(y_train))
        print("Unique labels in y_val:", np.unique(y_val))
        print("Unique labels in y_test:", np.unique(y_test))

    return train_dataset, val_dataset, test_dataset


def normalize_data(X, mean=None, std=None):
    if mean is None or std is None:
        # Calculate mean and std for each channel across the entire dataset
        mean = X.mean(axis=(0, 1), keepdims=True)
        std = X.std(axis=(0, 1), keepdims=True)
    # Normalize data (avoid division by zero)
    X_normalized = (X - mean) / (std + 1e-8)
    return X_normalized, mean, std
>>>>>>> REMOVED_KEY
