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



