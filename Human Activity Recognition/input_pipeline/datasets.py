import tensorflow as tf
import numpy as np
import pandas as pd
import os
import matplotlib.pyplot as plt


# Load raw data from files
def load_hapt_data(acc_file, gyro_file, labels_file):
    acc_data = np.loadtxt(acc_file)
    gyro_data = np.loadtxt(gyro_file)
    labels = pd.read_csv(
        labels_file,
        sep=" ",
        header=None,
        names=["ExperimentID", "UserID", "ActivityID", "StartIdx", "EndIdx"],
    )
    return acc_data, gyro_data, labels


# Split data by user IDs
def split_hapt_data(labels, train_users, val_users, test_users):
    train_labels = labels[labels["UserID"].isin(train_users)]
    val_labels = labels[labels["UserID"].isin(val_users)]
    test_labels = labels[labels["UserID"].isin(test_users)]
    return train_labels, val_labels, test_labels


# Create TensorFlow dataset
def create_tf_dataset(acc_data, gyro_data, labels):
    def load_segment(start, end):
        acc_segment = acc_data[start:end]
        gyro_segment = gyro_data[start:end]
        return np.hstack((acc_segment, gyro_segment))

    segments = []
    activities = []
    for _, row in labels.iterrows():
        start_idx = int(row["StartIdx"]) - 1  # Convert 1-based to 0-based
        end_idx = int(row["EndIdx"])
        segments.append(load_segment(start_idx, end_idx))
        activities.append(row["ActivityID"])

    def generator():
        for segment, label in zip(segments, activities):
            yield segment, label

    dataset = tf.data.Dataset.from_generator(
        generator,
        output_signature=(
            tf.TensorSpec(shape=(None, 6), dtype=tf.float32),
            tf.TensorSpec(shape=(), dtype=tf.int32),
        ),
    )
    return dataset


# Preprocessing function
def preprocess(segment, label):
    segment = tf.image.per_image_standardization(segment)  # Normalize
    label = tf.one_hot(label - 1, depth=12)  # One-hot encode activity ID
    return segment, label


# Augmentation function
def augment(segment, label):
    segment = tf.image.random_flip_left_right(segment)
    noise = tf.random.normal(shape=tf.shape(segment), mean=0.0, stddev=0.01)
    segment += noise
    return segment, label


# Prepare dataset for training
def prepare_dataset(dataset, batch_size, shuffle_buffer, augment_data=False):
    dataset = dataset.map(preprocess, num_parallel_calls=tf.data.experimental.AUTOTUNE)
    if augment_data:
        dataset = dataset.map(augment, num_parallel_calls=tf.data.experimental.AUTOTUNE)
    dataset = dataset.shuffle(shuffle_buffer)
    dataset = dataset.batch(batch_size).prefetch(tf.data.experimental.AUTOTUNE)
    return dataset


# Visualize data samples
def visualize_samples(dataset, num_samples=5):
    for segment, label in dataset.take(num_samples):
        plt.plot(segment.numpy())
        plt.title(f"Activity: {tf.argmax(label).numpy() + 1}")
        plt.show()


# Load data
acc_file = "acc_exp01_user01.txt"
gyro_file = "gyro_exp01_user01.txt"
labels_file = "labels.txt"
acc_data, gyro_data, labels = load_hapt_data(acc_file, gyro_file, labels_file)

# Define splits
train_users = list(range(1, 22))
val_users = list(range(28, 31))
test_users = list(range(22, 28))
train_labels, val_labels, test_labels = split_hapt_data(
    labels, train_users, val_users, test_users
)

# Create datasets
ds_train = create_tf_dataset(acc_data, gyro_data, train_labels)
ds_val = create_tf_dataset(acc_data, gyro_data, val_labels)
ds_test = create_tf_dataset(acc_data, gyro_data, test_labels)

# Prepare datasets
ds_train = prepare_dataset(
    ds_train, batch_size=32, shuffle_buffer=1000, augment_data=True
)
ds_val = prepare_dataset(ds_val, batch_size=32, shuffle_buffer=1000)
ds_test = prepare_dataset(ds_test, batch_size=32, shuffle_buffer=1000)

# Visualize samples
visualize_samples(ds_train)
