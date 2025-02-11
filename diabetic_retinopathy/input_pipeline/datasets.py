import gin
import logging
import tensorflow as tf
import tensorflow_datasets as tfds
import pandas as pd
import os
import matplotlib.pyplot as plt
from input_pipeline.preprocessing import preprocess, augment


@gin.configurable
def load(
    name,
    train_image_dir,
    test_image_dir,
    train_labels_path,
    test_labels_path,
    validation_split,
):
    """
    Load and preprocess the idrid dataset.
    Args:
        name (str): Name of the dataset.
        train_image_dir (str): Directory containing training images.
        test_image_dir (str): Directory containing test images.
        train_labels_path (str): Path to the CSV file with training labels.
        test_labels_path (str): Path to the CSV file with test labels.
        validation_split (float): Fraction of training data to use for validation.
    Returns:
        tuple: Prepared training, validation, and test datasets along with dataset information.
    """
    if name == "idrid":
        logging.info(f"Preparing dataset {name}...")

        # Load labels
        train_labels = pd.read_csv(train_labels_path)
        test_labels = pd.read_csv(test_labels_path)

        # Create TensorFlow datasets
        ds_train = create_tf_dataset(train_image_dir, train_labels)
        ds_test = create_tf_dataset(test_image_dir, test_labels)

        # Split train data into training and validation sets
        total_train_samples = len(train_labels)
        ds_train = ds_train.shuffle(total_train_samples, seed=42)
        val_size = int(total_train_samples * validation_split)
        ds_val = ds_train.take(val_size)
        ds_train = ds_train.skip(val_size)

        # For better output appearance
        print("------------------------------------------------------------")
        print("------------------------------------------------------------")
        print("-")
        print("-")

        # Balance class distribution
        train_class_distribution = get_class_distribution(ds_train)
        print("Class Distribution Before Balancing:", train_class_distribution)
        ds_train = oversample(ds_train, train_class_distribution)
        balanced_classes = get_class_distribution(ds_train)
        print("Class Distribution After Balancing:", balanced_classes)

        # Get unique class labels
        unique_labels = get_unique_labels(ds_train)

        # Create dataset info dictionary
        ds_info = create_ds_info(
            train_dataset_size=get_dataset_size(ds_train),
            validation_dataset_size=get_dataset_size(ds_val),
            test_dataset_size=get_dataset_size(ds_test),
        )
        ds_info.update(
            create_ds_info(class_labels=unique_labels, num_classes=len(unique_labels))
        )

        return prepare(ds_train, ds_val, ds_test, ds_info)

    else:
        raise ValueError(f"Dataset {name} is not supported.")


@gin.configurable
def prepare(ds_train, ds_val, ds_test, ds_info, batch_size, caching):
    """
    Prepare datasets by applying preprocessing, augmentation, batching, and caching.
    Args:
        ds_train (tf.data.Dataset): Training dataset.
        ds_val (tf.data.Dataset): Validation dataset.
        ds_test (tf.data.Dataset): Test dataset.
        ds_info (dict): Information about the datasets.
        batch_size (int): Batch size for training and evaluation.
        caching (bool): Whether to cache datasets for faster access.
    Returns:
        tuple: Prepared training, validation, and test datasets along with dataset information.
    """
    # Prepare training dataset
    ds_train = ds_train.map(
        preprocess, num_parallel_calls=tf.data.experimental.AUTOTUNE
    )
    if caching:
        ds_train = ds_train.cache()
    ds_train = ds_train.map(augment, num_parallel_calls=tf.data.experimental.AUTOTUNE)
    ds_train = ds_train.shuffle(400)
    ds_train = ds_train.batch(batch_size)
    ds_train = ds_train.repeat(-1)
    ds_train = ds_train.prefetch(tf.data.experimental.AUTOTUNE)

    # Prepare validation dataset
    ds_val = ds_val.map(preprocess, num_parallel_calls=tf.data.experimental.AUTOTUNE)
    ds_val = ds_val.batch(batch_size)
    if caching:
        ds_val = ds_val.cache()
    ds_val = ds_val.prefetch(tf.data.experimental.AUTOTUNE)

    # Prepare test dataset
    ds_test = ds_test.map(preprocess, num_parallel_calls=tf.data.experimental.AUTOTUNE)
    ds_test = ds_test.batch(batch_size)
    if caching:
        ds_test = ds_test.cache()
    ds_test = ds_test.prefetch(tf.data.experimental.AUTOTUNE)

    # Display dataset information and sample images
    image_shape(ds_train, ds_info)
    diplay_images(ds_train, "Training Dataset")
    diplay_images(ds_val, "Validation Dataset")
    diplay_images(ds_test, "Test Dataset")

    return ds_train, ds_val, ds_test, ds_info


def create_tf_dataset(image_dir, labels_df):
    """
    Create a TensorFlow dataset from image directory and labels DataFrame.
    Args:
        image_dir (str): Directory containing images.
        labels_df (pd.DataFrame): DataFrame containing image names and labels.
    Returns:
        tf.data.Dataset: Dataset containing images and their corresponding labels.
    """
    image_paths = tf.constant(
        [os.path.join(image_dir, fname + ".jpg") for fname in labels_df["Image name"]]
    )
    labels = tf.constant(
        labels_df["Retinopathy grade"].apply(lambda x: 0 if x in [0, 1] else 1).values
    )
    def load_image_and_label(path, label):
        image = tf.io.read_file(path)
        image = tf.image.decode_png(image, channels=3)
        return image, label
    dataset = tf.data.Dataset.from_tensor_slices((image_paths, labels))
    dataset = dataset.map(
        load_image_and_label, num_parallel_calls=tf.data.experimental.AUTOTUNE
    )
    return dataset


def image_shape(dataset, ds_info):
    """
    Update dataset information with image and batch shapes.
    Args:
        dataset (tf.data.Dataset): Dataset to extract shape information from.
        ds_info (dict): Dictionary to update with shape information.
    """
    for images, labels in dataset.take(1):
        ds_info.update(
            create_ds_info(image_shape=images[0].shape, batch_shape=images.shape)
        )
        for k, v in ds_info.items():
            print(f"{k} : {v}")


def diplay_images(dataset, dataset_name="Dataset"):
    """
    Display sample images from the dataset.
    Args:
        dataset (tf.data.Dataset): Dataset to display images from.
        dataset_name (str): Name of the dataset for display purposes.
    """
    for images, labels in dataset.take(1):
        image = images[0]
        label = labels[0]
        # Display the image
        plt.imshow(image.numpy())
        plt.axis("off")
        plt.title(f"{dataset_name} - Label: {label.numpy()}")
        plt.show()


def create_ds_info(**kwargs):
    """
    Create a dictionary with dataset information.
    Args:
        **kwargs: Key-value pairs representing dataset information.
    Returns:
        dict: Dictionary containing dataset information.
    """
    return {key: value for key, value in kwargs.items()}


def get_unique_labels(dataset):
    """
    Get unique labels from the dataset.
    Args:
        dataset (tf.data.Dataset): Dataset to extract unique labels from.
    Returns:
        list: List of unique labels.
    """
    all_labels = dataset.map(lambda _, label: label)
    unique_labels = tf.unique(tf.stack(list(all_labels.as_numpy_iterator()))).y
    return sorted(unique_labels.numpy().tolist())


def get_class_distribution(dataset):
    """
    Get the distribution of classes in the dataset.
    Args:
        dataset (tf.data.Dataset): Dataset to analyze.
    Returns:
        dict: Dictionary with class counts.
    """
    class_counts = {0: 0, 1: 0}
    for _, label in dataset:
        class_counts[label.numpy()] += 1
    return class_counts


def get_dataset_size(dataset):
    """
    Get the size of the dataset.
    Args:
        dataset (tf.data.Dataset): Dataset to analyze.
    Returns:
        int: Number of samples in the dataset.
    """
    return sum(1 for _ in dataset)


def oversample(dataset, target_class_counts):
    """
    Oversample the dataset to balance class distribution.
    Args:
        dataset (tf.data.Dataset): Dataset to balance.
        target_class_counts (dict): Dictionary with class counts to balance.
    Returns:
        tf.data.Dataset: Balanced dataset with equal class distribution.
    """
    class_0_samples = dataset.filter(lambda _, label: label == 0)
    class_1_samples = dataset.filter(lambda _, label: label == 1)
    max_count = max(target_class_counts.values())
    class_0_oversampled = class_0_samples.repeat().take(max_count)
    class_1_oversampled = class_1_samples.repeat().take(max_count)
    balanced_dataset = class_0_oversampled.concatenate(class_1_oversampled)
    return balanced_dataset.shuffle(400)
