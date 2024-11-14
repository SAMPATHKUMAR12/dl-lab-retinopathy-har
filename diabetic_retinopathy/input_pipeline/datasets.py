import gin
import logging
import tensorflow as tf
import tensorflow_datasets as tfds
import pandas as pd
from input_pipeline.preprocessing import preprocess, augment
import os
import matplotlib.pyplot as plt


@gin.configurable
def load(
    name,
    train_dir,
    test_dir,
    train_csv_path,
    test_csv_path,
    batch_size,
):
    if name == "idrid":
        logging.info(f"Preparing dataset {name}...")

        # Load CSV files containing labels
        train_labels_df = pd.read_csv(train_csv_path)
        test_labels_df = pd.read_csv(test_csv_path)

        # Creat label dictionaries
        train_label_dict = {
            f"{filename}.jpg": label
            for filename, label in zip(
                train_labels_df["Image name"], train_labels_df["Retinopathy grade"]
            )
        }
        test_label_dict = {
            f"{filename}.jpg": label
            for filename, label in zip(
                test_labels_df["Image name"], test_labels_df["Retinopathy grade"]
            )
        }

        # Create label lookup table
        label_lookup = tf.lookup.StaticHashTable(
            tf.lookup.KeyValueTensorInitializer(
                keys=tf.constant(list(train_label_dict.keys()), dtype=tf.string),
                values=tf.constant(list(train_label_dict.values()), dtype=tf.int32),
                key_dtype=tf.string,
                value_dtype=tf.int32,
            ),
            default_value=-1,
        )

        def load_image_and_label(img_path):
            img = tf.io.read_file(img_path)
            img = tf.image.decode_jpeg(img, channels=3)
            img = preprocess(img)
            filename = tf.strings.split(img_path, os.sep)[-1]
            label = label_lookup.lookup(filename)
            return img, label

        def create_dataset(images_dir, label_dict):
            image_paths = [
                os.path.join(images_dir, fname)
                for fname in os.listdir(images_dir)
                if fname in label_dict
            ]
            image_paths = tf.convert_to_tensor(image_paths, dtype=tf.string)
            # Create TensorFlow dataset
            dataset = tf.data.Dataset.from_tensor_slices(image_paths)
            # Apply image preprocessing
            dataset = dataset.map(
                load_image_and_label, num_parallel_calls=tf.data.AUTOTUNE
            )
            dataset = (
                dataset.shuffle(buffer_size=10000)
                .batch(batch_size)
                .prefetch(buffer_size=tf.data.AUTOTUNE)
            )
            return dataset

        # Create datasets
        # Create the dataset
        ds_train = create_dataset(train_dir, train_label_dict)

        # Materialize the dataset into a list of elements (images, labels)
        train_data = list(ds_train)  # Materializing the dataset to a list

        # Check dataset size before split
        print("Dataset size (before split):", len(train_data))

        # Define validation split size
        validation_split = 0.2
        validation_size = int(len(train_data) * validation_split)
        train_size = len(train_data) - validation_size

        # Split the dataset into train and validation
        ds_val = train_data[:validation_size]  # First 'validation_size' elements
        ds_train = train_data[validation_size:]  # Remaining elements for training

        # Check the size of each split
        print("Validation Dataset size (after split):", len(ds_val))
        print("Train Dataset size (after split):", len(ds_train))

        # Convert back to tf.data.Dataset if necessary
        ds_val = tf.data.Dataset.from_tensor_slices(ds_val)
        ds_val = ds_val.map(
            lambda image, label: (
                tf.cast(image, tf.float32),
                tf.cast(label, tf.float32),
            )
        )

        ds_train = tf.data.Dataset.from_tensor_slices(ds_train)

        # Create test dataset
        ds_test = create_dataset(test_dir, test_label_dict)

        # Dataset information
        ds_info = {
            "train_size": train_size,
            "validation_size": validation_size,
            "test_size": len(test_label_dict),
            "num_classes": len(set(train_label_dict.values())),
        }

        # Print dataset information
        print(f"Training set size: {ds_info['train_size']}")
        print(f"Validation set size: {ds_info['validation_size']}")
        print(f"Test set size: {ds_info['test_size']}")
        print(f"Number of classes: {ds_info['num_classes']}")
        print(len(ds_test))  # Number of batches

        # Verify by displaying a batch of images and labels from the validation dataset
        for images, labels in ds_train.take(1):
            print("Validation batch of images shape:", images.shape)
            print("Validation batch of labels shape:", labels.shape)

        return prepare(ds_train, ds_val, ds_test, ds_info)

    else:
        raise ValueError


@gin.configurable
def prepare(ds_train, ds_val, ds_test, ds_info, batch_size, caching):
    # Prepare training dataset
    ds_train = ds_train.map(
        preprocess, num_parallel_calls=tf.data.experimental.AUTOTUNE
    )
    if caching:
        ds_train = ds_train.cache()
    ds_train = ds_train.map(augment, num_parallel_calls=tf.data.experimental.AUTOTUNE)
    ds_train = ds_train.shuffle(buffer_size=10000)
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

    return ds_train, ds_val, ds_test, ds_info
