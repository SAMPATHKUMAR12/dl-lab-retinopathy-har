import gin
import logging
import tensorflow as tf
import tensorflow_datasets as tfds
import pandas as pd
import os
import matplotlib.pyplot as plt
from input_pipeline.preprocessing import preprocess, augment

@gin.configurable
def load(name, train_image_dir, test_image_dir, train_labels_path, test_labels_path, validation_split):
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

        # Balance class distribution
        train_class_distribution = get_class_distribution(ds_train)
        ds_train = oversample(ds_train, train_class_distribution)

        # get unique class labels
        unique_labels = get_unique_labels(ds_train)

        # ds_info dict
        ds_info = create_ds_info(
            train_dataset_size = get_dataset_size(ds_train),
            validation_dataset_size= get_dataset_size(ds_val),
            test_dataset_size = get_dataset_size(ds_test)
        )
        # Adding new elements dynamically to ds_info
        ds_info.update(create_ds_info(class_lables=unique_labels, num_classes=len(unique_labels)))

        return prepare(ds_train, ds_val, ds_test, ds_info)

    else:
        raise ValueError(f"Dataset {name} is not supported.")
    

@gin.configurable
def prepare(ds_train, ds_val, ds_test, ds_info, batch_size, caching):
    # Prepare training dataset
    ds_train = ds_train.map(
        preprocess, num_parallel_calls=tf.data.experimental.AUTOTUNE)
    if caching:
        ds_train = ds_train.cache()
    ds_train = ds_train.map(
        augment, num_parallel_calls=tf.data.experimental.AUTOTUNE)
    ds_train = ds_train.shuffle(400)
    ds_train = ds_train.batch(batch_size)
    ds_train = ds_train.repeat(-1)
    ds_train = ds_train.prefetch(tf.data.experimental.AUTOTUNE)

    # Prepare validation dataset
    ds_val = ds_val.map(
        preprocess, num_parallel_calls=tf.data.experimental.AUTOTUNE)
    ds_val = ds_val.batch(batch_size)
    if caching:
        ds_val = ds_val.cache()
    ds_val = ds_val.prefetch(tf.data.experimental.AUTOTUNE)

    # Prepare test dataset
    ds_test = ds_test.map(
        preprocess, num_parallel_calls=tf.data.experimental.AUTOTUNE)
    ds_test = ds_test.batch(batch_size)
    if caching:
        ds_test = ds_test.cache()
    ds_test = ds_test.prefetch(tf.data.experimental.AUTOTUNE)

    #image shape and print ds_info
    image_shape(ds_train, ds_info)

    #display images with labels
    diplay_images(ds_train, "Training Dataset")
    diplay_images(ds_val, "Validation Dataset")
    diplay_images(ds_test, "Test Dataset")

    return ds_train, ds_val, ds_test, ds_info


def create_tf_dataset(image_dir, labels_df):
    image_paths = tf.constant([os.path.join(image_dir, fname + ".jpg") for fname in labels_df['Image name']])
    labels = tf.constant(labels_df['Retinopathy grade'].apply(lambda x: 0 if x in [0, 1] else 1).values)
    def load_image_and_label(path, label):
        image = tf.io.read_file(path)
        image = tf.image.decode_png(image, channels=3)
        return image, label
    dataset = tf.data.Dataset.from_tensor_slices((image_paths, labels))
    dataset = dataset.map(load_image_and_label, num_parallel_calls=tf.data.experimental.AUTOTUNE)
    return dataset


def image_shape(dataset, ds_info):
    for images, labels in dataset.take(1):
        ds_info.update(create_ds_info(image_shape=images[0].shape, batch_shape=images.shape))
        for k,v in ds_info.items():
            print(f"{k} : {v}")


def diplay_images(dataset, dataset_name="Dataset"):
    for images, labels in dataset.take(1):  
        image = images[0]  
        label = labels[0]
        # Display the image
        plt.imshow(image.numpy())  
        plt.axis('off')  
        plt.title(f"{dataset_name} - Label: {label.numpy()}") 
        plt.show()


def create_ds_info(**kwargs):
    return {key: value for key, value in kwargs.items()}


def get_unique_labels(dataset):
    all_labels = dataset.map(lambda _, label: label) 
    unique_labels = tf.unique(tf.stack(list(all_labels.as_numpy_iterator()))).y
    return unique_labels.numpy().tolist()


def get_class_distribution(dataset):
    class_counts = {0: 0, 1: 0}
    for _, label in dataset:
        class_counts[label.numpy()] += 1
    return class_counts


def get_dataset_size(dataset):
    return sum(1 for _ in dataset)


def oversample(dataset, target_class_counts):
    # Separate datasets for each class
    class_0_samples = dataset.filter(lambda _, label: label == 0)
    class_1_samples = dataset.filter(lambda _, label: label == 1)
    # Get the target counts for oversampling
    max_count = max(target_class_counts.values())
    # Oversample minority class
    class_0_oversampled = class_0_samples.repeat().take(max_count)
    class_1_oversampled = class_1_samples.repeat().take(max_count)
    # Combine datasets and shuffle
    balanced_dataset = class_0_oversampled.concatenate(class_1_oversampled)
    return balanced_dataset.shuffle(400)



# # Define your augmentation function (e.g., random flip, rotation)
# def augment_fn(image):
#     image = tf.image.random_flip_left_right(image)
#     image = tf.image.random_brightness(image, max_delta=0.1)
#     image = tf.image.random_contrast(image, lower=0.9, upper=1.1)
#     return image


