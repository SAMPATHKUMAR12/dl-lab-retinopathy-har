import gin
import logging
import tensorflow as tf
import tensorflow_datasets as tfds
import pandas as pd
import os
import matplotlib.pyplot as plt
from input_pipeline.preprocessing import preprocess, augment

@gin.configurable
def load(name, train_image_dir, test_image_dir, train_labels_path, test_labels_path):
    if name == "idrid":
        logging.info(f"Preparing dataset {name}...")
        # ...

        # Load labels
        train_labels = pd.read_csv(train_labels_path)
        test_labels = pd.read_csv(test_labels_path)

        # Create TensorFlow datasets
        ds_train = create_tf_dataset(
            train_image_dir, train_labels)
        ds_test = create_tf_dataset(
            test_image_dir, test_labels)

        # Split train into training and validation sets
        validation_split = 0.2
        total_train_samples = len(train_labels)
        val_size = int(total_train_samples * validation_split)

        ds_val = ds_train.take(val_size)
        ds_train = ds_train.skip(val_size)



        # Count the number of images in the validation dataset
        val_size_after_split = sum(1 for _ in ds_val)
        print(f"Total number of images in the validation dataset: {val_size_after_split}")

        # Print remaining training dataset size
        train_size_after_split = sum(1 for _ in ds_train)
        print(f"Total number of images remaining in the training dataset after split: {train_size_after_split}")

        # Create ds_info with correct structure
        ds_info = {
            "train_num_examples": total_train_samples - val_size,
            "validation_num_examples": val_size,
            "test_num_examples": len(test_labels),
            "image_shape": (256,256,3),
            "num_classes": 2
        }
        print(ds_info)
        return prepare(ds_train, ds_val, ds_test, ds_info)
    
    elif name == "mnist":
        logging.info(f"Preparing dataset {name}...")
        (ds_train, ds_val, ds_test), ds_info = tfds.load(
            'mnist',
            split=['train[:90%]', 'train[90%:]', 'test'],
            shuffle_files=True,
            as_supervised=True,
            with_info=True,
            data_dir=data_dir
        )

        return prepare(ds_train, ds_val, ds_test, ds_info)

    else:
        raise ValueError(f"Dataset {name} is not supported.")
    

def create_tf_dataset(image_dir, labels_df):
    """
    Creates a TensorFlow dataset from image directory and labels DataFrame.
    Converts labels: 0,1 -> 0 and 2,3,4 -> 1.
    """
    image_paths = [os.path.join(image_dir, fname + ".jpg") for fname in labels_df['Image name']]
    print(image_paths)
    
    # Map labels: 0,1 -> 0 and 2,3,4 -> 1
    labels = labels_df['Retinopathy grade'].apply(lambda x: 0 if x in [0, 1] else 1).values

    # Check label transformation
    print(labels_df['Retinopathy grade'])  # Original labels
    print(labels_df['Retinopathy grade'].apply(lambda x: 0 if x in [0, 1] else 1))  # Transformed labels

    def load_image_and_label(path, label):
        image = tf.io.read_file(path)
        image = tf.image.decode_png(image, channels=3)
        return image, label

    dataset = tf.data.Dataset.from_tensor_slices((image_paths, labels))
    dataset = dataset.map(load_image_and_label, num_parallel_calls=tf.data.experimental.AUTOTUNE)
    return dataset

        

@gin.configurable
def prepare(ds_train, ds_val, ds_test, ds_info, batch_size, caching):
    # Prepare training dataset
    ds_train = ds_train.map(
        preprocess, num_parallel_calls=tf.data.experimental.AUTOTUNE)
    if caching:
        ds_train = ds_train.cache()
    ds_train = ds_train.map(
        augment, num_parallel_calls=tf.data.experimental.AUTOTUNE)
    ds_train = ds_train.shuffle(330)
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

    for images, labels in ds_train.take(1):  # Take the first batch
        image = images[0]  # Get the first image from the batch (you can modify to get any image)
        label = labels[0]
        plt.imshow(image.numpy())  # Convert tensor to numpy array for display
        plt.axis('off')  # Hide axes
        plt.title(f"Label: {label.numpy()}") 
        plt.show()  # Display the image

        # Print the pixel values of the image (the shape and the actual pixel values)
        print(f"Image Shape: {image.shape}")
        print(f"Pixel values of the image:\n{image.numpy()}")

        print("Shape of image batch:", images.shape)  # Shape of the entire batch
        print("Shape of a single image:", image.shape)  # Shape of a single image in the batch
        print("Shape of labels batch:", labels.shape)  # Shape of the entire label batch
        print("Shape of a single label:", label.shape)  # Shape of a single label


    for images, labels in ds_val.take(1):  # Take the first batch
        image = images[0]  # Get the first image from the batch (you can modify to get any image)
        label = labels[0]
        plt.imshow(image.numpy())  # Convert tensor to numpy array for display
        plt.axis('off')  # Hide axes
        plt.title(f"Label: {label.numpy()}") 
        plt.show()  # Display the image

        # Get image dimensions
        height, width, channels = image.shape  # Assuming image is (H, W, C)

        # Calculate center coordinates
        center_h = height // 2
        center_w = width // 2

        # Print the pixel value at the center
        print(f"Pixel value at the center ({center_h}, {center_w}): {image.numpy()[center_h, center_w]}")

        # Optionally print a 3x3 grid of pixels around the center
        grid_size = 1  # Radius around the center
        center_region = image.numpy()[center_h-grid_size:center_h+grid_size+1, center_w-grid_size:center_w+grid_size+1]
        print(f"3x3 pixel region around the center:\n{center_region}")

        print("Shape of image batch:", images.shape)  # Shape of the entire batch
        print("Shape of a single image:", image.shape)  # Shape of a single image in the batch
        print("Shape of labels batch:", labels.shape)  # Shape of the entire label batch
        print("Shape of a single label:", label.shape)  # Shape of a single label



    for images, labels in ds_test.take(1):  # Take the first batch
        image = images[0]  # Get the first image from the batch (you can modify to get any image)
        label = labels[0]
        plt.imshow(image.numpy())  # Convert tensor to numpy array for display
        plt.axis('off')  # Hide axes
        plt.title(f"Label: {label.numpy()}") 
        plt.show()  # Display the image

        # Get image dimensions
        height, width, channels = image.shape  # Assuming image is (H, W, C)

        # Calculate center coordinates
        center_h = height // 2
        center_w = width // 2

        # Print the pixel value at the center
        print(f"Pixel value at the center ({center_h}, {center_w}): {image.numpy()[center_h, center_w]}")

        # Optionally print a 3x3 grid of pixels around the center
        grid_size = 1  # Radius around the center
        center_region = image.numpy()[center_h-grid_size:center_h+grid_size+1, center_w-grid_size:center_w+grid_size+1]
        print(f"3x3 pixel region around the center:\n{center_region}")

        print("Shape of image batch:", images.shape)  # Shape of the entire batch
        print("Shape of a single image:", image.shape)  # Shape of a single image in the batch
        print("Shape of labels batch:", labels.shape)  # Shape of the entire label batch
        print("Shape of a single label:", label.shape)  # Shape of a single label


    return ds_train, ds_val, ds_test, ds_info