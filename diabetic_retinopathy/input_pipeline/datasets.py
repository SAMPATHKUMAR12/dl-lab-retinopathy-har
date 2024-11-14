import gin
import logging
import tensorflow as tf
import tensorflow_datasets as tfds
import pandas as pd
from input_pipeline.preprocessing import preprocess, augment
import os
import matplotlib.pyplot as plt

@gin.configurable
def load(name, train_image_dir, test_image_dir, train_labels_path, test_labels_path, batch_size):
    if name == "idrid":
        logging.info(f"Preparing dataset {name}...")
        
        # Loading label.csv files 
        train_labels_df = pd.read_csv(train_labels_path)
        test_labels_df = pd.read_csv(test_labels_path)

        # (image_id: label)
        train_labels = dict(zip(train_labels_df['Image name'], train_labels_df['Retinopathy grade']))
        test_labels = dict(zip(test_labels_df['Image name'], test_labels_df['Retinopathy grade']))

        # Preprocessing function for images
        def preprocess_image(image_path, label):
            image = tf.io.read_file(image_path)
            image = tf.image.decode_jpeg(image, channels=3)
            image = preprocess(image)
            return image, label

        # create dataset function
        def create_dataset(image_dir, labels, augment_fn=None):
            image_paths = [os.path.join(image_dir, f"{image_id}.jpg") for image_id in labels.keys()]
            image_labels = [labels[image_id] for image_id in labels.keys()]

            dataset = tf.data.Dataset.from_tensor_slices((image_paths, image_labels))
            dataset = dataset.map(lambda x, y: preprocess_image(x, y), num_parallel_calls=tf.data.AUTOTUNE)
            
            # augmentation only for training dataset
            if augment_fn:
                dataset = dataset.map(augment_fn, num_parallel_calls=tf.data.AUTOTUNE)

            
            return dataset

        # Create training, validation sets and testing datasets
        train_dataset = create_dataset(train_image_dir, train_labels, augment_fn=augment)

        train_ratio = 0.8 
        total_size = tf.data.experimental.cardinality(train_dataset).numpy()
        train_size = int(train_ratio * total_size)

        ds_train = train_dataset.take(train_size)
        ds_val = train_dataset.skip(train_size)

        ds_train = ds_train.shuffle(buffer_size=1000).batch(batch_size).prefetch(tf.data.AUTOTUNE)
        ds_val = ds_val.batch(batch_size).prefetch(tf.data.AUTOTUNE)

        test_dataset = create_dataset(test_image_dir, test_labels)
        ds_test = test_dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)

        print("Training dataset size:", tf.data.experimental.cardinality(ds_train).numpy())
        print("Validation dataset size:", tf.data.experimental.cardinality(ds_val).numpy())
        print("Test dataset size:", tf.data.experimental.cardinality(ds_test).numpy())

        for images, labels in ds_train.take(1):
            print("Image batch shape:", images.shape)
            print("Label batch shape:", labels.shape)

        for images, labels in ds_train.take(1):
            image_shape = images.shape[1:]  #(256, 256, 3)
            print(f"single image shape: {image_shape}")

        # Get classes from labels
        class_names = sorted(set(train_labels.values()))

        # ds_info
        ds_info = {
            'image_shape': image_shape, 
            'num_classes': len(class_names),
            'class_names': class_names, 
            'label_key': 'Retinopathy grade'
        }

        return ds_train, ds_val, ds_test, ds_info

    else:
        raise ValueError