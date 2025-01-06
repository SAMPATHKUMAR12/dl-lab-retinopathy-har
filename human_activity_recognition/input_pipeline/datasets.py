import gin
import logging
import tensorflow as tf
import numpy as np
import pandas as pd
import os
import matplotlib.pyplot as plt
from tensorflow.keras.utils import to_categorical
from tensorflow.keras import Sequential
from tensorflow.keras.layers import LSTM, Dense
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns

@gin.configurable
def load(name, train_image_dir=None, test_image_dir=None, train_labels_path=None, test_labels_path=None):
    if name == "hapt":
        logging.info(f"Preparing dataset {name}...")

        def normalize_data(X, mean=None, std=None):
            """
            Normalize the data using Z-Score normalization for each channel independently.
            Parameters:
                X (numpy.ndarray): The input data of shape (num_samples, sequence_length, num_channels).
                mean (numpy.ndarray): Precomputed mean values for each channel (optional).
                std (numpy.ndarray): Precomputed standard deviation values for each channel (optional).
            Returns:
                X_normalized (numpy.ndarray): The normalized data.
                mean (numpy.ndarray): Mean values for each channel.
                std (numpy.ndarray): Standard deviation values for each channel.
            """
            if mean is None or std is None:
                # Calculate mean and std for each channel across the entire dataset
                mean = X.mean(axis=(0, 1), keepdims=True)
                std = X.std(axis=(0, 1), keepdims=True)

            # Normalize data (avoid division by zero)
            X_normalized = (X - mean) / (std + 1e-8)
            return X_normalized, mean, std


        def process_all_files(raw_data_dir, labels_file_path, sequence_length):
            labels = pd.read_csv(labels_file_path, delim_whitespace=True, header=None,
                                 names=['Experiment', 'User', 'Activity', 'Start', 'End'])

            # Define user splits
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

            for experiment_id in labels['Experiment'].unique():
                for user_id in labels[labels['Experiment'] == experiment_id]['User'].unique():
                    print(f"Processing Experiment {experiment_id}, User {user_id}")

                    acc_file = f"{raw_data_dir}/acc_exp{experiment_id:02d}_user{user_id:02d}.txt"
                    gyro_file = f"{raw_data_dir}/gyro_exp{experiment_id:02d}_user{user_id:02d}.txt"

                    if not os.path.exists(acc_file) or not os.path.exists(gyro_file):
                        print(f"Missing files for Experiment {experiment_id}, User {user_id}")
                        continue

                    acc_data = pd.read_csv(acc_file, delim_whitespace=True, header=None)
                    gyro_data = pd.read_csv(gyro_file, delim_whitespace=True, header=None)
                    combined_data = pd.concat([acc_data, gyro_data], axis=1)

                    # Filter labels for this experiment and user
                    experiment_labels = labels[(labels['Experiment'] == experiment_id) &
                                                (labels['User'] == user_id)]

                    for _, row in experiment_labels.iterrows():
                        activity = row['Activity']
                        start_idx = row['Start'] - 1  # Adjust to zero-based indexing
                        end_idx = row['End']

                        # Extract labeled window
                        window = combined_data.iloc[start_idx:end_idx]

                        # Split window into sequences
                        for i in range(0, len(window) - sequence_length + 1, sequence_length):
                            segment = window.iloc[i:i + sequence_length].copy().values
                            allocate_segments(user_id, segment, activity)

            if not X_train or not X_val or not X_test:
                raise ValueError("No data segments were processed. Check your raw data and labels.")

            # Convert to NumPy arrays
            X_train, y_train = np.array(X_train), np.array(y_train)
            X_val, y_val = np.array(X_val), np.array(y_val)
            X_test, y_test = np.array(X_test), np.array(y_test)

            return X_train, y_train, X_val, y_val, X_test, y_test


   

        # Define paths and sequence length
        raw_data_dir = "/home/data/HAPT_dataset/RawData"
        labels_file_path = "/home/data/HAPT_dataset/RawData/labels.txt"
        sequence_length = 100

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


        # One-hot encode labels
        y_train_onehot = to_categorical(y_train)
        y_val_onehot = to_categorical(y_val)
        y_test_onehot = to_categorical(y_test)

        # Create TensorFlow datasets
        def create_tf_dataset(X, y):
            return tf.data.Dataset.from_tensor_slices((X, y)).shuffle(buffer_size=1000).batch(32).prefetch(tf.data.AUTOTUNE)

        train_dataset = create_tf_dataset(X_train, y_train_onehot)
        val_dataset = create_tf_dataset(X_val, y_val_onehot)
        test_dataset = create_tf_dataset(X_test, y_test_onehot)

        print("Unique labels in y_train:", np.unique(y_train))
        print("Unique labels in y_val:", np.unique(y_val))
        print("Unique labels in y_test:", np.unique(y_test))

        # Build the LSTM model
        model = Sequential([
            LSTM(64, input_shape=(sequence_length, 6), return_sequences=False),
            Dense(32, activation='relu'),
            Dense(y_train_onehot.shape[1], activation='softmax')
        ])
        model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

        # Train the model
        history = model.fit(train_dataset, validation_data=val_dataset, epochs=20)

        # Evaluate the model
        test_loss, test_accuracy = model.evaluate(test_dataset)
        print(f"Test Accuracy: {test_accuracy:.2f}")

        # Plot training and validation accuracy
        plt.plot(history.history['accuracy'], label='Train Accuracy')
        plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
        plt.legend()
        plt.show()

        # Confusion matrix and classification report
        y_pred = np.argmax(model.predict(X_test), axis=-1)
        cm = confusion_matrix(y_test, y_pred)

        plt.figure(figsize=(12, 10))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=np.unique(y_test), yticklabels=np.unique(y_test))
        plt.title('Confusion Matrix')
        plt.xlabel('Predicted Labels')
        plt.ylabel('True Labels')
        plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
        plt.close()

        print(classification_report(y_test, y_pred))

    else:
        raise ValueError(f"Dataset {name} is not supported.")