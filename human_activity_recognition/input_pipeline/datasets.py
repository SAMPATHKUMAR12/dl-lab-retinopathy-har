import gin
import logging
import tensorflow as tf
import tensorflow_datasets as tfds
import pandas as pd
import os
import matplotlib.pyplot as plt
import numpy as np
from input_pipeline.preprocessing import preprocess, augment
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split
from tensorflow.keras import Sequential
from tensorflow.keras.layers import LSTM, Dense

@gin.configurable
def load(name, train_image_dir, test_image_dir, train_labels_path, test_labels_path):
    if name == "hapt":
        logging.info(f"Preparing dataset {name}...")

        def normalize_data(X):
            mean = X.mean(axis=(0, 1), keepdims=True)
            std = X.std(axis=(0, 1), keepdims=True)
            return (X - mean) / std

        def process_all_files(raw_data_dir, labels_file_path, sequence_length):
            labels = pd.read_csv(labels_file_path, delim_whitespace=True, header=None,
                                names=['Experiment', 'User', 'Activity', 'Start', 'End'])

            X_all_segments = []
            y_all_segments = []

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
                        # num_sequences = (len(window) - sequence_length + 1) // sequence_length
                        # print(f"Activity {activity}: Window length = {len(window)}, Num sequences = {num_sequences}")
                        print(f"Activity {activity}: Window length = {len(window)}")


                        # Split window into sequences
                        for i in range(0, len(window) - sequence_length + 1, sequence_length):
                            segment = window.iloc[i:i + sequence_length].copy()
                            X_all_segments.append(segment.values)
                            y_all_segments.append(activity)

            if not X_all_segments:
                raise ValueError("No data segments were processed. Check your raw data and labels.")

            X_all = np.array(X_all_segments)
            y_all = np.array(y_all_segments)

            return X_all, y_all

        # Define paths and sequence length
        raw_data_dir = "/home/data/HAPT_dataset/RawData"
        labels_file_path = "/home/data/HAPT_dataset/RawData/labels.txt"
        sequence_length = 50

        # Process dataset
        X_all, y_all = process_all_files(raw_data_dir, labels_file_path, sequence_length)

        # Normalize data
        X_all = normalize_data(X_all)

        # Output shapes
        print(f"X_all shape: {X_all.shape}")  # Expected: (num_segments, sequence_length, 6)
        print(f"y_all shape: {y_all.shape}")  # Expected: (num_segments,)

        # print(f"Sample X_all[0]:\n{X_all[0]}")  # First segment features
        # print(f"Sample y_all[:10]: {y_all[:10]}")  # First 10 labels

        print(len(X_all))
        print(len(y_all))

        unique, counts = np.unique(y_all, return_counts=True)
        print(f"Label distribution:\n{dict(zip(unique, counts))}")



        # Split into training (70%), validation (15%), and testing (15%)
        X_train, X_temp, y_train, y_temp = train_test_split(X_all, y_all, test_size=0.3, random_state=42, stratify=y_all)
        X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)

        print(f"Training set: {X_train.shape}, {y_train.shape}")
        print(f"Validation set: {X_val.shape}, {y_val.shape}")
        print(f"Test set: {X_test.shape}, {y_test.shape}")

        y_train_onehot = to_categorical(y_train)
        y_val_onehot = to_categorical(y_val)
        y_test_onehot = to_categorical(y_test)


        def create_tf_dataset(X, y):
            return tf.data.Dataset.from_tensor_slices((X, y)).shuffle(buffer_size=1000).batch(32).prefetch(tf.data.AUTOTUNE)

        train_dataset = create_tf_dataset(X_train, y_train_onehot)
        val_dataset = create_tf_dataset(X_val, y_val_onehot)
        test_dataset = create_tf_dataset(X_test, y_test_onehot)


        model = Sequential([
            LSTM(64, input_shape=(sequence_length, 6), return_sequences=False),
            Dense(32, activation='relu'),
            Dense(y_train_onehot.shape[1], activation='softmax')
        ])
        model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

        history = model.fit(train_dataset, validation_data=val_dataset, epochs=20)

        test_loss, test_accuracy = model.evaluate(test_dataset)
        print(f"Test Accuracy: {test_accuracy:.2f}")


        plt.plot(history.history['accuracy'], label='Train Accuracy')
        plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
        plt.legend()
        plt.show()

        from sklearn.metrics import confusion_matrix, classification_report
        import seaborn as sns

        y_pred = np.argmax(model.predict(X_test), axis=-1)
        cm = confusion_matrix(y_test, y_pred)
        sns.heatmap(cm, annot=True, fmt='d')
        plt.show()

        print(classification_report(y_test, y_pred))
        

        labels = np.unique(y_test)  # Replace with actual label names if available

        plt.figure(figsize=(12, 10))  # Set figure size for better readability
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=labels, yticklabels=labels)

        plt.title('Confusion Matrix', fontsize=18)
        plt.xlabel('Predicted Labels', fontsize=14)
        plt.ylabel('True Labels', fontsize=14)
        plt.xticks(fontsize=12, rotation=45)
        plt.yticks(fontsize=12, rotation=0)

        # Save the plot as an image
        plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')  # High-quality image
        plt.close()  # Close the plot to avoid displaying it inline





    else:
        raise ValueError(f"Dataset {name} is not supported.")
    


