import tensorflow as tf
from sklearn.metrics import accuracy_score
import gin
from evaluation.metrics import report_of_classification
import numpy as np

@gin.configurable
def evaluate(model, ds_test, ds_info, run_paths, checkpoint_dir):
    """
    Evaluates a TensorFlow model using a checkpoint directory.

    Args:
        model (tf.keras.Model): The TensorFlow model to evaluate.
        checkpoint_dir (str): Path to the checkpoint directory.
        ds_test (tf.data.Dataset): Test dataset.
        ds_info (dict): Dataset information (e.g., class labels).
        run_paths (dict): Paths for saving results.

    Returns:
        float: Test accuracy.
    """
    # Load the latest checkpoint
    checkpoint = tf.train.Checkpoint(model=model)
    latest_checkpoint = tf.train.latest_checkpoint(checkpoint_dir)

    if latest_checkpoint:
        checkpoint.restore(latest_checkpoint).expect_partial()
        print(f"Loaded checkpoint from {latest_checkpoint}")
    else:
        print("No checkpoint found in the specified directory.")
        return None

    # Prepare for evaluation
    all_preds = []
    all_labels = []
    all_probs = []  # Store probability predictions

    for images, labels in ds_test:
        predictions = model(images, training=False)  # Get raw model outputs
        probs = tf.nn.softmax(predictions).numpy()  # Convert logits to probabilities
        preds = tf.argmax(probs, axis=1).numpy()  # Get class predictions

        labels = labels.numpy()  
        all_preds.extend(preds)
        all_labels.extend(labels)
        all_probs.extend(probs)  # Store probability scores

    # Calculate accuracy
    accuracy = accuracy_score(all_labels, all_preds)
    accuracy_percentage = accuracy * 100 
    print(f"Test Accuracy: {accuracy_percentage:.2f}%")

    # Classification report (now with probabilities)
    report_of_classification(all_labels, all_preds, np.array(all_probs), ds_info, run_paths)

    return accuracy



# import tensorflow as tf
# from sklearn.metrics import accuracy_score
# import gin
# from evaluation.metrics import report_of_classification

# @gin.configurable
# def evaluate(model, ds_test, ds_info, run_paths, checkpoint_dir):
#     """
#     Evaluates a TensorFlow model using a checkpoint directory.

#     Args:
#         model (tf.keras.Model): The TensorFlow model to evaluate.
#         checkpoint_dir (str): Path to the checkpoint directory.
#         ds_test (tf.data.Dataset): Test dataset.
#         ds_info (dict): Dataset information (e.g., class labels).
#         run_paths (dict): Paths for saving results.

#     Returns:
#         float: Test accuracy.
#     """
#     # Load the latest checkpoint
#     checkpoint = tf.train.Checkpoint(model=model)
#     latest_checkpoint = tf.train.latest_checkpoint(checkpoint_dir)

#     if latest_checkpoint:
#         checkpoint.restore(latest_checkpoint).expect_partial()
#         print(f"Loaded checkpoint from {latest_checkpoint}")
#     else:
#         print("No checkpoint found in the specified directory.")
#         return None

#     # Prepare for evaluation
#     all_preds = []
#     all_labels = []

#     for images, labels in ds_test:
#         predictions = model(images, training=False)  
#         preds = tf.argmax(predictions, axis=1).numpy()
#         labels = labels.numpy()  
#         all_preds.extend(preds)
#         all_labels.extend(labels)

#     # Calculate accuracy
#     accuracy = accuracy_score(all_labels, all_preds)
#     accuracy_percentage = accuracy * 100 
#     print(f"Test Accuracy: {accuracy_percentage:.2f}%")

#     # classification report
#     report_of_classification(all_labels, all_preds, ds_info, run_paths)

#     return accuracy