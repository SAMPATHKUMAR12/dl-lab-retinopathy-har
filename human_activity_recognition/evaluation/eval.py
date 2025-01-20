import tensorflow as tf
<<<<<<< HEAD
from sklearn.metrics import accuracy_score
import gin
from evaluation.metrics import report_of_classification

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

    for images, labels in ds_test:
        predictions = model(images, training=False)  
        preds = tf.argmax(predictions, axis=1).numpy()
        labels = labels.numpy()  
 
        # Filter out predictions and labels where labels are zero
        mask = labels != 0
        filtered_preds = preds[mask]
        filtered_labels = labels[mask]

        all_preds.extend(filtered_preds)
        all_labels.extend(filtered_labels)

    # Calculate accuracy
    accuracy = accuracy_score(all_labels, all_preds)
    accuracy_percentage = accuracy * 100 
    print(f"Test Accuracy: {accuracy_percentage:.2f}%")

    # classification report
    report_of_classification(all_labels, all_preds, ds_info, run_paths)

    return accuracy
=======

def evaluate(model, checkpoint, ds_test, ds_info, run_paths):

    return
>>>>>>> REMOVED_KEY
