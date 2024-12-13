import tensorflow as tf
import pandas as pd
import os
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns


def evaluate(model, checkpoint_dir, ds_test, ds_info, run_paths):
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
        predictions = model(images, training=False)  # Make predictions
        preds = tf.argmax(predictions, axis=1).numpy()  # Get class indices
        labels = labels.numpy()  # Convert labels to numpy (assuming labels are not one-hot encoded)

        all_preds.extend(preds)
        all_labels.extend(labels)

    # Calculate accuracy
    accuracy = accuracy_score(all_labels, all_preds)
    accuracy_percentage = accuracy * 100  # Convert to percentage
    print(f"Test Accuracy: {accuracy_percentage:.2f}%")  # Print accuracy as a percentage


    # Generate classification report
    class_labels = ds_info.get('class_labels', [0, 1])  # Default to binary classes [0, 1]
    target_names = [str(label) for label in class_labels]
    print("\nClassification Report:\n")
    print(classification_report(all_labels, all_preds, target_names=target_names))


    # Confusion matrix
    conf_matrix = confusion_matrix(all_labels, all_preds)
    print("\nConfusion Matrix:\n", conf_matrix)

    # Visualize confusion matrix
    plt.figure(figsize=(8, 6))
    sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues',
                xticklabels=target_names, yticklabels=target_names)
    plt.xlabel('Predicted Labels')
    plt.ylabel('True Labels')
    plt.title('Confusion Matrix')
    plt.savefig(os.path.join(run_paths['path_model_id'], 'confusion_matrix.png'))
    plt.show()

    # Save results
    results_dir = os.path.join(run_paths['path_model_id'], 'evaluation_results.csv')
    results_df = pd.DataFrame({
        'true_labels': all_labels,
        'predicted_labels': all_preds
    })
    results_df.to_csv(results_dir, index=False)
    print(f"Results saved to {results_dir}")

    return accuracy
