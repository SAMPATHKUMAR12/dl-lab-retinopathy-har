import tensorflow as tf
from sklearn.metrics import  confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
import os
import pandas as pd


def report_of_classification(all_labels, all_preds, ds_info, run_paths):
    # Generate classification report
    class_labels = ds_info.get('class_labels', ds_info['class_labels'])
    target_names = [str(label) for label in class_labels]
    print("\nClassification Report:\n")
    print(classification_report(all_labels, all_preds, target_names=target_names))
    # Confusion matrix
    display_confusion_matrix(all_labels, all_preds, target_names, run_paths)
    save_evaluation_results(all_labels, all_preds, run_paths)


def display_confusion_matrix(all_labels, all_preds, target_names, run_paths):
    conf_matrix = confusion_matrix(all_labels, all_preds)
    # Visualize confusion matrix
    plt.figure(figsize=(8, 6))
    sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues',
                xticklabels=target_names, yticklabels=target_names)
    plt.xlabel('Predicted Labels')
    plt.ylabel('True Labels')
    plt.title('Confusion Matrix')
    plt.savefig(os.path.join(run_paths['path_model_id'], 'confusion_matrix.png'))


def save_evaluation_results(all_labels, all_preds, run_paths):
    results_dir = os.path.join(run_paths['path_model_id'], 'evaluation_results.csv')
    results_df = pd.DataFrame({
        'true_labels': all_labels,
        'predicted_labels': all_preds
    })
    results_df.to_csv(results_dir, index=False)
    print(f"Results saved to {results_dir}")