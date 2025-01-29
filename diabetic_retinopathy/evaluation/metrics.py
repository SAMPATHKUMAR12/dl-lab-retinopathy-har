import tensorflow as tf
from sklearn.metrics import (confusion_matrix, classification_report, 
                             balanced_accuracy_score, roc_auc_score, roc_curve)
import matplotlib.pyplot as plt
import seaborn as sns
import os
import pandas as pd
import numpy as np


def report_of_classification(all_labels, all_preds, all_probs, ds_info, run_paths):
    # Generate classification report
    class_labels = ds_info.get('class_labels', [0, 1])
    target_names = [str(label) for label in class_labels]
    
    # Generate classification report as a dictionary
    report_dict = classification_report(all_labels, all_preds, target_names=target_names, output_dict=True)
    report_df = pd.DataFrame(report_dict).transpose()
    
    # Save classification report as an image with additional metrics
    save_classification_report_and_metrics(all_labels, all_preds, report_df, run_paths)
    
    print("\nClassification Report:\n")
    print(classification_report(all_labels, all_preds, target_names=target_names))

    # Confusion matrix
    display_confusion_matrix(all_labels, all_preds, target_names, run_paths)

    save_evaluation_results(all_labels, all_preds, run_paths)

    # Plot ROC Curve
    plot_roc_curve(all_labels, all_probs, run_paths)

def save_classification_report_and_metrics(all_labels, all_preds, report_df, run_paths):
    """
    Saves the classification report and additional metrics as two separate tables in one image.
    """
    # Compute additional metrics
    tn, fp, fn, tp = confusion_matrix(all_labels, all_preds).ravel()
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    balanced_accuracy = (sensitivity + specificity) / 2

    # Create a separate DataFrame for additional metrics
    metrics_df = pd.DataFrame({
        "Metric": ["Sensitivity", "Specificity", "Balanced Accuracy"],
        "Value": [sensitivity, specificity, balanced_accuracy]
    })

    # Create a figure with two subplots for tables
    fig, axes = plt.subplots(2, 1, figsize=(8, 6))  # Two rows, one column

    # Hide axes
    for ax in axes:
        ax.axis('tight')
        ax.axis('off')

    # Create tables
    table1 = axes[0].table(cellText=report_df.round(2).values,
                            colLabels=report_df.columns,
                            rowLabels=report_df.index,
                            cellLoc='center',
                            loc='center')

    table2 = axes[1].table(cellText=metrics_df.values,
                            colLabels=metrics_df.columns,
                            cellLoc='center',
                            loc='center')

    # Adjust font sizes
    table1.auto_set_font_size(False)
    table1.set_fontsize(10)
    table2.auto_set_font_size(False)
    table2.set_fontsize(10)

    # Save as an image
    img_path = os.path.join(run_paths['path_model_id'], 'classification_report_with_separate_metrics.png')
    plt.savefig(img_path, bbox_inches="tight", dpi=300)
    plt.close()

    print(f"Classification report and additional metrics saved as separate tables in: {img_path}")

def display_confusion_matrix(all_labels, all_preds, target_names, run_paths):
    conf_matrix = confusion_matrix(all_labels, all_preds)
    # Visualize confusion matrix
    plt.figure(figsize=(8, 6))
    sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues',
                xticklabels=target_names, yticklabels=target_names)
    plt.xlabel('Predicted Labels')
    plt.ylabel('True Labels')
    plt.title('Confusion Matrix')
    img_path = os.path.join(run_paths['path_model_id'], 'confusion_matrix.png')
    plt.savefig(img_path)
    plt.close()
    print(f"Confusion matrix saved as an image: {img_path}")


def save_evaluation_results(all_labels, all_preds, run_paths):
    results_dir = os.path.join(run_paths['path_model_id'], 'evaluation_results.csv')
    results_df = pd.DataFrame({
        'true_labels': all_labels,
        'predicted_labels': all_preds
    })
    results_df.to_csv(results_dir, index=False)
    print(f"Results saved to {results_dir}")


def plot_roc_curve(all_labels, all_probs, run_paths):
    fpr, tpr, _ = roc_curve(all_labels, all_probs[:, 1])  # Assuming binary classification
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, label=f'ROC Curve (AUC = {roc_auc_score(all_labels, all_probs[:, 1]):.2f})')
    plt.plot([0, 1], [0, 1], 'k--')  # Diagonal line for random performance
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve')
    plt.legend(loc='lower right')
    img_path = os.path.join(run_paths['path_model_id'], 'roc_curve.png')
    plt.savefig(img_path)
    plt.close()
    print(f"ROC curve saved as an image: {img_path}")


# import tensorflow as tf
# from sklearn.metrics import (confusion_matrix, classification_report, 
#                              balanced_accuracy_score, roc_auc_score, roc_curve)
# import matplotlib.pyplot as plt
# import seaborn as sns
# import os
# import pandas as pd
# import numpy as np


# def report_of_classification(all_labels, all_preds, all_probs, ds_info, run_paths):
#     # Generate classification report
#     class_labels = ds_info.get('class_labels', [0, 1])
#     target_names = [str(label) for label in class_labels]
    
#     # Generate classification report as a dictionary
#     report_dict = classification_report(all_labels, all_preds, target_names=target_names, output_dict=True)
#     report_df = pd.DataFrame(report_dict).transpose()
    
#     # Save classification report as an image
#     save_classification_report_as_image(report_df, run_paths)
#     print("\nClassification Report:\n")
#     print(classification_report(all_labels, all_preds, target_names=target_names))

#     # Confusion matrix
#     display_confusion_matrix(all_labels, all_preds, target_names, run_paths)

#     save_evaluation_results(all_labels, all_preds, run_paths)

#     # Calculate and display additional metrics
#     calculate_additional_metrics(all_labels, all_preds)


#     # Plot ROC Curve
#     plot_roc_curve(all_labels, all_probs, run_paths)


# def save_classification_report_as_image(report_df, run_paths):
#     """
#     Saves the classification report as a table image.
#     """
#     fig, ax = plt.subplots(figsize=(8, 4))
#     ax.axis('tight')
#     ax.axis('off')

#     # Create a table and add it to the figure
#     table = ax.table(cellText=report_df.round(2).values,
#                      colLabels=report_df.columns,
#                      rowLabels=report_df.index,
#                      cellLoc='center',
#                      loc='center')

#     table.auto_set_font_size(False)
#     table.set_fontsize(10)
#     table.auto_set_column_width(col=list(range(len(report_df.columns))))

#     # Save the figure as an image
#     img_path = os.path.join(run_paths['path_model_id'], 'classification_report.png')
#     plt.savefig(img_path, bbox_inches="tight", dpi=300)
#     plt.close()
#     print(f"Classification report saved as an image: {img_path}")
    

# def display_confusion_matrix(all_labels, all_preds, target_names, run_paths):
#     conf_matrix = confusion_matrix(all_labels, all_preds)
#     # Visualize confusion matrix
#     plt.figure(figsize=(8, 6))
#     sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues',
#                 xticklabels=target_names, yticklabels=target_names)
#     plt.xlabel('Predicted Labels')
#     plt.ylabel('True Labels')
#     plt.title('Confusion Matrix')
#     plt.savefig(os.path.join(run_paths['path_model_id'], 'confusion_matrix.png'))


# def save_evaluation_results(all_labels, all_preds, run_paths):
#     results_dir = os.path.join(run_paths['path_model_id'], 'evaluation_results.csv')
#     results_df = pd.DataFrame({
#         'true_labels': all_labels,
#         'predicted_labels': all_preds
#     })
#     results_df.to_csv(results_dir, index=False)
#     print(f"Results saved to {results_dir}")


# def plot_roc_curve(all_labels, all_probs, run_paths):
#     fpr, tpr, _ = roc_curve(all_labels, all_probs[:, 1])  # Assuming binary classification
#     plt.figure(figsize=(8, 6))
#     plt.plot(fpr, tpr, label=f'ROC Curve (AUC = {roc_auc_score(all_labels, all_probs[:, 1]):.2f})')
#     plt.plot([0, 1], [0, 1], 'k--')  # Diagonal line for random performance
#     plt.xlabel('False Positive Rate')
#     plt.ylabel('True Positive Rate')
#     plt.title('ROC Curve')
#     plt.legend(loc='lower right')
#     plt.savefig(os.path.join(run_paths['path_model_id'], 'roc_curve.png'))
#     plt.close()


# def calculate_additional_metrics(all_labels, all_preds):
#     # Compute confusion matrix
#     tn, fp, fn, tp = confusion_matrix(all_labels, all_preds).ravel()

#     # Sensitivity (Recall / True Positive Rate)
#     sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
#     print(f"Sensitivity: {sensitivity:.2f}")

#     # Specificity (True Negative Rate)
#     specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
#     print(f"Specificity: {specificity:.2f}")

#     # Balanced Accuracy (average of sensitivity and specificity)
#     balanced_accuracy = (sensitivity + specificity) / 2
#     print(f"Balanced Accuracy: {balanced_accuracy:.2f}")