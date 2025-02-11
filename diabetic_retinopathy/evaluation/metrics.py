import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
import matplotlib.pyplot as plt
import seaborn as sns
import os
import pandas as pd
import numpy as np
import gin

def report_of_classification(all_labels, all_preds, all_probs, ds_info, run_paths):
    """
    Generates and saves evaluation metrics including classification report, confusion matrix, and ROC curve.
    Args:
        all_labels (list or array): True labels of the test dataset.
        all_preds (list or array): Predicted labels from the model.
        all_probs (array): Predicted probabilities from the model.
        ds_info (dict): Dataset information including class labels.
        run_paths (dict): Dictionary containing paths to save evaluation results.
    Returns:
        None
    """
    class_labels = ds_info.get('class_labels', ds_info["class_labels"])
    target_names = [str(label) for label in class_labels]

    # Generate classification report as a DataFrame
    print("\nClassification Report:\n")
    print(classification_report(all_labels, all_preds, target_names=target_names))
    report_df = pd.DataFrame(classification_report(all_labels, all_preds, target_names=target_names, output_dict=True)).transpose()
    report_df.loc["accuracy", ["precision", "recall", "support"]] = pd.NA
    report_df = report_df.round(2)

    # Compute additional metrics
    tn, fp, fn, tp = confusion_matrix(all_labels, all_preds).ravel()
    metrics_df = pd.DataFrame({
        "Metric": ["Sensitivity", "Specificity", "Balanced Accuracy"],
        "Value": [tp / (tp + fn) if (tp + fn) > 0 else 0, 
                  tn / (tn + fp) if (tn + fp) > 0 else 0, 
                  (tp / (tp + fn) + tn / (tn + fp)) / 2]
    })

    # Save all visualizations
    save_combined_metrics(report_df, metrics_df, run_paths)
    save_confusion_matrix(all_labels, all_preds, target_names, run_paths)
    save_roc_curve(all_labels, all_probs, run_paths)

    # Save evaluation results to CSV
    pd.DataFrame({'true_labels': all_labels, 'predicted_labels': all_preds}).to_csv(
        os.path.join(run_paths['path_model_id'], 'evaluation_results.csv'), index=False)


@gin.configurable
def save_combined_metrics(report_df, metrics_df, run_paths, path_to_save_classification_report):
    """
    Saves the classification report and additional metrics in a visually enhanced image with proper spacing.
    Args:
        report_df (DataFrame): DataFrame containing the classification report.
        metrics_df (DataFrame): DataFrame containing additional computed metrics.
        run_paths (dict): Dictionary containing paths to save evaluation results.
        path_to_save_classification_report (str): Path to save the classification report image.
    Returns:
        None
    """
    sns.set_style("whitegrid")
    fig, axes = plt.subplots(2, 1, figsize=(9, 6))
    colors = ["#f4f4f4", "#e8e8e8"]
    
    for ax, data, title in zip(axes, [report_df, metrics_df], ["Classification Report", "Additional Metrics"]):
        ax.axis('tight')
        ax.axis('off')
        ax.set_title(title, fontsize=14, fontweight='bold', color="#333")
        # Create a styled table with added cell padding
        table = ax.table(cellText=data.round(3).values,
                         colLabels=data.columns,
                         rowLabels=data.index if title == "Classification Report" else None,
                         cellLoc='center', loc='center',
                         colColours=["#fabe93"] * len(data.columns))
        table.auto_set_font_size(False)
        table.set_fontsize(11)
        table.scale(1, 2) 
        # Apply alternating row colors for readability
        for key, cell in table._cells.items():
            if key[0] > 0: 
                cell.set_facecolor(colors[key[0] % 2])
            cell.set_edgecolor("#555")

    plt.subplots_adjust(hspace=0.6)
    img_path = os.path.join(run_paths['path_model_id'], 'classification_report_with_metrics.png')
    plt.savefig(img_path, bbox_inches="tight", dpi=300, facecolor='white')
    # Save the classification report to results folder
    directory = os.path.dirname(path_to_save_classification_report)
    if not os.path.exists(directory):
        os.makedirs(directory)
    plt.savefig(path_to_save_classification_report, bbox_inches="tight", dpi=300, facecolor='white')  
    plt.close()


@gin.configurable
def save_confusion_matrix(all_labels, all_preds, target_names, run_paths, path_to_save_confusion_matrix):
    """
    Saves the confusion matrix as an image.
    Args:
        all_labels (list or array): True labels of the test dataset.
        all_preds (list or array): Predicted labels from the model.
        target_names (list): List of class names.
        run_paths (dict): Dictionary containing paths to save evaluation results.
        path_to_save_confusion_matrix (str): Path to save the confusion matrix image.
    Returns:
        None
    """
    plt.figure(figsize=(8, 6))
    sns.heatmap(confusion_matrix(all_labels, all_preds), annot=True, fmt='d', cmap='Blues',
                xticklabels=target_names, yticklabels=target_names)
    plt.xlabel('Predicted Labels')
    plt.ylabel('True Labels')
    plt.title('Confusion Matrix')
    # Add legend manually
    legend_labels = ['0-NRDR', '1-RDR']
    handles = [plt.Line2D([0], [0], color='white', marker='s', markersize=5, label=label) for label in legend_labels]  # Reduce markersize

    plt.legend(handles=handles, loc='upper right', facecolor='#fffacd',  # Set background color
    edgecolor='black', fontsize=8, title_fontsize=9)  # Reduce font sizes


    plt.savefig(os.path.join(run_paths['path_model_id'], 'confusion_matrix.png'), bbox_inches="tight", dpi=300)
    # Save the confusion matrix to results folder
    plt.savefig(path_to_save_confusion_matrix, bbox_inches="tight", dpi=300)    
    plt.close()


@gin.configurable
def save_roc_curve(all_labels, all_probs, run_paths, path_to_save_roc_curve):
    """
    Saves the ROC curve as an image.
    Args:
        all_labels (list or array): True labels of the test dataset.
        all_probs (array): Predicted probabilities from the model.
        run_paths (dict): Dictionary containing paths to save evaluation results.
        path_to_save_roc_curve (str): Path to save the ROC curve image.
    Returns:
        None
    """
    fpr, tpr, _ = roc_curve(all_labels, all_probs[:, 1])
    auc_score = roc_auc_score(all_labels, all_probs[:, 1])
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, label=f'ROC Curve (AUC = {auc_score:.2f})', color='#d62728', lw=2)
    plt.plot([0, 1], [0, 1], 'k--', lw=1)  # Diagonal reference line
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve')
    plt.legend(loc='lower right')
    plt.savefig(os.path.join(run_paths['path_model_id'], 'roc_curve.png'), bbox_inches="tight", dpi=300)
    # save roc curve to results folder
    plt.savefig(path_to_save_roc_curve, bbox_inches="tight", dpi=300)  
    plt.close()
