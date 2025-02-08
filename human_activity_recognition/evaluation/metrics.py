import os
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_curve, roc_auc_score, 
    balanced_accuracy_score
)
import gin

def report_of_classification(all_labels, all_preds, all_probs, ds_info, run_paths):
    """
    Generates a classification report, computes additional metrics, 
    and saves results as images and CSV files.
    """

    # Get class labels from dataset info
    class_labels = ds_info.get("class_labels", ds_info["class_labels"])
    class_labels = class_labels[class_labels != 0]  # Remove label 0 if necessary
    target_names = [str(label) for label in class_labels]

    # Generate classification report
    report_df = pd.DataFrame(
        classification_report(all_labels, all_preds, target_names=target_names, output_dict=True)
    ).transpose()
    report_df.loc["accuracy", ["precision", "recall", "support"]] = pd.NA
    report_df = report_df.round(2)

    # Compute confusion matrix
    cm = confusion_matrix(all_labels, all_preds)

    if cm.shape == (2, 2):  # Binary classification
        tn, fp, fn, tp = cm.ravel()
        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        balanced_accuracy = (sensitivity + specificity) / 2
        metrics_df = pd.DataFrame({
            "Metric": ["Sensitivity", "Specificity", "Balanced Accuracy"],
            "Value": [sensitivity, specificity, balanced_accuracy]
        })
    else:  # Multi-class classification
        balanced_accuracy = balanced_accuracy_score(all_labels, all_preds)
        metrics_df = pd.DataFrame({
            "Metric": ["Balanced Accuracy"],
            "Value": [balanced_accuracy]
        })

    # Save all visualizations
    save_combined_metrics(report_df, metrics_df, run_paths)
    save_confusion_matrix(all_labels, all_preds, target_names, run_paths)

    # Save evaluation results to CSV
    pd.DataFrame({'true_labels': all_labels, 'predicted_labels': all_preds}).to_csv(
        os.path.join(run_paths['path_model_id'], 'evaluation_results.csv'), index=False
    )

@gin.configurable
def save_combined_metrics(report_df, metrics_df, run_paths, path_to_save_classification_report):
    """
    Saves the classification report and additional metrics as an image without section headings.
    """
    sns.set_style("whitegrid")
    fig, axes = plt.subplots(2, 1, figsize=(9, 6))
    colors = ["#f4f4f4", "#e8e8e8"]

    for ax, data in zip(axes, [report_df, metrics_df]):
        ax.axis('tight')
        ax.axis('off')
        table = ax.table(cellText=data.round(3).values,
                         colLabels=data.columns,
                         rowLabels=data.index if data is report_df else None,
                         cellLoc='center', loc='center',
                         colColours=["#fabe93"] * len(data.columns))
        table.auto_set_font_size(False)
        table.set_fontsize(11)
        table.scale(1, 1.3)
        for key, cell in table._cells.items():
            if key[0] > 0: 
                cell.set_facecolor(colors[key[0] % 2])
            cell.set_edgecolor("#555")

    # Adjust spacing between subplots
    plt.subplots_adjust(hspace=0.3)  # Reduced spacing as headings are removed

    img_path = os.path.join(run_paths['path_model_id'], 'classification_report_with_metrics_no_headings.png')
    plt.savefig(img_path, bbox_inches="tight", dpi=500, facecolor='white')

    directory = os.path.dirname(path_to_save_classification_report)
    if not os.path.exists(directory):
        os.makedirs(directory)
    plt.savefig(path_to_save_classification_report, bbox_inches="tight", dpi=500, facecolor='white')  
    plt.close()



@gin.configurable
def save_confusion_matrix(all_labels, all_preds, target_names, run_paths, path_to_save_confusion_matrix):
    """
    Saves the normalized confusion matrix as an image.
    """
    # Calculate the confusion matrix
    cm = confusion_matrix(all_labels, all_preds)
    
    # Normalize the confusion matrix
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    # Create the plot
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm_normalized, annot=True, fmt='.2f', cmap='Blues',
                xticklabels=target_names, yticklabels=target_names)
    plt.xlabel('Predicted Labels')
    plt.ylabel('True Labels')
    plt.title('Normalized Confusion Matrix')
    
    # Save the plot
    plt.savefig(os.path.join(run_paths['path_model_id'], 'confusion_matrix_normalized.png'), bbox_inches="tight", dpi=300)
    plt.savefig(path_to_save_confusion_matrix, bbox_inches="tight", dpi=300)    
    plt.close()


