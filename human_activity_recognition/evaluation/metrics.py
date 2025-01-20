import tensorflow as tf
<<<<<<< HEAD
from sklearn.metrics import  confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
import os
import pandas as pd
import numpy as np
import matplotlib.colors as mcolors


def report_of_classification(all_labels, all_preds, ds_info, run_paths):
    # Generate classification report
    class_labels = ds_info.get('class_labels', ds_info['class_labels'])
    class_labels = class_labels[class_labels != 0]  # Remove label 0
    target_names = [str(label) for label in class_labels]
    print("\nClassification Report:\n")
    print(classification_report(all_labels, all_preds, target_names=target_names))
    # Confusion matrix
    display_confusion_matrix(all_labels, all_preds, target_names, run_paths)
    save_evaluation_results(all_labels, all_preds, run_paths)


def display_confusion_matrix(all_labels, all_preds, target_names, run_paths):
    conf_matrix = confusion_matrix(all_labels, all_preds)
    row_max_indices = np.argmax(conf_matrix, axis=1)
    
    # Create a mask for highlighting maximum values
    highlight_mask = np.zeros_like(conf_matrix, dtype=bool)
    for i in range(conf_matrix.shape[0]):
        highlight_mask[i, row_max_indices[i]] = True

    # Custom colormap: one for normal cells, another for max predictions
    base_cmap = sns.light_palette("blue", as_cmap=True)
    highlight_cmap = mcolors.ListedColormap(['#FF6347'])  # Tomato color for highlights

    # Create the plot
    fig, ax = plt.subplots(figsize=(10, 8))
    
    sns.heatmap(conf_matrix, annot=True, fmt='d', cmap=base_cmap, linewidths=0.5, cbar=True, 
                xticklabels=target_names, yticklabels=target_names, square=True, mask=highlight_mask, alpha=0.8)
    
    sns.heatmap(conf_matrix, annot=True, fmt='d', cmap=highlight_cmap, linewidths=0.5, cbar=False, 
                xticklabels=target_names, yticklabels=target_names, square=True, mask=~highlight_mask, alpha=1)

    plt.xticks(rotation=45, ha="right", fontsize=12)
    plt.yticks(rotation=0, fontsize=12)
    plt.xlabel('Predicted Labels', fontsize=14, labelpad=10)
    plt.ylabel('True Labels', fontsize=14, labelpad=10)
    plt.title('Confusion Matrix ', fontsize=16, pad=15)

    # Save the result
    save_path = os.path.join(run_paths['path_model_id'], 'confusion_matrix_highlighted.png')
    plt.savefig(save_path, bbox_inches='tight', dpi=300)
    print(f"Confusion matrix saved to {save_path}")
    plt.close()



def save_evaluation_results(all_labels, all_preds, run_paths):
    results_dir = os.path.join(run_paths['path_model_id'], 'evaluation_results.csv')
    results_df = pd.DataFrame({
        'true_labels': all_labels,
        'predicted_labels': all_preds
    })
    results_df.to_csv(results_dir, index=False)
    print(f"Results saved to {results_dir}")
=======

class ConfusionMatrix(tf.keras.metrics.Metric):

    def __init(self, name="confusion_matrix", **kwargs):
        super(ConfusionMatrix, self).__init__(name=name, **kwargs)
        # ...

    def update_state(self, *args, **kwargs):
        # ...

    def result(self):
        # ...
>>>>>>> REMOVED_KEY
