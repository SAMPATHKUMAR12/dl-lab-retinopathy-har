import gin
<<<<<<< HEAD
import numpy as np

@gin.configurable
def normalize_data(data):
    """
    Apply Z-score normalization independently for each channel.
    Args:
        data: np.ndarray, shape (N, C), where N is the number of samples and C is the number of channels.
    Returns:
        Normalized data with zero mean and unit variance for each channel.
    """
    means = np.mean(data, axis=0)  # Calculate mean for each channel
    stds = np.std(data, axis=0)   # Calculate std deviation for each channel
    # Avoid division by zero by replacing zero std with a small value
    stds[stds == 0] = 1e-8
    normalized_data = (data - means) / stds
    return normalized_data


=======
import tensorflow as tf
import cv2
import numpy as np


@gin.configurable
def normalize_data(X, mean=None, std=None):
    if mean is None or std is None:
        # Calculate mean and std for each channel across the entire dataset
        mean = X.mean(axis=(0, 1), keepdims=True)
        std = X.std(axis=(0, 1), keepdims=True)
    # Normalize data (avoid division by zero)
    X_normalized = (X - mean) / (std + 1e-8)
    return X_normalized, mean, std
>>>>>>> REMOVED_KEY
