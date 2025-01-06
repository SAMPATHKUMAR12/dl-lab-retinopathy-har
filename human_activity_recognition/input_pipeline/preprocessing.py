import gin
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



