import gin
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


