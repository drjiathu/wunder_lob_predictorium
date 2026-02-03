import gc
import os
import psutil

import numpy as np
import torch


def set_seed(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def memory_usage_report():
    """报告内存使用情况"""
    process = psutil.Process(os.getpid())
    print("\n内存使用报告:")
    print(f"当前进程内存: {process.memory_info().rss / 1024**3:.2f} GB")
    print(f"可用系统内存: {psutil.virtual_memory().available / 1024**3:.2f} GB")
    print(f"系统内存总量: {psutil.virtual_memory().total / 1024**3:.2f} GB")
    # 强制垃圾回收
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        print(f"GPU内存使用: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")


def weighted_pearson_correlation(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Calculates the Weighted Pearson Correlation Coefficient.

    This metric emphasizes performance on data points with larger target amplitudes
    (larger price movements) by using the absolute value of the target as a sample weight.

    Predictions are clipped to the range [-6, 6] before calculation to prevent
    outliers from dominating the metric.

    Args:
        y_true: Ground truth target values (numpy array).
        y_pred: Predicted values (numpy array).

    Returns:
        float: Weighted Pearson correlation coefficient.
    """
    # Clip predictions to valid range [-6, 6]
    y_pred_clipped = np.clip(y_pred, -6.0, 6.0)

    # Calculate weights based on target amplitude
    weights = np.abs(y_true)
    weights = np.maximum(weights, 1e-8)

    # Calculate weighted means
    sum_w = np.sum(weights)
    if sum_w == 0:
        return 0.0

    mean_true = np.sum(y_true * weights) / sum_w
    mean_pred = np.sum(y_pred_clipped * weights) / sum_w

    # Calculate weighted deviations
    dev_true = y_true - mean_true
    dev_pred = y_pred_clipped - mean_pred

    # Calculate weighted covariance
    cov = np.sum(weights * dev_true * dev_pred) / sum_w

    # Calculate weighted variances
    var_true = np.sum(weights * dev_true**2) / sum_w
    var_pred = np.sum(weights * dev_pred**2) / sum_w

    # Compute correlation
    if var_true <= 0 or var_pred <= 0:
        return 0.0

    corr = cov / (np.sqrt(var_true) * np.sqrt(var_pred))

    return float(corr)


def new_weighted_pearson_correlation(y_true: np.ndarray, y_pred: np.ndarray):
    """Calculates the Weighted Pearson Correlation Coefficient.

    Supports both single-target (1D) and multi-target (2D) inputs.

    This metric emphasizes performance on data points with larger target amplitudes
    (larger price movements) by using the absolute value of the target as a sample weight.

    Predictions are clipped to the range [-6, 6] before calculation to prevent
    outliers from dominating the metric.

    Args:
        y_true: Ground truth target values (numpy array).
                - 1D array: shape (n_samples,) for single target
                - 2D array: shape (n_samples, n_targets) for multiple targets
        y_pred: Predicted values (numpy array, same shape as y_true).

    Returns:
        - For 1D input: float, single correlation coefficient
        - For 2D input: tuple (list of correlations, mean correlation)
            - correlations: list of float, correlation for each target
            - mean_correlation: float, average of all correlations

    Examples:
        >>> # Single target
        >>> y_true = np.array([1.0, 2.0, 3.0])
        >>> y_pred = np.array([1.1, 2.1, 2.9])
        >>> corr = new_weighted_pearson_correlation(y_true, y_pred)
        >>> print(corr)  # Returns a single float

        >>> # Multiple targets
        >>> y_true = np.array([[1.0, 2.0], [2.0, 3.0], [3.0, 4.0]])
        >>> y_pred = np.array([[1.1, 2.1], [2.1, 3.1], [2.9, 3.9]])
        >>> corrs, avg_corr = new_weighted_pearson_correlation(y_true, y_pred)
        >>> print(corrs)  # Returns [corr_target0, corr_target1]
        >>> print(avg_corr)  # Returns mean of correlations
    """
    # Ensure inputs are numpy arrays
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    # Check input shapes match
    if y_true.shape != y_pred.shape:
        raise ValueError(
            f"Shape mismatch: y_true.shape={y_true.shape}, y_pred.shape={y_pred.shape}"
        )

    # Clip predictions to valid range [-6, 6]
    y_pred_clipped = np.clip(y_pred, -6.0, 6.0)

    # Handle 1D input (single target)
    if y_true.ndim == 1:
        return _compute_single_weighted_correlation(y_true, y_pred_clipped)

    # Handle 2D input (multiple targets)
    elif y_true.ndim == 2:
        correlations = []
        for i in range(y_true.shape[1]):
            corr = _compute_single_weighted_correlation(
                y_true[:, i], y_pred_clipped[:, i]
            )
            correlations.append(corr)

        mean_correlation = np.mean(correlations)
        return correlations, float(mean_correlation)

    else:
        raise ValueError(
            f"Input must be 1D or 2D array, got {y_true.ndim}D array"
        )


def _compute_single_weighted_correlation(y_true: np.ndarray, y_pred_clipped: np.ndarray) -> float:
    """Helper function to compute weighted correlation for a single target.

    Args:
        y_true: 1D array of ground truth values
        y_pred_clipped: 1D array of clipped predictions

    Returns:
        float: Weighted Pearson correlation coefficient
    """
    # Calculate weights based on target amplitude
    weights = np.abs(y_true)
    weights = np.maximum(weights, 1e-8)

    # Calculate weighted means
    sum_w = np.sum(weights)
    if sum_w == 0:
        return 0.0

    mean_true = np.sum(y_true * weights) / sum_w
    mean_pred = np.sum(y_pred_clipped * weights) / sum_w

    # Calculate weighted deviations
    dev_true = y_true - mean_true
    dev_pred = y_pred_clipped - mean_pred

    # Calculate weighted covariance
    cov = np.sum(weights * dev_true * dev_pred) / sum_w

    # Calculate weighted variances
    var_true = np.sum(weights * dev_true**2) / sum_w
    var_pred = np.sum(weights * dev_pred**2) / sum_w

    # Compute correlation
    if var_true <= 0 or var_pred <= 0:
        return 0.0

    corr = cov / (np.sqrt(var_true) * np.sqrt(var_pred))

    return float(corr)
