"""
Statistical Utility Functions
==============================

Common statistical helpers used across the DataSentinel pipeline.

Author: Shubham Sunder Kadam
"""

import numpy as np
from typing import Tuple, Optional


def robust_zscore(x: np.ndarray) -> np.ndarray:
    """Compute Z-scores using median and MAD (robust to outliers)."""
    median = np.median(x)
    mad = np.median(np.abs(x - median))
    mad_scaled = mad * 1.4826  # Consistency constant for normal distribution
    if mad_scaled == 0:
        return np.zeros_like(x)
    return (x - median) / mad_scaled


def iqr_bounds(x: np.ndarray, multiplier: float = 1.5) -> Tuple[float, float]:
    """Compute IQR-based outlier bounds."""
    q25, q75 = np.percentile(x, [25, 75])
    iqr = q75 - q25
    return float(q25 - multiplier * iqr), float(q75 + multiplier * iqr)


def entropy(x: np.ndarray) -> float:
    """Compute Shannon entropy of a discrete distribution."""
    _, counts = np.unique(x, return_counts=True)
    probs = counts / counts.sum()
    probs = probs[probs > 0]
    return float(-np.sum(probs * np.log2(probs)))


def cramers_v(confusion_matrix: np.ndarray) -> float:
    """Compute Cramér's V statistic for categorical association."""
    from scipy.stats import chi2_contingency
    chi2, _, _, _ = chi2_contingency(confusion_matrix)
    n = confusion_matrix.sum()
    min_dim = min(confusion_matrix.shape) - 1
    if min_dim == 0 or n == 0:
        return 0.0
    return float(np.sqrt(chi2 / (n * min_dim)))


def gini_impurity(x: np.ndarray) -> float:
    """Compute Gini impurity for a categorical variable."""
    _, counts = np.unique(x, return_counts=True)
    probs = counts / counts.sum()
    return float(1.0 - np.sum(probs ** 2))


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity between two vectors."""
    dot = np.dot(a, b)
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    if norm == 0:
        return 0.0
    return float(dot / norm)


def moving_average(x: np.ndarray, window: int = 5) -> np.ndarray:
    """Compute simple moving average."""
    return np.convolve(x, np.ones(window) / window, mode="valid")


def percentile_rank(value: float, reference: np.ndarray) -> float:
    """Compute the percentile rank of a value in a reference distribution."""
    return float(np.mean(reference <= value) * 100)


def coefficient_of_variation(x: np.ndarray) -> float:
    """Compute coefficient of variation (CV = std/mean)."""
    mean = np.mean(x)
    if mean == 0:
        return float("inf")
    return float(np.std(x) / abs(mean))


def detect_bimodality(x: np.ndarray) -> Tuple[bool, float]:
    """
    Detect bimodality using Hartigan's dip statistic approximation.
    Returns (is_bimodal, bimodality_coefficient).
    """
    from scipy.stats import kurtosis, skew
    n = len(x)
    s = skew(x)
    k = kurtosis(x)
    # Bimodality coefficient (SAS formula)
    bc = (s ** 2 + 1) / (k + 3 * (n - 1) ** 2 / ((n - 2) * (n - 3)))
    return bc > 0.555, float(bc)
