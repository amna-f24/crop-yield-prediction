"""Missing-observation handling that never invents data.

Missing vegetation values stay missing (NaN). Models receive the values plus an observation mask;
missing entries enter as 0 after scaling and the mask is 0 there. Scaler statistics use observed
training entries only. There is no interpolation, back-filling or extrapolation.
"""
from __future__ import annotations

import numpy as np


def observation_mask(values: np.ndarray) -> np.ndarray:
    """1.0 where observed, 0.0 where missing."""
    return (~np.isnan(values)).astype(np.float32)


def observed_stats(train_values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-channel mean and std over observed training entries (axis 0 = samples and steps)."""
    flat = train_values.reshape(-1, train_values.shape[-1])
    mean = np.nanmean(flat, axis=0)
    std = np.nanstd(flat, axis=0)
    return mean, np.where(std > 0, std, 1.0)


def scale_with_mask(values: np.ndarray, mean: np.ndarray, std: np.ndarray):
    """Return (scaled values with missing -> 0, mask). Observed entries are only rescaled."""
    mask = observation_mask(values)
    scaled = (values - mean) / std
    return np.where(mask > 0, scaled, 0.0).astype(np.float32), mask
