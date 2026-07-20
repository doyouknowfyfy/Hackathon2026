"""Regression metrics for balance prediction.

All functions accept array-likes (numpy arrays, lists, or torch tensors) and
return python floats, so they work equally in a training loop and a notebook.
Metrics are always computed on the **original target scale** (the caller is
responsible for inverse-transforming a standardised target first).
"""
from __future__ import annotations

import numpy as np


def _to_1d_numpy(x) -> np.ndarray:
    if hasattr(x, "detach"):          # torch tensor
        x = x.detach().cpu().numpy()
    return np.asarray(x, dtype=np.float64).reshape(-1)


def rmse(y_true, y_pred) -> float:
    """Root mean squared error."""
    yt, yp = _to_1d_numpy(y_true), _to_1d_numpy(y_pred)
    return float(np.sqrt(np.mean((yp - yt) ** 2)))


def mae(y_true, y_pred) -> float:
    """Mean absolute error."""
    yt, yp = _to_1d_numpy(y_true), _to_1d_numpy(y_pred)
    return float(np.mean(np.abs(yp - yt)))


def r2(y_true, y_pred) -> float:
    """Coefficient of determination (1 - SS_res / SS_tot).

    Returns NaN when the target has zero variance (SS_tot == 0), which is the
    only case where R^2 is undefined.
    """
    yt, yp = _to_1d_numpy(y_true), _to_1d_numpy(y_pred)
    ss_tot = float(np.sum((yt - yt.mean()) ** 2))
    if ss_tot == 0.0:
        return float("nan")
    ss_res = float(np.sum((yt - yp) ** 2))
    return 1.0 - ss_res / ss_tot


def nmad(y_true, y_pred) -> float:
    """Normalised median absolute deviation of the residuals.

    ``NMAD = 1.4826 * median(| e - median(e) |)`` where ``e = y_pred - y_true``.

    The 1.4826 factor makes NMAD a consistent estimator of the residual standard
    deviation under a Gaussian, but because it is built on medians it is robust
    to the heavy right tail typical of balance data (a handful of very-high-
    balance accounts won't dominate it the way they do RMSE). Reporting it
    alongside RMSE tells you how much of the error is "typical" vs. tail-driven.
    """
    yt, yp = _to_1d_numpy(y_true), _to_1d_numpy(y_pred)
    resid = yp - yt
    med = np.median(resid)
    return float(1.4826 * np.median(np.abs(resid - med)))


def compute_metrics(y_true, y_pred) -> dict[str, float]:
    """All four metrics in one dict: rmse, mae, r2, nmad."""
    return {
        "rmse": rmse(y_true, y_pred),
        "mae": mae(y_true, y_pred),
        "r2": r2(y_true, y_pred),
        "nmad": nmad(y_true, y_pred),
    }


# Metrics where "lower is better" — used by the trainer to decide improvement.
LOWER_IS_BETTER = {"rmse", "mae", "nmad"}


def is_improvement(monitor: str, current: float, best: float, min_delta: float = 0.0) -> bool:
    """True if `current` is a meaningful improvement over `best` for `monitor`."""
    if monitor in LOWER_IS_BETTER:
        return current < best - min_delta
    return current > best + min_delta        # e.g. r2: higher is better
