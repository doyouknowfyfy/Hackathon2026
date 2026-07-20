"""Turn raw (NaN-holed) time series into model-ready arrays.

Two flavours of missingness are handled here, exactly as the task specifies:

1. **Random missing** -> imputed, and every originally-missing cell is flagged in
   an ``indicator`` array. Values + indicator are later stacked into ``2F``
   channels for the conv, so the kernel sees the filled value and a
   "this was fabricated" flag on the same footing.

2. **Block / systematic missing** (e.g. the account opened in month 5, so months
   1-4 are structurally absent) -> also imputed + flagged in ``indicator`` *and*
   additionally recorded in a ``block_mask`` so the tokenizer can swap a whole
   dead patch for a single learned mask token instead of convolving over
   imputed emptiness.

The functions are deliberately numpy-only (no torch) so data prep can run in a
separate, lightweight process from training.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


# ---------------------------------------------------------------------------
# Scalers (kept tiny and dependency-free so a fitted scaler pickles cleanly)
# ---------------------------------------------------------------------------
@dataclass
class StandardScaler:
    """Per-feature standardiser fit on observed (non-missing) values only."""

    mean_: np.ndarray | None = None
    std_: np.ndarray | None = None

    def fit(self, x: np.ndarray, observed: np.ndarray | None = None) -> "StandardScaler":
        """`x`: (..., F). `observed`: same shape bool mask of valid cells; if
        None, all cells are treated as observed."""
        x = np.asarray(x, dtype=np.float64)
        flat = x.reshape(-1, x.shape[-1])
        if observed is not None:
            obs = np.asarray(observed, dtype=bool).reshape(-1, x.shape[-1])
        else:
            obs = np.isfinite(flat)
        mean = np.zeros(x.shape[-1])
        std = np.ones(x.shape[-1])
        for j in range(x.shape[-1]):
            col = flat[obs[:, j], j]
            col = col[np.isfinite(col)]
            if col.size:
                mean[j] = col.mean()
                s = col.std()
                std[j] = s if s > 1e-8 else 1.0
        self.mean_, self.std_ = mean, std
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        return (np.asarray(x, dtype=np.float64) - self.mean_) / self.std_

    def inverse_transform(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(x, dtype=np.float64) * self.std_ + self.mean_


@dataclass
class TargetScaler:
    """Scalar standardiser for the regression target."""

    mean_: float = 0.0
    std_: float = 1.0

    def fit(self, y: np.ndarray) -> "TargetScaler":
        y = np.asarray(y, dtype=np.float64).reshape(-1)
        self.mean_ = float(y.mean())
        s = float(y.std())
        self.std_ = s if s > 1e-8 else 1.0
        return self

    def transform(self, y: np.ndarray) -> np.ndarray:
        return (np.asarray(y, dtype=np.float64) - self.mean_) / self.std_

    def inverse_transform(self, y: np.ndarray) -> np.ndarray:
        return np.asarray(y, dtype=np.float64) * self.std_ + self.mean_


# ---------------------------------------------------------------------------
# Missingness resolution + imputation
# ---------------------------------------------------------------------------
def infer_block_mask(numeric_nan: np.ndarray) -> np.ndarray:
    """Infer per-record block (systematic) missingness from leading dead months.

    A timestep is treated as block-missing when *every* feature is NaN at that
    step **and** the step lies in the leading run of all-NaN months (i.e. before
    the account's first observed month). This matches the "card opened in month
    k -> months < k are structurally absent" scenario. Scattered later all-NaN
    months are left as random missing (they are unusual and safer to impute than
    to blank out with a mask token).

    Parameters
    ----------
    numeric_nan : (N, T, F) float with np.nan in missing cells.

    Returns
    -------
    block_mask : (N, T) bool, True where the whole record-timestep is a
        structural gap.
    """
    numeric_nan = np.asarray(numeric_nan, dtype=np.float64)
    all_missing = np.all(np.isnan(numeric_nan), axis=2)      # (N, T)
    # Leading run of all-NaN months == cumulative AND along time: a step is a
    # structural gap iff it and every earlier step are fully missing. Vectorised
    # so it scales to millions of accounts.
    return np.logical_and.accumulate(all_missing, axis=1)


def _impute_series(numeric_nan: np.ndarray, strategy: str,
                   feature_mean: np.ndarray) -> np.ndarray:
    """Fill NaNs in (N, T, F) according to `strategy`. `feature_mean` is (F,)."""
    x = np.array(numeric_nan, dtype=np.float64, copy=True)
    n, t, f = x.shape
    if strategy in ("ffill_mean", "ffill"):
        # Forward fill along time, then back fill so leading gaps get the first
        # observed value, then any still-NaN (all-missing feature) -> mean.
        for j in range(1, t):
            prev = x[:, j - 1, :]
            cur = x[:, j, :]
            take = np.isnan(cur)
            cur[take] = prev[take]
        for j in range(t - 2, -1, -1):
            nxt = x[:, j + 1, :]
            cur = x[:, j, :]
            take = np.isnan(cur)
            cur[take] = nxt[take]
    if strategy == "zero":
        x[np.isnan(x)] = 0.0
        return x
    # Fill any remaining NaN with the per-feature mean.
    inds = np.where(np.isnan(x))
    x[inds] = np.take(feature_mean, inds[2])
    return x


@dataclass
class Preprocessor:
    """Fit-on-train / apply-to-any preprocessing bundle.

    Usage
    -----
    >>> pre = Preprocessor(impute="ffill_mean").fit(num_train_nan, y_train)
    >>> values, indicator, block = pre.transform_features(num_train_nan)
    >>> y_scaled = pre.transform_target(y_train)
    """

    impute: str = "ffill_mean"
    standardize_features: bool = True
    standardize_target: bool = True
    feature_scaler: StandardScaler | None = None
    target_scaler: TargetScaler | None = None
    _feature_mean: np.ndarray | None = None

    def __post_init__(self) -> None:
        valid = ("ffill_mean", "ffill", "mean", "zero")
        if self.impute not in valid:
            raise ValueError(f"unknown impute strategy {self.impute!r}; use one of {valid}")

    @classmethod
    def from_config(cls, cfg) -> "Preprocessor":
        """Build a Preprocessor from a ``DataConfig`` (see ``cc_balance.config``)."""
        return cls(
            impute=cfg.impute,
            standardize_features=cfg.standardize_features,
            standardize_target=cfg.standardize_target,
        )

    def fit(self, numeric_nan: np.ndarray, y: np.ndarray) -> "Preprocessor":
        numeric_nan = np.asarray(numeric_nan, dtype=np.float64)
        observed = np.isfinite(numeric_nan)
        # Per-feature mean over observed cells, used both to impute and (optionally)
        # to standardise.
        f = numeric_nan.shape[-1]
        mean = np.zeros(f)
        for j in range(f):
            col = numeric_nan[..., j][observed[..., j]]
            mean[j] = col.mean() if col.size else 0.0
        self._feature_mean = mean

        if self.standardize_features:
            self.feature_scaler = StandardScaler().fit(numeric_nan, observed)
        if self.standardize_target:
            self.target_scaler = TargetScaler().fit(y)
        return self

    def transform_features(
        self, numeric_nan: np.ndarray, block_mask: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Raw (N, T, F) with NaNs -> (values, indicator, block_mask).

        values     : (N, T, F) float32, imputed and (optionally) standardised.
        indicator  : (N, T, F) float32, 1.0 where the cell was originally missing.
        block_mask : (N, T)    bool,   True where the whole timestep is a
                     structural gap (fed to the tokenizer's mask-token path).

        Pass ``block_mask`` explicitly (e.g. built from each account's known open
        month) to override the default inference. When omitted it is inferred
        from the *leading* run of all-NaN months via ``infer_block_mask`` — which
        only catches structural gaps at the start of the window (account open),
        not trailing gaps; supply your own mask if you need those.
        """
        numeric_nan = np.asarray(numeric_nan, dtype=np.float64)
        indicator = (~np.isfinite(numeric_nan)).astype(np.float32)
        if block_mask is None:
            block_mask = infer_block_mask(numeric_nan)
        else:
            block_mask = np.asarray(block_mask, dtype=bool)
            if block_mask.shape != numeric_nan.shape[:2]:
                raise ValueError(
                    f"block_mask shape {block_mask.shape} != (N, T) "
                    f"{numeric_nan.shape[:2]}"
                )
        values = _impute_series(numeric_nan, self.impute, self._feature_mean)
        if self.standardize_features and self.feature_scaler is not None:
            values = self.feature_scaler.transform(values)
        return values.astype(np.float32), indicator, block_mask

    def transform_target(self, y: np.ndarray) -> np.ndarray:
        if self.standardize_target and self.target_scaler is not None:
            return self.target_scaler.transform(y).astype(np.float32)
        return np.asarray(y, dtype=np.float32).reshape(-1)

    def inverse_target(self, y_scaled: np.ndarray) -> np.ndarray:
        if self.standardize_target and self.target_scaler is not None:
            return self.target_scaler.inverse_transform(y_scaled)
        return np.asarray(y_scaled, dtype=np.float64).reshape(-1)
