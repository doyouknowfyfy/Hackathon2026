"""Synthetic credit-card panel generator for demos and tests.

Produces data with the same shape/quirks as the real problem so the notebook
runs end-to-end without any private data:

- 12 months of numeric features (balance, payment, credit line, utilisation,
  purchases) per account, with realistic-ish dynamics.
- **Block missingness**: each account opens in a random month; everything before
  the open month is structurally absent (NaN across all features).
- **Random missingness**: a small fraction of the remaining cells are dropped at
  random (sensor/reporting gaps).
- Snapshot categoricals (card_type, promotion_category).
- Target: the account's yearly *average* balance over its observed months, plus
  a categorical effect and noise -> a scalar to regress.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

FEATURE_NAMES = ("balance", "payment", "credit_line", "utilisation", "purchases")
CAT_NAMES = ("card_type", "promotion_category")
CAT_CARDINALITIES = (4, 3)               # 4 card types, 3 promo categories


@dataclass
class SyntheticConfig:
    n_accounts: int = 4000
    seq_len: int = 12
    random_missing_rate: float = 0.08
    max_open_month: int = 6              # open month drawn from 0..max_open_month-1
    noise_std: float = 40.0
    seed: int = 0


def make_synthetic_panel(cfg: SyntheticConfig | None = None):
    """Return a dict of raw arrays (with NaNs) + metadata.

    Keys
    ----
    numeric_nan : (N, T, F) float32, NaN in missing cells (random + block).
    categorical : (N, C)    int64 snapshot categoricals.
    target      : (N,)      float32 yearly average balance.
    open_month  : (N,)      int, first observed month per account (for reference).
    feature_names, cat_names, cat_cardinalities : metadata tuples.
    """
    cfg = cfg or SyntheticConfig()
    rng = np.random.default_rng(cfg.seed)
    n, t = cfg.n_accounts, cfg.seq_len
    f = len(FEATURE_NAMES)

    # --- snapshot categoricals ---
    card_type = rng.integers(0, CAT_CARDINALITIES[0], size=n)
    promo = rng.integers(0, CAT_CARDINALITIES[1], size=n)
    categorical = np.stack([card_type, promo], axis=1).astype(np.int64)

    # Categorical effects on the balance level.
    card_effect = np.array([0.0, 300.0, 700.0, 1500.0])[card_type]     # premium tiers
    promo_effect = np.array([0.0, -150.0, 250.0])[promo]

    # --- latent monthly balance dynamics ---
    base = rng.normal(1200, 500, size=n) + card_effect + promo_effect
    base = np.clip(base, 50, None)
    trend = rng.normal(0, 30, size=n)                                  # per-month drift
    season_amp = rng.normal(120, 40, size=n)
    months = np.arange(t)[None, :]                                     # (1, T)

    balance = (
        base[:, None]
        + trend[:, None] * months
        + season_amp[:, None] * np.sin(2 * np.pi * months / 12.0)
        + rng.normal(0, 60, size=(n, t))
    )
    balance = np.clip(balance, 0, None)

    credit_line = np.clip(base[:, None] * 3 + rng.normal(0, 200, size=(n, t)), 500, None)
    utilisation = np.clip(balance / credit_line, 0, 1.5)
    payment = np.clip(balance * rng.uniform(0.05, 0.4, size=(n, t))
                      + rng.normal(0, 30, size=(n, t)), 0, None)
    purchases = np.clip(balance * rng.uniform(0.1, 0.6, size=(n, t))
                        + rng.normal(0, 50, size=(n, t)), 0, None)

    numeric = np.stack([balance, payment, credit_line, utilisation, purchases], axis=2)
    numeric = numeric.astype(np.float32)                              # (N, T, F)

    # --- block missingness: months before the account opened ---
    open_month = rng.integers(0, cfg.max_open_month, size=n)
    observed_mask = months >= open_month[:, None]                     # (N, T) bool

    # --- target: yearly average balance over OBSERVED months (+ small noise) ---
    obs_counts = observed_mask.sum(axis=1).clip(min=1)
    target = (balance * observed_mask).sum(axis=1) / obs_counts
    target = target + rng.normal(0, cfg.noise_std, size=n)
    target = target.astype(np.float32)

    # --- apply missingness to produce the NaN-holed observed tensor ---
    numeric_nan = numeric.copy()
    # block: blank all features before open month
    block = ~observed_mask                                            # (N, T)
    numeric_nan[block] = np.nan
    # random: drop a fraction of the observed cells
    rand_drop = (rng.random(size=(n, t, f)) < cfg.random_missing_rate) & observed_mask[..., None]
    numeric_nan[rand_drop] = np.nan

    return {
        "numeric_nan": numeric_nan,
        "categorical": categorical,
        "target": target,
        "open_month": open_month,
        "feature_names": FEATURE_NAMES,
        "cat_names": CAT_NAMES,
        "cat_cardinalities": CAT_CARDINALITIES,
    }


def train_holdout_split(n: int, holdout_frac: float = 0.2, seed: int = 0):
    """Return (train_idx, holdout_idx) as a random split of range(n)."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    n_hold = int(round(holdout_frac * n))
    return perm[n_hold:], perm[:n_hold]
