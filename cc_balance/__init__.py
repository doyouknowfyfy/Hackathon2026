"""cc_balance — Transformer forecaster for yearly average credit-card balance.

Pipeline
--------
1. ``preprocess.Preprocessor``  : raw NaN-holed panel -> (values, indicator,
   block_mask) + fitted feature/target scalers. Random gaps become an indicator
   channel; structural (block) gaps are additionally flagged for the mask token.
   Its knobs are described by ``config.DataConfig`` (``Preprocessor.from_config``).
2. ``data.BalanceDataset``      : wraps the arrays for a DataLoader.
3. ``model.CreditBalanceTransformer`` : CNN-as-tokenizer (2F channels, patch
   mask token) -> Transformer -> late fusion of snapshot categoricals -> scalar.
4. ``train.train_model``        : holdout-RMSE model selection + early stopping,
   recording rmse/mae/r2/nmad every epoch.
"""
from __future__ import annotations

from .config import DataConfig, ModelConfig, TrainConfig
from .preprocess import (
    Preprocessor,
    StandardScaler,
    TargetScaler,
    infer_block_mask,
)
from .data import BalanceDataset, collate, move_batch
from .tokenizer import CNNPatchTokenizer
from .model import CreditBalanceTransformer, SinusoidalPositionalEncoding
from .metrics import compute_metrics, rmse, mae, r2, nmad, is_improvement
from .train import (
    TrainResult, train_model, evaluate, make_loader, load_checkpoint, resolve_runtime,
)
from .synthetic import (
    SyntheticConfig,
    make_synthetic_panel,
    train_holdout_split,
)

__all__ = [
    # config
    "ModelConfig", "DataConfig", "TrainConfig",
    # preprocess
    "Preprocessor", "StandardScaler", "TargetScaler", "infer_block_mask",
    # data
    "BalanceDataset", "collate", "move_batch",
    # model
    "CNNPatchTokenizer", "CreditBalanceTransformer", "SinusoidalPositionalEncoding",
    # metrics
    "compute_metrics", "rmse", "mae", "r2", "nmad", "is_improvement",
    # train
    "TrainResult", "train_model", "evaluate", "make_loader", "load_checkpoint",
    "resolve_runtime",
    # synthetic
    "SyntheticConfig", "make_synthetic_panel", "train_holdout_split",
]
