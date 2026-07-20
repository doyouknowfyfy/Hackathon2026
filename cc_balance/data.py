"""Dataset + collation feeding the balance forecaster.

The heavy lifting (imputation, indicator + block-mask construction, scaling) is
done once in ``cc_balance.preprocess``; this module just wraps the resulting
arrays in a ``torch.utils.data.Dataset`` and stacks them into batches.

A model-ready batch is a dict of:
    values     (B, T, F) float32  imputed + standardised time series
    indicator  (B, T, F) float32  1.0 where originally missing
    block_mask (B, T)    bool     True where a whole timestep is a structural gap
    categorical(B, C)    long     snapshot categoricals (omitted if none)
    target     (B,)      float32  (scaled) regression target  (omitted at inference)
"""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset


class BalanceDataset(Dataset):
    """In-memory dataset over preprocessed arrays.

    Parameters
    ----------
    values, indicator : (N, T, F) float arrays from ``Preprocessor.transform_features``.
    block_mask        : (N, T) bool array from the same call.
    categorical       : (N, C) integer array of snapshot categoricals, or None.
    target            : (N,) float array of (scaled) targets, or None for inference.
    """

    def __init__(
        self,
        values: np.ndarray,
        indicator: np.ndarray,
        block_mask: np.ndarray,
        categorical: np.ndarray | None = None,
        target: np.ndarray | None = None,
    ):
        self.values = np.asarray(values, dtype=np.float32)
        self.indicator = np.asarray(indicator, dtype=np.float32)
        self.block_mask = np.asarray(block_mask, dtype=bool)
        self.categorical = (
            np.asarray(categorical, dtype=np.int64) if categorical is not None else None
        )
        self.target = (
            np.asarray(target, dtype=np.float32).reshape(-1) if target is not None else None
        )

        n = self.values.shape[0]
        assert self.indicator.shape == self.values.shape, "indicator/values shape mismatch"
        assert self.block_mask.shape == self.values.shape[:2], "block_mask shape mismatch"
        if self.categorical is not None:
            assert self.categorical.shape[0] == n, "categorical length mismatch"
            if self.categorical.ndim == 1:
                self.categorical = self.categorical[:, None]
        if self.target is not None:
            assert self.target.shape[0] == n, "target length mismatch"
        self.n = n

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        item = {
            "values": torch.from_numpy(self.values[idx].copy()),
            "indicator": torch.from_numpy(self.indicator[idx].copy()),
            "block_mask": torch.from_numpy(self.block_mask[idx].copy()),
        }
        if self.categorical is not None:
            item["categorical"] = torch.from_numpy(self.categorical[idx].copy())
        if self.target is not None:
            item["target"] = torch.tensor(self.target[idx], dtype=torch.float32)
        return item


def collate(batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    """Stack per-sample dicts into a batched dict (default DataLoader collate is
    fine too; this is here to be explicit and to keep the block_mask as bool)."""
    out = {
        "values": torch.stack([b["values"] for b in batch]),
        "indicator": torch.stack([b["indicator"] for b in batch]),
        "block_mask": torch.stack([b["block_mask"] for b in batch]),
    }
    if "categorical" in batch[0]:
        out["categorical"] = torch.stack([b["categorical"] for b in batch])
    if "target" in batch[0]:
        out["target"] = torch.stack([b["target"] for b in batch])
    return out


def move_batch(batch: dict[str, torch.Tensor], device) -> dict[str, torch.Tensor]:
    """Move every tensor in a batch dict to `device`."""
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}
