"""Supervised training loop with holdout-driven model selection + early stopping.

Both model selection and early stopping watch the holdout ``monitor`` metric
(RMSE by default), computed on the **original** target scale. Every epoch's
train and holdout metrics (rmse, mae, r2, nmad) are recorded in ``history`` so
they can be serialised and visualised later.
"""
from __future__ import annotations

import copy
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .config import TrainConfig
from .data import BalanceDataset, collate, move_batch
from .metrics import compute_metrics, is_improvement
from .model import CreditBalanceTransformer


@dataclass
class TrainResult:
    best_state: dict                     # best model state_dict (cpu tensors)
    best_epoch: int
    best_metrics: dict[str, float]       # holdout metrics at the best epoch
    history: list[dict]                  # per-epoch train + holdout metrics
    stopped_early: bool

    def to_json(self, path: str | Path) -> None:
        """Persist the per-epoch history (not the weights) for later plotting."""
        payload = {
            "best_epoch": self.best_epoch,
            "best_metrics": self.best_metrics,
            "stopped_early": self.stopped_early,
            "history": self.history,
        }
        Path(path).write_text(json.dumps(payload, indent=2))

    def save_checkpoint(self, path: str | Path) -> None:
        """Save the best (selected) model weights to `path` via ``torch.save``."""
        torch.save(self.best_state, path)


def load_checkpoint(model: nn.Module, path: str | Path,
                    map_location="cpu") -> nn.Module:
    """Load weights saved by ``TrainResult.save_checkpoint`` into `model`."""
    model.load_state_dict(torch.load(path, map_location=map_location))
    return model


def _resolve_device(cfg: TrainConfig) -> torch.device:
    if cfg.device is not None:
        return torch.device(cfg.device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_loader(dataset: BalanceDataset, cfg: TrainConfig, shuffle: bool) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=shuffle,
        num_workers=cfg.num_workers,
        collate_fn=collate,
        drop_last=False,
        pin_memory=False,
    )


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    inverse_target=None,
) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
    """Run the model over `loader`; return (metrics, y_true, y_pred).

    `inverse_target` (callable, e.g. ``Preprocessor.inverse_target``) maps scaled
    predictions/targets back to the original balance scale before metrics; if
    None the values are used as-is.
    """
    model.eval()
    preds, trues = [], []
    for batch in loader:
        batch = move_batch(batch, device)
        out = model.predict(batch)
        preds.append(out.detach().cpu().numpy())
        trues.append(batch["target"].detach().cpu().numpy())
    y_pred = np.concatenate(preds).reshape(-1)
    y_true = np.concatenate(trues).reshape(-1)
    if inverse_target is not None:
        y_pred = inverse_target(y_pred)
        y_true = inverse_target(y_true)
    return compute_metrics(y_true, y_pred), y_true, y_pred


def _build_scheduler(optimizer, cfg: TrainConfig):
    if cfg.scheduler == "plateau":
        mode = "min" if cfg.monitor in ("rmse", "mae", "nmad") else "max"
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode=mode, factor=cfg.plateau_factor,
            patience=cfg.plateau_patience, min_lr=cfg.min_lr,
        )
    if cfg.scheduler == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=cfg.max_epochs, eta_min=cfg.min_lr,
        )
    return None


def train_model(
    model: CreditBalanceTransformer,
    train_dataset: BalanceDataset,
    holdout_dataset: BalanceDataset,
    cfg: TrainConfig | None = None,
    inverse_target=None,
) -> TrainResult:
    """Fit `model`, selecting the checkpoint with the best holdout monitor metric.

    Parameters
    ----------
    inverse_target : callable mapping scaled -> original target scale (typically
        ``preprocessor.inverse_target``). Metrics and early stopping are always
        computed on the original scale so RMSE is in real balance units.
    """
    cfg = cfg or TrainConfig()
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    if cfg.deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    device = _resolve_device(cfg)
    model.to(device)

    train_loader = make_loader(train_dataset, cfg, shuffle=True)
    holdout_loader = make_loader(holdout_dataset, cfg, shuffle=False)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
    )
    scheduler = _build_scheduler(optimizer, cfg)
    loss_fn = nn.MSELoss()

    lower_better = cfg.monitor in ("rmse", "mae", "nmad")
    best_score = math.inf if lower_better else -math.inf
    # CPU clone (matches the per-epoch snapshot below) so best_state is always
    # portable, even in the pathological no-improvement case.
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    best_epoch = 0
    best_metrics: dict[str, float] = {}
    history: list[dict] = []
    epochs_no_improve = 0
    stopped_early = False

    for epoch in range(1, cfg.max_epochs + 1):
        # ---- train ----
        model.train()
        running = 0.0
        n_seen = 0
        for batch in train_loader:
            batch = move_batch(batch, device)
            optimizer.zero_grad()
            pred = model.predict(batch)
            loss = loss_fn(pred, batch["target"])
            loss.backward()
            if cfg.grad_clip is not None:
                nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()
            bs = batch["target"].size(0)
            running += loss.item() * bs
            n_seen += bs
        train_loss = running / max(1, n_seen)

        # ---- evaluate (original scale) ----
        holdout_metrics, _, _ = evaluate(model, holdout_loader, device, inverse_target)

        cur_lr = optimizer.param_groups[0]["lr"]
        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "lr": cur_lr,
            **{f"holdout_{k}": v for k, v in holdout_metrics.items()},
        }
        if cfg.eval_train:
            train_metrics, _, _ = evaluate(model, train_loader, device, inverse_target)
            record.update({f"train_{k}": v for k, v in train_metrics.items()})
        history.append(record)

        # ---- scheduler ----
        if scheduler is not None:
            if cfg.scheduler == "plateau":
                scheduler.step(holdout_metrics[cfg.monitor])
            else:
                scheduler.step()

        # ---- model selection + early stopping on holdout monitor ----
        score = holdout_metrics[cfg.monitor]
        if is_improvement(cfg.monitor, score, best_score, cfg.min_delta):
            best_score = score
            best_state = copy.deepcopy(
                {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            )
            best_epoch = epoch
            best_metrics = dict(holdout_metrics)
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        if cfg.verbose:
            print(
                f"epoch {epoch:3d} | train_loss {train_loss:.4f} | "
                f"holdout RMSE {holdout_metrics['rmse']:.4f} "
                f"MAE {holdout_metrics['mae']:.4f} "
                f"R2 {holdout_metrics['r2']:.4f} "
                f"NMAD {holdout_metrics['nmad']:.4f} | "
                f"lr {cur_lr:.2e} | best@{best_epoch} ({cfg.monitor}={best_score:.4f})"
            )

        if epochs_no_improve >= cfg.patience:
            stopped_early = True
            if cfg.verbose:
                print(f"early stopping at epoch {epoch} (no improvement in "
                      f"{cfg.patience} epochs); best epoch {best_epoch}")
            break

    # Restore the best checkpoint into the live model.
    model.load_state_dict(best_state)
    return TrainResult(
        best_state=best_state,
        best_epoch=best_epoch,
        best_metrics=best_metrics,
        history=history,
        stopped_early=stopped_early,
    )
