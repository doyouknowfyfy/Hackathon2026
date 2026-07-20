"""The balance forecaster: CNN tokenizer -> Transformer -> late-fusion MLP head.

    values, indicator, block_mask               categorical (snapshot)
              |                                        |
     CNNPatchTokenizer  (2F channels, patch mask token)|
              |                                        |
        patch tokens (B, L, d_model)                   |
              |                                        |
     Transformer encoder (+ optional CLS)              |
              |                                        |
        pooled time-series vector (B, d_model)   per-column embeddings
                        \\                           /
                         concat  (late fusion)  <---
                              |
                          MLP head
                              |
                     scalar balance prediction
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from .config import ModelConfig
from .tokenizer import CNNPatchTokenizer


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 64):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32)
            * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1)]


class CreditBalanceTransformer(nn.Module):
    """End-to-end regressor producing one scalar per account."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.tokenizer = CNNPatchTokenizer(cfg)

        self.use_cls = cfg.pool == "cls"
        if self.use_cls:
            self.cls_token = nn.Parameter(torch.zeros(1, 1, cfg.d_model))
            nn.init.trunc_normal_(self.cls_token, std=0.02)

        self.pos = SinusoidalPositionalEncoding(
            cfg.d_model, max_len=cfg.n_patches + 2
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=cfg.d_model,
            nhead=cfg.n_heads,
            dim_feedforward=cfg.d_model * cfg.ff_mult,
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer, num_layers=cfg.n_layers, enable_nested_tensor=False
        )
        self.out_norm = nn.LayerNorm(cfg.d_model)

        # Late-fusion categorical embeddings (one table per snapshot column).
        embed_dims = cfg.resolved_cat_embed_dims
        self.cat_embeds = nn.ModuleList(
            [nn.Embedding(card, dim) for card, dim in zip(cfg.cat_cardinalities, embed_dims)]
        )

        # Regression head over [pooled_ts | categorical_embeddings].
        fusion_dim = cfg.d_model + cfg.cat_embed_total
        self.head = nn.Sequential(
            nn.Linear(fusion_dim, cfg.head_hidden),
            nn.LayerNorm(cfg.head_hidden),
            nn.GELU(),
            nn.Dropout(cfg.head_dropout),
            nn.Linear(cfg.head_hidden, 1),
        )

    # -- pooling ------------------------------------------------------------
    def _pool(self, h: torch.Tensor, patch_inactive: torch.Tensor) -> torch.Tensor:
        """h: (B, S, d_model) transformer output. Returns (B, d_model).

        With CLS pooling, take the CLS position. With mean pooling, average over
        the *active* patches only, so a run of learned mask tokens (dead patches)
        doesn't drag the pooled representation toward the mask embedding. If an
        account is entirely inactive we fall back to a plain mean.
        """
        if self.use_cls:
            return h[:, 0]
        # h has no CLS prepended in the mean path.
        keep = (~patch_inactive).float().unsqueeze(-1)         # (B, L, 1)
        denom = keep.sum(dim=1).clamp_min(1e-6)                # (B, 1)
        masked_mean = (h * keep).sum(dim=1) / denom
        # Rows with no active patch fall back to a plain mean over all tokens;
        # torch.where keeps this differentiable and avoids in-place assignment.
        empty = keep.sum(dim=1) < 0.5                          # (B, 1)
        return torch.where(empty, h.mean(dim=1), masked_mean)

    def _fuse_categoricals(self, ts_vec: torch.Tensor,
                           categorical: torch.Tensor | None) -> torch.Tensor:
        if not self.cat_embeds:
            return ts_vec
        if categorical is None:
            raise ValueError("model has categorical embeddings but no categorical input")
        embs = [emb(categorical[:, i]) for i, emb in enumerate(self.cat_embeds)]
        return torch.cat([ts_vec, *embs], dim=-1)

    # -- forward ------------------------------------------------------------
    def forward(
        self,
        values: torch.Tensor,               # (B, T, F)
        indicator: torch.Tensor,            # (B, T, F)
        block_mask: torch.Tensor,           # (B, T) bool
        categorical: torch.Tensor | None = None,   # (B, C) long
    ) -> torch.Tensor:
        tokens, patch_inactive = self.tokenizer(values, indicator, block_mask)  # (B, L, d)

        if self.use_cls:
            cls = self.cls_token.expand(tokens.size(0), -1, -1)
            tokens = torch.cat([cls, tokens], dim=1)               # (B, L+1, d)

        tokens = self.pos(tokens)
        h = self.transformer(tokens)                               # mask tokens still attend
        h = self.out_norm(h)

        if self.use_cls:
            ts_vec = h[:, 0]
        else:
            ts_vec = self._pool(h, patch_inactive)

        fused = self._fuse_categoricals(ts_vec, categorical)
        return self.head(fused).squeeze(-1)                        # (B,)

    def predict(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        return self(
            batch["values"], batch["indicator"], batch["block_mask"],
            batch.get("categorical"),
        )

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
