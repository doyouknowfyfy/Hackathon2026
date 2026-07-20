"""CNN-as-tokenizer with a BERT-style patch mask token.

Design (cf. CTTS / Stockformer / CTLNet):

- Each of the ``F`` time-series features is a *channel*. We stack the imputed
  ``values`` with their ``indicator`` (missing flag) to get ``2F`` input
  channels, so the 1D convolution — sliding along the **time** axis — sees the
  filled value and the "this was fabricated" flag together and can learn to
  discount imputed positions. This is the handling for **random** missingness.

- A small same-padding conv *stem* mixes channels/time into ``d_model`` while
  keeping ``T`` steps, then a strided *patch* convolution (kernel = ``patch_len``,
  stride = ``patch_stride``) turns the sequence into ``L`` patch tokens — the
  tokens the Transformer will attend over.

- **Block** missingness is handled at the token level: if an entire patch is a
  structural gap (all its months are block-missing, e.g. before the account
  opened), we discard whatever the conv produced there and substitute a single
  learned ``mask_token`` vector — BERT-style — rather than convolving over
  imputed emptiness.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .config import ModelConfig


class CNNPatchTokenizer(nn.Module):
    """(values, indicator, block_mask) -> (tokens, patch_inactive)."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        in_ch = cfg.n_features * 2                        # values + indicator channels

        # Same-padding conv stem: mixes the 2F channels into d_model, keeps T.
        pad = cfg.conv_kernel // 2
        layers: list[nn.Module] = []
        c_in = in_ch
        for _ in range(cfg.conv_stem_layers):
            layers += [
                nn.Conv1d(c_in, cfg.d_model, kernel_size=cfg.conv_kernel, padding=pad),
                nn.GELU(),
            ]
            c_in = cfg.d_model
        self.stem = nn.Sequential(*layers)

        # Strided patch projection: (B, d_model, T) -> (B, d_model, L).
        self.patch_proj = nn.Conv1d(
            cfg.d_model, cfg.d_model,
            kernel_size=cfg.patch_len, stride=cfg.patch_stride,
        )

        # Learned "inactive / missing" patch embedding (BERT-style mask token).
        self.mask_token = nn.Parameter(torch.zeros(cfg.d_model))
        nn.init.trunc_normal_(self.mask_token, std=0.02)

        self.n_patches = cfg.n_patches

    def _patch_inactive(self, block_mask: torch.Tensor) -> torch.Tensor:
        """block_mask (B, T) bool -> patch_inactive (B, L) bool.

        A patch is inactive iff *every* timestep inside its conv window is
        block-missing. The unfold windows match the patch conv exactly (same
        kernel/stride, no padding), so token i corresponds to window i.
        """
        # (B, L, patch_len)
        windows = block_mask.unfold(
            dimension=1, size=self.cfg.patch_len, step=self.cfg.patch_stride
        )
        return windows.all(dim=-1)

    def forward(
        self,
        values: torch.Tensor,        # (B, T, F)
        indicator: torch.Tensor,     # (B, T, F)
        block_mask: torch.Tensor,    # (B, T) bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Stack into 2F channels, conv expects (B, C, T).
        x = torch.cat([values, indicator], dim=-1)       # (B, T, 2F)
        x = x.transpose(1, 2)                             # (B, 2F, T)

        h = self.stem(x)                                 # (B, d_model, T)
        h = self.patch_proj(h)                           # (B, d_model, L)
        tokens = h.transpose(1, 2)                        # (B, L, d_model)

        patch_inactive = self._patch_inactive(block_mask)  # (B, L) bool
        # Swap dead patches for the learned mask token.
        mask = patch_inactive.unsqueeze(-1)               # (B, L, 1)
        tokens = torch.where(mask, self.mask_token.to(tokens.dtype), tokens)
        return tokens, patch_inactive
