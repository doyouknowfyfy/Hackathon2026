"""Configuration dataclasses for the credit-card balance forecaster.

Everything the model, data pipeline, and training loop need to be reproduced
lives in one of these three dataclasses so an experiment is fully described by
``(ModelConfig, DataConfig, TrainConfig)``.
"""
from __future__ import annotations

from dataclasses import dataclass

_VALID_IMPUTE = ("ffill_mean", "ffill", "mean", "zero")


@dataclass
class ModelConfig:
    """Architecture hyper-parameters.

    The model is a CNN-as-tokenizer feeding a Transformer encoder, with a late
    fusion of snapshot (per-account) categorical embeddings before a scalar
    regression head. See ``cc_balance.model`` for the wiring.
    """

    n_features: int                      # F: number of numeric time-series features
    seq_len: int = 12                    # T: months of history
    patch_len: int = 3                   # tokenizer patch (kernel) width in months
    patch_stride: int = 3                # tokenizer patch stride; == patch_len -> non-overlapping

    # Snapshot categoricals (card_type, promotion_category, ...). One cardinality
    # per categorical column, in the same order they appear in the ``categorical``
    # tensor. Empty tuple -> no categoricals (pure time-series model).
    cat_cardinalities: tuple[int, ...] = ()
    cat_embed_dims: tuple[int, ...] | None = None  # None -> heuristic per column

    # Transformer trunk.
    d_model: int = 128
    n_heads: int = 8
    n_layers: int = 3
    ff_mult: int = 4
    dropout: float = 0.1

    # CNN tokenizer stem: `conv_stem_layers` same-padding Conv1d layers that mix
    # features/time into d_model channels before the strided patch projection.
    conv_stem_layers: int = 1
    conv_kernel: int = 3

    pool: str = "mean"                   # mean | cls  (how the token sequence -> vector)

    # Regression head (MLP over [pooled_ts | categorical_embeddings]).
    head_hidden: int = 128
    head_dropout: float = 0.2

    def __post_init__(self) -> None:
        if self.pool not in ("mean", "cls"):
            raise ValueError(f"pool must be 'mean' or 'cls', got {self.pool!r}")
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})"
            )
        if self.patch_len > self.seq_len:
            raise ValueError("patch_len cannot exceed seq_len")
        if self.conv_stem_layers < 1:
            # The strided patch conv expects d_model in-channels, which only the
            # stem produces; with no stem the 2F channels would mismatch.
            raise ValueError("conv_stem_layers must be >= 1")
        if self.conv_kernel % 2 == 0:
            # Even kernels can't be centre-padded, so the same-padding stem would
            # change the sequence length and break patch<->mask alignment.
            raise ValueError("conv_kernel must be odd so the stem preserves seq_len")
        if self.cat_embed_dims is not None and len(self.cat_embed_dims) != len(
            self.cat_cardinalities
        ):
            raise ValueError("cat_embed_dims must align with cat_cardinalities")

    @property
    def n_patches(self) -> int:
        """Number of patch tokens the tokenizer produces (conv output length)."""
        return (self.seq_len - self.patch_len) // self.patch_stride + 1

    @property
    def resolved_cat_embed_dims(self) -> tuple[int, ...]:
        """Embedding width per categorical, using a fastai-style heuristic when
        the user did not pin them explicitly."""
        if self.cat_embed_dims is not None:
            return tuple(self.cat_embed_dims)
        return tuple(_default_embed_dim(c) for c in self.cat_cardinalities)

    @property
    def cat_embed_total(self) -> int:
        return sum(self.resolved_cat_embed_dims)


def _default_embed_dim(cardinality: int) -> int:
    """Small, sane embedding width for a categorical with `cardinality` levels."""
    return int(min(16, max(2, round(1.6 * cardinality ** 0.56))))


@dataclass
class DataConfig:
    """Describes the raw arrays and how missingness is defined.

    - ``feature_names`` / ``cat_names`` are for bookkeeping / plotting only.
    - ``impute`` controls how *random* gaps are filled before they reach the
      conv (block gaps are also filled, but additionally flagged for the
      patch-level mask token). ``ffill_mean`` = forward-fill then per-feature
      mean; ``mean`` = per-feature mean only; ``zero`` = fill with 0.
    """

    n_features: int
    seq_len: int = 12
    feature_names: tuple[str, ...] = ()
    cat_names: tuple[str, ...] = ()
    impute: str = "ffill_mean"           # ffill_mean | ffill | mean | zero
    standardize_features: bool = True
    standardize_target: bool = True

    def __post_init__(self) -> None:
        if self.impute not in _VALID_IMPUTE:
            raise ValueError(f"unknown impute strategy {self.impute!r}")


@dataclass
class TrainConfig:
    """Optimisation + early-stopping settings.

    Model selection and early stopping are both driven by holdout RMSE (the
    metric named in ``monitor``), as requested.
    """

    max_epochs: int = 100
    lr: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 256
    grad_clip: float | None = 1.0

    # Early stopping on the holdout monitor metric.
    monitor: str = "rmse"                 # which holdout metric drives selection/stop
    patience: int = 12
    min_delta: float = 0.0                # min improvement to reset the patience clock

    # LR schedule. "plateau" halves LR when holdout RMSE stalls; "cosine" anneals
    # over max_epochs; "none" keeps LR fixed.
    scheduler: str = "plateau"            # plateau | cosine | none
    plateau_factor: float = 0.5
    plateau_patience: int = 4
    min_lr: float = 1e-6

    num_workers: int = 0
    seed: int = 0
    device: str | None = None             # None -> cuda if available else cpu
    verbose: bool = True
    # Compute clean train-set metrics each epoch (an extra forward pass) so the
    # train-vs-holdout curves are comparable. Turn off to halve epoch cost when
    # you only care about the holdout curve.
    eval_train: bool = True
    deterministic: bool = False           # set cudnn deterministic for GPU repro

    # --- GPU acceleration (all no-ops on CPU) ---
    # Each is tri-state: None -> auto (enabled on CUDA, off on CPU); True/False
    # forces it. The training *process* (splits, selection, early stop, metrics)
    # is identical either way — these only change how the math is executed.
    amp: bool | None = None               # mixed precision (autocast + GradScaler)
    amp_dtype: str = "float16"            # float16 | bfloat16 (CUDA autocast dtype)
    pin_memory: bool | None = None        # pinned host memory for faster H2D copies
    cudnn_benchmark: bool | None = None   # cudnn autotuner (fixed shapes -> faster)
    persistent_workers: bool = False      # keep DataLoader workers alive across epochs
    compile: bool = False                 # torch.compile the model (PyTorch 2.x)

    def __post_init__(self) -> None:
        if self.scheduler not in ("plateau", "cosine", "none"):
            raise ValueError(f"unknown scheduler {self.scheduler!r}")
        if self.amp_dtype not in ("float16", "bfloat16"):
            raise ValueError(f"amp_dtype must be float16 or bfloat16, got {self.amp_dtype!r}")
