# cc_balance

Transformer forecaster for **yearly average credit-card balance** — one scalar
per account — from 12 months of numeric time-series features plus static
(snapshot) categoricals.

## Architecture

```
values, indicator, block_mask                         categorical (snapshot)
        │                                                     │
CNNPatchTokenizer                                             │
  • 2F input channels = imputed values ⊕ missing indicators   │
  • same-padding conv stem (feature/time mixing)              │
  • strided patch conv  → L patch tokens                      │
  • dead patches → learned BERT-style mask token              │
        │                                                     │
Transformer encoder (+ optional CLS)                          │
        │                                                     │
pooled time-series vector ─────── concat (LATE fusion) ── categorical embeddings
                                        │
                                    MLP head
                                        │
                              scalar balance prediction
```

Reference points: CTTS / Stockformer / CTLNet (CNN-as-tokenizer → Transformer).

### Missingness — handled two ways
- **Random gaps** → imputed **and** flagged in an indicator channel per feature.
  The conv sees `2F` channels (value + "this was fabricated" flag) so it can
  learn to discount imputed positions.
- **Block / systematic gaps** (account opened mid-window) → if a *whole patch*
  is dead, its token is replaced by a single learned mask vector rather than
  convolving over imputed emptiness. Partially-dead patches still go through the
  conv (their cells carry the indicator flag).

### Late fusion
Snapshot categoricals are embedded per column, then concatenated with the
**pooled** Transformer output before the MLP head — fused late, so the
Transformer only ever sees the time series.

## Quickstart

```python
from cc_balance import (
    make_synthetic_panel, train_holdout_split, Preprocessor, BalanceDataset,
    ModelConfig, CreditBalanceTransformer, TrainConfig, train_model,
)

data = make_synthetic_panel()                      # or your own loader
num, cat, y = data["numeric_nan"], data["categorical"], data["target"]

tr, ho = train_holdout_split(len(y), holdout_frac=0.2, seed=0)
pre = Preprocessor().fit(num[tr], y[tr])           # fit on TRAIN only

def ds(idx):
    v, i, b = pre.transform_features(num[idx])
    return BalanceDataset(v, i, b, cat[idx], pre.transform_target(y[idx]))

cfg = ModelConfig(n_features=num.shape[2], cat_cardinalities=data["cat_cardinalities"])
model = CreditBalanceTransformer(cfg)
result = train_model(model, ds(tr), ds(ho), TrainConfig(),
                     inverse_target=pre.inverse_target)   # RMSE on real scale

result.to_json("history.json")                     # per-epoch RMSE/MAE/R2/NMAD
```

## CPU vs GPU training

`train_model` is a single device-agnostic engine — the training *process*
(train/holdout split, holdout-RMSE selection, early stopping, per-epoch
RMSE/MAE/R²/NMAD) is identical on CPU and GPU. Leave `TrainConfig.device=None`
to auto-detect CUDA. On a GPU it additionally turns on, by default:

| `TrainConfig` field | effect on CUDA | on CPU |
|---------------------|----------------|--------|
| `amp` (+ `amp_dtype`) | mixed precision: `autocast` + `GradScaler` | no-op |
| `pin_memory`          | pinned host memory + non-blocking copies | off |
| `cudnn_benchmark`     | cudnn kernel autotuner (fixed shapes)    | off |
| `num_workers` / `persistent_workers` | parallel data loading | serial |
| `compile`             | `torch.compile(model)`                   | off |

Each acceleration switch is **tri-state**: `None` = auto (on for CUDA, off for
CPU), or force `True`/`False`. Metrics and early stopping always run in fp32 on
the original balance scale, so mixed precision never changes model selection.
`resolve_runtime(cfg)` reports what will actually run:

```python
from cc_balance import TrainConfig, resolve_runtime
rt = resolve_runtime(TrainConfig(device=None))
# {'device': cuda, 'amp': True, 'pin_memory': True, 'cudnn_benchmark': True, ...}

# GPU-tuned run (all no-ops if there's no GPU):
cfg = TrainConfig(batch_size=1024, num_workers=4, amp=None,   # None = auto
                  persistent_workers=True, deterministic=False)
```

Set `deterministic=True` for bit-reproducible GPU runs (disables the autotuner).
Checkpoints stay portable even with `compile=True` — weights are snapshotted
through the uncompiled module, so `load_checkpoint` works into a plain model.

## Bringing your own data

Provide three arrays:

| array         | shape       | dtype  | meaning                                  |
|---------------|-------------|--------|------------------------------------------|
| `numeric_nan` | `(N, T, F)` | float  | features, `np.nan` in missing cells      |
| `categorical` | `(N, C)`    | int    | snapshot categoricals (0-indexed levels) |
| `target`      | `(N,)`      | float  | yearly average balance                   |

`Preprocessor` infers the block mask from leading all-NaN months. If you know
each account's open month, build the `(N, T)` bool block mask yourself and pass
the arrays straight to `BalanceDataset` for exact control.

## Modules

| module          | contents                                                        |
|-----------------|-----------------------------------------------------------------|
| `config.py`     | `ModelConfig`, `DataConfig`, `TrainConfig`                       |
| `preprocess.py` | imputation, indicator/block-mask build, feature/target scalers  |
| `data.py`       | `BalanceDataset`, `collate`, `move_batch`                       |
| `tokenizer.py`  | `CNNPatchTokenizer` (conv tokens + patch mask token)            |
| `model.py`      | `CreditBalanceTransformer`                                       |
| `metrics.py`    | `rmse`, `mae`, `r2`, `nmad`, `compute_metrics`                  |
| `train.py`      | `train_model` (holdout-RMSE selection + early stop), `evaluate` |
| `synthetic.py`  | `make_synthetic_panel` for the demo/tests                       |

See `notebooks/credit_balance_transformer_demo.ipynb` for the full
training + transformer-tuning walkthrough.
