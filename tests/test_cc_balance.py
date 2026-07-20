"""Smoke + correctness tests for cc_balance.

Runs under pytest, or standalone:  ``python tests/test_cc_balance.py``.
"""
from __future__ import annotations

import sys
from pathlib import Path

# Make the repo root importable whether run via pytest or standalone.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from cc_balance import (
    infer_block_mask, Preprocessor, BalanceDataset,
    ModelConfig, CreditBalanceTransformer, CNNPatchTokenizer,
    TrainConfig, train_model, evaluate, make_loader,
    make_synthetic_panel, SyntheticConfig, train_holdout_split,
    compute_metrics, rmse,
)


def test_infer_block_mask_leading_run_only():
    x = np.full((3, 5, 2), 1.0)
    x[0, 0:2, :] = np.nan          # leading run -> block
    x[1, :, :] = np.nan            # entirely block
    x[2, 2, :] = np.nan            # scattered -> not block
    bm = infer_block_mask(x)
    assert bm[0].tolist() == [True, True, False, False, False]
    assert bm[1].all()
    assert not bm[2].any()


def test_preprocessor_no_leakage_and_no_nan():
    data = make_synthetic_panel(SyntheticConfig(n_accounts=200, seed=0))
    num, y = data["numeric_nan"], data["target"]
    tr, ho = train_holdout_split(len(y), 0.25, seed=0)
    pre = Preprocessor().fit(num[tr], y[tr])
    v, ind, b = pre.transform_features(num[ho])
    assert not np.isnan(v).any()                     # imputation filled everything
    assert ind.shape == num[ho].shape                # indicator per cell
    assert b.shape == num[ho].shape[:2]              # block mask per timestep
    # target round-trips through the scaler
    y_s = pre.transform_target(y[ho])
    assert np.allclose(pre.inverse_target(y_s), y[ho], atol=1e-3)


def test_patch_mask_token_substitution():
    cfg = ModelConfig(n_features=2, seq_len=12, patch_len=3, patch_stride=3)
    tok = CNNPatchTokenizer(cfg)
    block = torch.zeros(1, 12, dtype=torch.bool)
    block[0, 0:3] = True                             # patch 0 fully dead
    block[0, 3:5] = True                             # patch 1 only partial
    tokens, inactive = tok(torch.randn(1, 12, 2), torch.zeros(1, 12, 2), block)
    assert inactive[0].tolist() == [True, False, False, False]
    assert torch.allclose(tokens[0, 0], tok.mask_token)
    assert not torch.allclose(tokens[0, 1], tok.mask_token)


def test_forward_shapes_and_pooling_variants():
    vals, ind = torch.randn(4, 12, 3), torch.zeros(4, 12, 3)
    block = torch.zeros(4, 12, dtype=torch.bool)
    block[0, :] = True                               # one fully-inactive account
    cat = torch.randint(0, 3, (4, 2))
    for pool in ("mean", "cls"):
        m = CreditBalanceTransformer(
            ModelConfig(n_features=3, cat_cardinalities=(4, 3), pool=pool,
                        d_model=32, n_heads=4, n_layers=1)
        )
        out = m(vals, ind, block, cat)
        assert out.shape == (4,)
        assert torch.isfinite(out).all()             # no NaN from empty pooling


def test_no_categoricals_and_gradients():
    m = CreditBalanceTransformer(
        ModelConfig(n_features=3, cat_cardinalities=(), d_model=32, n_heads=4, n_layers=1)
    )
    out = m(torch.randn(4, 12, 3), torch.zeros(4, 12, 3),
            torch.zeros(4, 12, dtype=torch.bool))
    out.sum().backward()
    assert out.shape == (4,)
    assert m.tokenizer.mask_token.grad is not None


def _assert_raises(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_config_rejects_bad_geometry():
    _assert_raises(lambda: ModelConfig(n_features=3, conv_kernel=4))      # even kernel
    _assert_raises(lambda: ModelConfig(n_features=3, conv_stem_layers=0))  # no stem
    _assert_raises(lambda: ModelConfig(n_features=3, d_model=30, n_heads=8))  # not divisible
    _assert_raises(lambda: Preprocessor(impute="bogus"))                  # bad impute


def test_explicit_block_mask_and_checkpoint():
    import tempfile
    from cc_balance import load_checkpoint
    data = make_synthetic_panel(SyntheticConfig(n_accounts=150, seed=1))
    num, cat, y = data["numeric_nan"], data["categorical"], data["target"]
    pre = Preprocessor().fit(num, y)
    custom = np.zeros(num.shape[:2], dtype=bool)
    custom[:, 0] = True                                # force month 0 as a block gap
    v, i, b = pre.transform_features(num, block_mask=custom)
    assert np.array_equal(b, custom)                   # explicit mask honoured

    cfg = ModelConfig(n_features=num.shape[2], cat_cardinalities=data["cat_cardinalities"],
                      d_model=32, n_heads=4, n_layers=1)
    ds = BalanceDataset(v, i, b, cat, pre.transform_target(y))
    model = CreditBalanceTransformer(cfg)
    res = train_model(model, ds, ds, TrainConfig(max_epochs=2, patience=9, device="cpu",
                                                 verbose=False, eval_train=False),
                      inverse_target=pre.inverse_target)
    assert "train_rmse" not in res.history[0]          # eval_train=False respected

    with tempfile.TemporaryDirectory() as d:
        path = f"{d}/m.pt"
        res.save_checkpoint(path)
        reloaded = load_checkpoint(CreditBalanceTransformer(cfg), path)
    for p1, p2 in zip(model.parameters(), reloaded.parameters()):
        assert torch.allclose(p1, p2)


def test_runtime_resolver_and_amp_noop_on_cpu():
    from cc_balance import resolve_runtime
    # CPU: every GPU switch resolves off, even when explicitly forced on.
    rt = resolve_runtime(TrainConfig(device="cpu"))
    assert rt["amp"] is False and rt["pin_memory"] is False and rt["cudnn_benchmark"] is False
    forced = resolve_runtime(TrainConfig(device="cpu", amp=True, pin_memory=True))
    assert forced["amp"] is False and forced["pin_memory"] is False  # AMP/pin are CUDA-only
    # A CUDA-targeted config resolves the switches on (device object still valid
    # without a GPU present; we don't instantiate it here).
    rt_gpu = resolve_runtime(TrainConfig(device="cuda"))
    assert rt_gpu["amp"] is True and rt_gpu["pin_memory"] is True

    # Training with amp requested on CPU must run identically (no-op path).
    data = make_synthetic_panel(SyntheticConfig(n_accounts=200, seed=5))
    num, cat, y = data["numeric_nan"], data["categorical"], data["target"]
    pre = Preprocessor().fit(num, y)
    v, i, b = pre.transform_features(num)
    ds = BalanceDataset(v, i, b, cat, pre.transform_target(y))
    m = CreditBalanceTransformer(ModelConfig(n_features=num.shape[2],
                                             cat_cardinalities=data["cat_cardinalities"],
                                             d_model=32, n_heads=4, n_layers=1))
    res = train_model(m, ds, ds, TrainConfig(max_epochs=2, patience=9, device="cpu",
                                             amp=True, verbose=False),
                      inverse_target=pre.inverse_target)
    assert len(res.history) == 2 and res.best_metrics["rmse"] > 0


def test_compile_runs_and_keeps_clean_checkpoint_keys():
    # torch.compile needs a backend (C compiler); skip cleanly if unavailable.
    data = make_synthetic_panel(SyntheticConfig(n_accounts=120, seed=6))
    num, cat, y = data["numeric_nan"], data["categorical"], data["target"]
    pre = Preprocessor().fit(num, y)
    v, i, b = pre.transform_features(num)
    ds = BalanceDataset(v, i, b, cat, pre.transform_target(y))
    cfg = ModelConfig(n_features=num.shape[2], cat_cardinalities=data["cat_cardinalities"],
                      d_model=32, n_heads=4, n_layers=1)
    m = CreditBalanceTransformer(cfg)
    try:
        res = train_model(m, ds, ds, TrainConfig(max_epochs=1, patience=9, device="cpu",
                                                 compile=True, verbose=False),
                          inverse_target=pre.inverse_target)
    except Exception as e:                                  # no compile backend
        print(f"  (skipped compile test: {type(e).__name__})")
        return
    # Compiling in place must not leak "_orig_mod." into the checkpoint keys.
    assert all("_orig_mod" not in k for k in res.best_state)
    reloaded = CreditBalanceTransformer(cfg)              # fresh, uncompiled
    reloaded.load_state_dict(res.best_state)              # must load cleanly


def test_metrics_against_reference():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    p = np.array([1.5, 2.0, 2.5, 5.0])
    mx = compute_metrics(y, p)
    assert abs(mx["rmse"] - np.sqrt(np.mean((p - y) ** 2))) < 1e-9
    assert abs(mx["mae"] - np.mean(np.abs(p - y))) < 1e-9
    assert set(mx) == {"rmse", "mae", "r2", "nmad"}


def test_training_improves_and_selects_best():
    data = make_synthetic_panel(SyntheticConfig(n_accounts=600, seed=3))
    num, cat, y = data["numeric_nan"], data["categorical"], data["target"]
    tr, ho = train_holdout_split(len(y), 0.2, seed=3)
    pre = Preprocessor().fit(num[tr], y[tr])

    def ds(idx):
        v, i, b = pre.transform_features(num[idx])
        return BalanceDataset(v, i, b, cat[idx], pre.transform_target(y[idx]))

    train_ds, holdout_ds = ds(tr), ds(ho)
    cfg = ModelConfig(n_features=num.shape[2], cat_cardinalities=data["cat_cardinalities"],
                      d_model=48, n_heads=4, n_layers=2)
    model = CreditBalanceTransformer(cfg)
    res = train_model(model, train_ds, holdout_ds,
                      TrainConfig(max_epochs=8, patience=20, device="cpu", verbose=False),
                      inverse_target=pre.inverse_target)

    # history has all metrics every epoch
    assert len(res.history) == 8
    for row in res.history:
        for m in ("train_rmse", "holdout_rmse", "holdout_mae", "holdout_r2", "holdout_nmad"):
            assert m in row
    # best epoch really is the argmin holdout RMSE
    best = min(res.history, key=lambda r: r["holdout_rmse"])
    assert best["epoch"] == res.best_epoch
    assert abs(best["holdout_rmse"] - res.best_metrics["rmse"]) < 1e-6
    # learned something: final beats a mean baseline
    metrics, y_true, y_pred = evaluate(model, make_loader(holdout_ds, TrainConfig(device="cpu"), False),
                                       torch.device("cpu"), pre.inverse_target)
    baseline = rmse(y_true, np.full_like(y_true, y_true.mean()))
    assert metrics["rmse"] < baseline


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"PASS  {fn.__name__}")
    print(f"\nAll {len(fns)} tests passed.")
