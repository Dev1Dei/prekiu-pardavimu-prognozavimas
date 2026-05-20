# -*- coding: utf-8 -*-
# Modelio mokymas

from __future__ import annotations

import os
import joblib
import numpy as np
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBRegressor

from evaluate import evaluate_horizons, print_results, finalize_predictions

_CUSTOM_XGB_PARAM_KEYS = {
    "early_stopping_rounds",
    "integer_output",
    "sku_embedding_dim",
    "slid_embedding_dim",
    "max_train_rows",
    "subsample_seed",
}

def _clean_xgb_params(params: dict) -> dict:
    out = {k: v for k, v in params.items() if k not in _CUSTOM_XGB_PARAM_KEYS}
    out.setdefault("objective", "reg:squarederror")
    out.setdefault("eval_metric", "rmse")
    out.setdefault("tree_method", "hist")
    return out

def _maybe_subsample_indices(n_rows: int, max_rows: int | None, seed: int = 42) -> np.ndarray | None:
    if max_rows is None:
        return None
    max_rows = int(max_rows)
    if max_rows <= 0 or n_rows <= max_rows:
        return None
    rng = np.random.default_rng(seed)
    idx = rng.choice(n_rows, size=max_rows, replace=False)
    idx.sort()
    return idx

def _flatten(X: np.ndarray, sku_ids: np.ndarray, le: LabelEncoder | None = None):
    n = len(X)
    X_flat = X.reshape(n, -1).astype(np.float32, copy=False)
    if le is None:
        le = LabelEncoder()
        sku_enc = le.fit_transform(sku_ids).reshape(-1, 1).astype(np.float32)
    else:
        known = set(le.classes_)
        safe = np.array([s if s in known else le.classes_[0] for s in sku_ids])
        sku_enc = le.transform(safe).reshape(-1, 1).astype(np.float32)
    return np.hstack([X_flat, sku_enc]).astype(np.float32, copy=False), le

def _print_pred_stats(horizon_label: str, y_true: np.ndarray, y_pred: np.ndarray, mask=None) -> None:
    y_true = np.asarray(y_true, dtype=np.float32).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=np.float32).reshape(-1)
    if mask is not None:
        mask = np.asarray(mask, dtype=bool).reshape(-1)
        y_true = y_true[mask]
        y_pred = y_pred[mask]
    if len(y_true) == 0:
        return
    err = np.abs(y_true - y_pred)
    print(
        f"[XGBoost multi {horizon_label}] pred stats | "
        f"actual mean={np.mean(y_true):.4f}, p95={np.percentile(y_true, 95):.4f}, max={np.max(y_true):.4f} | "
        f"pred mean={np.mean(y_pred):.4f}, median={np.median(y_pred):.4f}, "
        f"p95={np.percentile(y_pred, 95):.4f}, max={np.max(y_pred):.4f} | "
        f"abs_err p95={np.percentile(err, 95):.4f}, max={np.max(err):.4f}"
    )

def train_xgboost_multi(X_train, y_train, X_test, y_test, sku_train, sku_test,
                        baselines, insample_naive_mae, input_cols, params,
                        output_dir, horizon=4, val_fraction=0.15,
                        tr_idx=None, prebuilt_tabular=None, val_idx=None, valid_mask=None):
    model_dir = os.path.join(output_dir, "xgboost")
    os.makedirs(model_dir, exist_ok=True)

    if prebuilt_tabular is None:
        if tr_idx is None or val_idx is None:
            raise ValueError("train_xgboost_multi expects tr_idx/val_idx when prebuilt_tabular is not supplied.")
        X_tr, le = _flatten(X_train[tr_idx], sku_train[tr_idx], None)
        X_val, _ = _flatten(X_train[val_idx], sku_train[val_idx], le)
        X_te, _ = _flatten(X_test, sku_test, le)
        y_tr = y_train[tr_idx]
        y_val = y_train[val_idx]
    else:
        X_tr = np.asarray(prebuilt_tabular["X_tr_flat"], dtype=np.float32)
        X_val = np.asarray(prebuilt_tabular["X_val_flat"], dtype=np.float32)
        X_te = np.asarray(prebuilt_tabular["X_te_flat"], dtype=np.float32)
        y_tr = np.asarray(prebuilt_tabular["y_tr"], dtype=np.float32)
        y_val = np.asarray(prebuilt_tabular["y_val"], dtype=np.float32)
        le = prebuilt_tabular.get("label_encoder")

    max_train_rows = params.get("max_train_rows", None)
    sub_idx = _maybe_subsample_indices(
        n_rows=len(X_tr),
        max_rows=max_train_rows,
        seed=int(params.get("subsample_seed", params.get("random_state", 42))),
    )
    if sub_idx is not None:
        print(f"[XGBoost multi] Subsampling train rows: {len(X_tr):,} -> {len(sub_idx):,}")
        X_tr = X_tr[sub_idx]
        y_tr = y_tr[sub_idx]

    print(f"\nXGBoost multi | train: {X_tr.shape} | val: {X_val.shape} | test: {X_te.shape}")

    fit_params = _clean_xgb_params(params)
    early_stopping_rounds = int(params.get("early_stopping_rounds", 200))
    integer_output = bool(params.get("integer_output", False))
    verbose_fit = bool(fit_params.get("verbosity", 0) > 0)

    models = {}
    evals_results = {}
    y_pred = np.zeros((len(X_te), horizon), dtype=np.float32)

    for h in range(horizon):
        print(f"\n--- XGBoost multi H{h + 1} ---")
        model = XGBRegressor(
            **fit_params,
            early_stopping_rounds=early_stopping_rounds,
        )
        model.fit(
            X_tr,
            y_tr[:, h],
            eval_set=[(X_val, y_val[:, h])],
            verbose=verbose_fit,
        )
        pred_h = np.asarray(model.predict(X_te), dtype=np.float32).reshape(-1)
        y_pred[:, h] = pred_h
        models[f"H{h + 1}"] = model
        evals_results[f"H{h + 1}"] = model.evals_result()
        model.save_model(os.path.join(model_dir, f"model_multi_H{h + 1}.json"))
        print(f"  H{h + 1} best_iteration={getattr(model, 'best_iteration', None)} | best_score={getattr(model, 'best_score', None)}")

        mask_h = None
        if valid_mask is not None and np.asarray(valid_mask).ndim == 2 and np.asarray(valid_mask).shape[1] > h:
            mask_h = np.asarray(valid_mask)[:, h]
        _print_pred_stats(f"H{h + 1}", y_test[:, h], pred_h, mask=mask_h)

    joblib.dump(models, os.path.join(model_dir, "models_multi_by_horizon.pkl"))
    if le is not None:
        joblib.dump(le, os.path.join(model_dir, "sku_label_encoder.pkl"))

    y_pred_raw = finalize_predictions(y_pred, integer_output=False)
    y_pred_out = finalize_predictions(y_pred, integer_output=integer_output)

    results_df = evaluate_horizons(
        y_test,
        y_pred_raw,
        baselines,
        "XGBoost",
        insample_naive_mae,
        horizon=horizon,
        valid_mask=valid_mask,
    )
    print_results(results_df)
    results_df.to_csv(os.path.join(model_dir, "results.csv"), index=False)

    return {
        "models": models,
        "evals_results": evals_results,
        "evals_result": evals_results,
        "y_pred": y_pred_out,
        "y_pred_raw": y_pred_raw,
        "results_df": results_df,
    }
