# -*- coding: utf-8 -*-
# Modelio mokymas

from __future__ import annotations

import os
import joblib
import numpy as np
from xgboost import XGBRegressor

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

def _print_pred_stats(y_true: np.ndarray, y_pred: np.ndarray) -> None:
    y_true = np.asarray(y_true, dtype=np.float32).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=np.float32).reshape(-1)
    if len(y_true) == 0:
        return
    err = np.abs(y_true - y_pred)
    print(
        f"[XGBoost recursive val] pred stats | "
        f"actual mean={np.mean(y_true):.4f}, p95={np.percentile(y_true, 95):.4f}, max={np.max(y_true):.4f} | "
        f"pred mean={np.mean(y_pred):.4f}, median={np.median(y_pred):.4f}, "
        f"p95={np.percentile(y_pred, 95):.4f}, max={np.max(y_pred):.4f} | "
        f"abs_err p95={np.percentile(err, 95):.4f}, max={np.max(err):.4f}"
    )

def train_xgboost_recursive(X_train, y_train, sku_train, input_cols, params,
                            output_dir, tr_idx, val_idx, prebuilt_tabular=None):
    model_dir = os.path.join(output_dir, "xgboost")
    os.makedirs(model_dir, exist_ok=True)

    if prebuilt_tabular is None:
        raise ValueError("train_xgboost_recursive expects prebuilt_tabular.")

    X_tr = np.asarray(prebuilt_tabular["X_tr_flat"], dtype=np.float32)
    y_tr = np.asarray(prebuilt_tabular["y_tr"], dtype=np.float32).reshape(-1)
    X_val = np.asarray(prebuilt_tabular.get("X_val_flat"), dtype=np.float32)
    y_val = np.asarray(prebuilt_tabular.get("y_val"), dtype=np.float32).reshape(-1)

    le = prebuilt_tabular.get("label_encoder")
    categorical_encoders = prebuilt_tabular.get("categorical_encoders", {})

    max_train_rows = params.get("max_train_rows", None)
    sub_idx = _maybe_subsample_indices(
        n_rows=len(X_tr),
        max_rows=max_train_rows,
        seed=int(params.get("subsample_seed", params.get("random_state", 42))),
    )
    if sub_idx is not None:
        print(f"[XGBoost recursive] Subsampling train rows: {len(X_tr):,} -> {len(sub_idx):,}")
        X_tr = X_tr[sub_idx]
        y_tr = y_tr[sub_idx]

    print(f"\nXGBoost recursive | train: {X_tr.shape} | val: {X_val.shape}")

    fit_params = _clean_xgb_params(params)
    early_stopping_rounds = int(params.get("early_stopping_rounds", 200))
    integer_output = bool(params.get("integer_output", False))
    verbose_fit = bool(fit_params.get("verbosity", 0) > 0)

    model = XGBRegressor(
        **fit_params,
        early_stopping_rounds=early_stopping_rounds,
    )
    model.fit(
        X_tr,
        y_tr,
        eval_set=[(X_val, y_val)],
        verbose=verbose_fit,
    )

    evals_result = model.evals_result()
    val_pred = np.asarray(model.predict(X_val), dtype=np.float32).reshape(-1)
    _print_pred_stats(y_val, val_pred)
    print(f"  recursive best_iteration={getattr(model, 'best_iteration', None)} | best_score={getattr(model, 'best_score', None)}")

    model.save_model(os.path.join(model_dir, "model_recursive.json"))
    joblib.dump(model, os.path.join(model_dir, "model_recursive.pkl"))
    joblib.dump(le, os.path.join(model_dir, "sku_label_encoder.pkl"))
    joblib.dump(categorical_encoders, os.path.join(model_dir, "categorical_encoders.pkl"))

    return {
        "model": model,
        "models": {"recursive": model},
        "evals_result": evals_result,
        "evals_results": {"recursive": evals_result},
        "label_encoder": le,
        "categorical_encoders": categorical_encoders,
        "integer_output": integer_output,
    }
