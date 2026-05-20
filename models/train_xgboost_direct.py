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

def _flatten(X: np.ndarray,
             sku_ids: np.ndarray,
             input_cols: list[str],
             le: LabelEncoder | None = None) -> tuple[np.ndarray, LabelEncoder]:

    n = len(X)
    X_flat = X.reshape(n, -1).astype(np.float32, copy=False)

    if le is None:
        le = LabelEncoder()
        sku_enc = le.fit_transform(sku_ids).reshape(-1, 1).astype(np.float32)
    else:
        known = set(le.classes_)
        unseen = [s for s in sku_ids if s not in known]
        if unseen:
            print(
                f"  [XGBoost] WARNING: {len(unseen)} unseen SKU(s) in input; "
                f"remapped to {le.classes_[0]!r}."
            )
        safe = np.array([s if s in known else le.classes_[0] for s in sku_ids])
        sku_enc = le.transform(safe).reshape(-1, 1).astype(np.float32)

    return np.hstack([X_flat, sku_enc]).astype(np.float32, copy=False), le

def _print_pred_stats(model_name: str, horizon_label: str, y_true: np.ndarray, y_pred: np.ndarray, mask=None) -> None:
    y_true = np.asarray(y_true, dtype=np.float32).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=np.float32).reshape(-1)

    if mask is not None:
        mask = np.asarray(mask, dtype=bool).reshape(-1)
        y_true = y_true[mask]
        y_pred = y_pred[mask]

    if len(y_true) == 0:
        print(f"[{model_name} {horizon_label}] no valid rows for prediction diagnostics")
        return

    err = np.abs(y_true - y_pred)
    print(
        f"[{model_name} {horizon_label}] pred stats | "
        f"actual mean={np.mean(y_true):.4f}, p95={np.percentile(y_true, 95):.4f}, max={np.max(y_true):.4f} | "
        f"pred mean={np.mean(y_pred):.4f}, median={np.median(y_pred):.4f}, "
        f"p95={np.percentile(y_pred, 95):.4f}, max={np.max(y_pred):.4f} | "
        f"abs_err p95={np.percentile(err, 95):.4f}, max={np.max(err):.4f}"
    )

def train_xgboost(X_train: np.ndarray,
                  y_train: np.ndarray,
                  X_test: np.ndarray,
                  y_test: np.ndarray,
                  sku_train: np.ndarray,
                  sku_test: np.ndarray,
                  baselines: dict[str, np.ndarray],
                  insample_naive_mae: float,
                  input_cols: list[str],
                  params: dict,
                  output_dir: str,
                  horizon: int = 4,
                  val_fraction: float = 0.15,
                  tr_idx: np.ndarray | None = None,
                  prebuilt_tabular: dict | None = None,
                  val_idx: np.ndarray | None = None,
                  valid_mask: np.ndarray | None = None) -> dict:
    os.makedirs(os.path.join(output_dir, "xgboost"), exist_ok=True)

    if X_train.ndim != 3 or X_test.ndim != 3:
        raise ValueError(f"X_train and X_test must be 3D, got {X_train.ndim}D and {X_test.ndim}D")
    if y_train.ndim != 2 or y_test.ndim != 2:
        raise ValueError(f"y_train and y_test must be 2D, got {y_train.ndim}D and {y_test.ndim}D")
    if len(X_train) != len(y_train) or len(X_train) != len(sku_train):
        raise ValueError(f"Train length mismatch: X={len(X_train)}, y={len(y_train)}, sku={len(sku_train)}")
    if len(X_test) != len(y_test) or len(X_test) != len(sku_test):
        raise ValueError(f"Test length mismatch: X={len(X_test)}, y={len(y_test)}, sku={len(sku_test)}")
    if y_train.shape[1] != horizon:
        raise ValueError(f"y_train has {y_train.shape[1]} horizons, expected {horizon}")
    if y_test.shape[1] != horizon:
        raise ValueError(f"y_test has {y_test.shape[1]} horizons, expected {horizon}")
    if X_train.shape[2] != len(input_cols):
        raise ValueError(f"X_train has {X_train.shape[2]} features, input_cols has {len(input_cols)}")
    if X_test.shape[2] != len(input_cols):
        raise ValueError(f"X_test has {X_test.shape[2]} features, input_cols has {len(input_cols)}")

    if prebuilt_tabular is None:
        if tr_idx is None or val_idx is None:
            raise ValueError("train_xgboost expects tr_idx/val_idx when prebuilt_tabular is not supplied.")
        X_tr_flat, le = _flatten(X_train[tr_idx], sku_train[tr_idx], input_cols, le=None)
        X_val_flat, _ = _flatten(X_train[val_idx], sku_train[val_idx], input_cols, le=le)
        X_te_flat, _ = _flatten(X_test, sku_test, input_cols, le=le)
        y_tr = y_train[tr_idx]
        y_val = y_train[val_idx]
    else:
        X_tr_flat = np.asarray(prebuilt_tabular["X_tr_flat"], dtype=np.float32)
        X_val_flat = np.asarray(prebuilt_tabular["X_val_flat"], dtype=np.float32)
        X_te_flat = np.asarray(prebuilt_tabular["X_te_flat"], dtype=np.float32)
        le = prebuilt_tabular.get("label_encoder")
        y_tr = np.asarray(prebuilt_tabular["y_tr"], dtype=np.float32)
        y_val = np.asarray(prebuilt_tabular["y_val"], dtype=np.float32)

    max_train_rows = params.get("max_train_rows", None)
    sub_idx = _maybe_subsample_indices(
        n_rows=len(X_tr_flat),
        max_rows=max_train_rows,
        seed=int(params.get("subsample_seed", params.get("random_state", 42))),
    )
    if sub_idx is not None:
        print(f"[XGBoost] Subsampling train rows for XGBoost: {len(X_tr_flat):,} -> {len(sub_idx):,}")
        X_tr_flat = X_tr_flat[sub_idx]
        y_tr = y_tr[sub_idx]

    print(f"\nXGBoost | train: {X_tr_flat.shape} | val: {X_val_flat.shape} | test: {X_te_flat.shape}")

    fit_params = _clean_xgb_params(params)
    early_stopping_rounds = int(params.get("early_stopping_rounds", 200))
    integer_output = bool(params.get("integer_output", False))
    verbose_fit = bool(fit_params.get("verbosity", 0) > 0)

    models = {}
    evals_results = {}
    y_pred = np.zeros((len(X_test), horizon), dtype=np.float32)

    for h in range(horizon):
        print(f"\n--- XGBoost H{h + 1} ---")
        model = XGBRegressor(
            **fit_params,
            early_stopping_rounds=early_stopping_rounds,
        )
        model.fit(
            X_tr_flat,
            y_tr[:, h],
            eval_set=[(X_val_flat, y_val[:, h])],
            verbose=verbose_fit,
        )
        pred_h = np.asarray(model.predict(X_te_flat), dtype=np.float32).reshape(-1)
        y_pred[:, h] = pred_h
        models[f"H{h + 1}"] = model
        evals_results[f"H{h + 1}"] = model.evals_result()

        model.save_model(os.path.join(output_dir, "xgboost", f"model_H{h + 1}.json"))
        best_iter = getattr(model, "best_iteration", None)
        best_score = getattr(model, "best_score", None)
        print(f"  H{h + 1} best_iteration={best_iter} | best_score={best_score}")

        mask_h = None
        if valid_mask is not None and np.asarray(valid_mask).ndim == 2 and np.asarray(valid_mask).shape[1] > h:
            mask_h = np.asarray(valid_mask)[:, h]
        _print_pred_stats("XGBoost", f"H{h + 1}", y_test[:, h], pred_h, mask=mask_h)

    y_pred_raw = finalize_predictions(y_pred, integer_output=False)
    y_pred_out = finalize_predictions(y_pred, integer_output=integer_output)

    if le is not None:
        joblib.dump(le, os.path.join(output_dir, "xgboost", "sku_label_encoder.pkl"))
        print(f"  Saved SKU LabelEncoder ({len(le.classes_)} classes)")

    results_df = evaluate_horizons(
        y_true=y_test,
        y_pred=y_pred_raw,
        baselines=baselines,
        model_name="XGBoost",
        insample_naive_mae=insample_naive_mae,
        horizon=horizon,
        valid_mask=valid_mask,
    )
    print_results(results_df)
    results_df.to_csv(os.path.join(output_dir, "xgboost", "results.csv"), index=False)

    return {
        "models": models,
        "evals_results": evals_results,
        "evals_result": evals_results,
        "y_pred": y_pred_out,
        "y_pred_raw": y_pred_raw,
        "results_df": results_df,
    }
