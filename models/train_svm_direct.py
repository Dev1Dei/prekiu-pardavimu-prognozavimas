# -*- coding: utf-8 -*-
# Modelio mokymas

from __future__ import annotations

import os
import gc
import joblib
import numpy as np

from evaluate import evaluate_horizons, print_results, finalize_predictions
from models.svm_backend import build_linear_svr_model, describe_svm_model

def _flatten(X: np.ndarray) -> np.ndarray:
    n = len(X)
    return X.reshape(n, -1).astype(np.float32, copy=False)

def _maybe_subsample_train(X: np.ndarray, y: np.ndarray, params: dict, label: str):

    max_rows = params.get("max_train_rows", params.get("SVM_MAX_TRAIN_ROWS", None))
    if max_rows is None:
        return X, y

    max_rows = int(max_rows)
    if max_rows <= 0 or len(X) <= max_rows:
        return X, y

    seed = int(params.get("subsample_seed", params.get("random_state", 42)))
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X), size=max_rows, replace=False)
    idx.sort()

    print(f"[svm] {label}: subsampling train rows {len(X):,} -> {max_rows:,} | seed={seed}")
    return X[idx], y[idx]

def train_svm(X_train: np.ndarray,
              y_train: np.ndarray,
              X_test: np.ndarray,
              y_test: np.ndarray,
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
    os.makedirs(os.path.join(output_dir, "svm"), exist_ok=True)

    if X_train.ndim != 3 or X_test.ndim != 3:
        raise ValueError(f"X_train and X_test must be 3D, got {X_train.ndim}D and {X_test.ndim}D")
    if y_train.ndim != 2 or y_test.ndim != 2:
        raise ValueError(f"y_train and y_test must be 2D, got {y_train.ndim}D and {y_test.ndim}D")
    if len(X_train) != len(y_train):
        raise ValueError(f"Train length mismatch: X={len(X_train)}, y={len(y_train)}")
    if len(X_test) != len(y_test):
        raise ValueError(f"Test length mismatch: X={len(X_test)}, y={len(y_test)}")
    if y_train.shape[1] != horizon:
        raise ValueError(f"y_train has {y_train.shape[1]} horizons, expected {horizon}")
    if y_test.shape[1] != horizon:
        raise ValueError(f"y_test has {y_test.shape[1]} horizons, expected {horizon}")
    if X_train.shape[2] != len(input_cols):
        raise ValueError(f"X_train has {X_train.shape[2]} features, input_cols has {len(input_cols)}")
    if X_test.shape[2] != len(input_cols):
        raise ValueError(f"X_test has {X_test.shape[2]} features, input_cols has {len(input_cols)}")

    if prebuilt_tabular is None:
        X_tr_flat = _flatten(X_train)
        X_te_flat = _flatten(X_test)
        y_tr = y_train.astype(np.float32, copy=False)
        categorical_mode = "none"
    else:
        X_tr_flat = np.asarray(prebuilt_tabular["X_tr_flat"], dtype=np.float32)
        X_te_flat = np.asarray(prebuilt_tabular["X_te_flat"], dtype=np.float32)
        y_tr = np.asarray(prebuilt_tabular["y_tr"], dtype=np.float32)
        categorical_mode = prebuilt_tabular.get("categorical_mode", "none")

    X_tr_flat, y_tr = _maybe_subsample_train(X_tr_flat, y_tr, params, label="direct")

    print(f"\nSVM direct | train: {X_tr_flat.shape} | test: {X_te_flat.shape} | categorical_mode={categorical_mode}")
    integer_output = bool(params.get("integer_output", False))

    models = {}
    backend_used_by_horizon = {}
    training_history = {}
    y_pred = np.zeros((len(X_test), horizon), dtype=np.float32)

    for h in range(horizon):
        print(f"\n--- SVM Direct H{h+1} ---")
        model, backend_used = build_linear_svr_model(params)
        model.fit(X_tr_flat, y_tr[:, h])
        y_pred[:, h] = np.asarray(model.predict(X_te_flat), dtype=np.float32).reshape(-1)
        models[f"H{h+1}"] = model
        backend_used_by_horizon[f"H{h+1}"] = backend_used
        training_history[f"H{h+1}"] = {
            "backend_used": backend_used,
            "model_description": describe_svm_model(model),
        }
        joblib.dump(model, os.path.join(output_dir, "svm", f"model_H{h+1}_{backend_used}.pkl"))
        print(f"  H{h+1} done | {describe_svm_model(model)}")
        gc.collect()

    y_pred_raw = finalize_predictions(y_pred, integer_output=False)
    y_pred_out = finalize_predictions(y_pred, integer_output=integer_output)

    results_df = evaluate_horizons(
        y_true=y_test,
        y_pred=y_pred_raw,
        baselines=baselines,
        model_name="SVM",
        insample_naive_mae=insample_naive_mae,
        horizon=horizon,
        valid_mask=valid_mask,
    )
    print_results(results_df)
    results_df.to_csv(os.path.join(output_dir, "svm", "results.csv"), index=False)

    return {
        "models": models,
        "backend_used_by_horizon": backend_used_by_horizon,
        "training_history": training_history,
        "history": training_history,
        "evals_result": {},
        "evals_results": {},
        "categorical_mode": categorical_mode,
        "y_pred": y_pred_out,
        "y_pred_raw": y_pred_raw,
        "results_df": results_df,
    }
