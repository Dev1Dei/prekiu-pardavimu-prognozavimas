# -*- coding: utf-8 -*-
# Modelio mokymas

from __future__ import annotations

import gc
import joblib
import os
import numpy as np

from evaluate import evaluate_horizons, print_results, finalize_predictions
from models.svm_backend import build_linear_svr_model, describe_svm_model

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

def train_svm_multi(X_train, y_train, X_test, y_test,
                    baselines, insample_naive_mae, input_cols, params,
                    output_dir, horizon=4, val_fraction=0.15,
                    tr_idx=None, prebuilt_tabular=None, val_idx=None, valid_mask=None):
    model_dir = os.path.join(output_dir, "svm")
    os.makedirs(model_dir, exist_ok=True)

    if prebuilt_tabular is None:
        X_tr_flat = X_train[tr_idx].reshape(len(tr_idx), -1).astype(np.float32, copy=False)
        X_te_flat = X_test.reshape(len(X_test), -1).astype(np.float32, copy=False)
        y_tr = y_train[tr_idx].astype(np.float32, copy=False)
        categorical_mode = "none"
    else:
        X_tr_flat = np.asarray(prebuilt_tabular["X_tr_flat"], dtype=np.float32)
        X_te_flat = np.asarray(prebuilt_tabular["X_te_flat"], dtype=np.float32)
        y_tr = np.asarray(prebuilt_tabular["y_tr"], dtype=np.float32)
        categorical_mode = prebuilt_tabular.get("categorical_mode", "none")

    X_tr_flat, y_tr = _maybe_subsample_train(X_tr_flat, y_tr, params, label="multi-output")

    print(f"\nSVM multi | train: {X_tr_flat.shape} | test: {X_te_flat.shape} | categorical_mode={categorical_mode}")
    integer_output = bool(params.get("integer_output", False))

    models = {}
    backend_used_by_horizon = {}
    training_history = {}
    y_pred = np.zeros((len(X_te_flat), horizon), dtype=np.float32)

    for h in range(horizon):
        print(f"\n--- SVM Multi output column H{h+1} ---")
        model, backend_used = build_linear_svr_model(params)
        model.fit(X_tr_flat, y_tr[:, h])
        y_pred[:, h] = np.asarray(model.predict(X_te_flat), dtype=np.float32).reshape(-1)
        models[f"H{h+1}"] = model
        backend_used_by_horizon[f"H{h+1}"] = backend_used
        training_history[f"H{h+1}"] = {
            "backend_used": backend_used,
            "model_description": describe_svm_model(model),
        }
        print(f"  H{h+1} done | {describe_svm_model(model)}")
        gc.collect()

    joblib.dump(models, os.path.join(model_dir, "models_multi_by_horizon.pkl"))
    y_pred_raw = finalize_predictions(y_pred, integer_output=False)
    y_pred_out = finalize_predictions(y_pred, integer_output=integer_output)
    results_df = evaluate_horizons(y_test, y_pred_raw, baselines, "SVM", insample_naive_mae, horizon=horizon, valid_mask=valid_mask)
    print_results(results_df)
    results_df.to_csv(os.path.join(model_dir, "results.csv"), index=False)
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
