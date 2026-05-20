# -*- coding: utf-8 -*-
# Modelio mokymas

from __future__ import annotations

import joblib
import os
import numpy as np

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

def train_svm_recursive(X_train, y_train, input_cols, params,
                        output_dir, tr_idx, val_idx, prebuilt_tabular=None):
    model_dir = os.path.join(output_dir, "svm")
    os.makedirs(model_dir, exist_ok=True)
    if prebuilt_tabular is None:
        raise ValueError("train_svm_recursive expects prebuilt_tabular.")

    X_tr = np.asarray(prebuilt_tabular["X_tr_flat"], dtype=np.float32)
    y_tr = np.asarray(prebuilt_tabular["y_tr"], dtype=np.float32).reshape(-1)
    categorical_mode = prebuilt_tabular.get("categorical_mode", "none")

    X_tr, y_tr = _maybe_subsample_train(X_tr, y_tr, params, label="recursive")

    print(f"\nSVM recursive | train: {X_tr.shape} | categorical_mode={categorical_mode}")
    integer_output = bool(params.get("integer_output", False))
    model, backend_used = build_linear_svr_model(params)
    model.fit(X_tr, y_tr)
    joblib.dump(model, os.path.join(model_dir, f"model_recursive_{backend_used}.pkl"))
    model_description = describe_svm_model(model)
    training_history = {"recursive": {"backend_used": backend_used, "model_description": model_description}}
    print(f"  recursive model done | {model_description}")
    return {
        "model": model,
        "models": {"recursive": model},
        "backend_used": backend_used,
        "training_history": training_history,
        "history": training_history,
        "evals_result": {},
        "evals_results": {},
        "integer_output": integer_output,
        "categorical_mode": categorical_mode,
        "categorical_encoders": prebuilt_tabular.get("categorical_encoders", {}),
    }
