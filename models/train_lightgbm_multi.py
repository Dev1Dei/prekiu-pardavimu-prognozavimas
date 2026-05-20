# -*- coding: utf-8 -*-
# Modelio mokymas

from __future__ import annotations

import joblib
import os
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.preprocessing import LabelEncoder

from evaluate import evaluate_horizons, print_results, finalize_predictions

def _flatten(X: np.ndarray, sku_ids: np.ndarray, le: LabelEncoder | None = None):
    n = len(X)
    df = pd.DataFrame(X.reshape(n, -1).astype(np.float32))
    if le is None:
        le = LabelEncoder()
        sku_enc = le.fit_transform(sku_ids).astype(np.int32)
    else:
        known = set(le.classes_)
        safe = np.array([s if s in known else le.classes_[0] for s in sku_ids])
        sku_enc = le.transform(safe).astype(np.int32)
    df["skuID"] = sku_enc
    return df, le

def train_lightgbm_multi(X_train, y_train, X_test, y_test, sku_train, sku_test,
                         baselines, insample_naive_mae, input_cols, params,
                         output_dir, horizon=4, val_fraction=0.15,
                         tr_idx=None, prebuilt_tabular=None, val_idx=None, valid_mask=None):
    model_dir = os.path.join(output_dir, "lightgbm")
    os.makedirs(model_dir, exist_ok=True)

    if prebuilt_tabular is None:
        if tr_idx is None or val_idx is None:
            raise ValueError("train_lightgbm_multi expects tr_idx/val_idx when prebuilt_tabular is not supplied.")
        df_tr, le = _flatten(X_train[tr_idx], sku_train[tr_idx], None)
        df_val, _ = _flatten(X_train[val_idx], sku_train[val_idx], le)
        df_te, _ = _flatten(X_test, sku_test, le)
        y_tr = y_train[tr_idx]
        y_val = y_train[val_idx]
        cat_feature = ["skuID"]
    else:
        df_tr = prebuilt_tabular["df_tr"]
        df_val = prebuilt_tabular["df_val"]
        df_te = prebuilt_tabular["df_te"]
        y_tr = np.asarray(prebuilt_tabular["y_tr"], dtype=np.float32)
        y_val = np.asarray(prebuilt_tabular["y_val"], dtype=np.float32)
        le = prebuilt_tabular.get("label_encoder")
        cat_feature = prebuilt_tabular.get("cat_feature", ["skuID"])

    print(f"\nLightGBM multi | train: {df_tr.shape} | val: {df_val.shape} | test: {df_te.shape}")

    fit_params = {k: v for k, v in params.items() if k not in ("early_stopping_rounds", "integer_output")}
    early_stopping_rounds = int(params.get("early_stopping_rounds", 500))
    integer_output = bool(params.get("integer_output", False))

    models = {}
    evals_results = {}
    y_pred = np.zeros((len(df_te), horizon), dtype=np.float32)

    for h in range(horizon):
        print(f"\n--- LightGBM multi H{h+1} ---")
        evals_result_h = {}
        callbacks = [
            lgb.record_evaluation(evals_result_h),
            lgb.early_stopping(stopping_rounds=early_stopping_rounds, verbose=False),
            lgb.log_evaluation(period=200),
        ]
        model = lgb.LGBMRegressor(**fit_params)
        model.fit(
            df_tr,
            y_tr[:, h],
            eval_set=[(df_val, y_val[:, h])],
            callbacks=callbacks,
            categorical_feature=cat_feature,
        )
        y_pred[:, h] = np.asarray(model.predict(df_te), dtype=np.float32).reshape(-1)
        models[f"H{h+1}"] = model
        evals_results[f"H{h+1}"] = evals_result_h
        model.booster_.save_model(os.path.join(model_dir, f"model_multi_H{h+1}.txt"))
        print(f"  H{h+1} best_iteration={getattr(model, 'best_iteration_', None)}")

    joblib.dump(models, os.path.join(model_dir, "models_multi_by_horizon.pkl"))
    if le is not None:
        joblib.dump(le, os.path.join(model_dir, "sku_label_encoder.pkl"))

    y_pred_raw = finalize_predictions(y_pred, integer_output=False)
    y_pred_out = finalize_predictions(y_pred, integer_output=integer_output)
    results_df = evaluate_horizons(y_test, y_pred_raw, baselines, "LightGBM", insample_naive_mae, horizon=horizon, valid_mask=valid_mask)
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
