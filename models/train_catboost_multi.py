# -*- coding: utf-8 -*-
# Modelio mokymas

from __future__ import annotations

import copy
import os
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

from evaluate import evaluate_horizons, print_results, finalize_predictions

def _flatten(X: np.ndarray, sku_ids: np.ndarray, input_cols: list[str]) -> pd.DataFrame:
    n, seq_length, _ = X.shape
    feat_names = [f"{col}_t{t}" for t in range(seq_length) for col in input_cols]
    X_flat = X.reshape(n, -1).astype(np.float32)
    df = pd.DataFrame(X_flat, columns=feat_names)
    df["skuID"] = sku_ids.astype(str)
    return df

def train_catboost_multi(X_train, y_train, X_test, y_test, sku_train, sku_test,
                         baselines, insample_naive_mae, input_cols, params,
                         output_dir, horizon=4, val_fraction=0.15,
                         tr_idx=None, prebuilt_tabular=None, val_idx=None, valid_mask=None):
    model_dir = os.path.join(output_dir, "catboost")
    os.makedirs(model_dir, exist_ok=True)

    if prebuilt_tabular is None:
        X_tr = X_train[tr_idx]; X_val = X_train[val_idx]
        y_tr = y_train[tr_idx]; y_val = y_train[val_idx]
        sku_tr = sku_train[tr_idx]; sku_v = sku_train[val_idx]
        df_tr = _flatten(X_tr, sku_tr, input_cols)
        df_val = _flatten(X_val, sku_v, input_cols)
        df_te = _flatten(X_test, sku_test, input_cols)
        cat_features = ["skuID"]
    else:
        df_tr = prebuilt_tabular["df_tr"]
        df_val = prebuilt_tabular["df_val"]
        df_te = prebuilt_tabular["df_te"]
        cat_features = prebuilt_tabular["cat_features"]
        y_tr = prebuilt_tabular["y_tr"]
        y_val = prebuilt_tabular["y_val"]

    print(f"\nCatBoost multi | train: {df_tr.shape} | val: {df_val.shape} | test: {df_te.shape}")
    fit_params = copy.deepcopy(params)
    integer_output = fit_params.pop("integer_output", False)
    fit_params["loss_function"] = "MultiRMSE"

    model = CatBoostRegressor(**fit_params)
    model.fit(df_tr, y_tr, cat_features=cat_features, eval_set=(df_val, y_val), use_best_model=True)
    evals_result = model.get_evals_result()
    y_pred = model.predict(df_te).astype(np.float32)
    y_pred_raw = finalize_predictions(y_pred, integer_output=False)
    y_pred_out = finalize_predictions(y_pred, integer_output=integer_output)

    model.save_model(os.path.join(model_dir, "model_multi.cbm"))
    results_df = evaluate_horizons(y_test, y_pred_raw, baselines, "CatBoost", insample_naive_mae, horizon=horizon, valid_mask=valid_mask)
    print_results(results_df)
    results_df.to_csv(os.path.join(model_dir, "results.csv"), index=False)
    return {
        "models": {"multi": model},
        "evals_result": evals_result,
        "evals_results": {"H1_H4": evals_result},
        "y_pred": y_pred_out,
        "y_pred_raw": y_pred_raw,
        "results_df": results_df,
    }
