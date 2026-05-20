# -*- coding: utf-8 -*-
# Modelio mokymas

from __future__ import annotations

import copy
import os
import numpy as np
from catboost import CatBoostRegressor

def train_catboost_recursive(X_train, y_train, sku_train, input_cols, params,
                             output_dir, tr_idx, val_idx, prebuilt_tabular=None):
    model_dir = os.path.join(output_dir, "catboost")
    os.makedirs(model_dir, exist_ok=True)

    if prebuilt_tabular is None:
        raise ValueError("train_catboost_recursive expects prebuilt_tabular for consistency.")

    df_tr = prebuilt_tabular["df_tr"]
    df_val = prebuilt_tabular["df_val"]
    cat_features = prebuilt_tabular["cat_features"]
    y_tr = np.asarray(prebuilt_tabular["y_tr"], dtype=np.float32).reshape(-1)
    y_val = np.asarray(prebuilt_tabular["y_val"], dtype=np.float32).reshape(-1)

    print(f"\nCatBoost recursive | train: {df_tr.shape} | val: {df_val.shape}")
    fit_params = copy.deepcopy(params)
    integer_output = bool(fit_params.pop("integer_output", False))
    fit_params["loss_function"] = "RMSE"

    model = CatBoostRegressor(**fit_params)
    model.fit(df_tr, y_tr, cat_features=cat_features, eval_set=(df_val, y_val), use_best_model=True)
    evals_result = model.get_evals_result()
    model.save_model(os.path.join(model_dir, "model_recursive.cbm"))
    return {
        "model": model,
        "models": {"recursive": model},
        "evals_result": evals_result,
        "evals_results": {"recursive": evals_result},
        "integer_output": integer_output,
        "categorical_encoders": prebuilt_tabular.get("categorical_encoders", {}),
    }
