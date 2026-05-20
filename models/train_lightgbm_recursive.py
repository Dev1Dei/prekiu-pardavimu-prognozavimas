# -*- coding: utf-8 -*-
# Modelio mokymas

from __future__ import annotations

import joblib
import os
import numpy as np
import lightgbm as lgb

def train_lightgbm_recursive(X_train, y_train, sku_train, input_cols, params,
                             output_dir, tr_idx, val_idx, prebuilt_tabular=None):
    model_dir = os.path.join(output_dir, "lightgbm")
    os.makedirs(model_dir, exist_ok=True)
    if prebuilt_tabular is None:
        raise ValueError("train_lightgbm_recursive expects prebuilt_tabular.")

    df_tr = prebuilt_tabular["df_tr"]
    df_val = prebuilt_tabular["df_val"]
    y_tr = np.asarray(prebuilt_tabular["y_tr"], dtype=np.float32).reshape(-1)
    y_val = np.asarray(prebuilt_tabular["y_val"], dtype=np.float32).reshape(-1)
    le = prebuilt_tabular.get("label_encoder")
    cat_feature = prebuilt_tabular.get("cat_feature", ["skuID"])
    categorical_encoders = prebuilt_tabular.get("categorical_encoders", {})

    print(f"\nLightGBM recursive | train: {df_tr.shape} | val: {df_val.shape}")
    fit_params = {k: v for k, v in params.items() if k not in ("early_stopping_rounds", "integer_output")}
    early_stopping_rounds = int(params.get("early_stopping_rounds", 500))
    integer_output = bool(params.get("integer_output", False))

    evals_result = {}
    callbacks = [
        lgb.record_evaluation(evals_result),
        lgb.early_stopping(stopping_rounds=early_stopping_rounds, verbose=False),
        lgb.log_evaluation(period=200),
    ]
    model = lgb.LGBMRegressor(**fit_params)
    model.fit(
        df_tr,
        y_tr,
        eval_set=[(df_val, y_val)],
        callbacks=callbacks,
        categorical_feature=cat_feature,
    )

    model.booster_.save_model(os.path.join(model_dir, "model_recursive.txt"))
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
