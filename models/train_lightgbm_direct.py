# -*- coding: utf-8 -*-
# Modelio mokymas

import os
import joblib
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.preprocessing import LabelEncoder

from evaluate import evaluate_horizons, print_results, finalize_predictions

                                                              

                                                              

def _flatten(X: np.ndarray,
             sku_ids: np.ndarray,
             le: LabelEncoder = None) -> tuple[pd.DataFrame, LabelEncoder]:

    N      = len(X)
    X_flat = X.reshape(N, -1).astype(np.float32)
    df     = pd.DataFrame(X_flat)

    if le is None:
        le      = LabelEncoder()
        sku_enc = le.fit_transform(sku_ids).astype(np.int32)
    else:
        known         = set(le.classes_)
        unseen_unique = [s for s in set(sku_ids) if s not in known]
        if unseen_unique:
            print(f"  [LightGBM] WARNING: {len(unseen_unique)} unique unseen SKU(s) in input — "
                  f"remapped to '{le.classes_[0]}'. Check pipeline for data leakage.")
        safe    = np.array([s if s in known else le.classes_[0] for s in sku_ids])
        sku_enc = le.transform(safe).astype(np.int32)

    df["skuID"] = sku_enc
    return df, le

                                                              

                                                              

def train_lightgbm(X_train: np.ndarray,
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

    os.makedirs(os.path.join(output_dir, "lightgbm"), exist_ok=True)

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
    if not (0 < val_fraction < 1):
        raise ValueError(f"val_fraction must be in (0, 1), got {val_fraction}")
    if len(X_train) < 2:
        raise ValueError("Need at least 2 training sequences for LightGBM train/val split.")

    if prebuilt_tabular is None:
        if tr_idx is None or val_idx is None:
            tr_idx, val_idx = [], []
            for sku in np.unique(sku_train):
                mask = np.where(sku_train == sku)[0]
                n_sku = len(mask)
                n_v = max(1, int(n_sku * val_fraction)) if n_sku >= 2 else 0
                n_t = n_sku - n_v
                tr_idx.extend(mask[:n_t].tolist())
                val_idx.extend(mask[n_t:].tolist())

            tr_idx = np.array(tr_idx)
            val_idx = np.array(val_idx)

        if len(tr_idx) == 0:
            raise ValueError("Per-SKU val split left no training sequences.")
        if len(val_idx) == 0:
            raise ValueError("Per-SKU val split left no validation sequences.")

        X_tr = X_train[tr_idx]; X_val = X_train[val_idx]
        y_tr = y_train[tr_idx]; y_val = y_train[val_idx]
        sku_tr = sku_train[tr_idx]; sku_v = sku_train[val_idx]

        df_tr, le = _flatten(X_tr, sku_tr, le=None)
        df_val, _ = _flatten(X_val, sku_v, le=le)
        df_te, _ = _flatten(X_test, sku_test, le=le)
        cat_feature = ["skuID"]
    else:
        df_tr = prebuilt_tabular["df_tr"]
        df_val = prebuilt_tabular["df_val"]
        df_te = prebuilt_tabular["df_te"]
        cat_feature = prebuilt_tabular["cat_feature"]
        le = prebuilt_tabular["label_encoder"]
        y_tr = prebuilt_tabular["y_tr"]
        y_val = prebuilt_tabular["y_val"]

    print(f"\nLightGBM | train: {df_tr.shape} | val: {df_val.shape} | test: {df_te.shape}")

    fit_params = {
        k: v for k, v in params.items()
        if k not in ("early_stopping_rounds", "integer_output")
    }
    early_stopping_rounds = params.get("early_stopping_rounds", 500)
    integer_output = params.get("integer_output", False)

    models = {}
    evals_results = {}
    y_pred = np.zeros((len(X_test), horizon), dtype=np.float32)

    for h in range(horizon):
        print(f"\n--- LightGBM H{h+1} ---")

        evals_result_h = {}
        callbacks = [
            lgb.record_evaluation(evals_result_h),
            lgb.early_stopping(stopping_rounds=early_stopping_rounds, verbose=False),
            lgb.log_evaluation(period=200),
        ]
        model = lgb.LGBMRegressor(**fit_params)
        model.fit(
            df_tr,  y_tr[:, h],
            eval_set=[(df_val, y_val[:, h])],
            callbacks=callbacks,
            categorical_feature=cat_feature,
        )
        y_pred[:, h] = model.predict(df_te).astype(np.float32)
        models[f"H{h+1}"] = model
        evals_results[f"H{h+1}"] = evals_result_h

        model.booster_.save_model(
            os.path.join(output_dir, "lightgbm", f"model_H{h+1}.txt")
        )
        print(f"  H{h+1} best_iteration={model.best_iteration_}")

        

    y_pred_raw = finalize_predictions(
        y_pred,
        integer_output=False,
    )
    y_pred_out = finalize_predictions(
        y_pred,
        integer_output=integer_output,
    )

    joblib.dump(le, os.path.join(output_dir, "lightgbm", "sku_label_encoder.pkl"))
    print(f"  Saved SKU LabelEncoder ({len(le.classes_)} classes)")

    results_df = evaluate_horizons(
        y_true=y_test,
        y_pred=y_pred_raw,
        baselines=baselines,
        model_name="LightGBM",
        insample_naive_mae=insample_naive_mae,
        horizon=horizon,
        valid_mask=valid_mask,
    )
    print_results(results_df)
    results_df.to_csv(os.path.join(output_dir, "lightgbm", "results.csv"), index=False)

    return {
        "models": models,
        "evals_results": evals_results,
        "evals_result": evals_results,
        "y_pred": y_pred_out,
        "y_pred_raw": y_pred_raw,
        "results_df": results_df,
        "label_encoder": le,
    }
