# -*- coding: utf-8 -*-
# Modelio mokymas

from __future__ import annotations
import numpy as np
from .neural_with_categoricals import train_recurrent_model

def train_lstm(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray, y_test: np.ndarray,
               sku_train: np.ndarray, sku_test: np.ndarray, slid_train: np.ndarray, slid_test: np.ndarray,
               baselines: dict[str, np.ndarray], insample_naive_mae: float, input_cols: list[str],
               params: dict, output_dir: str, model_name: str = "LSTM", horizon: int = 1,
               val_fraction: float = 0.15, target_transform: str = "none",
               tr_idx: np.ndarray | None = None, val_idx: np.ndarray | None = None,
               valid_mask: np.ndarray | None = None) -> dict:
    if tr_idx is None or val_idx is None:
        raise ValueError("train_lstm expects tr_idx and val_idx in final6.")
    return train_recurrent_model(
        recurrent_type="lstm", X_train=X_train, y_train=y_train, X_test=X_test, y_test=y_test,
        sku_train=sku_train, sku_test=sku_test, slid_train=slid_train, slid_test=slid_test,
        baselines=baselines, insample_naive_mae=insample_naive_mae, input_cols=input_cols,
        params=params, output_dir=output_dir, model_name=model_name, horizon=horizon,
        target_transform=target_transform, tr_idx=tr_idx, val_idx=val_idx, valid_mask=valid_mask, evaluate=True,
    )
