# -*- coding: utf-8 -*-
# Modelio mokymas

from __future__ import annotations
import numpy as np
from .neural_with_categoricals import train_recurrent_model

def train_gru_recursive(X_train, y_train, sku_train, slid_train, input_cols, params, output_dir,
                        tr_idx, val_idx, model_name="GRU", target_transform="log1p"):
    return train_recurrent_model(
        recurrent_type="gru", X_train=X_train, y_train=y_train, sku_train=sku_train, slid_train=slid_train,
        input_cols=input_cols, params=params, output_dir=output_dir, model_name=model_name,
        horizon=1, target_transform=target_transform, tr_idx=tr_idx, val_idx=val_idx, evaluate=False,
    )
