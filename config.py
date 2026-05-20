# -*- coding: utf-8 -*-
# Konfigūracija

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR     = str(PROJECT_ROOT / "data")
RESULTS_DIR  = str(PROJECT_ROOT / "final6" / "final6_results")
CACHE_DIR = PROJECT_ROOT / "final6" / "cache"
CACHE_DIR.mkdir(exist_ok = True)

USE_WEEKLY_CACHE = True
FEATURE_VERSION = "final6_v15_final8_pair_filter_20260523"

GAP_FILL_ENABLED = False
MAX_GAP_FILL_WEEKS = 52
PRINT_GAP_FILL_DIAGNOSTICS = False


STORE_SCOPE = "all"
TARGET_SLID = 12
TARGET_SLIDS = None

EXCLUDED_SLIDS = [7, 238]

MIN_NONZERO_WEEKS_PER_PAIR = 3
MIN_TOTAL_CONSUMPTION_PER_PAIR = 1.0

MIN_NONZERO_HISTORY_WEEKS_PER_SEQUENCE = 3

KEEP_SPARSE_HISTORY_IF_FUTURE_NONZERO = False

EXCLUDED_CATEGORY_GROUPS = [
    "Dėžutės pakavimui, maišeliai",
]

TEST_YEAR        = 2024
TEST_WEEK_START  = 36
N_ORIGIN_WEEKS   = 8
HORIZON          = 4
SEQ_LENGTH       = 12
WINDOW_STEP      = 1
INTEGER_OUTPUT = True
USE_HORIZON_CACHE = True
ENABLE_PLOTS = True
ENABLE_CODE_SNAPSHOT = True
ENABLE_WORKBOOK_LOGGING = True
HORIZONS_TO_RUN = [1, 2, 3, 4]
APPLY_ACTIVE_ROW_SPLIT_FILTER = False
DATA_PROCESSING_MODE = "final6_cleaned"


RUN_STRATEGIES = {
    "direct": True,
    "multi_output": True,
    "recursive": True,
}

MULTI_OUTPUT_TRAIN_MODE = "full_horizon_only"

EVAL_COMMON_MASK_MODE = "common"

ENABLE_CORRELATION_PLOTS = True
ENABLE_ALL_VALID_H4_SEQUENCE_PLOTS = True
ENABLE_FULL_TIMELINE_PLOTS = True
MAX_ALL_VALID_H4_SEQUENCE_PLOTS = 100
PLOTS_LANGUAGE = "lt"

ENABLE_SPYDER_DEBUG_EXPORT = True
SPYDER_DEBUG_N_ROWS = 50
SPYDER_DEBUG_N_SEQUENCES = 10
SPYDER_DEBUG_N_H4_SEQUENCES = 25
SPYDER_DEBUG_EXPORT_CSV = True
SPYDER_DEBUG_EXPORT_DIRNAME = "spyder_debug_examples"

SEQUENCE_BUILD_PROGRESS_EVERY = 10000

FILTER_ALL_ZERO_SEQUENCES = True
PRINT_SEQUENCE_FILTER_DIAGNOSTICS = True

RECURSIVE_NEURAL_PREDICT_BATCH_SIZE = 4096
SVM_CATEGORICAL_MODE = "none"

SVM_BACKEND = "sklearn"
SVM_FALLBACK_TO_SKLEARN = True

SKU_EMBEDDING_DIM = 16
SLID_EMBEDDING_DIM = 4

NEURAL_BATCH_SIZE = 4096
NEURAL_EVAL_BATCH_SIZE = 4096
NEURAL_NUM_WORKERS = 0
NEURAL_USE_AMP = True
NEURAL_ALLOW_TF32 = True
NEURAL_CUDNN_BENCHMARK = True
NEURAL_LOG_EVERY_EPOCHS = 5


INPUT_COLS = [
    "consumption",
    "purchasingPrice",
    "salesPrice",
    "profit",
    "stock_start_week",
    "stock_end_week",
    "stock_change",
    "stock_ratio",
    "week_sin",
    "week_cos",
    "lockWeeksRemaining",
    "unique_items_count",

    "cons_lag_1",
    "cons_lag_2",
    "cons_lag_3",
    "cons_lag_4",
    "cons_lag_8",
    "cons_lag_12",
    "cons_roll_mean_4",
    "cons_roll_mean_8",
    "cons_roll_mean_12",
]

TARGET_COL = "consumption"
SKU_COL = "skuID"


RECURSIVE_KNOWN_FUTURE_COLS = [
    "purchasingPrice",
    "salesPrice",
    "profit",
    "stock_start_week",
    "stock_end_week",
    "week_sin",
    "week_cos",
    "lockWeeksRemaining",
    "unique_items_count",
]


RANDOM_SEED = 42

CATBOOST_PARAMS = {
    "loss_function":  "RMSE",
    "iterations":     10000,
    "depth":          6,
    "learning_rate":  0.08,
    "l2_leaf_reg": 1,
    "early_stopping_rounds": 300,
    "verbose":        200,
    "random_seed":    RANDOM_SEED,
    "integer_output":  INTEGER_OUTPUT,
    "task_type": "CPU",
}

XGBOOST_PARAMS = {
    "objective": "reg:squarederror",
    "eval_metric": "rmse",
    "n_estimators": 10000,

    "max_depth": 8,
    "learning_rate": 0.1,

    "min_child_weight": 30,
    "subsample": 0.8,
    "colsample_bytree": 1.0,

    "reg_lambda": 10.0,
    "reg_alpha": 0.5,
    "gamma": 0.1,

    "early_stopping_rounds": 300,
    "tree_method": "hist",
    "device": "cuda",
    "verbosity": 0,
    "random_state": RANDOM_SEED,
}

LIGHTGBM_PARAMS = {
    "objective":          "regression",
    "n_estimators":       10000,
    "num_leaves":         63,
    "learning_rate":      0.03,
    "min_child_samples":  40,
    "subsample":          0.8,
    "colsample_bytree":   0.8,
    "reg_lambda":         5.0,
    "verbosity":          -1,
    "random_state":       RANDOM_SEED,
    "device_type": "cpu",
}
LIGHTGBM_EARLY_STOPPING = 500

SVM_BACKEND = "sgd"
SVM_FALLBACK_TO_SKLEARN = False

SVM_BACKEND = "sklearn"
SVM_FALLBACK_TO_SKLEARN = True

SVM_PARAMS = {
    "backend": "sklearn",
    "fallback_to_sklearn": True,

    "C": 3.0,
    "epsilon": 0.05,
    "loss": "epsilon_insensitive",
    "tol": 1e-3,
    "max_iter": 10000,
    "random_state": RANDOM_SEED,

    "max_train_rows": None,
    "subsample_seed": RANDOM_SEED,
}

LSTM_VANILLA_PARAMS = {
    "units":        128,
    "n_layers":     1,
    "dropout":      0.0,
    "dense_units":  16,
    "learning_rate":0.003,
    "batch_size":   NEURAL_BATCH_SIZE,
    "eval_batch_size": NEURAL_EVAL_BATCH_SIZE,
    "num_workers":  NEURAL_NUM_WORKERS,
    "use_amp":      NEURAL_USE_AMP,
    "allow_tf32":   NEURAL_ALLOW_TF32,
    "cudnn_benchmark": NEURAL_CUDNN_BENCHMARK,
    "log_every_epochs": NEURAL_LOG_EVERY_EPOCHS,
    "epochs":       10000,
    "early_stopping_patience": 300,
    "reduce_lr_patience":      8,
    "reduce_lr_factor":        0.5,
    "min_lr":                  1e-5,
    "integer_output":  INTEGER_OUTPUT,
    "sku_embedding_dim": SKU_EMBEDDING_DIM,
    "slid_embedding_dim": SLID_EMBEDDING_DIM,
}

LSTM_STACKED_PARAMS = {
    "units":        96,
    "n_layers":     2,
    "dropout":      0.0,
    "dense_units":  16,
    "learning_rate":0.003,
    "batch_size":   NEURAL_BATCH_SIZE,
    "eval_batch_size": NEURAL_EVAL_BATCH_SIZE,
    "num_workers":  NEURAL_NUM_WORKERS,
    "use_amp":      NEURAL_USE_AMP,
    "allow_tf32":   NEURAL_ALLOW_TF32,
    "cudnn_benchmark": NEURAL_CUDNN_BENCHMARK,
    "log_every_epochs": NEURAL_LOG_EVERY_EPOCHS,
    "epochs":       10000,
    "early_stopping_patience": 300,
    "reduce_lr_patience":      8,
    "reduce_lr_factor":        0.5,
    "min_lr":                  1e-5,
    "integer_output":  INTEGER_OUTPUT,
    "sku_embedding_dim": SKU_EMBEDDING_DIM,
    "slid_embedding_dim": SLID_EMBEDDING_DIM,
}

GRU_PARAMS = {
    "units":        64,
    "n_layers":     1,
    "dropout":      0.0,
    "dense_units":  16,
    "learning_rate":0.0005,
    "batch_size":   NEURAL_BATCH_SIZE,
    "eval_batch_size": NEURAL_EVAL_BATCH_SIZE,
    "num_workers":  NEURAL_NUM_WORKERS,
    "use_amp":      NEURAL_USE_AMP,
    "allow_tf32":   NEURAL_ALLOW_TF32,
    "cudnn_benchmark": NEURAL_CUDNN_BENCHMARK,
    "log_every_epochs": NEURAL_LOG_EVERY_EPOCHS,
    "epochs":       10000,
    "early_stopping_patience": 300,
    "reduce_lr_patience":      8,
    "reduce_lr_factor":        0.5,
    "min_lr":                  1e-5,
    "integer_output":  INTEGER_OUTPUT,
    "sku_embedding_dim": SKU_EMBEDDING_DIM,
    "slid_embedding_dim": SLID_EMBEDDING_DIM,
}


RUN_MODELS = {
    "catboost":     True,
    "xgboost":      True,
    "lightgbm":     True,
    "svm":          True,
    "lstm_vanilla": True,
    "lstm_stacked": True,
    "gru":          True,
}
