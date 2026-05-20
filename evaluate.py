# -*- coding: utf-8 -*-
# Vertinimo metrikos

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def finalize_predictions(y_pred: np.ndarray,
                         integer_output: bool = False,
                         min_value: float = 0.0) -> np.ndarray:
    y_pred = np.asarray(y_pred, dtype=np.float32)
    y_pred = np.clip(y_pred, min_value, None)

    if integer_output:
        y_pred = np.floor(y_pred + 0.5).astype(np.float32)

    return y_pred

def _baseline_diagnostic(y_true: np.ndarray,
                         y_pred: np.ndarray,
                         baseline_pred: np.ndarray,
                         prefix: str) -> dict:
    y_true = np.asarray(y_true, dtype=np.float32).ravel()
    y_pred = np.asarray(y_pred, dtype=np.float32).ravel()
    baseline_pred = np.asarray(baseline_pred, dtype=np.float32).ravel()

    if len(y_true) == 0:
        return {
            f"{prefix}_mean_err_diff": float("nan"),
            f"{prefix}_median_err_diff": float("nan"),
            f"{prefix}_wins_pct": float("nan"),
            f"{prefix}_losses_pct": float("nan"),
            f"{prefix}_ties_pct": float("nan"),
            f"{prefix}_mean_win_margin": 0.0,
            f"{prefix}_mean_loss_margin": 0.0,
            f"{prefix}_sum_win_margin": 0.0,
            f"{prefix}_sum_loss_margin": 0.0,
        }

    model_abs_err = np.abs(y_true - y_pred)
    base_abs_err  = np.abs(y_true - baseline_pred)
    diff = model_abs_err - base_abs_err

    wins_mask   = diff < 0
    losses_mask = diff > 0
    ties_mask   = diff == 0

    out = {
        f"{prefix}_mean_err_diff": float(np.mean(diff)),
        f"{prefix}_median_err_diff": float(np.median(diff)),
        f"{prefix}_wins_pct": float(wins_mask.mean() * 100.0),
        f"{prefix}_losses_pct": float(losses_mask.mean() * 100.0),
        f"{prefix}_ties_pct": float(ties_mask.mean() * 100.0),
        f"{prefix}_mean_win_margin": float(np.mean(-diff[wins_mask])) if wins_mask.any() else 0.0,
        f"{prefix}_mean_loss_margin": float(np.mean(diff[losses_mask])) if losses_mask.any() else 0.0,
        f"{prefix}_sum_win_margin": float(np.sum(-diff[wins_mask])) if wins_mask.any() else 0.0,
        f"{prefix}_sum_loss_margin": float(np.sum(diff[losses_mask])) if losses_mask.any() else 0.0,
    }
    return out

def compute_insample_naive_mae(df_train: pd.DataFrame,
                               target_col: str = "consumption") -> float:
    per_series_maes = []
    group_cols = ["slid", "skuID"] if "slid" in df_train.columns else ["skuID"]

    for _, group in df_train.groupby(group_cols):
        g = group.sort_values(["year", "week"]).reset_index(drop=True)
        if len(g) < 2:
            continue

        years = g["year"].values
        weeks = g["week"].values
        vals  = g[target_col].values
        base  = int(years.min())
        abs_w = (years - base) * 52 + weeks

        consecutive_diffs = []
        for i in range(len(abs_w) - 1):
            if abs_w[i + 1] - abs_w[i] == 1:
                consecutive_diffs.append(abs(vals[i + 1] - vals[i]))

        if consecutive_diffs:
            per_series_maes.append(float(np.mean(consecutive_diffs)))

    if not per_series_maes:
        return float("nan")
    return float(np.mean(per_series_maes))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(mean_absolute_error(y_true, y_pred))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def mase(y_true: np.ndarray,
         y_pred: np.ndarray,
         insample_naive_mae: float) -> float:
    if np.isnan(insample_naive_mae) or insample_naive_mae == 0:
        return float("nan")
    return float(mean_absolute_error(y_true, y_pred)) / insample_naive_mae


def r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.float32).ravel()
    y_pred = np.asarray(y_pred, dtype=np.float32).ravel()

    if len(y_true) == 0:
        return float("nan")

    try:
        return float(r2_score(y_true, y_pred))
    except Exception:
        return float("nan")


def round_preds(y_pred: np.ndarray) -> np.ndarray:
    y_pred = np.asarray(y_pred, dtype=np.float32)
    y_pred = np.clip(y_pred, 0, None)
    return np.floor(y_pred + 0.5).astype(np.float32)


def evaluate_horizons(y_true: np.ndarray,
                      y_pred: np.ndarray,
                      baselines: dict[str, np.ndarray],
                      model_name: str,
                      insample_naive_mae: float,
                      horizon: int = 4,
                      valid_mask: np.ndarray | None = None,
                      common_mask_mode: str | None = None) -> pd.DataFrame:
    if len(y_true) == 0:
        raise ValueError("evaluate_horizons: y_true is empty — no test sequences to evaluate.")
    if y_true.ndim != 2 or y_true.shape[1] != horizon:
        raise ValueError(f"y_true must be (N, {horizon}), got {y_true.shape}")
    if y_true.shape != y_pred.shape:
        raise ValueError(f"Shape mismatch: y_true {y_true.shape}, y_pred {y_pred.shape}")

    y_true = np.asarray(y_true, dtype=np.float32)
    y_pred = np.asarray(y_pred, dtype=np.float32)
    y_pred_r = round_preds(y_pred)

    if valid_mask is None:
        valid_mask = np.ones_like(y_true, dtype=bool)
    else:
        valid_mask = np.asarray(valid_mask, dtype=bool)
        if valid_mask.shape != y_true.shape:
            raise ValueError(f"valid_mask shape mismatch: expected {y_true.shape}, got {valid_mask.shape}")

    if common_mask_mode is None:
        try:
            import config as _config
            common_mask_mode = getattr(_config, "EVAL_COMMON_MASK_MODE", "per_horizon")
        except Exception:
            common_mask_mode = "per_horizon"

    if common_mask_mode not in ("per_horizon", "common"):
        raise ValueError(
            f"common_mask_mode must be 'per_horizon' or 'common', got {common_mask_mode!r}"
        )

    if common_mask_mode == "common":
        row_keep = valid_mask.all(axis=1)
        new_mask = np.zeros_like(valid_mask)
        new_mask[row_keep, :] = True
        n_kept = int(row_keep.sum())
        n_total = int(len(row_keep))
        print(
            f"[evaluate] common_mask_mode=common -> using {n_kept:,}/{n_total:,} rows "
            f"({(n_kept / max(n_total, 1)) * 100:.1f}%) for every horizon"
        )
        valid_mask = new_mask

    lag1  = np.asarray(baselines.get("lag1", np.zeros_like(y_true)), dtype=np.float32)
    roll4 = np.asarray(baselines.get("roll4_mean", np.zeros_like(y_true)), dtype=np.float32)

    if lag1.shape != y_true.shape:
        raise ValueError(f"lag1 shape mismatch: expected {y_true.shape}, got {lag1.shape}")
    if roll4.shape != y_true.shape:
        raise ValueError(f"roll4_mean shape mismatch: expected {y_true.shape}, got {roll4.shape}")

    lag1_r  = round_preds(lag1)
    roll4_r = round_preds(roll4)
    n_series_total = len(y_true)

    rows = []

    for h in range(horizon):
        mask_h = valid_mask[:, h]
        n_valid = int(mask_h.sum())

        if n_valid == 0:
            rows.append({
                "model":                     model_name,
                "horizon":                   f"H{h+1}",
                "n_series":                  0,
                "n_points":                  0,
                "mae":                       float("nan"),
                "rmse":                      float("nan"),
                "mase":                      float("nan"),
                "r2":                        float("nan"),
                "mae_rounded":               float("nan"),
                "rmse_rounded":              float("nan"),
                "mase_rounded":              float("nan"),
                "r2_rounded":                float("nan"),
                "beats_lag1_count_raw":      0,
                "beats_lag1_pct_raw":        float("nan"),
                "beats_roll4_count_raw":     0,
                "beats_roll4_pct_raw":       float("nan"),
                "beats_lag1_count":          0,
                "beats_lag1_pct":            float("nan"),
                "beats_roll4_count":         0,
                "beats_roll4_pct":           float("nan"),
                **_baseline_diagnostic(np.array([], dtype=np.float32), np.array([], dtype=np.float32), np.array([], dtype=np.float32), prefix="lag1"),
                **_baseline_diagnostic(np.array([], dtype=np.float32), np.array([], dtype=np.float32), np.array([], dtype=np.float32), prefix="roll4"),
            })
            continue

        yt  = y_true[mask_h, h]
        yp  = y_pred[mask_h, h]
        ypr = y_pred_r[mask_h, h]

        l1  = lag1[mask_h, h]
        l1r = lag1_r[mask_h, h]

        r4  = roll4[mask_h, h]
        r4r = roll4_r[mask_h, h]

        lag1_diag = _baseline_diagnostic(yt, yp, l1, prefix="lag1")
        roll4_diag = _baseline_diagnostic(yt, yp, r4, prefix="roll4")

        model_err_raw = np.abs(yt - yp)
        lag1_err_raw  = np.abs(yt - l1)
        roll4_err_raw = np.abs(yt - r4)

        beats_lag1_raw  = int(np.sum(model_err_raw < lag1_err_raw))
        beats_roll4_raw = int(np.sum(model_err_raw < roll4_err_raw))

        model_err_r = np.abs(yt - ypr)
        lag1_err_r  = np.abs(yt - l1r)
        roll4_err_r = np.abs(yt - r4r)

        beats_lag1_rounded  = int(np.sum(model_err_r < lag1_err_r))
        beats_roll4_rounded = int(np.sum(model_err_r < roll4_err_r))

        rows.append({
            "model":                     model_name,
            "horizon":                   f"H{h+1}",
            "n_series":                  n_valid,
            "n_points":                  n_valid,
            "mae":                       mae(yt, yp),
            "rmse":                      rmse(yt, yp),
            "mase":                      mase(yt, yp, insample_naive_mae),
            "r2":                        r2(yt, yp),
            "mae_rounded":               mae(yt, ypr),
            "rmse_rounded":              rmse(yt, ypr),
            "mase_rounded":              mase(yt, ypr, insample_naive_mae),
            "r2_rounded":                r2(yt, ypr),
            "beats_lag1_count_raw":      beats_lag1_raw,
            "beats_lag1_pct_raw":        round(beats_lag1_raw / n_valid * 100, 1),
            "beats_roll4_count_raw":     beats_roll4_raw,
            "beats_roll4_pct_raw":       round(beats_roll4_raw / n_valid * 100, 1),
            "beats_lag1_count":          beats_lag1_rounded,
            "beats_lag1_pct":            round(beats_lag1_rounded / n_valid * 100, 1),
            "beats_roll4_count":         beats_roll4_rounded,
            "beats_roll4_pct":           round(beats_roll4_rounded / n_valid * 100, 1),
            **lag1_diag,
            **roll4_diag,
        })

    flat_mask = valid_mask.reshape(-1)
    yt_flat  = y_true.reshape(-1)[flat_mask]
    yp_flat  = y_pred.reshape(-1)[flat_mask]
    ypr_flat = y_pred_r.reshape(-1)[flat_mask]
    l1_flat  = lag1.reshape(-1)[flat_mask]
    l1r_flat = lag1_r.reshape(-1)[flat_mask]
    r4_flat  = roll4.reshape(-1)[flat_mask]
    r4r_flat = roll4_r.reshape(-1)[flat_mask]

    model_err_raw_flat = np.abs(yt_flat - yp_flat)
    lag1_err_raw_flat  = np.abs(yt_flat - l1_flat)
    roll4_err_raw_flat = np.abs(yt_flat - r4_flat)
    model_err_r_flat = np.abs(yt_flat - ypr_flat)
    lag1_err_r_flat  = np.abs(yt_flat - l1r_flat)
    roll4_err_r_flat = np.abs(yt_flat - r4r_flat)

    beats_lag1_avg_raw      = int(np.sum(model_err_raw_flat < lag1_err_raw_flat))
    beats_roll4_avg_raw     = int(np.sum(model_err_raw_flat < roll4_err_raw_flat))
    beats_lag1_avg_rounded  = int(np.sum(model_err_r_flat < lag1_err_r_flat))
    beats_roll4_avg_rounded = int(np.sum(model_err_r_flat < roll4_err_r_flat))
    n_points = int(len(yt_flat))

    lag1_diag_avg = _baseline_diagnostic(yt_flat, yp_flat, l1_flat, prefix="lag1")
    roll4_diag_avg = _baseline_diagnostic(yt_flat, yp_flat, r4_flat, prefix="roll4")

    rows.append({
        "model":                     model_name,
        "horizon":                   "avg",
        "n_series":                  n_series_total,
        "n_points":                  n_points,
        "mae":                       mae(yt_flat, yp_flat) if n_points > 0 else float("nan"),
        "rmse":                      rmse(yt_flat, yp_flat) if n_points > 0 else float("nan"),
        "mase":                      mase(yt_flat, yp_flat, insample_naive_mae) if n_points > 0 else float("nan"),
        "r2":                        r2(yt_flat, yp_flat) if n_points > 0 else float("nan"),
        "mae_rounded":               mae(yt_flat, ypr_flat) if n_points > 0 else float("nan"),
        "rmse_rounded":              rmse(yt_flat, ypr_flat) if n_points > 0 else float("nan"),
        "mase_rounded":              mase(yt_flat, ypr_flat, insample_naive_mae) if n_points > 0 else float("nan"),
        "r2_rounded":                r2(yt_flat, ypr_flat) if n_points > 0 else float("nan"),
        "beats_lag1_count_raw":      beats_lag1_avg_raw,
        "beats_lag1_pct_raw":        round(beats_lag1_avg_raw / n_points * 100, 1) if n_points > 0 else float("nan"),
        "beats_roll4_count_raw":     beats_roll4_avg_raw,
        "beats_roll4_pct_raw":       round(beats_roll4_avg_raw / n_points * 100, 1) if n_points > 0 else float("nan"),
        "beats_lag1_count":          beats_lag1_avg_rounded,
        "beats_lag1_pct":            round(beats_lag1_avg_rounded / n_points * 100, 1) if n_points > 0 else float("nan"),
        "beats_roll4_count":         beats_roll4_avg_rounded,
        "beats_roll4_pct":           round(beats_roll4_avg_rounded / n_points * 100, 1) if n_points > 0 else float("nan"),
        **lag1_diag_avg,
        **roll4_diag_avg,
    })

    return pd.DataFrame(rows)


def print_results(df: pd.DataFrame) -> None:
    print(f"\n{'='*70}")
    print(f"  {df['model'].iloc[0]}")
    print(f"{'='*70}")
    cols = ["horizon", "n_series", "mae", "rmse", "mase", "r2"]
    print(df[cols].to_string(index=False, float_format=lambda x: f"{x:.4f}"))


def build_comparison_table(results: list[pd.DataFrame]) -> pd.DataFrame:
    return pd.concat(results, ignore_index=True)

def evaluate_horizons_by_tier(y_true: np.ndarray,
                              y_pred: np.ndarray,
                              baselines: dict[str, np.ndarray],
                              model_name: str,
                              insample_naive_mae: float,
                              tier_labels: np.ndarray,
                              horizon: int = 4,
                              valid_mask: np.ndarray | None = None,
                              common_mask_mode: str | None = None) -> pd.DataFrame:
    tier_labels = np.asarray(tier_labels)
    if len(tier_labels) != len(y_true):
        raise ValueError(f"tier_labels length mismatch: expected {len(y_true)}, got {len(tier_labels)}")

    rows = []
    unique_tiers = [t for t in pd.Series(tier_labels).dropna().astype(str).unique().tolist()]
    order = ["very_low", "low", "medium", "high", "unknown"]
    unique_tiers = [t for t in order if t in unique_tiers] + [t for t in unique_tiers if t not in order]

    for tier in unique_tiers:
        mask_rows = (tier_labels.astype(str) == str(tier))
        if not np.any(mask_rows):
            continue

        sub_df = evaluate_horizons(
            y_true=np.asarray(y_true)[mask_rows],
            y_pred=np.asarray(y_pred)[mask_rows],
            baselines={k: np.asarray(v)[mask_rows] for k, v in baselines.items()},
            model_name=model_name,
            insample_naive_mae=insample_naive_mae,
            horizon=horizon,
            valid_mask=np.asarray(valid_mask)[mask_rows] if valid_mask is not None else None,
            common_mask_mode=common_mask_mode,
        ).copy()
        sub_df.insert(1, "demand_tier", tier)
        rows.append(sub_df)

    if not rows:
        return pd.DataFrame()

    return pd.concat(rows, ignore_index=True)
