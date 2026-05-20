# -*- coding: utf-8 -*-
# Duomenų paruošimas

from __future__ import annotations
import glob
from pathlib import Path
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
import config

def filter_all_zero_sequences(X: np.ndarray, y: np.ndarray, input_cols: list[str], target_col: str='consumption', valid_mask: np.ndarray | None=None, sku_ids: np.ndarray | None=None, slid_ids: np.ndarray | None=None, meta: pd.DataFrame | None=None, future: np.ndarray | None=None, label: str='sequences'):
    if X is None or y is None or len(X) == 0:
        return (X, y, valid_mask, sku_ids, slid_ids, meta, future)
    if target_col in input_cols:
        target_idx = input_cols.index(target_col)
    elif 'consumption' in input_cols:
        target_idx = input_cols.index('consumption')
    else:
        target_idx = 0
    hist = X[:, :, target_idx].astype(np.float32, copy=False)
    history_sum = np.nansum(hist, axis=1)
    history_nonzero_weeks = np.nansum(hist > 0, axis=1).astype(np.int32)
    y_arr = np.asarray(y, dtype=np.float32)
    if valid_mask is not None:
        mask_arr = np.asarray(valid_mask, dtype=bool)
        if mask_arr.shape == y_arr.shape:
            future_sum = np.nansum(np.where(mask_arr, y_arr, 0.0), axis=1)
        else:
            future_sum = np.nansum(y_arr, axis=1)
    else:
        future_sum = np.nansum(y_arr, axis=1) if y_arr.ndim == 2 else y_arr.reshape(-1)
    if bool(getattr(config, 'FILTER_ALL_ZERO_SEQUENCES', False)):
        keep = (history_sum > 0) | (future_sum > 0)
    else:
        keep = np.ones(len(X), dtype=bool)
    min_hist_nonzero = int(getattr(config, 'MIN_NONZERO_HISTORY_WEEKS_PER_SEQUENCE', 0))
    keep_sparse_future = bool(getattr(config, 'KEEP_SPARSE_HISTORY_IF_FUTURE_NONZERO', False))
    if min_hist_nonzero > 0:
        active_history = history_nonzero_weeks >= min_hist_nonzero
        if keep_sparse_future:
            sequence_keep = active_history | (future_sum > 0)
        else:
            sequence_keep = active_history
        keep = keep & sequence_keep
    removed = int((~keep).sum())
    total = int(len(keep))
    if bool(getattr(config, 'PRINT_SEQUENCE_FILTER_DIAGNOSTICS', True)):
        kept = int(keep.sum())
        removed_pct = removed / total * 100.0 if total else 0.0
        if total > 0:
            pass
    if removed == 0:
        return (X, y, valid_mask, sku_ids, slid_ids, meta, future)
    X = X[keep]
    y = y[keep]
    if valid_mask is not None:
        valid_mask = valid_mask[keep]
    if sku_ids is not None:
        sku_ids = sku_ids[keep]
    if slid_ids is not None:
        slid_ids = slid_ids[keep]
    if meta is not None:
        meta = meta.loc[keep].reset_index(drop=True)
    if future is not None:
        future = future[keep]
    return (X, y, valid_mask, sku_ids, slid_ids, meta, future)

def normalize_int_list(values):
    if values is None:
        return []
    return sorted({int(v) for v in values})

def read_sku_metadata(data_dir: str | Path, filename: str='skus.csv') -> pd.DataFrame:
    path = Path(data_dir) / filename
    if not path.exists():
        return pd.DataFrame(columns=['skuID', 'skuName', 'categoryGroup'])
    meta = pd.read_csv(path, low_memory=False)
    if 'skuid' in meta.columns and 'skuID' not in meta.columns:
        meta = meta.rename(columns={'skuid': 'skuID'})
    keep_cols = [c for c in ['skuID', 'skuName', 'categoryGroup'] if c in meta.columns]
    if 'skuID' not in keep_cols:
        return pd.DataFrame(columns=['skuID', 'skuName', 'categoryGroup'])
    meta = meta[keep_cols].copy()
    meta['skuID'] = pd.to_numeric(meta['skuID'], errors='coerce')
    meta = meta.dropna(subset=['skuID']).drop_duplicates(subset=['skuID'])
    return meta.reset_index(drop=True)

def add_sku_metadata_to_weekly(weekly: pd.DataFrame, data_dir: str) -> pd.DataFrame:
    sku_meta = read_sku_metadata(data_dir)
    if sku_meta.empty:
        return weekly
    before = len(weekly)
    weekly = weekly.merge(sku_meta, on='skuID', how='left', validate='many_to_one')
    missing = int(weekly['categoryGroup'].isna().sum()) if 'categoryGroup' in weekly.columns else 0
    return weekly

def remove_excluded_category_groups(weekly: pd.DataFrame, excluded_categories: list[str] | None=None) -> pd.DataFrame:
    if not excluded_categories:
        return weekly
    if 'categoryGroup' not in weekly.columns:
        return weekly
    excluded_norm = {str(x).strip().lower() for x in excluded_categories}
    cat_norm = weekly['categoryGroup'].astype(str).str.strip().str.lower()
    before_rows = len(weekly)
    before_pairs = weekly[['slid', 'skuID']].drop_duplicates().shape[0]
    before_consumption = float(weekly['consumption'].sum())
    remove_mask = cat_norm.isin(excluded_norm)
    removed_summary = weekly.loc[remove_mask].groupby('categoryGroup', dropna=False).agg(rows=('skuID', 'size'), pairs=('skuID', 'nunique'), total_consumption=('consumption', 'sum'), max_weekly_consumption=('consumption', 'max')).reset_index().sort_values('total_consumption', ascending=False)
    weekly = weekly.loc[~remove_mask].copy()
    after_rows = len(weekly)
    after_pairs = weekly[['slid', 'skuID']].drop_duplicates().shape[0]
    after_consumption = float(weekly['consumption'].sum())
    if not removed_summary.empty:
        pass
    return weekly.reset_index(drop=True)

def build_weekly_cache_path(cache_dir: Path, feature_version: str, store_scope: str, target_slid: int | None=None, target_slids: list[int] | None=None, excluded_slids: list[int] | None=None) -> Path:
    target_slids = normalize_int_list(target_slids)
    excluded_slids = normalize_int_list(excluded_slids)
    excluded_tag = 'noexcl' if not excluded_slids else 'excl_' + '_'.join(map(str, excluded_slids))
    if store_scope == 'single':
        if target_slid is None:
            raise ValueError("target_slid must be provided when store_scope='single'")
        scope_tag = f'slid{int(target_slid)}'
    elif store_scope == 'all':
        scope_tag = 'allstores'
    elif store_scope == 'subset':
        if not target_slids:
            raise ValueError("target_slids must be provided when store_scope='subset'")
        scope_tag = 'subset_' + '_'.join(map(str, target_slids))
    else:
        raise ValueError(f'Unknown store_scope: {store_scope}')
    return cache_dir / f'weekly_engineered_{scope_tag}_{excluded_tag}_{feature_version}.parquet'

def add_feature_columns(weekly: pd.DataFrame) -> pd.DataFrame:
    group_cols = ['slid', 'skuID'] if 'slid' in weekly.columns else ['skuID']
    weekly = weekly.sort_values(group_cols + ['year', 'week']).reset_index(drop=True)
    g = weekly.groupby(group_cols, sort=False)
    weekly['unit_margin'] = weekly['salesPrice'] - weekly['purchasingPrice']
    for lag in [1, 2, 3, 4, 5, 6, 8, 12, 24]:
        weekly[f'cons_lag_{lag}'] = g['consumption'].shift(lag)
    for w in [2, 3, 4, 8, 12]:
        weekly[f'cons_roll_mean_{w}'] = g['consumption'].transform(lambda s, w=w: s.shift(1).rolling(w, min_periods=1).mean())
    for w in [4, 8]:
        weekly[f'cons_roll_std_{w}'] = g['consumption'].transform(lambda s, w=w: s.shift(1).rolling(w, min_periods=2).std())
    for w in [4, 8, 12]:
        weekly[f'nonzero_weeks_{w}'] = g['consumption'].transform(lambda s, w=w: s.shift(1).gt(0).rolling(w, min_periods=1).sum())
    weekly['cons_recent_vs_long'] = np.where(weekly['cons_roll_mean_12'] > 0, weekly['cons_roll_mean_4'] / weekly['cons_roll_mean_12'], 0.0)
    weekly['cons_vs_roll4'] = np.where(weekly['cons_roll_mean_4'] > 0, weekly['cons_lag_1'] / weekly['cons_roll_mean_4'], 0.0)
    weekly['cons_minus_roll4'] = weekly['cons_lag_1'] - weekly['cons_roll_mean_4']
    weekly['stock_change'] = g['stock_end_week'].diff()
    weekly['stock_ratio'] = np.where(weekly['stock_start_week'] > 0, weekly['stock_end_week'] / weekly['stock_start_week'], 0.0)
    weekly['stock_to_recent_cons_ratio'] = np.where(weekly['cons_roll_mean_4'] > 0, weekly['stock_end_week'] / weekly['cons_roll_mean_4'], 0.0)
    weekly['stock_to_recent_cons_ratio'] = weekly['stock_to_recent_cons_ratio'].clip(0, 20)
    weekly['low_stock_week'] = (weekly['stock_end_week'] <= weekly['cons_roll_mean_4']).astype(np.float32)
    weekly['salesPrice_change'] = g['salesPrice'].diff()
    weekly['purchasingPrice_change'] = g['purchasingPrice'].diff()
    weekly['profit_change'] = g['profit'].diff()
    weekly['price_change_last_week'] = (g['salesPrice'].diff().fillna(0) != 0).astype(np.float32)
    weekly['price_pct_change'] = g['salesPrice'].transform(lambda s: s.pct_change().replace([np.inf, -np.inf], np.nan).fillna(0.0)).clip(-1.0, 1.0)
    weekly['margin_change_last_week'] = g['unit_margin'].diff()
    fill_zero = ['unit_margin', 'cons_lag_1', 'cons_lag_2', 'cons_lag_3', 'cons_lag_4', 'cons_lag_5', 'cons_lag_6', 'cons_lag_8', 'cons_lag_12', 'cons_lag_24', 'cons_roll_mean_2', 'cons_roll_mean_3', 'cons_roll_mean_4', 'cons_roll_mean_8', 'cons_roll_mean_12', 'cons_roll_std_4', 'cons_roll_std_8', 'nonzero_weeks_4', 'nonzero_weeks_8', 'nonzero_weeks_12', 'cons_recent_vs_long', 'cons_vs_roll4', 'cons_minus_roll4', 'stock_change', 'stock_ratio', 'stock_to_recent_cons_ratio', 'low_stock_week', 'salesPrice_change', 'purchasingPrice_change', 'profit_change', 'price_change_last_week', 'price_pct_change', 'margin_change_last_week']
    weekly[fill_zero] = weekly[fill_zero].fillna(0.0)
    return weekly

def fill_calendar_gaps(weekly: pd.DataFrame, max_gap_weeks: int | None=26, print_diagnostics: bool=True) -> pd.DataFrame:
    if weekly.empty:
        return weekly
    weekly = weekly.sort_values(['slid', 'skuID', 'year', 'week']).reset_index(drop=True)
    base_year = int(weekly['year'].min())
    weekly['_abs_week'] = (weekly['year'] - base_year) * 52 + weekly['week']
    n_dropped_series = 0
    n_dropped_rows = 0
    if max_gap_weeks is not None:
        weekly['_gap'] = weekly.groupby(['slid', 'skuID'])['_abs_week'].diff()
        bad_pairs = weekly[weekly['_gap'] > max_gap_weeks][['slid', 'skuID']].drop_duplicates()
        if len(bad_pairs) > 0:
            n_dropped_series = len(bad_pairs)
            before_drop = len(weekly)
            weekly = weekly.merge(bad_pairs.assign(_drop_flag=1), on=['slid', 'skuID'], how='left')
            weekly = weekly[weekly['_drop_flag'].isna()].drop(columns=['_drop_flag'])
            n_dropped_rows = before_drop - len(weekly)
        weekly = weekly.drop(columns=['_gap'])
        weekly = weekly.reset_index(drop=True)
    if weekly.empty:
        weekly = weekly.drop(columns=['_abs_week'], errors='ignore')
        if print_diagnostics:
            pass
        return weekly
    series_keys = weekly[['slid', 'skuID']].drop_duplicates().reset_index(drop=True)
    bounds = weekly.groupby(['slid', 'skuID'], sort=False)['_abs_week'].agg(['min', 'max']).reset_index()
    sizes = (bounds['max'] - bounds['min'] + 1).astype(np.int64).to_numpy()
    if sizes.sum() == 0:
        weekly = weekly.drop(columns=['_abs_week'])
        return weekly
    abs_week_full = np.concatenate([np.arange(int(lo), int(hi) + 1, dtype=np.int64) for lo, hi in zip(bounds['min'].to_numpy(), bounds['max'].to_numpy())])
    slid_full = np.repeat(bounds['slid'].to_numpy(), sizes)
    sku_full = np.repeat(bounds['skuID'].to_numpy(), sizes)
    skeleton = pd.DataFrame({'slid': slid_full, 'skuID': sku_full, '_abs_week': abs_week_full})
    skeleton['year'] = base_year + (skeleton['_abs_week'] - 1) // 52
    skeleton['week'] = (skeleton['_abs_week'] - 1) % 52 + 1
    n_skeleton = len(skeleton)
    n_original = len(weekly)
    n_filled = n_skeleton - n_original
    merge_cols = ['slid', 'skuID', '_abs_week', 'year', 'week']
    filled = skeleton.merge(weekly, on=merge_cols, how='left', suffixes=('', '_orig'))
    zero_fill_cols = ['consumption', 'stock_start_week', 'stock_end_week', 'profit']
    for col in zero_fill_cols:
        if col in filled.columns:
            filled[col] = filled[col].fillna(0.0)
    price_cols = [c for c in ['salesPrice', 'purchasingPrice'] if c in filled.columns]
    if price_cols:
        filled = filled.sort_values(['slid', 'skuID', '_abs_week']).reset_index(drop=True)
        g = filled.groupby(['slid', 'skuID'], sort=False)
        for col in price_cols:
            filled[col] = g[col].ffill()
            filled[col] = g[col].bfill()
        for col in price_cols:
            filled[col] = filled[col].fillna(0.0)
    filled['week_sin'] = np.sin(2 * np.pi * filled['week'] / 52)
    filled['week_cos'] = np.cos(2 * np.pi * filled['week'] / 52)
    filled = filled.drop(columns=['_abs_week'])
    filled = filled.sort_values(['slid', 'skuID', 'year', 'week']).reset_index(drop=True)
    if print_diagnostics:
        n_series = len(series_keys)
        if max_gap_weeks is not None:
            pass
    return filled

def load_weekly_data(data_dir: str, store_scope: str='single', target_slid: int | None=None, target_slids: list[int] | None=None, excluded_slids: list[int] | None=None) -> pd.DataFrame:
    cache_dir = Path(getattr(config, 'CACHE_DIR', Path(__file__).resolve().parent / 'cache'))
    cache_dir.mkdir(parents=True, exist_ok=True)
    target_slids = normalize_int_list(target_slids)
    excluded_slids = normalize_int_list(excluded_slids)
    cache_path = build_weekly_cache_path(cache_dir, config.FEATURE_VERSION, store_scope, target_slid, target_slids, excluded_slids)
    if getattr(config, 'USE_WEEKLY_CACHE', False) and cache_path.exists():
        weekly = pd.read_parquet(cache_path)
        return weekly
    frames = [pd.read_csv(fn, header=0, sep=',', index_col=None, low_memory=False) for fn in glob.glob(str(Path(data_dir) / 'history*.csv'))]
    if not frames:
        raise FileNotFoundError(f'No history*.csv files found in {data_dir}')
    df = pd.concat(frames, ignore_index=True)
    if excluded_slids:
        before = len(df)
        df = df[~df['slid'].isin(excluded_slids)].copy()
    if store_scope == 'single':
        df = df[df['slid'] == int(target_slid)].copy()
    elif store_scope == 'subset':
        df = df[df['slid'].isin(target_slids)].copy()
    elif store_scope == 'all':
        pass
    else:
        raise ValueError(f'Unknown store_scope: {store_scope}')
    df['updateDate'] = pd.to_datetime(df['updateDate'])
    df['year'] = df['updateDate'].dt.year
    df['week'] = df['updateDate'].dt.isocalendar().week.astype(int)
    df = df.sort_values(['slid', 'skuID', 'year', 'week', 'updateDate'])
    weekly = df.groupby(['slid', 'skuID', 'year', 'week']).agg(consumption=('consumption', 'sum'), purchasingPrice=('purchasingPrice', 'mean'), salesPrice=('salesPrice', 'mean')).reset_index()
    stock_bow = df.groupby(['slid', 'skuID', 'year', 'week']).first().reset_index()[['slid', 'skuID', 'year', 'week', 'atSiteQnt']].rename(columns={'atSiteQnt': 'stock_start_week'})
    stock_eow = df.groupby(['slid', 'skuID', 'year', 'week']).last().reset_index()[['slid', 'skuID', 'year', 'week', 'atSiteQnt']].rename(columns={'atSiteQnt': 'stock_end_week'})
    weekly = weekly.merge(stock_bow, on=['slid', 'skuID', 'year', 'week']).merge(stock_eow, on=['slid', 'skuID', 'year', 'week'])
    weekly = weekly.sort_values(['slid', 'skuID', 'year', 'week']).reset_index(drop=True)
    weekly['profit'] = weekly['consumption'] * (weekly['salesPrice'] - weekly['purchasingPrice'])
    weekly['week_sin'] = np.sin(2 * np.pi * weekly['week'] / 52)
    weekly['week_cos'] = np.cos(2 * np.pi * weekly['week'] / 52)
    weekly = add_sku_metadata_to_weekly(weekly, data_dir)
    weekly = remove_excluded_category_groups(weekly, excluded_categories=getattr(config, 'EXCLUDED_CATEGORY_GROUPS', []))
    data_processing_mode = getattr(config, 'DATA_PROCESSING_MODE', 'final35')
    if data_processing_mode in {'final5', 'final6_cleaned'}:
        before_trim = len(weekly)
        weekly = weekly[~((weekly['year'] == 2022) & (weekly['week'] < 30)) & ~((weekly['year'] == 2024) & (weekly['week'] >= 40))].copy()
        pair_activity = weekly.groupby(['slid', 'skuID'], as_index=False).agg(n_weeks=('consumption', 'size'), nonzero_weeks=('consumption', lambda s: int((s > 0).sum())), total_consumption=('consumption', 'sum'))
        min_nonzero_weeks = int(getattr(config, 'MIN_NONZERO_WEEKS_PER_PAIR', 3))
        min_total_consumption = float(getattr(config, 'MIN_TOTAL_CONSUMPTION_PER_PAIR', 1.0))
        keep_pairs = pair_activity[(pair_activity['nonzero_weeks'] >= min_nonzero_weeks) & (pair_activity['total_consumption'] >= min_total_consumption)][['slid', 'skuID']]
        before_rows = len(weekly)
        before_pairs = weekly[['slid', 'skuID']].drop_duplicates().shape[0]
        before_consumption = float(weekly['consumption'].sum())
        weekly = weekly.merge(keep_pairs, on=['slid', 'skuID'], how='inner')
        after_rows = len(weekly)
        after_pairs = weekly[['slid', 'skuID']].drop_duplicates().shape[0]
        after_consumption = float(weekly['consumption'].sum())
        removed_rows = before_rows - after_rows
        removed_pairs = before_pairs - after_pairs
        removed_consumption = before_consumption - after_consumption
        activity_summary = pair_activity.copy()
        activity_summary['activity_tier'] = np.select([activity_summary['total_consumption'] == 0, activity_summary['nonzero_weeks'] <= 2, activity_summary['nonzero_weeks'].between(3, 5), activity_summary['nonzero_weeks'].between(6, 12), activity_summary['nonzero_weeks'] > 12], ['dead_no_sales', 'almost_dead_1_2_weeks', 'very_sparse_3_5_weeks', 'sparse_6_12_weeks', 'active_13plus_weeks'], default='unknown')
        activity_summary_print = activity_summary.groupby('activity_tier', as_index=False).agg(pairs=('skuID', 'size'), total_consumption=('total_consumption', 'sum'), mean_total_consumption=('total_consumption', 'mean'), median_total_consumption=('total_consumption', 'median')).sort_values('total_consumption', ascending=False)
        activity_summary_print['pair_share_pct'] = 100.0 * activity_summary_print['pairs'] / max(len(activity_summary), 1)
        activity_summary_print['consumption_share_pct'] = 100.0 * activity_summary_print['total_consumption'] / max(float(activity_summary['total_consumption'].sum()), 1.0)
    elif data_processing_mode == 'final35':
        pass
    else:
        raise ValueError(f'Unknown DATA_PROCESSING_MODE: {data_processing_mode!r}')
    weekly = weekly.sort_values(['slid', 'skuID', 'year', 'week']).reset_index(drop=True)
    if bool(getattr(config, 'GAP_FILL_ENABLED', False)):
        weekly = fill_calendar_gaps(weekly, max_gap_weeks=getattr(config, 'MAX_GAP_FILL_WEEKS', 26), print_diagnostics=bool(getattr(config, 'PRINT_GAP_FILL_DIAGNOSTICS', True)))
    weekly['absolute_week'] = (weekly['year'] - weekly['year'].min()) * 52 + weekly['week']
    weekly['first_absolute_week'] = weekly.groupby(['slid', 'skuID'])['absolute_week'].transform('min')
    weekly['lockWeeksRemaining'] = (12 - (weekly['absolute_week'] - weekly['first_absolute_week'])).clip(lower=0)
    weekly.drop(columns=['absolute_week', 'first_absolute_week'], inplace=True)
    active = weekly[(weekly['stock_end_week'] > 0) | (weekly['consumption'] > 0)]
    ui = active.groupby(['slid', 'year', 'week'])['skuID'].nunique().reset_index().rename(columns={'skuID': 'unique_items_count'})
    weekly = weekly.merge(ui, on=['slid', 'year', 'week'], how='left')
    weekly['unique_items_count'] = weekly['unique_items_count'].fillna(0).astype(int)
    weekly = add_feature_columns(weekly)
    if getattr(config, 'USE_WEEKLY_CACHE', False):
        weekly.to_parquet(cache_path, index=False)
    return weekly

def split_train_test(weekly: pd.DataFrame, test_year: int=2024, test_week_start: int=37, horizon: int=4, n_origin_weeks: int | None=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    test_weeks = list(range(test_week_start, test_week_start + horizon))
    test_mask = (weekly['year'] == test_year) & weekly['week'].isin(test_weeks)
    df_train = weekly[~test_mask].copy()
    df_test = weekly[test_mask].copy()
    df_test['is_origin_row'] = True
    data_processing_mode = getattr(config, 'DATA_PROCESSING_MODE', 'final35')
    if data_processing_mode in {'final35', 'final6_cleaned'}:
        if bool(getattr(config, 'APPLY_ACTIVE_ROW_SPLIT_FILTER', False)):
            df_train = df_train[(df_train['profit'] != 0) | (df_train['consumption'] > 0)]
            df_test = df_test[(df_test['profit'] != 0) | (df_test['consumption'] > 0)]
    else:
        df_train = df_train[(df_train['stock_end_week'] > 0) | (df_train['consumption'] > 0)]
        df_test = df_test[(df_test['stock_end_week'] > 0) | (df_test['consumption'] > 0)]
    return (df_train, df_test)

def build_train_sequences_for_horizon(df_train, input_cols, target_col='consumption', seq_length=12, target_h=1, window_step=1):
    df = df_train.sort_values(['slid', 'skuID', 'year', 'week']).reset_index(drop=True)
    X_blocks, y_blocks, sku_blocks, slid_blocks = ([], [], [], [])
    groups = list(df.groupby(['slid', 'skuID'], sort=False))
    n_groups = len(groups)
    progress_every = max(1, int(getattr(__import__('config'), 'SEQUENCE_BUILD_PROGRESS_EVERY', 1000)))
    for group_no, ((slid, sku_id), group) in enumerate(groups, start=1):
        group = group.sort_values(['year', 'week']).reset_index(drop=True)
        n_rows = len(group)
        n_samples = n_rows - seq_length - target_h + 1
        if n_samples <= 0:
            if group_no % progress_every == 0:
                pass
            continue
        feature_arr = group[input_cols].to_numpy(dtype=np.float32, copy=False)
        target_arr = group[target_col].to_numpy(dtype=np.float32, copy=False)
        windows = sliding_window_view(feature_arr, window_shape=(seq_length, feature_arr.shape[1]))[:, 0]
        X_group = windows[:n_samples]
        y_group = target_arr[seq_length + target_h - 1:seq_length + target_h - 1 + n_samples].reshape(-1, 1)
        if window_step > 1:
            X_group = X_group[::window_step]
            y_group = y_group[::window_step]
        if len(X_group) > 0:
            X_blocks.append(X_group.astype(np.float32, copy=False))
            y_blocks.append(y_group.astype(np.float32, copy=False))
            sku_blocks.append(np.full(len(X_group), sku_id))
            slid_blocks.append(np.full(len(X_group), slid))
        if group_no % progress_every == 0 or group_no == n_groups:
            seq_so_far = sum((len(x) for x in X_blocks))
    X = np.concatenate(X_blocks, axis=0).astype(np.float32, copy=False) if X_blocks else np.empty((0, seq_length, len(input_cols)), dtype=np.float32)
    y = np.concatenate(y_blocks, axis=0).astype(np.float32, copy=False) if y_blocks else np.empty((0, 1), dtype=np.float32)
    sku_ids = np.concatenate(sku_blocks, axis=0) if sku_blocks else np.empty((0,), dtype=object)
    slid_ids = np.concatenate(slid_blocks, axis=0) if slid_blocks else np.empty((0,), dtype=object)
    X, y, _, sku_ids, slid_ids, _, _ = filter_all_zero_sequences(X=X, y=y, input_cols=input_cols, target_col=target_col, sku_ids=sku_ids, slid_ids=slid_ids, label=f'Direct H{target_h} train')
    return (X, y, sku_ids, slid_ids)

def build_test_sequences_for_horizon(df_train, df_test, input_cols, target_col='consumption', seq_length=12, target_h=1):
    df_full = pd.concat([df_train, df_test], ignore_index=True).sort_values(['slid', 'skuID', 'year', 'week']).reset_index(drop=True)
    df_test_sorted = df_test.sort_values(['slid', 'skuID', 'year', 'week']).reset_index(drop=True)
    full_groups = {key: g.reset_index(drop=True) for key, g in df_full.groupby(['slid', 'skuID'], sort=False)}
    test_groups = list(df_test_sorted.groupby(['slid', 'skuID'], sort=False))
    n_groups = len(test_groups)
    progress_every = max(1, int(getattr(__import__('config'), 'SEQUENCE_BUILD_PROGRESS_EVERY', 1000)))
    X_list, y_list, meta_list = ([], [], [])
    skipped = 0
    for group_no, ((slid, sku_id), test_group) in enumerate(test_groups, start=1):
        g = full_groups.get((slid, sku_id))
        if g is None or len(g) == 0:
            skipped += len(test_group)
            continue
        position_lookup = {(int(r.year), int(r.week)): i for i, r in enumerate(g.itertuples(index=False))}
        for row in test_group.itertuples(index=False):
            if hasattr(row, 'is_origin_row') and (not bool(row.is_origin_row)):
                continue
            year = int(row.year)
            week = int(row.week)
            origin = position_lookup.get((year, week))
            if origin is None:
                skipped += 1
                continue
            start = origin - seq_length
            target_idx = origin + target_h - 1
            if start < 0 or target_idx >= len(g):
                skipped += 1
                continue
            ctx = g.iloc[start:origin]
            if len(ctx) != seq_length:
                skipped += 1
                continue
            X_list.append(ctx[input_cols].to_numpy(dtype=np.float32, copy=False))
            y_list.append(float(g.iloc[target_idx][target_col]))
            meta_list.append({'slid': int(slid), 'skuID': sku_id, 'year': year, 'week': week, 'target_h': target_h})
        if group_no % progress_every == 0 or group_no == n_groups:
            pass
    X = np.asarray(X_list, dtype=np.float32) if X_list else np.empty((0, seq_length, len(input_cols)), dtype=np.float32)
    y = np.asarray(y_list, dtype=np.float32).reshape(-1, 1)
    meta = pd.DataFrame(meta_list)
    X, y, _, _, _, meta, _ = filter_all_zero_sequences(X=X, y=y, input_cols=input_cols, target_col=target_col, meta=meta, label=f'Direct H{target_h} test')
    return (X, y, meta)

def build_train_sequences_recursive(df_train, input_cols, target_col='consumption', seq_length=12, window_step=1):
    df = df_train.sort_values(['slid', 'skuID', 'year', 'week']).reset_index(drop=True)
    X_blocks, y_blocks, sku_blocks, slid_blocks = ([], [], [], [])
    for _, group in df.groupby(['slid', 'skuID'], sort=False):
        group = group.sort_values(['year', 'week']).reset_index(drop=True)
        n_rows = len(group)
        n_samples = n_rows - seq_length
        if n_samples <= 0:
            continue
        features = group[input_cols].to_numpy(dtype=np.float32, copy=False)
        targets = group[target_col].to_numpy(dtype=np.float32, copy=False)
        windows = sliding_window_view(features, window_shape=(seq_length, features.shape[1]))[:, 0]
        X_group = windows[:n_samples]
        y_group = targets[seq_length:].reshape(-1, 1)
        if window_step > 1:
            X_group = X_group[::window_step]
            y_group = y_group[::window_step]
        if len(X_group) == 0:
            continue
        X_blocks.append(X_group.astype(np.float32, copy=False))
        y_blocks.append(y_group.astype(np.float32, copy=False))
        sku_blocks.append(np.full(len(X_group), group['skuID'].iloc[0]))
        slid_blocks.append(np.full(len(X_group), group['slid'].iloc[0]))
    X = np.concatenate(X_blocks, axis=0) if X_blocks else np.empty((0, seq_length, len(input_cols)), dtype=np.float32)
    y = np.concatenate(y_blocks, axis=0) if y_blocks else np.empty((0, 1), dtype=np.float32)
    sku_ids = np.concatenate(sku_blocks, axis=0) if sku_blocks else np.empty((0,), dtype=object)
    slid_ids = np.concatenate(slid_blocks, axis=0) if slid_blocks else np.empty((0,), dtype=object)
    X = X.astype(np.float32, copy=False)
    y = y.astype(np.float32, copy=False)
    X, y, _, sku_ids, slid_ids, _, _ = filter_all_zero_sequences(X=X, y=y, input_cols=input_cols, target_col=target_col, sku_ids=sku_ids, slid_ids=slid_ids, label='Recursive train')
    return (X.astype(np.float32, copy=False), y.astype(np.float32, copy=False), sku_ids, slid_ids)

def build_test_sequences_partial(df_train, df_test, input_cols, target_col='consumption', seq_length=12, horizon=4):
    df_full = pd.concat([df_train, df_test], ignore_index=True).sort_values(['slid', 'skuID', 'year', 'week']).reset_index(drop=True)
    df_test_sorted = df_test.sort_values(['slid', 'skuID', 'year', 'week']).reset_index(drop=True)
    full_groups = {key: g.reset_index(drop=True) for key, g in df_full.groupby(['slid', 'skuID'], sort=False)}
    test_groups = list(df_test_sorted.groupby(['slid', 'skuID'], sort=False))
    progress_every = max(1, int(getattr(config, 'SEQUENCE_BUILD_PROGRESS_EVERY', 1000)))
    n_groups = len(test_groups)
    X_list, y_list, future_list, mask_list, meta_list = ([], [], [], [], [])
    skipped_short, kept_partial = (0, 0)
    for group_no, ((slid, sku_id), test_group) in enumerate(test_groups, start=1):
        g = full_groups.get((slid, sku_id))
        if g is None or len(g) == 0:
            skipped_short += len(test_group)
            continue
        position_lookup = {(int(r.year), int(r.week)): i for i, r in enumerate(g.itertuples(index=False))}
        feature_arr = g[input_cols].to_numpy(dtype=np.float32, copy=False)
        target_arr = g[target_col].to_numpy(dtype=np.float32, copy=False)
        for row in test_group.itertuples(index=False):
            if hasattr(row, 'is_origin_row') and (not bool(row.is_origin_row)):
                continue
            year = int(row.year)
            week = int(row.week)
            origin = position_lookup.get((year, week))
            if origin is None:
                skipped_short += 1
                continue
            start = origin - seq_length
            if start < 0:
                skipped_short += 1
                continue
            end_future = min(origin + horizon, len(g))
            n_valid = end_future - origin
            if n_valid <= 0:
                skipped_short += 1
                continue
            ctx = feature_arr[start:origin]
            if len(ctx) != seq_length:
                skipped_short += 1
                continue
            fut_targets = target_arr[origin:end_future]
            fut_features = feature_arr[origin:end_future]
            y_pad = np.zeros(horizon, dtype=np.float32)
            y_pad[:n_valid] = fut_targets
            mask = np.zeros(horizon, dtype=bool)
            mask[:n_valid] = True
            fut_pad = np.zeros((horizon, len(input_cols)), dtype=np.float32)
            fut_pad[:n_valid] = fut_features
            if n_valid < horizon:
                kept_partial += 1
                fut_pad[n_valid:] = fut_features[-1]
            X_list.append(ctx)
            y_list.append(y_pad)
            future_list.append(fut_pad)
            mask_list.append(mask)
            meta_list.append({'slid': int(slid), 'skuID': sku_id, 'year': year, 'week': week, 'n_valid_horizons': int(n_valid)})
        if group_no % progress_every == 0 or group_no == n_groups:
            pass
    X = np.asarray(X_list, dtype=np.float32) if X_list else np.empty((0, seq_length, len(input_cols)), dtype=np.float32)
    y = np.asarray(y_list, dtype=np.float32) if y_list else np.empty((0, horizon), dtype=np.float32)
    future = np.asarray(future_list, dtype=np.float32) if future_list else np.empty((0, horizon, len(input_cols)), dtype=np.float32)
    mask = np.asarray(mask_list, dtype=bool) if mask_list else np.empty((0, horizon), dtype=bool)
    meta = pd.DataFrame(meta_list)
    X, y, mask, _, _, meta, future = filter_all_zero_sequences(X=X, y=y, input_cols=input_cols, target_col=target_col, valid_mask=mask, meta=meta, future=future, label='Shared H1-H4 test')
    return (X, y, future, mask, meta)

def build_train_sequences_multi(df_train, input_cols, target_col='consumption', seq_length=12, horizon=4, window_step=1, train_mode='full_horizon_only'):
    if train_mode not in {'full_horizon_only', 'padded'}:
        raise ValueError("train_mode must be 'full_horizon_only' or 'padded'")
    df = df_train.sort_values(['slid', 'skuID', 'year', 'week']).reset_index(drop=True)
    groups = list(df.groupby(['slid', 'skuID'], sort=False))
    n_groups = len(groups)
    progress_every = max(1, int(getattr(config, 'SEQUENCE_BUILD_PROGRESS_EVERY', 1000)))
    X_blocks, y_blocks, mask_blocks, sku_blocks, slid_blocks = ([], [], [], [], [])
    for group_no, ((slid, sku_id), group) in enumerate(groups, start=1):
        group = group.sort_values(['year', 'week']).reset_index(drop=True)
        n_rows = len(group)
        if train_mode == 'full_horizon_only':
            n_samples = n_rows - seq_length - horizon + 1
        else:
            n_samples = n_rows - seq_length
        if n_samples <= 0:
            if group_no % progress_every == 0:
                pass
            continue
        features = group[input_cols].to_numpy(dtype=np.float32, copy=False)
        targets = group[target_col].to_numpy(dtype=np.float32, copy=False)
        windows = sliding_window_view(features, window_shape=(seq_length, features.shape[1]))[:, 0]
        X_group = windows[:n_samples]
        y_group = np.zeros((n_samples, horizon), dtype=np.float32)
        mask_group = np.zeros((n_samples, horizon), dtype=bool)
        base_idx = np.arange(n_samples) + seq_length
        for h in range(horizon):
            target_idx = base_idx + h
            valid = target_idx < n_rows
            if train_mode == 'full_horizon_only':
                valid[:] = True
            y_group[valid, h] = targets[target_idx[valid]]
            mask_group[valid, h] = True
        if window_step > 1:
            X_group = X_group[::window_step]
            y_group = y_group[::window_step]
            mask_group = mask_group[::window_step]
        if len(X_group) > 0:
            X_blocks.append(X_group.astype(np.float32, copy=False))
            y_blocks.append(y_group.astype(np.float32, copy=False))
            mask_blocks.append(mask_group)
            sku_blocks.append(np.full(len(X_group), sku_id))
            slid_blocks.append(np.full(len(X_group), slid))
        if group_no % progress_every == 0 or group_no == n_groups:
            pass
    X = np.concatenate(X_blocks, axis=0).astype(np.float32, copy=False) if X_blocks else np.empty((0, seq_length, len(input_cols)), dtype=np.float32)
    y = np.concatenate(y_blocks, axis=0).astype(np.float32, copy=False) if y_blocks else np.empty((0, horizon), dtype=np.float32)
    mask = np.concatenate(mask_blocks, axis=0).astype(bool, copy=False) if mask_blocks else np.empty((0, horizon), dtype=bool)
    sku_ids = np.concatenate(sku_blocks, axis=0) if sku_blocks else np.empty((0,), dtype=object)
    slid_ids = np.concatenate(slid_blocks, axis=0) if slid_blocks else np.empty((0,), dtype=object)
    X, y, mask, sku_ids, slid_ids, _, _ = filter_all_zero_sequences(X=X, y=y, input_cols=input_cols, target_col=target_col, valid_mask=mask, sku_ids=sku_ids, slid_ids=slid_ids, label=f'Train H1-H{horizon} ({train_mode})')
    return (X, y, mask, sku_ids, slid_ids)

def compute_baselines_from_meta(df_train: pd.DataFrame, meta: pd.DataFrame, horizon: int=4):
    if len(meta) == 0:
        empty = np.empty((0, horizon), dtype=np.float32)
        return {'lag1': empty, 'roll4_mean': empty}
    tail = df_train.sort_values(['slid', 'skuID', 'year', 'week']).groupby(['slid', 'skuID'], sort=False)['consumption'].agg(lambda s: list(s.tail(4))).reset_index(name='tail_values')
    lookup = {(int(r.slid), r.skuID): np.asarray(r.tail_values, dtype=np.float32) for r in tail.itertuples(index=False)}
    lag1 = np.zeros((len(meta), horizon), dtype=np.float32)
    roll4 = np.zeros((len(meta), horizon), dtype=np.float32)
    for i, r in enumerate(meta.itertuples(index=False)):
        vals = lookup.get((int(r.slid), r.skuID), np.asarray([], dtype=np.float32))
        l1 = float(vals[-1]) if len(vals) else 0.0
        r4 = float(vals.mean()) if len(vals) else 0.0
        lag1[i, :] = l1
        roll4[i, :] = r4
    return {'lag1': lag1, 'roll4_mean': roll4}

def compute_baselines_for_horizon(df_train: pd.DataFrame, meta: pd.DataFrame):
    base = compute_baselines_from_meta(df_train, meta, horizon=1)
    return base
