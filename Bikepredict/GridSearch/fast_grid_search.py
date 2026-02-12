import numpy as np
import pandas as pd
import calendar
import warnings
from xgboost import XGBRegressor
from sktime.forecasting.compose import make_reduction

def rmse(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    return float(np.sqrt(np.nanmean((a-b)**2)))

def mae(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    return float(np.nanmean(np.abs(a-b)))

def idx_for_month(dt_index, period_m):
    return dt_index[dt_index.to_period("M") == period_m]

def expected_hours_for_month(period_m):
    y_, m_ = period_m.year, period_m.month
    days = calendar.monthrange(y_, m_)[1]
    return days * 24

def get_complete_months(y_res):
    """
    Identifies months that are complete (have all expected hours and no NaNs).
    """
    groups = {k: v for k, v in y_res.groupby(y_res.index.to_period("M"))}
    complete_months = []
    for p, s in groups.items():
        exp_h = expected_hours_for_month(p)
        if len(s) == exp_h and s.isna().sum() == 0:
            complete_months.append(p)
    return pd.PeriodIndex(complete_months).sort_values()

def generate_monthly_folds(complete_months, n_folds, seed=42):
    """
    Generates n_folds of (3 train months, 1 valid month) from consecutive windows.
    """
    windows = []
    for i in range(len(complete_months) - 3):
        w = complete_months[i:i+4]
        # Check strict consecutiveness
        if (w[1] == w[0] + 1) and (w[2] == w[1] + 1) and (w[3] == w[2] + 1):
            windows.append(tuple(w))
            
    print(f"Available 4-month windows: {len(windows)}")
    
    rng = np.random.default_rng(seed)
    if len(windows) < n_folds:
        raise ValueError(f"Not enough 4-month windows for {n_folds} folds. Available: {len(windows)}")
        
    fold_idx = rng.choice(len(windows), size=n_folds, replace=False)
    folds = [windows[i] for i in fold_idx]
    return folds

def fit_predict_fold_xgb(y_res, X_res, train_months, valid_month, cfg, gpu_params=None):
    """
    Fits an XGBoost residual forecaster on train_months and predicts valid_month.
    """
    idx = y_res.index
    # Combine train months
    train_idx = idx_for_month(idx, train_months[0])
    for m in train_months[1:]:
        train_idx = train_idx.union(idx_for_month(idx, m))
        
    valid_idx = idx_for_month(idx, valid_month)

    # Use option_context to silence FutureWarning about silent downcasting
    with pd.option_context("future.no_silent_downcasting", True):
        y_train = y_res.loc[train_idx].sort_index().asfreq("h").ffill().infer_objects(copy=False)
        X_train = X_res.loc[train_idx].sort_index().asfreq("h").ffill().infer_objects(copy=False)

        y_valid = y_res.loc[valid_idx].sort_index().asfreq("h").ffill().infer_objects(copy=False)
        X_valid = X_res.loc[valid_idx].sort_index().asfreq("h").ffill().infer_objects(copy=False)

    # Merge GPU params with config params
    xgb_params = gpu_params.copy() if gpu_params else {}
    xgb_params.update(cfg["xgb"])

    reg = XGBRegressor(**xgb_params)
    forecaster = make_reduction(reg, strategy="recursive", window_length=int(cfg["window_length"]))

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=UserWarning, message=".*Falling back to prediction using DMatrix.*")
        forecaster.fit(y_train, X=X_train)

        H = len(y_valid)
        fh = list(range(1, H+1))
        # Predict
        y_pred = forecaster.predict(fh=fh, X=X_valid)

    return y_valid, y_pred
