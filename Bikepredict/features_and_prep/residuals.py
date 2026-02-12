
import pandas as pd
import numpy as np

def calculate_residuals(y_series, y_hat_series):
    """
    Calculate residuals: y - y_hat
    Aligns both series by index.
    """
    # Ensure alignment
    common_index = y_series.index.intersection(y_hat_series.index)
    y = y_series.loc[common_index]
    y_hat = y_hat_series.loc[common_index]
    
    residuals = y - y_hat
    return residuals

def generate_lag_features(residuals, lags):
    """
    Generate lag features for residuals.
    """
    df = pd.DataFrame(index=residuals.index)
    for lag in lags:
        df[f'res_lag_{lag}'] = residuals.shift(lag)
    return df

def generate_rolling_features(residuals, windows):
    """
    Generate rolling features (mean, std) for residuals.
    Shift by 1 to ensure casing on past.
    """
    df = pd.DataFrame(index=residuals.index)
    # Variable to roll is residuals shifted by 1 (i.e., at t we know res_{t-1})
    # Wait, if we predict t, we know res_{t-1}. 
    # Rolling mean of window W ending at t-1.
    res_shifted = residuals.shift(1)
    
    for w in windows:
        df[f'res_roll_mean_{w}'] = res_shifted.rolling(window=w).mean()
        df[f'res_roll_std_{w}'] = res_shifted.rolling(window=w).std()
    return df

def generate_ewma_features(residuals, spans):
    """
    Generate EWMA features for residuals.
    Shift by 1.
    """
    df = pd.DataFrame(index=residuals.index)
    res_shifted = residuals.shift(1)
    
    for sp in spans:
        df[f'res_ewm_mean_{sp}'] = res_shifted.ewm(span=sp).mean()
    return df

def build_x_res(residuals, base_categoricals=None):
    """
    Build the full feature set for residuals modeling.
    Combines residuals features with base categorical dummies if provided.
    """
    from .feature_registry_residuals import RESIDUAL_LAGS, RESIDUAL_ROLLING_Windows, RESIDUAL_EWMA_Spans
    
    # 1. Residual Features
    lags_df = generate_lag_features(residuals, RESIDUAL_LAGS)
    roll_df = generate_rolling_features(residuals, RESIDUAL_ROLLING_Windows)
    ewm_df = generate_ewma_features(residuals, RESIDUAL_EWMA_Spans)
    
    X_res = pd.concat([lags_df, roll_df, ewm_df], axis=1)
    
    # 2. Add Base Categoricals (Dummies)
    if base_categoricals is not None:
        # Align
        common = X_res.index.intersection(base_categoricals.index)
        X_res = X_res.loc[common]
        base_cat = base_categoricals.loc[common]
        X_res = pd.concat([X_res, base_cat], axis=1)
        
    return X_res
