
import numpy as np
import pandas as pd

def impute_y_causal(y_series, alpha=0.5, s1=24, s2=168):
    y = y_series.copy()
    for t in range(len(y)):
        if pd.isna(y.iloc[t]):
            v1 = y.iloc[t - s1] if t - s1 >= 0 else np.nan
            v2 = y.iloc[t - s2] if t - s2 >= 0 else np.nan
            if np.isfinite(v1) and np.isfinite(v2):
                y.iloc[t] = alpha * v1 + (1 - alpha) * v2
            elif np.isfinite(v1):
                y.iloc[t] = v1
            elif np.isfinite(v2):
                y.iloc[t] = v2
            else:
                hour = y.index[t].hour
                prev = y.iloc[:t]
                if len(prev) > 0:
                   cand = prev[prev.index.hour == hour].dropna()
                   y.iloc[t] = float(cand.median()) if len(cand) else float(prev.dropna().median())
                else: 
                   y.iloc[t] = 0 # Fallback if no data available at all
    return y

def impute_exog_causal(X_df, categorical_cols, max_ffill=6):
    X = X_df.copy()
    for c in categorical_cols:
        if c in X.columns:
            X[c] = X[c].ffill()
    num_cols = [c for c in X.columns if c not in categorical_cols]
    for c in num_cols:
        if c in X.columns:
            X[c] = X[c].ffill(limit=max_ffill)
            for t in range(len(X)):
                if pd.isna(X.iloc[t][c]):
                    hour = X.index[t].hour
                    prev = X.iloc[:t][c]
                    if len(prev) > 0:
                         cand = prev[prev.index.hour == hour].dropna()
                         median_val = float(cand.median()) if len(cand) > 0 else float(prev.dropna().median())
                         # If still NaN because prev is all NaN, default to 0
                         X.iat[t, X.columns.get_loc(c)] = median_val if not pd.isna(median_val) else 0.0
                    else:
                         X.iat[t, X.columns.get_loc(c)] = 0.0
    return X
