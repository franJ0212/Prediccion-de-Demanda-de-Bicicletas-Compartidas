
import pandas as pd
import numpy as np
from statsmodels.tsa.stattools import adfuller, kpss

def audit_temporal(df, freq_expected='h'):
    idx = df.index
    n = len(idx)
    freq_inferred = pd.infer_freq(idx)
    
    # Chequear duplicados
    duplicates = idx.duplicated().any()
    
    # Chequear gaps
    if freq_expected:
        full_range = pd.date_range(start=idx.min(), end=idx.max(), freq=freq_expected)
        gaps = len(full_range) != len(idx)
        missing_steps = len(full_range) - len(idx)
    else:
        gaps = False
        missing_steps = 0
    
    return {
        'n': n,
        'start': idx.min(),
        'end': idx.max(),
        'freq_inferred': freq_inferred,
        'has_duplicates': duplicates,
        'has_gaps': gaps,
        'missing_steps': missing_steps
    }

def check_missingness(df, cols):
    missing = df[cols].isnull().sum()
    total = len(df)
    res = {}
    for col in cols:
        n_miss = missing[col]
        pct = (n_miss / total) * 100
        # Distribución simplificada (inicio, medio, fin)
        if n_miss > 0:
            is_na = df[col].isnull()
            n_chunks = 3
            chunk_size = total // n_chunks
            dist = []
            for i in range(n_chunks):
                start = i * chunk_size
                end = (i + 1) * chunk_size if i < n_chunks - 1 else total
                dist.append(is_na.iloc[start:end].sum())
            dist_str = "/".join(map(str, dist))
        else:
            dist_str = "0/0/0"
        res[col] = {'missing': n_miss, 'pct': pct, 'dist': dist_str}
    return res

def check_univariate(series):
    desc = series.describe()
    q1 = desc['25%']
    q3 = desc['75%']
    iqr = q3 - q1
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr
    outliers = ((series < lower_bound) | (series > upper_bound)).sum()
    negatives = (series < 0).sum()
    
    return {
        'stats': desc,
        'iqr': iqr,
        'outliers_iqr': outliers,
        'negatives': negatives
    }

def check_stationarity(series, method='adfuller'):
    # Dropna para statsmodels
    clean_series = series.dropna()
    
    if method == 'adfuller':
        # autolag='AIC' is default but good to be explicit
        res = adfuller(clean_series, autolag='AIC')
        return {'p_value': res[1], 'statistic': res[0], 'used_lag': res[2]}
    elif method == 'kpss':
        # KPSS: H0 = estacionario
        import warnings
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore")
            res = kpss(clean_series, regression='c', nlags="auto")
        return {'p_value': res[1], 'statistic': res[0]}
    return {}

def check_exog_alignment(df, y_col, exog_cols):
    # Ya asumimos que df contiene todo alineado por índice
    # Checking correlación simple
    corrs = df[exog_cols].corrwith(df[y_col])
    # Checking colinealidad entre exógenas
    exog_corr = df[exog_cols].corr()
    
    # Detectar colinealidad alta (>0.9)
    high_corr_pairs = []
    # Iterar triángulo superior
    mask = np.triu(np.ones_like(exog_corr, dtype=bool), k=1)
    # Use where to mask lower triangle and diag, assumes pandas > 1.0 or similar
    # Easier to iterate columns
    cols = exog_corr.columns
    for i in range(len(cols)):
        for j in range(i+1, len(cols)):
            col1 = cols[i]
            col2 = cols[j]
            val = exog_corr.loc[col1, col2]
            if abs(val) > 0.9:
                high_corr_pairs.append((col1, col2, val))
                
    return {
        'correlations_y': corrs,
        'high_corr_exog': high_corr_pairs
    }
