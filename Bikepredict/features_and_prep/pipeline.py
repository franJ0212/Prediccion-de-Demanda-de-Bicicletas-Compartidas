
import pandas as pd
from Bikepredict.utils.io import load_dataset
from Bikepredict.features_and_prep.imputation import impute_y_causal, impute_exog_causal
from Bikepredict.features_and_prep.feature_registry import build_full_features
from Bikepredict.features_and_prep.splitting import get_monthly_split_masks
from Bikepredict.features_and_prep.serialization import save_prepared

def run_feature_prep_pipeline(
    data_path, 
    target_col, 
    exog_cols, 
    categorical_cols,
    freq_expected='h',
    alpha_impute=0.5,
    max_ffill=6,
    pkl_out="artifacts/prepared_hourly.pkl"
):
    # 1. Carga y Time Index
    # load_dataset ya maneja la creación de timestamp si existen dteday y hr
    df = load_dataset(data_path, freq=None) # freq=None para no fallar si hay gaps al inicio
    
    # 2. Forzar índice completo
    full_idx = pd.date_range(start=df.index.min(), end=df.index.max(), freq=freq_expected)
    df = df.reindex(full_idx)
    
    y_raw = df[target_col].astype(float)
    X_raw = df[exog_cols].copy()
    
    n_gaps = int(y_raw.isna().sum())
    
    # 3. Imputación
    y_imp = impute_y_causal(y_raw, alpha=alpha_impute)
    X_imp = impute_exog_causal(X_raw, categorical_cols, max_ffill=max_ffill)
    
    # 4. Features
    X_full, feature_registry = build_full_features(y_imp, X_imp)
    
    # 4.1. Limpieza de Cold Start (Lags producen NaNs al inicio)
    # Eliminamos filas con NaNs generados por features (ej: primeros 168 registros)
    # para garantizar un conjunto de entrenamiento limpio.
    X_full = X_full.dropna()
    y_imp = y_imp.loc[X_full.index]
    
    # 5. Split
    train_mask, valid_mask, test_mask = get_monthly_split_masks(y_imp.index)
    
    # 6. Guardar
    payload = {
        "y": y_imp,
        "X": X_full,
        "feature_registry": feature_registry,
        "splits": {
            "train_mask": train_mask,
            "valid_mask": valid_mask,
            "test_mask": test_mask,
        },
        "metadata": {
            "freq": freq_expected,
            "range": [str(y_imp.index.min()), str(y_imp.index.max())],
            "n_obs": int(len(y_imp)),
            "n_gaps_originales": n_gaps,
            "imputation_policy": "seasonal_causal_blend"
        }
    }
    
    save_prepared(pkl_out, payload)
    
    return payload
