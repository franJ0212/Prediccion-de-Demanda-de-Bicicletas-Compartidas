
import numpy as np
import pandas as pd

# FAMILY CONSTANTS
FAMILY_CALENDAR = "calendar"
FAMILY_LAG = "lag"
FAMILY_ROLLING = "rolling"
FAMILY_FOURIER = "fourier"
FAMILY_EXOG = "exog"
FAMILY_DUMMY = "dummy"
FAMILY_INTERACTION = "interaction"
FAMILY_TRAFO = "transformation"
FAMILY_EWMA = "ewma"

def get_empty_registry():
    return pd.DataFrame(columns=[
        "feature_name", 
        "family", 
        "params", 
        "causal", 
        "leakage_risk", 
        "notes"
    ])

def register_feature(registry, name, family, params=None, causal=True, leakage_risk=False, notes=""):
    new_row = {
        "feature_name": name,
        "family": family,
        "params": str(params) if params else "",
        "causal": causal,
        "leakage_risk": leakage_risk,
        "notes": notes
    }
    return pd.concat([registry, pd.DataFrame([new_row])], ignore_index=True)

def add_calendar_features(index, registry):
    df = pd.DataFrame(index=index)
    
    # Originales
    df["hr"] = index.hour
    registry = register_feature(registry, "hr", FAMILY_CALENDAR, causal=True)
    
    df["weekday"] = index.dayofweek
    registry = register_feature(registry, "weekday", FAMILY_CALENDAR, causal=True)
    
    df["is_weekend"] = (df["weekday"] >= 5).astype(int)
    registry = register_feature(registry, "is_weekend", FAMILY_CALENDAR, causal=True)
    
    df["month"] = index.month
    registry = register_feature(registry, "month", FAMILY_CALENDAR, causal=True)
    
    df["dayofyear"] = index.dayofyear
    registry = register_feature(registry, "dayofyear", FAMILY_CALENDAR, causal=True)

    # Cyclic
    df["sin_hr"] = np.sin(2*np.pi*df["hr"]/24.0)
    registry = register_feature(registry, "sin_hr", FAMILY_CALENDAR, params="period=24")
    
    df["cos_hr"] = np.cos(2*np.pi*df["hr"]/24.0)
    registry = register_feature(registry, "cos_hr", FAMILY_CALENDAR, params="period=24")
    
    df["sin_wday"] = np.sin(2*np.pi*df["weekday"]/7.0)
    registry = register_feature(registry, "sin_wday", FAMILY_CALENDAR, params="period=7")
    
    df["cos_wday"] = np.cos(2*np.pi*df["weekday"]/7.0)
    registry = register_feature(registry, "cos_wday", FAMILY_CALENDAR, params="period=7")
    
    df["sin_doy"] = np.sin(2*np.pi*df["dayofyear"]/365.25)
    registry = register_feature(registry, "sin_doy", FAMILY_CALENDAR, params="period=365.25")
    
    df["cos_doy"] = np.cos(2*np.pi*df["dayofyear"]/365.25)
    registry = register_feature(registry, "cos_doy", FAMILY_CALENDAR, params="period=365.25")
    
    return df, registry

def add_lags(y, registry, lags=(1,2,3,24,48,168)):
    out = {}
    for k in lags:
        name = f"lag_{k}"
        out[name] = y.shift(k)
        registry = register_feature(registry, name, FAMILY_LAG, params=f"k={k}", causal=True)
    return pd.DataFrame(out, index=y.index), registry

def add_rolling(y, registry, windows=(3,6,24,168)):
    out = {}
    shifted = y.shift(1) # Causalidad estricta
    
    # Means
    for w in windows:
        name = f"roll_mean_{w}"
        out[name] = shifted.rolling(window=w, min_periods=1).mean()
        registry = register_feature(registry, name, FAMILY_ROLLING, params=f"w={w}, stat=mean", causal=True)
        
    # Stds
    for w in (24,168):
        name = f"roll_std_{w}"
        out[name] = shifted.rolling(window=w, min_periods=2).std()
        registry = register_feature(registry, name, FAMILY_ROLLING, params=f"w={w}, stat=std", causal=True)
        
    return pd.DataFrame(out, index=y.index), registry

def add_fourier(index, registry, period, K):
    t = np.arange(len(index))
    cols = {}
    for k in range(1, K+1):
        name_sin = f"fourier_{period}_sin_{k}"
        name_cos = f"fourier_{period}_cos_{k}"
        
        cols[name_sin] = np.sin(2*np.pi*k*t/period)
        cols[name_cos] = np.cos(2*np.pi*k*t/period)
        
        registry = register_feature(registry, name_sin, FAMILY_FOURIER, params=f"P={period}, k={k}")
        registry = register_feature(registry, name_cos, FAMILY_FOURIER, params=f"P={period}, k={k}")
        
    return pd.DataFrame(cols, index=index), registry

def add_dummies(df_base, registry, cols_to_dummy):
    """Genera dummies one-hot para columnas categóricas."""
    dummy_dfs = []
    
    # Para asegurar consistencia, usamos get_dummies pero con cuidado sobre las columnas resultantes.
    # En producción idealmente usamos OneHotEncoder con handle_unknown='ignore'.
    # Aquí usamos pandas get_dummies asumiendo que el set de valores en train cubre lo necesario o aceptamos ceros.
    
    for c in cols_to_dummy:
        if c in df_base.columns:
            # Drop first para evitar colinealidad perfecta (opcional, pero recomendado en linear models)
            d = pd.get_dummies(df_base[c], prefix=c, drop_first=True)
            for col_name in d.columns:
                registry = register_feature(registry, col_name, FAMILY_DUMMY, params=f"origin={c}")
            dummy_dfs.append(d)
            
    if dummy_dfs:
        return pd.concat(dummy_dfs, axis=1), registry
    else:
        return pd.DataFrame(index=df_base.index), registry

def add_interactions(df_features, registry):
    """
    workingday x hr (interacción)
    Representa el efecto hora diferenciado por día laboral.
    """
    out = {}
    # Requerimos que 'workingday' y 'hr' (o sus representaciones) existan.
    # Usaremos workingday * sin_hr / cos_hr para capturar el ciclo circular modificado
    
    if "workingday" in df_features.columns and "sin_hr" in df_features.columns:
        out["inter_work_sin_hr"] = df_features["workingday"] * df_features["sin_hr"]
        registry = register_feature(registry, "inter_work_sin_hr", FAMILY_INTERACTION, params="workingday*sin_hr")
        
        out["inter_work_cos_hr"] = df_features["workingday"] * df_features["cos_hr"]
        registry = register_feature(registry, "inter_work_cos_hr", FAMILY_INTERACTION, params="workingday*cos_hr")
        
    return pd.DataFrame(out, index=df_features.index), registry

def add_ewma(y, registry, half_lives=(12, 48)):
    out = {}
    shifted = y.shift(1)
    for hl in half_lives:
        name = f"ewm_mean_{hl}"
        out[name] = shifted.ewm(halflife=hl).mean()
        registry = register_feature(registry, name, FAMILY_EWMA, params=f"hl={hl}", causal=True)
    return pd.DataFrame(out, index=y.index), registry

def build_full_features(y, X_exog, s_daily=24, s_weekly=168, k24=3, k168=3):
    registry = get_empty_registry()
    
    # 1. Exógenas originales (registradas)
    # X_exog ya viene imputado.
    for c in X_exog.columns:
        # Detectar si es categórica o numérica para notas
        notes = "Risk collinearity" if c in ["temp", "atemp"] else ""
        registry = register_feature(registry, c, FAMILY_EXOG, causal=True, notes=notes)
    
    # 2. Calendario
    cal, registry = add_calendar_features(y.index, registry)
    
    # 3. Dummies
    # Determinamos categóricas basándonos en nombres típicos o paso explícito
    cols_dummy = ["season", "weathersit", "weekday", "month"]
    # Aseguramos que existan en X_exog o cal
    # 'weekday' y 'month' están en cal, 'season' y 'weathersit' en X_exog
    combined_base = pd.concat([X_exog, cal], axis=1)
    # Filtrar solo las que existen
    base_cols = [c for c in cols_dummy if c in combined_base.columns]
    dummies, registry = add_dummies(combined_base, registry, base_cols)
    
    # 4. Lags
    lags, registry = add_lags(y, registry)
    
    # 5. Rolling
    roll, registry = add_rolling(y, registry)
    
    # 6. EWMA
    ewma, registry = add_ewma(y, registry)
    
    # 7. Fourier
    f24, registry = add_fourier(y.index, registry, period=s_daily, K=k24)
    f168, registry = add_fourier(y.index, registry, period=s_weekly, K=k168)
    
    # 8. Transformaciones Y (Log) y Box-Cox (registro placeholder)
    log1p_y = np.log1p(y)
    log1p_y.name = "log1p_y"
    registry = register_feature(registry, "log1p_y", FAMILY_TRAFO, params="log1p", causal=True)
    
    # Registro de Alternativa Box-Cox (no se calcula columna, solo se documenta posibilidad)
    registry = register_feature(registry, "boxcox_y", FAMILY_TRAFO, params="boxcox", causal=True, notes="Alternative candidate, not active")
    
    # 9. Interacciones
    # Necesitamos un precorpus con lo generado hasta ahora para calcular interacciones
    pre_corpus = pd.concat([X_exog, cal], axis=1)
    inters, registry = add_interactions(pre_corpus, registry)
    
    # Concatenar todo (excluyendo bases que ya fueron dumificadas si se desea, 
    # pero el mandato es "todas las candidatas", así que mantenemos original y dummy)
    X_full = pd.concat([X_exog, cal, dummies, lags, roll, ewma, f24, f168, inters, log1p_y], axis=1)
    
    return X_full, registry
