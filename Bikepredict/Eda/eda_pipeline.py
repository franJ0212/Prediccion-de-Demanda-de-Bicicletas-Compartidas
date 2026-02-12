
import pandas as pd
from Bikepredict.utils.io import load_dataset
from Bikepredict.Eda.eda_checks import (
    audit_temporal, check_missingness, check_univariate, 
    check_stationarity, check_exog_alignment
)
from Bikepredict.utils.reporting import render_ascii_report

def run_eda_pipeline(file_path, target_col='cnt', exog_cols=None):
    if exog_cols is None:
        exog_cols = []
        
    # 1. Carga
    df = load_dataset(file_path)
    
    # 2. Auditoría
    temporal_audit = audit_temporal(df)
    
    # 3. Missingness
    cols_to_check = [target_col] + exog_cols
    # Ensure cols exist
    cols_to_check = [c for c in cols_to_check if c in df.columns]
    
    missingness = check_missingness(df, cols_to_check)
    
    # 4. Univariado Y
    if target_col in df.columns:
        univariate_y = check_univariate(df[target_col])
    else:
        univariate_y = {}
    
    # 5. Estacionariedad
    stat_results = {}
    if target_col in df.columns:
        y = df[target_col]
        
        stat_results['y_t'] = {
            'adf': check_stationarity(y, 'adfuller'),
            'kpss': check_stationarity(y, 'kpss')
        }
        
        y_diff = y.diff().dropna()
        stat_results['diff_y'] = {
            'adf': check_stationarity(y_diff, 'adfuller'),
            'kpss': check_stationarity(y_diff, 'kpss')
        }
        
        y_diff24 = y.diff(24).dropna()
        stat_results['diff24_y'] = {
            'adf': check_stationarity(y_diff24, 'adfuller'),
            'kpss': check_stationarity(y_diff24, 'kpss')
        }
    
    # 6. Exógenas
    present_exogs = [c for c in exog_cols if c in df.columns]
    if target_col in df.columns and present_exogs:
        exog_analysis = check_exog_alignment(df, target_col, present_exogs)
    else:
        exog_analysis = {'correlations_y': pd.Series(), 'high_corr_exog': []}
    
    # 7. Split Plan
    if not df.empty:
        end_date = df.index.max()
        # Default split logic
        test_start = pd.Timestamp("2012-12-01 00:00:00")
        if test_start > end_date or test_start < df.index.min():
             test_start = end_date - pd.Timedelta(days=30) # Fallback
             
        valid_start = pd.Timestamp("2012-09-01 00:00:00")
        if valid_start > test_start or valid_start < df.index.min():
             valid_start = test_start - pd.Timedelta(days=90) # Fallback

        split_plan = {
            'train_start': df.index.min(),
            'train_end': valid_start - pd.Timedelta(hours=1),
            'valid_start': valid_start,
            'valid_end': test_start - pd.Timedelta(hours=1),
            'test_start': test_start,
            'test_end': end_date
        }
    else:
        split_plan = {}
    
    results = {
        'dataset_name': 'Bike Sharing Dataset',
        'target': target_col,
        'exogs': present_exogs,
        'temporal': temporal_audit,
        'index_type': str(type(df.index)),
        'missingness': missingness,
        'univariate': univariate_y,
        'stationarity': stat_results,
        'exog_analysis': exog_analysis,
        'split_plan': split_plan
    }
    
    return results, df
