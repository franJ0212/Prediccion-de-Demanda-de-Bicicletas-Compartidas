
import pickle
import pandas as pd
from darts import TimeSeries

def load_dataset(pkl_path):
    """Loads the prepared dataset from a pickle file."""
    with open(pkl_path, "rb") as f:
        ts = pickle.load(f)
    
    y = ts["y"]
    X = ts["X"]
    splits = ts["splits"]
    meta = ts.get("metadata", {})
    
    # Deduplicate columns (hr/weekday repeated)
    X = X.loc[:, ~X.columns.duplicated()]
    
    print("Dataset loaded:", y.shape, "X:", X.shape)
    print("Freq:", meta.get("freq"))
    
    return y, X, splits

def get_allowed_features(X, allow_prefixes, allow_exact, exclude_prefixes, exclude_exact):
    """Filters permissible future covariates."""
    def is_allowed(col):
        if col in exclude_exact:
            return False
        for p in exclude_prefixes:
            if col.startswith(p):
                return False
        if col in allow_exact:
            return True
        for p in allow_prefixes:
            if col.startswith(p):
                return True
        return False

    future_cols = [c for c in X.columns if is_allowed(c)]
    print("n_future_covariates:", len(future_cols))
    return future_cols

def create_darts_timeseries(y, X, splits, future_cols):
    """Creates Darts TimeSeries objects for train, valid, and test sets."""
    train_mask = splits["train_mask"]
    valid_mask = splits["valid_mask"]
    test_mask = splits["test_mask"]
    
    y_train, y_valid, y_test = y[train_mask], y[valid_mask], y[test_mask]
    X_train = X.loc[train_mask, future_cols]
    X_valid = X.loc[valid_mask, future_cols]
    X_test  = X.loc[test_mask, future_cols]
    
    print("Train:", y_train.index.min(), "->", y_train.index.max(), "n=", len(y_train))
    print("Valid:", y_valid.index.min(), "->", y_valid.index.max(), "n=", len(y_valid))
    print("Test :", y_test.index.min(),  "->", y_test.index.max(),  "n=", len(y_test))
    
    assert y_train.isna().sum() == 0 and y_valid.isna().sum() == 0 and y_test.isna().sum() == 0
    
    # Convert to Darts TimeSeries
    y_train_ts = TimeSeries.from_series(y_train)
    y_valid_ts = TimeSeries.from_series(y_valid)
    y_test_ts  = TimeSeries.from_series(y_test)
    
    cov_train_ts = TimeSeries.from_dataframe(X_train)
    cov_valid_ts = TimeSeries.from_dataframe(X_valid)
    cov_test_ts  = TimeSeries.from_dataframe(X_test)
    
    return (
        y_train_ts, y_valid_ts, y_test_ts,
        cov_train_ts, cov_valid_ts, cov_test_ts,
        y_train, y_valid  # return pandas series too for concatenation later if needed
    )

def prepare_refit_data(y_train, y_valid, X_train, X_valid):
    """Concatenates train and valid sets for refitting."""
    y_trainval = pd.concat([y_train, y_valid])
    X_trainval = pd.concat([X_train, X_valid])
    
    y_trainval_ts = TimeSeries.from_series(y_trainval)
    cov_trainval_ts = TimeSeries.from_dataframe(X_trainval)
    
    return y_trainval_ts, cov_trainval_ts
