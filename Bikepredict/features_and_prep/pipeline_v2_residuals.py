
import pandas as pd
from ..CES.data_loader import load_dataset, get_allowed_features
from ..CES.modeling import AutoCESWithCovariates
from .residuals import calculate_residuals, build_x_res
from .serialization import save_prepared_artifact
from darts import TimeSeries

def run_pipeline_v2(pkl_path, model_path, output_path):
    # 1. Load Data
    print("Loading data...")
    y, X, splits = load_dataset(pkl_path)
    
    # 2. Load Model
    print("Loading model...")
    import pickle
    with open(model_path, "rb") as f:
        model = pickle.load(f)
        
    # 3. Define X_modelo (Covariates used by CES)
    # We need to reuse the logic from step 3 to filter allowed features
    # Or rely on what the model expects?
    # Ideally reuse.
    # We need to import the params.
    allow_future_prefixes = ["fourier_24_", "fourier_168_"]
    allow_future_exact = [
        "temp","atemp","hum","windspeed","season","weathersit","workingday","holiday",
        "hr","weekday","is_weekend","month","dayofyear",
        "sin_hr","cos_hr","sin_wday","cos_wday","sin_doy","cos_doy"
    ]
    exclude_prefixes = ["lag_", "roll_"]
    exclude_exact = ["log1p_y"]
    
    future_cols = get_allowed_features(X, allow_future_prefixes, allow_future_exact, exclude_prefixes, exclude_exact)
    X_modelo = X[future_cols]
    
    # 4. Generate In-Sample Predictions (y_hat_ces)
    # We need to predict for the whole AVAILABLE history (Train + Valid).
    # Test is strictly out of sample, but we can generate "in-sample" style predictions if we have the ground truth
    # Just to analyze residuals on test?
    # The prompt says: "Calcular residuos solo en train+valid" (Recommendation).
    # But later: "y_res = y - y_hat_ces".
    # And "test (último mes)".
    # Usually we want to TRAIN the residual model on Train+Valid.
    # So we need residuals for Train+Valid.
    
    # Let's generate for the whole dataset range where possible (where we have X).
    
    print("Generating historical forecasts (this may take a while)...")
    # Convert to Darts TS
    y_ts = TimeSeries.from_series(y)
    
    # Fix for 0 components issue: explicit float cast and value_cols
    X_modelo = X_modelo.astype(float)
    cov_ts = TimeSeries.from_dataframe(X_modelo, value_cols=list(X_modelo.columns))
    
    # Note: historical_forecasts might be slow.
    # start=24*7 (1 week) to allow warmup?
    # Default start=0.5 means from the beginning?
    # AutoCES needs some history.
    # Let's start from index 0 if possible, or index 24.
    
    y_hat_ts = model.historical_forecasts(
        series=y_ts,
        future_covariates=cov_ts,
        start=None, # Default: auto
        forecast_horizon=1,
        stride=1,
        retrain=False,
        verbose=True
    )
    
    y_hat_ces = y_hat_ts.pd_series()
    
    # 5. Compute Residuals
    y_res = calculate_residuals(y, y_hat_ces)
    
    # 6. Build X_res
    # Base categorical dummies
    # "season, weathersit, workingday, holiday, weekday, month, hr"
    dummy_cols = ["season", "weathersit", "workingday", "holiday", "weekday", "month", "hr"]
    # Ensure they exist in X
    available_dummies = [c for c in dummy_cols if c in X.columns]
    
    X_dummies = pd.get_dummies(X[available_dummies], columns=available_dummies, drop_first=True)
    
    # We also want continuous vars? "temp, atemp, hum, windspeed"
    continuous_vars = ["temp", "atemp", "hum", "windspeed", "is_weekend", "dayofyear"]
    available_cont = [c for c in continuous_vars if c in X.columns]
    X_cont = X[available_cont]
    
    X_base = pd.concat([X_cont, X_dummies], axis=1)
    
    print("Building X_res...")
    X_res = build_x_res(y_res, base_categoricals=X_base)
    
    # 7. Save
    data_dict = {
        "y": y,
        "X": X,
        "X_modelo": X_modelo,
        "y_hat_ces": y_hat_ces,
        "y_res": y_res,
        "X_res": X_res,
        "splits": splits,
        "metadata": {
            "version": "v2",
            "source_kl": pkl_path,
            "model_source": model_path
        }
    }
    
    save_prepared_artifact(data_dict, output_path)
    print("Pipeline V2 Residuals completed.")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--pkl", default="artifacts/prepared_hourly.pkl")
    parser.add_argument("--model", default="artifacts/models_v2/autoces_boxcox_model.pkl")
    parser.add_argument("--out", default="artifacts/prepared_hourly2.pkl")
    args = parser.parse_args()
    
    run_pipeline_v2(args.pkl, args.model, args.out)
