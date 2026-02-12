
from darts import TimeSeries
from darts.models.forecasting.sf_auto_ces import StatsForecastAutoCES
from darts.metrics import rmse, mae, smape
from sklearn.linear_model import LinearRegression
import pandas as pd
import numpy as np
from scipy import stats
# Import statsforecast directly for the workaround
from statsforecast import StatsForecast
from statsforecast.models import AutoCES

class AutoCESWithCovariates:
    def __init__(self, season_length=24, model="Z", use_boxcox=False):
        self.season_length = season_length
        self.model_code = model
        self.linear_model = LinearRegression()
        self.ces_model = StatsForecastAutoCES(season_length=season_length, model=model)
        self.has_covariates = False
        self.use_boxcox = use_boxcox
        self.lambda_ = None
        self.shift_ = 0
        
    def _transform(self, series):
        if not self.use_boxcox:
            return series
            
        y = series.pd_series().values
        # Handle zero or negative values by shifting if necessary
        if np.any(y <= 0):
            self.shift_ = abs(np.min(y)) + 1.0
        else:
            self.shift_ = 0
            
        y_shifted = y + self.shift_
        y_transformed, self.lambda_ = stats.boxcox(y_shifted)
        
        return TimeSeries.from_times_and_values(series.time_index, y_transformed)

    def _inverse_transform(self, series_transformed):
        if not self.use_boxcox:
            return series_transformed
            
        y_trans = series_transformed.pd_series().values
        
        # Inverse BoxCox
        if self.lambda_ == 0:
            y_inv = np.exp(y_trans)
        else:
            # Avoid overflow/complex numbers if y_trans * lambda + 1 < 0
            base = y_trans * self.lambda_ + 1
            # We enforce base > 0 for safety to avoid NaN/Complex
            base = np.maximum(base, 1e-6) 
            y_inv = np.power(base, 1 / self.lambda_)
            
        y_final = y_inv - self.shift_
        
        return TimeSeries.from_times_and_values(series_transformed.time_index, y_final)

    def fit(self, series, future_covariates=None):
        # 1. Apply Box-Cox to target series if requested
        series_to_fit = self._transform(series)
        
        if future_covariates is None:
            self.has_covariates = False
            self.ces_model.fit(series_to_fit)
            return

        self.has_covariates = True
        
        # Convert to arrays for sklearn
        y = series_to_fit.pd_series().values
        X = future_covariates.pd_dataframe().values
        
        # Ensure dimensions match
        if len(X) < len(y):
             raise ValueError("Future covariates must cover the series duration during fit.")
             
        # Use only common index intersection if needed
        common_index = series.time_index.intersection(future_covariates.time_index)
        y_aligned = series_to_fit.pd_series().loc[common_index].values
        X_aligned = future_covariates.pd_dataframe().loc[common_index].values
        
        # Fit Linear Regression
        self.linear_model.fit(X_aligned, y_aligned)
        
        # Get Residuals
        regression_pred = self.linear_model.predict(X_aligned)
        residuals = y_aligned - regression_pred
        
        # Create TimeSeries for residuals
        residuals_ts = TimeSeries.from_times_and_values(common_index, residuals)
        
        # Fit AutoCES on residuals
        self.ces_model.fit(residuals_ts)
        
    def predict(self, n, series, future_covariates=None):
        # Transform history series for context
        if self.use_boxcox:
            y_hist = series.pd_series().values
            y_hist_shifted = y_hist + self.shift_
            if self.lambda_ == 0:
                 y_hist_transformed = np.log(y_hist_shifted)
            else:
                 y_hist_transformed = (np.power(y_hist_shifted, self.lambda_) - 1) / self.lambda_
            
            series_history_transformed = TimeSeries.from_times_and_values(series.time_index, y_hist_transformed)
        else:
            series_history_transformed = series

        if not self.has_covariates:
            pred_trans = self.ces_model.predict(n=n) 
            return self._inverse_transform(pred_trans)
            
        if future_covariates is None:
             raise ValueError("Model was trained with covariates, but none provided for prediction.")
             
        # 1. Predict with Linear Model
        start_time = series.end_time() + series.freq
        
        full_cov_df = future_covariates.pd_dataframe()
        
        try:
            needed_index = pd.date_range(start=start_time, periods=n, freq=series.freq)
            # Try strict matching, but allow for simple containment check
            # if not needed_index.isin(full_cov_df.index).all():
            #    pass
            
            X_future = full_cov_df.loc[needed_index].values
            
        except KeyError:
             raise ValueError("future_covariates do not cover the requested forecast horizon.")
        
        linear_pred_values = self.linear_model.predict(X_future)
        linear_pred_ts = TimeSeries.from_times_and_values(needed_index, linear_pred_values)
        
        # 2. Predict with AutoCES (on residuals)
        # We don't need to recompute historic residuals for predict call as 
        # StatsForecastAutoCES relies on self.fit() state (residuals of training)
        ces_pred_ts = self.ces_model.predict(n=n)
        
        # 3. Sum components (in transformed space)
        final_pred_transformed = linear_pred_ts + ces_pred_ts
        
        # 4. Inverse Transform
        return self._inverse_transform(final_pred_transformed)

    def historical_forecasts(self, series, future_covariates=None, start=0.5, forecast_horizon=1, stride=1, retrain=False, last_points_only=False, verbose=False):
        # 1. Transform series
        if self.use_boxcox:
             # Similar to predict, transform without overwriting lambda if possible?
             # For historical forecasts (in-sample), we ideally use the training lambda.
             # If exact series is passed, result is same.
             y_raw = series.pd_series().values
             y_shifted = y_raw + self.shift_
             if self.lambda_ == 0:
                  y_trans = np.log(y_shifted)
             else:
                  y_trans = (np.power(y_shifted, self.lambda_) - 1) / self.lambda_
             series_transformed = TimeSeries.from_times_and_values(series.time_index, y_trans)
        else:
             series_transformed = series
        
        # If no covariates, we can't use Darts historical_forecasts with retrain=False for AutoCES.
        # We must use proper statsforecast fitted values.
        if not self.has_covariates:
             # Use StatsForecast directly on transformed series
             df = pd.DataFrame({
                 'ds': series_transformed.time_index,
                 'y': series_transformed.values().flatten(),
                 'unique_id': 1.0
             })
             
             model_sf = AutoCES(season_length=self.season_length, model=self.model_code)
             sf = StatsForecast(models=[model_sf], freq=series_transformed.freq_str)
             sf.fit(df)
             
             # Extract fitted values
             # fitted_ is a numpy array of shape (n_series, n_time, n_models)
             # Here (1, T, 1) -> flatten
             fitted_vals = sf.fitted_[0, :, 0] 
             
             # Align with original index (StatsForecast might pad or cut? usually aligned with input df)
             pred_trans = TimeSeries.from_times_and_values(series_transformed.time_index, fitted_vals)
             return self._inverse_transform(pred_trans)

        if future_covariates is None:
             raise ValueError("Model was trained with covariates, but none provided for historical forecasts.")

        # 2. Linear Model Predictions (In-Sample / Expanding)
        # Align
        common_index = series_transformed.time_index.intersection(future_covariates.time_index)
        
        if len(common_index) == 0:
             raise ValueError(f"No intersection between series ({len(series_transformed)}) and future_covariates ({len(future_covariates)}) in historical_forecasts.")
        
        y_aligned = series_transformed.pd_series().loc[common_index].values
        X_aligned = future_covariates.pd_dataframe().loc[common_index].values
        
        # Linear predictions on the whole range
        linear_pred_values = self.linear_model.predict(X_aligned)
        linear_pred_ts = TimeSeries.from_times_and_values(common_index, linear_pred_values)
        
        # Residuals
        residuals = y_aligned - linear_pred_values
        
        # 3. CES Model "Fitted Values" on Residuals
        # Bypass Darts limitation regarding retrain=False by using StatsForecast directly
        
        # Prepare DataFrame for StatsForecast
        # Needs unique_id, ds, y
        df_res = pd.DataFrame({
            'ds': common_index,
            'y': residuals,
            'unique_id': 1.0
        })
        
        # Instantiate local StatsForecast model
        model_sf = AutoCES(season_length=self.season_length, model=self.model_code)
        sf = StatsForecast(models=[model_sf], freq=series.freq_str)
        
        if verbose:
            print("Fitting StatsForecast AutoCES on residuals to get in-sample values...")
            
        sf.fit(df_res)
        
        # We need to call forecast with fitted=True to populate in-sample values
        _ = sf.forecast(df=df_res, h=1, fitted=True)
        
        # Get fitted values
        # forecast_fitted_values() returns a DataFrame with columns: unique_id, ds, y, AutoCES...
        fitted_df = sf.forecast_fitted_values()
        
        # Extract the column corresponding to the model
        # The column name is usually the model name (e.g. 'AutoCES') or alias.
        # Check columns excluding unique_id, ds, y
        model_cols = [c for c in fitted_df.columns if c not in ['unique_id', 'ds', 'y']]
        if len(model_cols) == 0:
             raise ValueError("No fitted values column found in StatsForecast result.")
        
        # Assuming single model
        fitted_col = model_cols[0]
        fitted_residuals = fitted_df[fitted_col].values
        
        ces_in_sample_ts = TimeSeries.from_times_and_values(common_index, fitted_residuals)
        
        # 4. Sum components
        total_forecast_trans = linear_pred_ts + ces_in_sample_ts
        
        return self._inverse_transform(total_forecast_trans)

    def save(self, path):
        import pickle
        with open(path, "wb") as f:
            pickle.dump(self, f)

def train_model(y_train_ts, cov_train_ts, season_length=24, model="Z", random_state=42, use_boxcox=False):
    """Trains the AutoCES model with Covariates and optional Box-Cox Support."""
    model = AutoCESWithCovariates(season_length=season_length, model=model, use_boxcox=use_boxcox)
    model.fit(y_train_ts, future_covariates=cov_train_ts)
    return model

def evaluate_predictions(model, y_history_ts, future_covariates_ts, y_true_ts, history_covariates_ts=None):
    """Generates predictions and calculates metrics."""
    
    full_covariates = future_covariates_ts
    if history_covariates_ts is not None:
        full_covariates = history_covariates_ts.append(future_covariates_ts)

    # Predict
    pred = model.predict(n=len(y_true_ts), series=y_history_ts, future_covariates=full_covariates)
    
    # Calculate metrics
    metrics = {
        "RMSE": float(rmse(y_true_ts, pred)),
        "MAE": float(mae(y_true_ts, pred)),
        "sMAPE": float(smape(y_true_ts, pred)),
    }
    
    return pred, metrics
