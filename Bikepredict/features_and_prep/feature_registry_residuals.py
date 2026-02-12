
# Configuration for residual features

RESIDUAL_LAGS = [1, 2, 3, 24, 48, 168]

RESIDUAL_ROLLING_Windows = [24, 168]
# For rolling features we use shift(1) to avoid leakage if target was at t. But residuals are at t-1 known at t?
# Residuals y_t - hat_y_t. To predict t+1, we know residual at t.
# So lag_1 is res_t.
# Rolling mean of last 24 residuals (t-23...t) is valid for t+1.

RESIDUAL_EWMA_Spans = [12, 48]
