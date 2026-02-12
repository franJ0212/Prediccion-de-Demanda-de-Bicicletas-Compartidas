
import os
import matplotlib.pyplot as plt
from statsmodels.graphics.tsaplots import plot_acf

def save_plots(y_valid_ts, pred_valid, y_test_ts, pred_test, resid_valid, fig_dir):
    """Generates and saves diagnostic plots."""
    os.makedirs(fig_dir, exist_ok=True)
    
    # Forecast vs Actual - VALID
    plt.figure()
    y_valid_ts.plot(label="y_valid")
    pred_valid.plot(label="pred_valid")
    plt.legend()
    plt.title("Forecast vs Actual - VALID")
    plt.savefig(os.path.join(fig_dir, "forecast_valid.png"), dpi=160, bbox_inches="tight")
    plt.close()

    # Forecast vs Actual - TEST
    plt.figure()
    y_test_ts.plot(label="y_test")
    pred_test.plot(label="pred_test")
    plt.legend()
    plt.title("Forecast vs Actual - TEST")
    plt.savefig(os.path.join(fig_dir, "forecast_test.png"), dpi=160, bbox_inches="tight")
    plt.close()

    # Residuals - VALID
    plt.figure()
    resid_valid.plot()
    plt.title("Residuals (VALID)")
    plt.savefig(os.path.join(fig_dir, "residuals_valid.png"), dpi=160, bbox_inches="tight")
    plt.close()

    # Residual ACF - VALID
    plt.figure()
    plot_acf(resid_valid, lags=min(200, len(resid_valid)-1))
    plt.title("ACF Residuals (VALID)")
    plt.savefig(os.path.join(fig_dir, "residuals_acf_valid.png"), dpi=160, bbox_inches="tight")
    plt.close()
