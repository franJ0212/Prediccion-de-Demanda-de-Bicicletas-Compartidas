
import numpy as np
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from scipy.stats import jarque_bera, shapiro
from statsmodels.tsa.stattools import adfuller

def calculate_health_metrics(y_true_ts, pred_ts):
    """Calculates diagnostic health metrics for the model residuals."""
    y_true_pd = y_true_ts.pd_series()
    pred_pd = pred_ts.pd_series()
    
    resid = (y_true_pd - pred_pd).dropna()
    T = len(resid)
    
    lags = sorted(set([max(5, int(np.log(T))), 24, 48, 168]))
    lags = [l for l in lags if l < T-1]
    
    # Ljung-Box
    lb = acorr_ljungbox(resid, lags=lags, return_df=True)
    lb_pmin = float(lb["lb_pvalue"].min())
    
    # Normality
    jb_stat, jb_p = jarque_bera(resid)
    if T > 5000:
        sample = resid.sample(5000, random_state=42)
        sh_stat, sh_p = shapiro(sample)
    else:
        sh_stat, sh_p = shapiro(resid)
        
    # ARCH
    arch_stat, arch_p, _, _ = het_arch(resid, nlags=min(24, T//5))
    
    # Stationarity
    adf_p = float(adfuller(resid, autolag="AIC")[1])
    
    return {
        "LjungBox_p_min": lb_pmin,
        "JarqueBera_p": float(jb_p),
        "Shapiro_p": float(sh_p),
        "ARCHLM_p": float(arch_p),
        "ADF_resid_p": adf_p,
    }, resid

def generate_ascii_report(metrics_valid, metrics_test, health, horizon, n_valid, n_test):
    """Generates an ASCII report of the model performance and diagnostics."""
    def pass_fail(p, mode):
        if p is None:
            return "NA"
        if mode == "gt":
            return "PASS" if p > 0.05 else "FAIL"
        if mode == "lt":
            return "PASS" if p < 0.05 else "FAIL"
        return "NA"

    checks = [
        ("Ljung-Box (min p)", health["LjungBox_p_min"], "gt", "Independencia de residuos"),
        ("Jarque-Bera", health["JarqueBera_p"], "gt", "Normalidad (advertencia si falla)"),
        ("Shapiro", health["Shapiro_p"], "gt", "Normalidad (muestra si T grande)"),
        ("ARCH-LM", health["ARCHLM_p"], "gt", "Homocedasticidad / ARCH"),
        ("ADF residuos", health["ADF_resid_p"], "lt", "Residuos estacionarios"),
        ("Radio espectral", None, "lt", "Estabilidad dinámica (si accesible)"),
    ]

    lines = []
    lines.append("="*100)
    lines.append("BIKEPREDICT - PASO 3: AutoCES + SALUD (VALID)")
    lines.append(f"HORIZON: {horizon} | Valid n={n_valid} | Test n={n_test}")
    lines.append("-" * 100)
    
    lines.append("METRICAS VALID")
    for k, v in metrics_valid.items():
        lines.append(f"  {k:10s}: {v: .6f}")
    lines.append("")
    
    lines.append("METRICAS TEST")
    for k, v in metrics_test.items():
        lines.append(f"  {k:10s}: {v: .6f}")
    lines.append("")
    
    lines.append("SALUD (VALID RESID)")
    lines.append(f"{'Prueba':25s} | {'p-value':10s} | {'Estado':6s} | Nota")
    lines.append("-" * 100)
    
    for name, pval, mode, note in checks:
        state = pass_fail(pval, mode)
        ptxt = "NA" if pval is None else f"{pval: .4g}"
        lines.append(f"{name:25s} | {ptxt:10s} | {state:6s} | {note}")
    lines.append("=" * 100)
    
    return "\n".join(lines)
