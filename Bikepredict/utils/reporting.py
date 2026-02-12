
def render_ascii_report(eda_results):
    r = eda_results
    header = "="*80 + "\n"
    header += "BIKEPREDICT - EDA PASO 1 (HOURLY)\n"
    header += f"Dataset     : {r.get('dataset_name', 'Bike Sharing')}\n"
    header += f"Target (y)  : {r['target']}\n"
    header += f"Exógenas (X): {', '.join(r['exogs'])}\n"
    
    freq_inf = r['temporal']['freq_inferred']
    header += f"Frecuencia  : Esperada=h  | Inferida={freq_inf}  | Estacionalidades s1=24, s2=168\n"
    
    start_str = r['temporal']['start'].strftime('%Y-%m-%d %H:%M')
    end_str = r['temporal']['end'].strftime('%Y-%m-%d %H:%M')
    header += f"Periodo     : {start_str}  ->  {end_str}   (n={r['temporal']['n']})\n"
    header += "="*80 + "\n\n"
    
    # 1) Auditoria
    s1 = "1) AUDITORIA TEMPORAL\n" + "-"*80 + "\n"
    t = r['temporal']
    s1 += f"Index type          : {r['index_type']}\n"
    s1 += f"Duplicados          : {'SI' if t['has_duplicates'] else 'NO'}\n"
    s1 += f"Gaps                : {'SI' if t['has_gaps'] else 'NO'} (Missing steps: {t['missing_steps']})\n"
    s1 += f"Irregularidad freq  : {'ALTA' if t['freq_inferred'] is None else 'BAJA'}\n"
    s1 += "Notas               : " + ("Se recomienda resamplear" if t['has_gaps'] else "Índice completo") + "\n\n"
    
    # 2) Missingness
    s2 = "2) MISSINGNESS (NaNs)\n" + "-"*80 + "\n"
    s2 += f"{'Variable':<15} {'NaNs':<7} {'%NaN':<7} {'Distribución (inicio/medio/fin)'}\n"
    for col, data in r['missingness'].items():
        s2 += f"{col:<15} {data['missing']:<7} {data['pct']:>5.2f}%   {data['dist']}\n"
    s2 += "\n"

    # 3) Univariado
    s3 = f"3) RESUMEN UNIVARIADO DE y_t = {r['target']}\n" + "-"*80 + "\n"
    u = r['univariate']
    stats = u['stats']
    s3 += f"Media={stats['mean']:.1f}  Mediana={stats['50%']:.1f}  Std={stats['std']:.1f}  IQR={u['iqr']:.1f}\n"
    
    # Safe get for percentiles
    p1 = stats.get('min', 0) # approximation if perc not available
    p5 = stats.get('5%', stats.get('min', 0)) 
    p95 = stats.get('95%', stats.get('max', 0))
    p99 = stats.get('99%', stats.get('max', 0))
    
    s3 += f"Percentiles: p1={p1:.0f}  p5={p5:.0f}  p95={p95:.0f}  p99={p99:.0f}\n"
    s3 += f"Valores imposibles: {'SI' if u['negatives'] > 0 else 'NO'} (negativos={u['negatives']})\n"
    s3 += f"Outliers robustos : {u['outliers_iqr']} observaciones (IQR rule)\n\n"
    
    # 4) Perfil Estacional
    s4 = "4) PERFIL ESTACIONAL (HOURLY)\n" + "-"*80 + "\n"
    s4 += "Perfil por hora (0-23):\n  - (Ver gráficos adjuntos)\n"
    s4 += "Perfil por día de semana:\n  - (Ver gráficos adjuntos)\n\n"
    
    # 5) Dependencia
    s5 = "5) DEPENDENCIA TEMPORAL (ACF/PACF) Y EVIDENCIA DE s\n" + "-"*80 + "\n"
    s5 += "Evidencia s=24  : (Evaluar visualmente en ACF)\n"
    s5 += "Evidencia s=168 : (Evaluar visualmente en ACF)\n\n"
    
    # 6) Estacionariedad
    s6 = "6) ESTACIONARIEDAD (ADF / KPSS)\n" + "-"*80 + "\n"
    stat = r['stationarity']
    for k, v in stat.items():
        s6 += f"{k}:\n"
        adf_p = v['adf'].get('p_value', 1.0)
        kpss_p = v['kpss'].get('p_value', 0.0)
        s6 += f"  ADF  p={adf_p:.2f}  | KPSS p={kpss_p:.2f}\n"
    s6 += "Recomendación: Evaluar diferenciación si ADF > 0.05 o KPSS < 0.05.\n\n"
    
    # 7) Exógenas
    s7 = "7) EXÓGENAS (X_t)\n" + "-"*80 + "\n"
    ex = r['exog_analysis']
    s7 += "Colinealidad (paares > 0.9):\n"
    if ex['high_corr_exog']:
        for pair in ex['high_corr_exog']:
            s7 += f"  Corr({pair[0]}, {pair[1]}) = {pair[2]:.2f}\n"
    else:
        s7 += "  Ninguna detectada.\n"
    s7 += "Correlación con y (top):\n"
    
    corr_series = ex['correlations_y'].sort_values(ascending=False).head(5)
    for idx, val in corr_series.items():
        s7 += f"  {idx}: {val:.2f}\n"
    s7 += "\n"
    
    # 8) Split
    s8 = "8) PLAN DE SPLIT TEMPORAL\n" + "-"*80 + "\n"
    sp = r['split_plan']
    # Handle Timestamps
    import pandas as pd
    def fmt(t):
        if isinstance(t, pd.Timestamp):
            return t.strftime('%Y-%m-%d %H:%M')
        return str(t)
        
    s8 += f"Train : {fmt(sp['train_start'])} -> {fmt(sp['train_end'])}\n"
    s8 += f"Valid : {fmt(sp['valid_start'])} -> {fmt(sp['valid_end'])}\n"
    s8 += f"Test  : {fmt(sp['test_start'])} -> {fmt(sp['test_end'])}\n"
    s8 += "Justificación: 70/20/10 aprox o ciclos completos.\n\n"
    
    # 9) Riesgos
    s9 = "9) RIESGOS Y DECISIONES\n" + "-"*80 + "\n"
    s9 += "- (Completar manualmente basado en hallazgos)\n"
    
    footer = "="*80 + "\n" + "FIN REPORTE EDA PASO 1 (HOURLY)\n" + "="*80 + "\n"
    
    return header + s1 + s2 + s3 + s4 + s5 + s6 + s7 + s8 + s9 + footer
