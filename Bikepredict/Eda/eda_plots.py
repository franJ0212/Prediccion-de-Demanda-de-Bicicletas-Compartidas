
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
import pandas as pd

def plot_univariate_analysis(df, col='cnt'):
    """Genera gráficos univariados: serie temporal y distribución."""
    fig, axes = plt.subplots(nrows=2, ncols=1, figsize=(14, 8))
    
    # 1. Serie temporal
    df[col].plot(ax=axes[0], color='C0', linewidth=0.8)
    axes[0].set_title(f'Serie temporal: {col} (H)', fontsize=12)
    axes[0].set_ylabel(col)
    axes[0].grid(True, alpha=0.3)
    
    # 2. Histograma / KDE
    sns.histplot(df[col].dropna(), kde=True, ax=axes[1], color='C0')
    axes[1].set_title(f'Distribución: {col}', fontsize=12)
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig

def plot_seasonal_profiles(df, col='cnt'):
    """Genera boxplots por hora del día y día de la semana."""
    fig, axes = plt.subplots(nrows=1, ncols=2, figsize=(16, 6))
    
    # Preparar datos auxiliares si no existen
    temp_df = df.copy()
    if 'hr' not in temp_df.columns:
        temp_df['hr'] = temp_df.index.hour
    if 'weekday' not in temp_df.columns:
        temp_df['weekday'] = temp_df.index.weekday

    # 1. Perfil Horario
    sns.boxplot(data=temp_df, x='hr', y=col, ax=axes[0], palette='viridis')
    axes[0].set_title(f'Perfil Horario (0-23) de {col}', fontsize=12)
    axes[0].set_xlabel('Hora')
    
    # 2. Perfil Semanal
    sns.boxplot(data=temp_df, x='weekday', y=col, ax=axes[1], palette='magma')
    axes[1].set_title(f'Perfil Semanal (0=Mon, 6=Sun) de {col}', fontsize=12)
    axes[1].set_xlabel('Día Semana')
    
    plt.tight_layout()
    return fig

def plot_acf_pacf_diagnostics(df, col='cnt', lags=72):
    """Gráficos de Autocorrelación y Autocorrelación Parcial."""
    fig, axes = plt.subplots(nrows=2, ncols=1, figsize=(14, 8))
    
    series = df[col].dropna()
    
    plot_acf(series, lags=lags, ax=axes[0], title=f'Autocorrelation (ACF) - {col}')
    axes[0].grid(True, alpha=0.3)
    
    plot_pacf(series, lags=lags, ax=axes[1], title=f'Partial Autocorrelation (PACF) - {col}')
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig
