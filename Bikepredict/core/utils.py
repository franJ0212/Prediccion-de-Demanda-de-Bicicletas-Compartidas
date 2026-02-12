import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from typing import Optional

def plot_forecast_vs_actual(
    train: pd.Series,
    test: pd.Series,
    pred: pd.Series,
    pred_ic: Optional[pd.DataFrame] = None,
    model_label: str = "Modelo",
    context_len: int = 50,
    figsize: tuple = (14, 5),
    title: Optional[str] = None,
    show_plot: bool = True
) -> Optional[plt.Figure]:
    """
    Genera un gráfico comparativo entre predicción y valores reales con contexto histórico.

    Parameters
    ----------
    train : pd.Series
        Serie de entrenamiento (usada para mostrar el contexto final).
    test : pd.Series
        Serie de prueba (valores reales).
    pred : pd.Series
        Serie predicción puntual.
    pred_ic : pd.DataFrame, optional
        DataFrame con columnas 'lower' y 'upper' para intervalos de confianza.
    model_label : str, default="Modelo"
        Etiqueta del modelo para la leyenda (ej. "AR(5)").
    context_len : int, default=50
        Número de observaciones finales del train a mostrar.
    figsize : tuple, default=(14, 5)
        Tamaño de la figura.
    title : str, optional
        Título del gráfico. Si None, se genera automáticamente.
    show_plot : bool, default=True
        Si True, llama a plt.show().

    Returns
    -------
    plt.Figure or None
        La figura generada si show_plot=False, sino None.
    """
    # Crear figura
    fig, ax = plt.subplots(figsize=figsize)

    # 1. Plot Contexto (Train)
    contexto = train.iloc[-context_len:] if len(train) > context_len else train
    ax.plot(contexto.index, contexto.values, color='steelblue', label='Train (contexto)')

    # 2. Plot Real (Test)
    ax.plot(test.index, test.values, color='black', linewidth=2, label='Real (test)')

    # 3. Plot Predicción
    # Asegurar alineación de índices si pred no tiene índice o es diferente (asume alineado al test)
    # Si pred es Series con índice, usamos su índice. Si es array, usamos el de test.
    idx_pred = pred.index if isinstance(pred, pd.Series) else test.index
    val_pred = pred.values if isinstance(pred, pd.Series) else pred
    
    ax.plot(idx_pred, val_pred, color='red', linewidth=2,
            linestyle='--', marker='o', markersize=4, label=f'Predicción {model_label}')

    # 4. Intervalos de Confianza
    if pred_ic is not None:
        if 'lower' in pred_ic.columns and 'upper' in pred_ic.columns:
            # Asumimos que pred_ic tiene el mismo índice que pred/test
            idx_ic = pred_ic.index if isinstance(pred_ic, pd.DataFrame) else test.index
            ax.fill_between(idx_ic,
                            pred_ic['lower'].values, pred_ic['upper'].values,
                            color='red', alpha=0.15, label='IC 95%')

    # Línea divisoria
    if len(test) > 0:
        ax.axvline(test.index[0], color='gray', linestyle=':', alpha=0.7)

    # Decoración
    h = len(test)
    titulo_final = title if title else f'Predicción {model_label} vs Real — horizonte {h} pasos'
    
    ax.set_title(titulo_final, fontsize=13)
    ax.set_xlabel('Fecha')
    ax.set_ylabel('Valor')
    ax.legend(loc='best')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()

    if show_plot:
        plt.show()
        return None
    else:
        return fig
