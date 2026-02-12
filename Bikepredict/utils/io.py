
import pandas as pd
import os

def load_dataset(file_path, time_col=None, freq='h'):
    """
    Carga el dataset y asegura la consistencia del índice temporal.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"No se encontró el archivo: {file_path}")

    df = pd.read_csv(file_path)
    
    # Construcción de timestamp horario específico para Bike Sharing (dteday + hr)
    if 'dteday' in df.columns and 'hr' in df.columns:
        # Convertir dteday a datetime
        df['dteday'] = pd.to_datetime(df['dteday'])
        # Sumar horas
        df['datetime'] = df['dteday'] + pd.to_timedelta(df['hr'], unit='h')
        df = df.set_index('datetime').sort_index()
    elif time_col:
        df[time_col] = pd.to_datetime(df[time_col])
        df = df.set_index(time_col).sort_index()
    
    # Asignar frecuencia explícita si es posible
    if freq:
        try:
            df = df.asfreq(freq)
        except Exception:
            pass # Se reportará en auditoría si hay huecos

    return df
