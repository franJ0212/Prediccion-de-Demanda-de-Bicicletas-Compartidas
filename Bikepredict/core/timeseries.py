# SeriesTiempoJF/core/timeseries.py

import pandas as pd
import numpy as np
import warnings
from typing import Union, Optional, List, Dict, Any, Tuple
from scipy import stats
from functools import cached_property
import matplotlib.pyplot as plt


class TimeSeries:
    """
    Contenedor inteligente para series temporales con preprocesamiento integrado.
    
    Gestiona datos temporales, covariables, transformaciones y cálculo de propiedades
    estadísticas con sistema de caché inteligente.
    
    Attributes
    ----------
    data_original : pd.Series
        Serie original sin modificar, siempre intacta
    serie : pd.Series
        Serie actual (puede haber sido transformada)
    covariables : pd.DataFrame | None
        Covariables alineadas temporalmente
    nombre : str
        Identificador descriptivo
    frecuencia : str | None
        Frecuencia inferida o asignada ('D', 'W', 'M', etc.)
    seasonal_periods : tuple[int, ...] | None
        Periodos estacionales detectados o especificados
    seasonal_period_principal : int | None
        Periodo estacional principal activo
    """
    
    def __init__(
        self,
        data: Union[pd.Series, pd.DataFrame, np.ndarray],
        covariables: Optional[pd.DataFrame] = None,
        nombre: Optional[str] = None,
        freq: Optional[str] = None,
        target_col: Optional[Union[str, int]] = None,
        date_column: Optional[str] = None,
        is_stationary: Optional[bool] = None,
        has_trend: Optional[bool] = None,
        seasonal_periods: Optional[Union[int, List[int], Tuple[int, ...]]] = None,
        ventana_inicial: Optional[int] = None,
        metadata: Optional[Dict[str, Any]] = None,
        print_debug: bool = False
    ):
        """
        Construye objeto TimeSeries y valida datos de entrada.
        
        Parameters
        ----------
        data : pd.Series | pd.DataFrame | np.ndarray
            Datos de la serie temporal
        covariables : pd.DataFrame | None, optional
            Variables exógenas alineadas temporalmente
        nombre : str | None, optional
            Identificador descriptivo de la serie
        freq : str | None, optional
            Frecuencia forzada ('D', 'W', 'M', etc.). Si None, se infiere
        target_col : str | int | None, optional
            Si data es DataFrame, columna a usar como serie objetivo
        date_column : str | None, optional
            Si data es DataFrame sin DatetimeIndex, columna a usar como índice temporal
        is_stationary : bool | None, optional
            Indica si serie es estacionaria (metadata usuario)
        has_trend : bool | None, optional
            Indica si serie tiene tendencia (metadata usuario)
        seasonal_periods : int | list[int] | tuple[int, ...] | None, optional
            Periodo(s) estacional(es). Si es secuencia, primero es el principal
        ventana_inicial : int | None, optional
            Ventana para media/varianza móvil. Si None, se infiere
        metadata : dict | None, optional
            Diccionario libre para contexto adicional (unidades, origen, etc.)
        print_debug : bool, default=False
            Activar mensajes de debug durante construcción
        """
        self._print_debug = print_debug
        self._nombre = nombre or "serie_sin_nombre"
        
        # Metadata de usuario
        self._metadata_usuario = metadata.copy() if metadata else {}
        self._is_stationary_usuario = is_stationary
        self._has_trend_usuario = has_trend
        
        # Validación y normalización de datos
        self._data_original, self._covariables_original = self._validar_y_normalizar(
            data, covariables, target_col, date_column
        )
        
        # Forzar frecuencia si se especificó
        if freq is not None:
            self._forzar_frecuencia(freq)
        
        # Estado mutable (serie actual)
        self._serie = self._data_original.copy()
        self._covariables = (
            self._covariables_original.copy() if self._covariables_original is not None else None
        )
        
        # Historial de transformaciones
        self._transformaciones = []
        
        # Configurar periodos estacionales
        self._configurar_estacionalidad(seasonal_periods)
        
        # Configuración de ventana móvil
        self._ventana_movil = (
            ventana_inicial if ventana_inicial is not None 
            else self._inferir_ventana_inicial()
        )
        
        # Caché de propiedades calculadas
        self._cache_propiedades = {}
        
        # Diagnóstico de NaNs al cargar
        self._diagnostico_nans_inicial()
        
        # Validar coherencia de metadata de usuario
        self._validar_coherencia_metadata()
        
        if self._print_debug:
            print(f"[DEBUG] TimeSeries '{self._nombre}' construido exitosamente")
            print(f"[DEBUG] Longitud: {len(self._serie)}, Frecuencia: {self.frecuencia}")
            print(f"[DEBUG] Periodo estacional principal: {self.seasonal_period_principal}")
    
    
    def _validar_y_normalizar(
        self,
        data: Union[pd.Series, pd.DataFrame, np.ndarray],
        covariables: Optional[pd.DataFrame],
        target_col: Optional[Union[str, int]],
        date_column: Optional[str]
    ) -> Tuple[pd.Series, Optional[pd.DataFrame]]:
        """
        Valida y normaliza datos de entrada a formatos internos estándar.
        
        Parameters
        ----------
        data : pd.Series | pd.DataFrame | np.ndarray
        covariables : pd.DataFrame | None
        target_col : str | int | None
        date_column : str | None
        
        Returns
        -------
        tuple[pd.Series, pd.DataFrame | None]
            Serie normalizada y covariables validadas
        
        Raises
        ------
        TypeError
            Si data no es de tipo soportado
        ValueError
            Si data está vacío o covariables no alineadas
        """
        # Normalizar data a pd.Series
        if isinstance(data, pd.Series):
            serie = data.copy()
            
        elif isinstance(data, pd.DataFrame):
            if data.shape[1] == 0:
                raise ValueError("DataFrame vacío proporcionado")
            
            # Procesar date_column si se especificó
            if date_column is not None:
                if date_column not in data.columns:
                    raise ValueError(f"date_column '{date_column}' no encontrada en DataFrame")
                
                data = data.set_index(date_column)
                if self._print_debug:
                    print(f"[DEBUG] Columna '{date_column}' establecida como índice temporal")
            
            # Seleccionar columna objetivo
            if target_col is not None:
                if isinstance(target_col, str):
                    if target_col not in data.columns:
                        raise ValueError(f"target_col '{target_col}' no encontrada")
                    serie = data[target_col].copy()
                elif isinstance(target_col, int):
                    if target_col >= data.shape[1]:
                        raise ValueError(f"target_col índice {target_col} fuera de rango")
                    serie = data.iloc[:, target_col].copy()
                else:
                    raise TypeError("target_col debe ser str o int")
                
                if self._print_debug:
                    print(f"[DEBUG] Columna objetivo especificada: '{serie.name}'")
            else:
                # Default: primera columna
                serie = data.iloc[:, 0].copy()
                if self._print_debug:
                    print(f"[DEBUG] Usando primera columna como serie: '{serie.name}'")
            
            # Columnas restantes como covariables si no se pasó covariables
            if covariables is None:
                cols_restantes = [col for col in data.columns if col != serie.name]
                if cols_restantes:
                    covariables = data[cols_restantes].copy()
                    if self._print_debug:
                        print(f"[DEBUG] {len(cols_restantes)} columnas como covariables")
        
        elif isinstance(data, np.ndarray):
            if data.size == 0:
                raise ValueError("Array vacío proporcionado")
            
            if data.ndim > 1:
                if data.shape[1] == 0:
                    raise ValueError("Array vacío proporcionado")
                
                col_objetivo = target_col if isinstance(target_col, int) else 0
                serie = pd.Series(data[:, col_objetivo])
                
                # Resto de columnas como covariables
                if data.shape[1] > 1 and covariables is None:
                    cols_cov = [i for i in range(data.shape[1]) if i != col_objetivo]
                    if cols_cov:
                        covariables = pd.DataFrame(data[:, cols_cov])
            else:
                serie = pd.Series(data)
            
            if self._print_debug:
                print("[DEBUG] ndarray convertido a pd.Series sin índice temporal")
        
        else:
            raise TypeError(
                f"Tipo de dato no soportado: {type(data)}. "
                "Use pd.Series, pd.DataFrame o np.ndarray"
            )
        
        # Validar que serie no esté vacía
        if len(serie) == 0:
            raise ValueError("Serie vacía después de normalización")
        
        # Validar covariables si existen
        covs_validadas = None
        if covariables is not None:
            if not isinstance(covariables, pd.DataFrame):
                raise TypeError("covariables debe ser pd.DataFrame o None")
            
            if len(covariables) != len(serie):
                raise ValueError(
                    f"Longitud de covariables ({len(covariables)}) "
                    f"no coincide con serie ({len(serie)})"
                )
            
            # Alinear índice si la serie tiene DatetimeIndex
            if isinstance(serie.index, pd.DatetimeIndex):
                covariables.index = serie.index
            
            covs_validadas = covariables.copy()
        
        # Advertencia si no hay índice temporal
        if not isinstance(serie.index, pd.DatetimeIndex):
            warnings.warn(
                "Serie sin DatetimeIndex detectada. Usando índice entero genérico. "
                "Algunas funcionalidades de diagnóstico estacional pueden no estar disponibles.",
                UserWarning
            )
        
        return serie, covs_validadas
    
    
    def _forzar_frecuencia(self, freq: str):
        """
        Fuerza frecuencia en el índice de la serie.
        
        Parameters
        ----------
        freq : str
            Frecuencia a asignar
        
        Raises
        ------
        ValueError
            Si serie no tiene DatetimeIndex
        """
        if not isinstance(self._data_original.index, pd.DatetimeIndex):
            raise ValueError(
                "No se puede forzar frecuencia en serie sin DatetimeIndex. "
                "Use date_column para convertir primero."
            )
        
        # Mapeo de frecuencias legacy a nuevas (pandas >= 2.2)
        freq_map = {
            'M': 'ME',   # Mensual fin de mes
            'Q': 'QE',   # Trimestral fin de trimestre  
            'Y': 'YE',   # Anual fin de año
            'A': 'YE',   # Alias anual
        }

        freq_normalizada = freq_map.get(freq, freq)

        if freq != freq_normalizada and self._print_debug:
            print(f"[DEBUG] Frecuencia '{freq}' convertida a '{freq_normalizada}'")

        try:
            self._data_original.index.freq = freq_normalizada
            if self._print_debug:
                print(f"[DEBUG] Frecuencia forzada a: {freq}")
        except Exception as e:
            warnings.warn(
                f"No se pudo forzar frecuencia '{freq}': {e}. "
                "Se mantendrá frecuencia inferida.",
                UserWarning
            )
    
    
    def _configurar_estacionalidad(self, seasonal_periods: Optional[Union[int, List[int], Tuple[int, ...]]]):
        """
        Configura periodos estacionales de la serie.
        
        Parameters
        ----------
        seasonal_periods : int | list[int] | tuple[int, ...] | None
            Periodo(s) estacional(es). Si es secuencia, primero es principal
        """
        if seasonal_periods is None:
            self._seasonal_periods = None
            self._seasonal_period_principal = None
        elif isinstance(seasonal_periods, int):
            if seasonal_periods <= 0:
                raise ValueError("seasonal_period debe ser > 0")
            self._seasonal_periods = (seasonal_periods,)
            self._seasonal_period_principal = seasonal_periods
        elif isinstance(seasonal_periods, (list, tuple)):
            if not seasonal_periods:
                raise ValueError("seasonal_periods no puede estar vacío")
            if not all(isinstance(p, int) and p > 0 for p in seasonal_periods):
                raise ValueError("Todos los periodos deben ser enteros > 0")
            
            self._seasonal_periods = tuple(seasonal_periods)
            self._seasonal_period_principal = seasonal_periods[0]
            
            if self._print_debug:
                print(f"[DEBUG] Periodos estacionales: {self._seasonal_periods}")
                print(f"[DEBUG] Principal: {self._seasonal_period_principal}")
        else:
            raise TypeError("seasonal_periods debe ser int, list o tuple")
    
    
    def _inferir_ventana_inicial(self) -> int:
        """
        Infiere ventana móvil inicial según frecuencia detectada.
        
        Returns
        -------
        int
            Tamaño de ventana sugerido
        """
        if isinstance(self._serie.index, pd.DatetimeIndex):
            freq = pd.infer_freq(self._serie.index)
            
            # Mapeo frecuencia -> ventana típica (nomenclatura moderna pandas)
            freq_map = {
                'D': 7,       # semanal
                'W': 4,       # mensual
                'ME': 3,      # trimestral (month end)
                'MS': 3,      # trimestral (month start)
                'QE': 4,      # anual (quarter end)
                'QS': 4,      # anual (quarter start)
                'YE': 4,      # cuatrianual (year end)
                'YS': 4,      # cuatrianual (year start)
                'h': 24,      # diario (hour)
                'min': 60,    # horario (minute)
                # Compatibilidad con nomenclatura antigua
                'M': 3,
                'Q': 4,
                'Y': 4,
                'H': 24,
                'T': 60,
            }
            
            if freq:
                # Buscar por prefijo exacto o primeros caracteres
                for key in freq_map:
                    if freq.startswith(key):
                        return freq_map[key]
        
        # Default: raíz cuadrada de longitud (heurística común)
        return max(3, int(np.sqrt(len(self._serie))))
    
    
    def _diagnostico_nans_inicial(self):
        """
        Diagnostica presencia, densidad y ubicación de valores faltantes.
        Ejecutado automáticamente al cargar datos.
        """
        if not self.tiene_nans:
            if self._print_debug:
                print("[DEBUG] No se detectaron valores faltantes")
            return
        
        n_nans = self._serie.isna().sum()
        densidad = (n_nans / len(self._serie)) * 100
        
        # Ubicación: inicio, medio, fin
        tercio = len(self._serie) // 3
        nans_inicio = self._serie.iloc[:tercio].isna().sum()
        nans_medio = self._serie.iloc[tercio:2*tercio].isna().sum()
        nans_fin = self._serie.iloc[2*tercio:].isna().sum()
        
        warnings.warn(
            f"\n{'='*60}\n"
            f"VALORES FALTANTES DETECTADOS EN '{self._nombre}'\n"
            f"{'='*60}\n"
            f"Total NaNs: {n_nans} ({densidad:.2f}% de la serie)\n"
            f"Distribución:\n"
            f"  - Primer tercio: {nans_inicio} ({nans_inicio/tercio*100:.1f}%)\n"
            f"  - Tercio medio:  {nans_medio} ({nans_medio/tercio*100:.1f}%)\n"
            f"  - Último tercio: {nans_fin} ({nans_fin/tercio*100:.1f}%)\n"
            f"\nNOTA: Métodos de imputación pendientes de implementación.\n"
            f"      Por ahora, elimine/impute manualmente antes de modelar.\n"
            f"{'='*60}",
            UserWarning
        )
    
    
    def _validar_coherencia_metadata(self):
        """
        Valida coherencia entre metadata de usuario y características detectadas.
        
        Emite warnings si hay conflictos lógicos (ej: is_stationary=True pero tendencia fuerte).
        """
        # Solo validar si el usuario especificó metadata
        if self._is_stationary_usuario is None and self._has_trend_usuario is None:
            return
        
        # Detectar tendencia simple: regresión lineal sobre índice
        tendencia_detectada = self._detectar_tendencia_simple()
        
        # Conflicto 1: is_stationary=True pero has_trend=True
        if self._is_stationary_usuario is True and self._has_trend_usuario is True:
            warnings.warn(
                f"\n{'='*60}\n"
                f"CONFLICTO LÓGICO EN METADATA - Serie '{self._nombre}'\n"
                f"{'='*60}\n"
                f"Usuario especificó: is_stationary=True y has_trend=True\n"
                f"\nEstas propiedades son lógicamente incompatibles:\n"
                f"  - Estacionaria implica media/varianza constantes\n"
                f"  - Tendencia implica media no constante\n"
                f"\nRecomendación: Revise sus parámetros de entrada.\n"
                f"{'='*60}",
                UserWarning
            )
        
        # Conflicto 2: is_stationary=True pero detector encuentra tendencia significativa
        if self._is_stationary_usuario is True and tendencia_detectada:
            warnings.warn(
                f"\n{'='*60}\n"
                f"CONFLICTO DETECTADO - Serie '{self._nombre}'\n"
                f"{'='*60}\n"
                f"Usuario marcó: is_stationary=True\n"
                f"Detector encontró: Tendencia significativa (p < 0.05)\n"
                f"\nHmph, Maestro, tus parámetros entran en conflicto lógico.\n"
                f"La serie muestra una pendiente estadísticamente significativa,\n"
                f"lo cual contradice la estacionariedad declarada.\n"
                f"\nAcciones sugeridas:\n"
                f"  - Revisar parámetro is_stationary\n"
                f"  - Aplicar diferenciación antes de modelar\n"
                f"  - Permitir que la librería detecte automáticamente\n"
                f"{'='*60}",
                UserWarning
            )
        
        # Conflicto 3: has_trend=False pero detector encuentra tendencia
        if self._has_trend_usuario is False and tendencia_detectada:
            warnings.warn(
                f"\n{'='*60}\n"
                f"CONFLICTO DETECTADO - Serie '{self._nombre}'\n"
                f"{'='*60}\n"
                f"Usuario marcó: has_trend=False\n"
                f"Detector encontró: Tendencia significativa (p < 0.05)\n"
                f"\nLa regresión lineal muestra una pendiente no nula.\n"
                f"Recomendación: Permitir detección automática o revisar datos.\n"
                f"{'='*60}",
                UserWarning
            )
    
    
    def _detectar_tendencia_simple(self) -> bool:
        """
        Detecta tendencia mediante regresión lineal simple.
        
        Returns
        -------
        bool
            True si pendiente es significativamente diferente de cero (p < 0.05)
        """
        from scipy.stats import linregress
        
        # Usar solo valores no-NaN
        serie_limpia = self._serie.dropna()
        if len(serie_limpia) < 10:
            return False  # Muy pocos datos para detectar tendencia
        
        x = np.arange(len(serie_limpia))
        y = serie_limpia.values
        
        try:
            slope, intercept, r_value, p_value, std_err = linregress(x, y)
            
            if self._print_debug:
                print(f"[DEBUG] Detección de tendencia:")
                print(f"[DEBUG]   Pendiente: {slope:.6f}")
                print(f"[DEBUG]   p-value: {p_value:.6f}")
            
            # Tendencia significativa si p < 0.05
            return p_value < 0.05
            
        except Exception as e:
            if self._print_debug:
                print(f"[DEBUG] Error detectando tendencia: {e}")
            return False
    
    
    def _invalidar_cache(self):
        """Limpia caché de propiedades calculadas tras transformaciones."""
        self._cache_propiedades.clear()
        
        if self._print_debug:
            print("[DEBUG] Caché de propiedades invalidado")
    
    
    # =====================================================================
    # PROPIEDADES CORE
    # =====================================================================
    
    @property
    def data_original(self) -> pd.Series:
        """Serie original sin modificar, siempre intacta."""
        return self._data_original.copy()
    
    @property
    def serie(self) -> pd.Series:
        """Serie actual (puede haber sido transformada)."""
        return self._serie.copy()
    
    @property
    def covariables(self) -> Optional[pd.DataFrame]:
        """Covariables alineadas a la serie actual."""
        return self._covariables.copy() if self._covariables is not None else None
    
    @property
    def nombre(self) -> str:
        """Identificador de la serie."""
        return self._nombre
    
    @property
    def frecuencia(self) -> Optional[str]:
        """Frecuencia inferida o asignada ('D', 'W', 'M', etc.)."""
        if isinstance(self._serie.index, pd.DatetimeIndex):
            freq = pd.infer_freq(self._serie.index)
            return freq if freq else "irregular"
        return None
    
    @property
    def tiene_nans(self) -> bool:
        """Indica si hay valores faltantes en serie actual."""
        return self._serie.isna().any()
    
    @property
    def longitud(self) -> int:
        """Largo de la serie actual."""
        return len(self._serie)
    
    @property
    def seasonal_periods(self) -> Optional[Tuple[int, ...]]:
        """Periodos estacionales (todos)."""
        return self._seasonal_periods
    
    @property
    def seasonal_period_principal(self) -> Optional[int]:
        """Periodo estacional principal activo."""
        return self._seasonal_period_principal
    
    @seasonal_period_principal.setter
    def seasonal_period_principal(self, valor: int):
        """
        Cambia periodo estacional principal.
        
        Parameters
        ----------
        valor : int
            Nuevo periodo principal (debe estar en seasonal_periods)
        
        Raises
        ------
        ValueError
            Si valor no está en seasonal_periods
        """
        if self._seasonal_periods is None:
            raise ValueError("No hay periodos estacionales definidos")
        
        if valor not in self._seasonal_periods:
            raise ValueError(
                f"Periodo {valor} no está en seasonal_periods: {self._seasonal_periods}"
            )
        
        self._seasonal_period_principal = valor
        
        if self._print_debug:
            print(f"[DEBUG] Periodo estacional principal cambiado a: {valor}")
    
    @property
    def metadata(self) -> Dict[str, Any]:
        """Metadata adicional de usuario."""
        return self._metadata_usuario.copy()
    
    @property
    def is_stationary_usuario(self) -> Optional[bool]:
        """Indicador de estacionariedad especificado por usuario."""
        return self._is_stationary_usuario
    
    @property
    def has_trend_usuario(self) -> Optional[bool]:
        """Indicador de tendencia especificado por usuario."""
        return self._has_trend_usuario
    
    
    # =====================================================================
    # PROPIEDADES ESTADÍSTICAS (cached)
    # =====================================================================
    
    @property
    def media_movil(self) -> pd.Series:
        """
        Media móvil de la serie con ventana configurable.
        
        Returns
        -------
        pd.Series
            Media móvil centrada
        """
        if 'media_movil' not in self._cache_propiedades:
            self._cache_propiedades['media_movil'] = (
                self._serie.rolling(window=self._ventana_movil, center=True).mean()
            )
            
            if self._print_debug:
                print(f"[DEBUG] Media móvil calculada (ventana={self._ventana_movil})")
        
        return self._cache_propiedades['media_movil'].copy()
    
    @property
    def varianza_movil(self) -> pd.Series:
        """
        Varianza móvil de la serie con ventana configurable.
        
        Returns
        -------
        pd.Series
            Varianza móvil centrada
        """
        if 'varianza_movil' not in self._cache_propiedades:
            self._cache_propiedades['varianza_movil'] = (
                self._serie.rolling(window=self._ventana_movil, center=True).var()
            )
            
            if self._print_debug:
                print(f"[DEBUG] Varianza móvil calculada (ventana={self._ventana_movil})")
        
        return self._cache_propiedades['varianza_movil'].copy()
    
    @property
    def ventana_movil(self) -> int:
        """Tamaño de ventana para estadísticos móviles."""
        return self._ventana_movil
    
    @ventana_movil.setter
    def ventana_movil(self, valor: int):
        """
        Asigna nueva ventana móvil e invalida caché.
        
        Parameters
        ----------
        valor : int
            Nueva ventana (debe ser >= 2)
        
        Raises
        ------
        ValueError
            Si ventana < 2
        """
        if valor < 2:
            raise ValueError("Ventana móvil debe ser >= 2")
        
        if valor != self._ventana_movil:
            self._ventana_movil = valor
            
            # Invalidar solo propiedades móviles
            self._cache_propiedades.pop('media_movil', None)
            self._cache_propiedades.pop('varianza_movil', None)
            
            if self._print_debug:
                print(f"[DEBUG] Ventana móvil actualizada a {valor}")
    
    
    # =====================================================================
    # TRANSFORMACIONES TEMPORALES (retornan nuevo TimeSeries)
    # =====================================================================
    
    def agrupar_por(
        self,
        frecuencia: str,
        method: str = 'mean',
        covariables_method: Optional[dict] = None
    ) -> 'TimeSeries':
        """
        Agrupa serie a nueva frecuencia temporal (resampleo).
        
        Retorna un NUEVO objeto TimeSeries sin mutar el original.
        
        Parameters
        ----------
        frecuencia : str
            Frecuencia objetivo ('D', 'W', 'M', 'Q', 'Y', etc.)
        method : str, default='mean'
            Método de agregación: 'sum', 'mean', 'last', 'first', 'max', 'min'
        covariables_method : dict | None, optional
            Diccionario {nombre_col: method} para sobrescribir agregación
            por columna en covariables
        
        Returns
        -------
        TimeSeries
            Nueva instancia con serie y covariables re-muestreadas
        
        Raises
        ------
        ValueError
            Si serie no tiene DatetimeIndex
        
        Examples
        --------
        >>> ts_semanal = ts.agrupar_por('W', method='sum')
        >>> ts_mensual = ts.agrupar_por('M', method='mean',
        ...                              covariables_method={'volumen': 'sum'})
        """
        if not isinstance(self._serie.index, pd.DatetimeIndex):
            raise ValueError(
                "agrupar_por() requiere DatetimeIndex. "
                "Serie actual tiene índice genérico."
            )
        
        # Mapeo de métodos válidos
        metodos_validos = {'sum', 'mean', 'last', 'first', 'max', 'min'}
        if method not in metodos_validos:
            raise ValueError(f"method '{method}' no válido. Use uno de {metodos_validos}")
        
        # Resamplear serie principal
        resampler = self._serie.resample(frecuencia)
        serie_agrupada = getattr(resampler, method)()
        
        if self._print_debug:
            print(f"[DEBUG] Serie agrupada de {len(self._serie)} a {len(serie_agrupada)} obs")
            print(f"[DEBUG] Método: {method}, Frecuencia: {frecuencia}")
        
        # Resamplear covariables si existen
        covs_agrupadas = None
        if self._covariables is not None:
            covs_agrupadas = pd.DataFrame(index=serie_agrupada.index)
            
            for col in self._covariables.columns:
                # Usar method específico si se proveyó, sino usar el general
                col_method = (
                    covariables_method.get(col, method)
                    if covariables_method else method
                )
                
                resampler_cov = self._covariables[col].resample(frecuencia)
                covs_agrupadas[col] = getattr(resampler_cov, col_method)()
            
            if self._print_debug:
                print(f"[DEBUG] {len(self._covariables.columns)} covariables agrupadas")
        
        # Crear nuevo TimeSeries
        nuevo_ts = TimeSeries(
            data=serie_agrupada,
            covariables=covs_agrupadas,
            nombre=f"{self._nombre}_agrupado_{frecuencia}",
            freq=frecuencia,
            seasonal_periods=self._seasonal_periods,
            metadata=self._metadata_usuario,
            print_debug=self._print_debug
        )
        
        return nuevo_ts
    
    
    # =====================================================================
    # TRANSFORMACIONES DE VALOR (mutan self.serie)
    # =====================================================================
    
    def transformar_boxcox(
        self,
        lambda_valor: Optional[float] = None,
        apply_to_covs: Union[bool, List[str]] = False
    ):
        """
        Aplica transformación Box-Cox a la serie.
        
        Modifica self.serie in-place. Requiere valores estrictamente positivos.
        
        Parameters
        ----------
        lambda_valor : float | None, optional
            Parámetro lambda de Box-Cox. Si None, se estima automáticamente
        apply_to_covs : bool | list[str], default=False
            - False: no aplicar a covariables
            - True: aplicar a todas las covariables numéricas continuas
            - list[str]: aplicar solo a covariables especificadas
        
        Raises
        ------
        ValueError
            Si serie contiene valores <= 0
        
        Notes
        -----
        Almacena lambda usado en historial para poder invertir transformación.
        """
        # Validar positividad
        if (self._serie <= 0).any():
            raise ValueError(
                "Box-Cox requiere valores estrictamente positivos. "
                f"Serie contiene {(self._serie <= 0).sum()} valores <= 0"
            )
        
        # Estimar lambda si no se proveyó
        if lambda_valor is None:
            _, lambda_estimado = stats.boxcox(self._serie.dropna())
            lambda_valor = lambda_estimado
            
            if self._print_debug:
                print(f"[DEBUG] Lambda estimado automáticamente: {lambda_valor:.4f}")
        
        # Aplicar transformación
        self._serie = pd.Series(
            stats.boxcox(self._serie, lmbda=lambda_valor),
            index=self._serie.index
        )
        
        # Procesar covariables si se solicitó
        covs_transformadas = []
        if self._covariables is not None and apply_to_covs:
            covs_transformadas = self._aplicar_transformacion_covs(
                apply_to_covs,
                lambda col: self._boxcox_columna(col, lambda_valor)
            )
        
        # Registrar transformación
        self._transformaciones.append({
            "tipo": "boxcox",
            "lambda": lambda_valor,
            "covariables_afectadas": covs_transformadas
        })
        
        self._invalidar_cache()
        
        if self._print_debug:
            print(f"[DEBUG] Box-Cox aplicado (lambda={lambda_valor:.4f})")
    
    
    def _boxcox_columna(self, columna: pd.Series, lambda_valor: float) -> pd.Series:
        """Aplica Box-Cox a una columna individual de covariables."""
        if (columna <= 0).any():
            warnings.warn(
                f"Columna '{columna.name}' contiene valores <= 0. Saltando Box-Cox.",
                UserWarning
            )
            return columna
        
        return pd.Series(
            stats.boxcox(columna, lmbda=lambda_valor),
            index=columna.index,
            name=columna.name
        )
    
    
    def invertir_boxcox(self, valores_transformados: Union[pd.Series, np.ndarray]) -> pd.Series:
        """
        Invierte transformación Box-Cox usando lambda almacenado.
        
        Parameters
        ----------
        valores_transformados : pd.Series | np.ndarray
            Valores en escala transformada
        
        Returns
        -------
        pd.Series
            Valores en escala original
        
        Raises
        ------
        RuntimeError
            Si no se ha aplicado Box-Cox previamente
        """
        # Buscar último Box-Cox en historial
        lambda_usado = None
        for trans in reversed(self._transformaciones):
            if trans["tipo"] == "boxcox":
                lambda_usado = trans["lambda"]
                break
        
        if lambda_usado is None:
            raise RuntimeError(
                "No se encontró transformación Box-Cox previa. "
                "Aplique transformar_boxcox() antes de invertir."
            )
        
        # Invertir
        valores_inv = stats.inv_boxcox(valores_transformados, lambda_usado)
        
        if isinstance(valores_transformados, pd.Series):
            return pd.Series(valores_inv, index=valores_transformados.index)
        else:
            return pd.Series(valores_inv)
    
    
    def transformar_log(self, apply_to_covs: Union[bool, List[str]] = False):
        """
        Aplica transformación logarítmica (ln) a la serie.
        
        Modifica self.serie in-place. Requiere valores estrictamente positivos.
        Caso especial de Box-Cox con lambda=0.
        
        Parameters
        ----------
        apply_to_covs : bool | list[str], default=False
            - False: no aplicar a covariables
            - True: aplicar a todas las covariables numéricas continuas
            - list[str]: aplicar solo a covariables especificadas
        
        Raises
        ------
        ValueError
            Si serie contiene valores <= 0
        """
        if (self._serie <= 0).any():
            raise ValueError(
                "Transformación log requiere valores estrictamente positivos. "
                f"Serie contiene {(self._serie <= 0).sum()} valores <= 0"
            )
        
        self._serie = np.log(self._serie)
        
        # Procesar covariables
        covs_transformadas = []
        if self._covariables is not None and apply_to_covs:
            covs_transformadas = self._aplicar_transformacion_covs(
                apply_to_covs,
                lambda col: self._log_columna(col)
            )
        
        self._transformaciones.append({
            "tipo": "log",
            "covariables_afectadas": covs_transformadas
        })
        
        self._invalidar_cache()
        
        if self._print_debug:
            print("[DEBUG] Transformación log aplicada")
    
    
    def _log_columna(self, columna: pd.Series) -> pd.Series:
        """Aplica log a una columna individual de covariables."""
        if (columna <= 0).any():
            warnings.warn(
                f"Columna '{columna.name}' contiene valores <= 0. Saltando log.",
                UserWarning
            )
            return columna
        
        return np.log(columna)
    
    
    def invertir_log(self, valores_transformados: Union[pd.Series, np.ndarray]) -> pd.Series:
        """
        Invierte transformación logarítmica.
        
        Parameters
        ----------
        valores_transformados : pd.Series | np.ndarray
            Valores en escala log
        
        Returns
        -------
        pd.Series
            Valores en escala original (exp)
        """
        valores_inv = np.exp(valores_transformados)
        
        if isinstance(valores_transformados, pd.Series):
            return pd.Series(valores_inv, index=valores_transformados.index)
        else:
            return pd.Series(valores_inv)
    
    
    def diferenciar(self, orden: int = 1, apply_to_covs: Union[bool, List[str]] = False):
        """
        Aplica diferenciación de orden especificado.
        
        Modifica self.serie in-place. Reduce longitud en `orden` observaciones.
        
        Parameters
        ----------
        orden : int, default=1
            Orden de diferenciación (d en ARIMA)
        apply_to_covs : bool | list[str], default=False
            - False: no aplicar a covariables
            - True: aplicar a todas las covariables numéricas continuas
            - list[str]: aplicar solo a covariables especificadas
        
        Raises
        ------
        ValueError
            Si orden < 1 o si longitud resultante sería < 2
        """
        if orden < 1:
            raise ValueError("Orden de diferenciación debe ser >= 1")
        
        if len(self._serie) - orden < 2:
            raise ValueError(
                f"Longitud resultante ({len(self._serie) - orden}) sería < 2. "
                "No se puede diferenciar."
            )
        
        self._serie = self._serie.diff(periods=orden).dropna()
        
        # Procesar covariables
        covs_transformadas = []
        if self._covariables is not None:
            if apply_to_covs:
                covs_transformadas = self._aplicar_transformacion_covs(
                    apply_to_covs,
                    lambda col: col.diff(periods=orden).dropna()
                )
            
            # Alinear índice aunque no se transformen
            self._covariables = self._covariables.loc[self._serie.index]
        
        self._transformaciones.append({
            "tipo": "diferenciacion",
            "orden": orden,
            "covariables_afectadas": covs_transformadas
        })
        
        self._invalidar_cache()
        
        if self._print_debug:
            print(f"[DEBUG] Diferenciación de orden {orden} aplicada")
            print(f"[DEBUG] Nueva longitud: {len(self._serie)}")
    
    
    def _aplicar_transformacion_covs(
        self,
        apply_to_covs: Union[bool, List[str]],
        transformacion_func
    ) -> List[str]:
        """
        Aplica función de transformación a covariables según especificación.
        
        Valida que solo se transformen columnas numéricas continuas.
        
        Parameters
        ----------
        apply_to_covs : bool | list[str]
        transformacion_func : callable
            Función que toma pd.Series y retorna pd.Series transformado
        
        Returns
        -------
        list[str]
            Nombres de columnas efectivamente transformadas
        """
        if self._covariables is None:
            return []
        
        transformadas = []
        
        # Determinar columnas objetivo
        if isinstance(apply_to_covs, bool):
            if not apply_to_covs:
                return []
            # True: todas las numéricas continuas
            cols_objetivo = self._identificar_numericas_continuas()
        elif isinstance(apply_to_covs, list):
            # Validar que existan
            cols_no_encontradas = set(apply_to_covs) - set(self._covariables.columns)
            if cols_no_encontradas:
                raise ValueError(
                    f"Covariables no encontradas: {cols_no_encontradas}"
                )
            # Validar que sean numéricas continuas
            cols_objetivo = [
                col for col in apply_to_covs
                if col in self._identificar_numericas_continuas()
            ]
            
            cols_rechazadas = set(apply_to_covs) - set(cols_objetivo)
            if cols_rechazadas:
                warnings.warn(
                    f"Columnas no numéricas continuas ignoradas: {cols_rechazadas}",
                    UserWarning
                )
        else:
            raise TypeError(
                "apply_to_covs debe ser bool o list[str]"
            )
        
        # Aplicar transformación
        for col in cols_objetivo:
            try:
                self._covariables[col] = transformacion_func(self._covariables[col])
                transformadas.append(col)
                
                if self._print_debug:
                    print(f"[DEBUG] Transformación aplicada a covariable '{col}'")
            except Exception as e:
                warnings.warn(
                    f"Error transformando '{col}': {e}. Columna sin modificar.",
                    UserWarning
                )
        
        return transformadas
    
    
    def _identificar_numericas_continuas(self) -> List[str]:
        """
        Identifica columnas de covariables que son numéricas continuas.
        
        Criterio: dtype float o int con cardinalidad > 10 valores únicos.
        
        Returns
        -------
        list[str]
            Nombres de columnas continuas
        """
        if self._covariables is None:
            return []
        
        continuas = []
        for col in self._covariables.columns:
            dtype = self._covariables[col].dtype
            
            # Debe ser numérico
            if not pd.api.types.is_numeric_dtype(dtype):
                continue
            
            # Si es float, asumimos continua
            if pd.api.types.is_float_dtype(dtype):
                continuas.append(col)
                continue
            
            # Si es int, verificar cardinalidad
            if pd.api.types.is_integer_dtype(dtype):
                n_unicos = self._covariables[col].nunique()
                if n_unicos > 10:  # Heurística: >10 valores únicos → continua
                    continuas.append(col)
        
        return continuas
    
    
    def resetear(self):
        """
        Revierte serie a data_original, limpia historial y caché.
        
        Covariables también se resetean a su estado original.
        """
        self._serie = self._data_original.copy()
        self._covariables = (
            self._covariables_original.copy()
            if self._covariables_original is not None
            else None
        )
        self._transformaciones.clear()
        self._invalidar_cache()
        
        if self._print_debug:
            print("[DEBUG] Serie reseteada a estado original")
    
    
    # =====================================================================
    # VISUALIZACIÓN
    # =====================================================================
    
    def plot(
        self,
        figsize: Tuple[float, float] = (12, 5),
        title: Optional[str] = None,
        xlabel: Optional[str] = None,
        ylabel: Optional[str] = None,
        mostrar_media_movil: bool = False,
        mostrar_tendencia: bool = False,
        ax: Optional[plt.Axes] = None
    ) -> plt.Figure:
        """
        Grafica la serie temporal de manera minimalista con paleta viridis.
        
        Parameters
        ----------
        figsize : tuple[float, float], default=(12, 5)
            Tamaño de la figura
        title : str | None, optional
            Título del gráfico. Si None, usa self.nombre
        xlabel : str | None, optional
            Etiqueta eje X. Si None, usa 'Tiempo' o índice según disponibilidad
        ylabel : str | None, optional
            Etiqueta eje Y. Si None, usa nombre de serie
        mostrar_media_movil : bool, default=False
            Superponer media móvil
        mostrar_tendencia : bool, default=False
            Superponer línea de tendencia (regresión lineal)
        ax : plt.Axes | None, optional
            Eje existente para plotear. Si None, crea nueva figura
        
        Returns
        -------
        plt.Figure
            Objeto figura de matplotlib
        
        Examples
        --------
        >>> fig = ts.plot(mostrar_media_movil=True, mostrar_tendencia=True)
        >>> plt.show()
        """
        # Crear figura si no se pasó eje
        if ax is None:
            fig, ax = plt.subplots(figsize=figsize)
        else:
            fig = ax.get_figure()
        
        # Paleta viridis
        color_principal = plt.cm.viridis(0.6)
        color_media = plt.cm.viridis(0.3)
        color_tendencia = plt.cm.viridis(0.9)
        
        # Plot serie principal
        ax.plot(
            self._serie.index,
            self._serie.values,
            color=color_principal,
            linewidth=1.5,
            label='Serie'
        )
        
        # Media móvil si se solicita
        if mostrar_media_movil:
            media = self.media_movil
            ax.plot(
                media.index,
                media.values,
                color=color_media,
                linewidth=2,
                linestyle='--',
                label=f'Media móvil (w={self._ventana_movil})',
                alpha=0.8
            )
        
        # Tendencia si se solicita
        if mostrar_tendencia:
            from scipy.stats import linregress
            
            serie_limpia = self._serie.dropna()
            x = np.arange(len(serie_limpia))
            y = serie_limpia.values
            
            slope, intercept, r_value, p_value, std_err = linregress(x, y)
            tendencia = slope * x + intercept
            
            ax.plot(
                serie_limpia.index,
                tendencia,
                color=color_tendencia,
                linewidth=2,
                linestyle=':',
                label=f'Tendencia (R²={r_value**2:.3f})',
                alpha=0.7
            )
        
        # Configuración estética minimalista
        ax.set_title(
            title if title else f"Serie Temporal: {self._nombre}",
            fontsize=14,
            pad=15
        )
        
        ax.set_xlabel(
            xlabel if xlabel else ('Tiempo' if isinstance(self._serie.index, pd.DatetimeIndex) else 'Índice'),
            fontsize=11
        )
        
        ax.set_ylabel(
            ylabel if ylabel else (self._serie.name if self._serie.name else 'Valor'),
            fontsize=11
        )
        
        # Grid sutil
        ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
        
        # Leyenda si hay elementos adicionales
        if mostrar_media_movil or mostrar_tendencia:
            ax.legend(loc='best', framealpha=0.9, fontsize=9)
        
        # Ajustar layout
        fig.tight_layout()
        
        return fig
    
    
    # =====================================================================
    # HISTORIAL Y ESTADO
    # =====================================================================
    
    @property
    def historial_transformaciones(self) -> List[dict]:
        """
        Historial ordenado de transformaciones aplicadas.
        
        Returns
        -------
        list[dict]
            Lista de transformaciones con metadata
        """
        return self._transformaciones.copy()
    
    
    def resumen(self, print_debug: bool = False) -> dict:
        """
        Genera resumen completo del estado actual del objeto.
        
        Parameters
        ----------
        print_debug : bool, default=False
            Si True, imprime resumen además de retornarlo
        
        Returns
        -------
        dict
            Resumen estructurado con claves:
            - nombre: str
            - longitud: int
            - frecuencia: str | None
            - tiene_nans: bool
            - n_covariables: int
            - transformaciones_aplicadas: list
            - ventana_movil: int
            - seasonal_periods: tuple | None
            - seasonal_period_principal: int | None
            - is_stationary_usuario: bool | None
            - has_trend_usuario: bool | None
            - metadata: dict
        """
        resumen = {
            "nombre": self._nombre,
            "longitud": self.longitud,
            "frecuencia": self.frecuencia,
            "tiene_nans": self.tiene_nans,
            "n_covariables": len(self._covariables.columns) if self._covariables is not None else 0,
            "transformaciones_aplicadas": self.historial_transformaciones,
            "ventana_movil": self._ventana_movil,
            "seasonal_periods": self._seasonal_periods,
            "seasonal_period_principal": self._seasonal_period_principal,
            "is_stationary_usuario": self._is_stationary_usuario,
            "has_trend_usuario": self._has_trend_usuario,
            "metadata": self._metadata_usuario
        }
        
        if print_debug or self._print_debug:
            print("\n" + "="*60)
            print(f"RESUMEN: {resumen['nombre']}")
            print("="*60)
            print(f"Longitud:             {resumen['longitud']}")
            print(f"Frecuencia:           {resumen['frecuencia']}")
            print(f"Tiene NaNs:           {resumen['tiene_nans']}")
            print(f"N° covariables:       {resumen['n_covariables']}")
            print(f"Ventana móvil:        {resumen['ventana_movil']}")
            print(f"Periodos estacionales: {resumen['seasonal_periods']}")
            print(f"  Principal:          {resumen['seasonal_period_principal']}")
            print(f"\nMetadata usuario:")
            print(f"  is_stationary:      {resumen['is_stationary_usuario']}")
            print(f"  has_trend:          {resumen['has_trend_usuario']}")
            if resumen['metadata']:
                for key, val in resumen['metadata'].items():
                    print(f"  {key}: {val}")
            print(f"\nTransformaciones aplicadas: {len(resumen['transformaciones_aplicadas'])}")
            for i, trans in enumerate(resumen['transformaciones_aplicadas'], 1):
                print(f"  {i}. {trans['tipo']}", end="")
                if trans['tipo'] == 'boxcox':
                    print(f" (lambda={trans['lambda']:.4f})", end="")
                elif trans['tipo'] == 'diferenciacion':
                    print(f" (orden={trans['orden']})", end="")
                if trans.get('covariables_afectadas'):
                    print(f" → covs: {trans['covariables_afectadas']}", end="")
                print()
            print("="*60 + "\n")
        
        return resumen
    
    
    # =====================================================================
    # EXTRACCIÓN PARA MODELOS
    # =====================================================================
    
    def obtener_serie(self) -> pd.Series:
        """Retorna copia de la serie actual."""
        return self._serie.copy()
    
    
    def obtener_covariables(self) -> Optional[pd.DataFrame]:
        """Retorna copia de las covariables actuales."""
        return self._covariables.copy() if self._covariables is not None else None
