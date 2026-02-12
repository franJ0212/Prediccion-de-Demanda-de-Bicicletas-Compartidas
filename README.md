# Predicción de Demanda de Bicicletas Compartidas

Este repositorio contiene un proyecto de análisis y modelado de series temporales aplicado a la predicción de demanda de alquiler de bicicletas. El objetivo principal es predecir el número de alquileres por hora basándose en datos históricos, meteorológicos y estacionales.

El proyecto está estructurado para demostrar un flujo de trabajo completo de Data Science, desde el análisis exploratorio hasta la ingeniería de características avanzada y la implementación de estrategias de modelado híbrido, utilizando una arquitectura de código modular encapsulada en el paquete `Bikepredict`.

## Estructura del Proyecto

El código se divide en una librería local (`Bikepredict`) que contiene la lógica reutilizable y notebooks numerados que ejecutan las etapas del pipeline:

### Notebooks Principales
*   **1.- EDA.ipynb**: Análisis Exploratorio de Datos. Investigación de patrones temporales, correlaciones con variables climáticas y distribuciones.
*   **2.- Features y Prep.ipynb**: Pipeline de transformación de datos. Creación de variables (lags, ventanas móviles, componentes temporales) y preparación para el modelado.
*   **3.- AutoCES.ipynb**: Implementación y evaluación del modelo de Suavizado Exponencial Complejo (CES) como línea base y componente de tendencia/estacionalidad.
*   **4.- CES + XGBoost (Fast Grid GPU).ipynb**: Estrategia de modelado final. Utiliza XGBoost para modelar los residuos del modelo CES, optimizando hiperparámetros mediante búsqueda en rejilla (Grid Search).

### Librería `Bikepredict`
El núcleo del proyecto se encuentra en el directorio `Bikepredict/`, organizado en módulos para asegurar mantenibilidad y escalabilidad:
*   `CES/`: Implementación y diagnóstico de modelos de Suavizado Exponencial.
*   `features_and_prep/`: Pipelines de scikit-learn personalizados, registros de características y manejo de imputación.
*   `GridSearch/`: Utilidades para optimización de hiperparámetros.
*   `core/` & `utils/`: Herramientas para manejo de series temporales, I/O y reportes.

## Resultados del Modelo

Se comparó el desempeño de un enfoque híbrido (CES + XGBoost) frente a un modelo base estocástico (CES). El modelo híbrido demostró una mejora significativa en la capacidad predictiva al capturar relaciones no lineales en los residuos.

| Métrica | Modelo CES Base | Modelo Final (CES + XGBoost) |
| :--- | :--- | :--- |
| **RMSE** | 109.5943 | **54.0413** |
| **MAE** | 69.4824 | **27.0392** |

![Gráfico de Predicción](prediccion.png)
*Comparativa visual de las predicciones frente a los valores reales.*

## Datos y Atribución

Los datos utilizados corresponden al "Bike Sharing Dataset", que contiene el historial de dos años (2011-2012) del sistema Capital Bikeshare en Washington D.C., enriquecido con información meteorológica.

Para más detalles sobre las variables originales, consultar el archivo `Data.txt` incluido en este repositorio.

**Fuente y Cita:**
Hadi Fanaee-T, Laboratory of Artificial Intelligence and Decision Support (LIAAD), University of Porto.
Datos disponibles originalmente en el UCI Machine Learning Repository.
