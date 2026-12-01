# Detector de Intrusiones de Red: Análisis de 2.8 Millones de Flujos de Tráfico

## Descripción

Este proyecto analiza 2.8 millones de flujos de tráfico de red del dataset **CIC-IDS-2017** para responder preguntas útiles para un equipo de seguridad: qué tan confiables son los datos, en qué se distinguen los ataques del tráfico normal y qué tan bien los detecta un modelo de Machine Learning. Incluye una auditoría de calidad de datos, un análisis de patrones de ataque y la comparación de tres modelos de clasificación, con los resultados traducidos a términos de operación: ataques que se escapan y falsas alarmas.

Este repositorio es el resultado de un proyecto guiado, enfocado en aplicar las mejores prácticas de la industria en cada fase del ciclo de vida de la ciencia de datos.

## Tabla de Contenidos

1.  [Preguntas que Responde](#preguntas-que-responde)
2.  [Hallazgos Principales](#hallazgos-principales)
3.  [Dataset](#dataset)
4.  [Estructura del Proyecto](#estructura-del-proyecto)
5.  [Pipeline de Datos y Modelado](#pipeline-de-datos-y-modelado)
6.  [Resultados del Modelo](#resultados-del-modelo)
7.  [Limitaciones y Siguientes Pasos](#limitaciones-y-siguientes-pasos)
8.  [Módulos de Machine Learning](#módulos-de-machine-learning)
9.  [Cómo Ejecutar este Proyecto](#cómo-ejecutar-este-proyecto)
10. [Herramientas Utilizadas](#herramientas-utilizadas)

## Preguntas que Responde

1. ¿Qué tan confiables son los datos?
2. ¿Cómo se distribuyen los ataques durante la semana de captura y a qué puertos van?
3. ¿En qué se distingue cada tipo de ataque del tráfico normal?
4. ¿Qué tan bien detecta un modelo los ataques y qué tanto se puede confiar en esa evaluación?

## Hallazgos Principales

### Calidad de datos

- **El 11.7% de las filas están duplicadas** (329,691), con hasta un 45% en SSH-Patator y un 43% en PortScan.
- **6,790 registros tienen exactamente las mismas características pero distinta etiqueta**, lo que pone un límite al desempeño de cualquier modelo.
- **15 columnas no aportan información:** 8 siempre valen 0 y otras 7 son copias exactas de otra columna.
- **2,867 registros tienen valores infinitos o vacíos**, todos por flujos con duración cero, y **115 tienen duración negativa**.

### Patrones de ataque

- **Cada tipo de ataque aparece en un solo bloque de la semana:** la proporción de ataques va del 0% el lunes al 56% el viernes en la tarde.
- **Casi todos los ataques se concentran en un solo puerto** (80, 21, 22 o 444). PortScan es la excepción: toca exactamente 1,000 puertos, lo que coincide con el escaneo por defecto de nmap.
- **La duración del flujo separa claramente 9 de los 14 tipos de ataque:** PortScan dura unas 660 veces menos que el tráfico normal, y los DoS "lentos" mantienen la conexión abierta más de un minuto.

![Proporción de tráfico malicioso por bloque de captura](reports/figures/04_ataques_por_bloque.png)

![Duración de los flujos por tipo de tráfico](reports/figures/04_duracion_por_tipo.png)

### Evaluación del modelo

- **El 13.9% de los registros de prueba ya estaba, idéntico, en entrenamiento** (56% en PortScan y 47% en SSH-Patator), justo en las clases donde el modelo parece perfecto. Las métricas reportadas son optimistas.
- **Los dos mejores modelos detectan más del 99.8% de los ataques.** La diferencia está en las falsas alarmas: con SMOTE se escapan 47 ataques en vez de 266, pero las falsas alarmas suben de 456 a 1,780.

![Registros de prueba que el modelo ya había visto](reports/figures/05_copias_prueba_en_entrenamiento.png)

## Dataset

El dataset utilizado es el **CIC-IDS-2017**, generado por el Canadian Institute for Cybersecurity. Contiene tráfico de red capturado durante 5 días, con una mezcla de tráfico benigno y ataques comunes.

- **Fuente Original:** [CIC-IDS-2017 Dataset](http://cicresearch.ca/CICDataset/CIC-IDS-2017/)

- **Paper de Referencia:** Para citar el trabajo original, por favor refiérase al siguiente paper académico:
  > Sharafaldin, I., Lashkari, A. H., & Ghorbani, A. A. (2018). _Toward generating a new intrusion detection dataset and intrusion traffic characterization_. In Proceedings of the 4th International Conference on Information Systems Security and Privacy (ICISSP).

## Estructura del Proyecto

El análisis está dividido en varios notebooks secuenciales, cada uno con un propósito específico:

- **`notebooks/00_data_ingestion_and_optimization.ipynb`**: Carga los 8 archivos CSV originales, los une, realiza una limpieza fundamental (valores nulos, caracteres, etc.), optimiza los tipos de datos para reducir el uso de memoria en más de un 60% y guarda el resultado en un único archivo Parquet.
- **`notebooks/01_exploratory_data_analysis.ipynb`**: Realiza un análisis visual para entender la distribución de las clases (descubriendo un severo desbalance), el poder predictivo de las características individuales (usando histogramas y box plots) y la redundancia entre ellas (con una matriz de correlación de Spearman).
- **`notebooks/02_feature_engineering_and_preprocessing.ipynb`**: Prepara los datos para el modelado. Esto incluye la selección de características (manual basada en EDA y automática con `SelectFromModel`), la división de datos en entrenamiento/prueba (`train_test_split` con estratificación) y el escalado de características (`StandardScaler`).
- **`notebooks/03_model_training_and_evaluation.ipynb`**: Entrena, evalúa y compara tres experimentos de modelos utilizando `Pipelines` para un flujo de trabajo robusto: Regresión Logística (baseline), Random Forest y Random Forest con datos balanceados por SMOTE.
- **`notebooks/04_traffic_patterns_and_data_quality.ipynb`**: Audita la calidad de los datos (infinitos, duraciones negativas, duplicados, etiquetas contradictorias y columnas sin información) y analiza los patrones del tráfico: distribución de los ataques por día, puertos atacados y perfil de cada ataque frente al tráfico normal.
- **`notebooks/05_model_results_reading.ipynb`**: Mide cuántos registros de prueba ya estaban en entrenamiento y traduce los resultados de los modelos a términos de operación: ataques que se escapan y falsas alarmas.

## Pipeline de Datos y Modelado

El flujo de trabajo implementado sigue las siguientes fases:

1.  **Ingesta:** Se procesan más de 2.8 millones de registros de los archivos CSV y se consolidan en un archivo Parquet.
2.  **Análisis Exploratorio (EDA):** Se identifican características clave como `Flow Duration` y redundancias. Se confirma un severo desbalance de clases.
3.  **Preprocesamiento:** Se reduce la dimensionalidad de 78 a 39 características mediante `SelectFromModel` y se estandarizan los datos.
4.  **Modelado:**
    - Se establece un **baseline** con `LogisticRegression`, que muestra un buen rendimiento en clases mayoritarias pero falla en las minoritarias.
    - Se entrena un **`RandomForestClassifier`**, que mejora drásticamente la detección de ataques raros.
    - Se aplica **SMOTE** para balancear el conjunto de entrenamiento, lo que reduce los ataques no detectados a cambio de más falsas alarmas.
5.  **Auditoría y patrones:** Se mide la calidad de los datos y se analiza cuándo ocurren los ataques, a qué puertos van y en qué se distinguen del tráfico normal.
6.  **Lectura de resultados:** Se verifica qué tanto se puede confiar en la evaluación y se traducen las métricas a ataques que se escapan y falsas alarmas.

## Resultados del Modelo

Se compararon tres modelos. La Regresión Logística deja pasar como tráfico normal la mayoría de los ataques poco frecuentes (el 100% de los ataques web y el 99.9% de FTP-Patator), así que la comparación relevante es entre los dos Random Forest:

| Modelo | Ataques que pasan como normales | Falsas alarmas | % de alertas que son falsas |
|---|---|---|---|
| Random Forest | 266 de 166,967 | 456 | 0.27% |
| Random Forest + SMOTE | 47 de 166,967 | 1,780 | 1.06% |

- **SMOTE mejora la detección de algunas clases raras, pero no de todas:** el `recall` de Bot sube de 75.8% a 99.0% y el de XSS de 16.3% a 74.5%, pero el de Web Attack Brute Force baja de 92.0% a 49.8%.
- **El costo está en la precisión:** la de Bot cae de 0.90 a 0.33, es decir, de cada 3 alertas de Bot solo 1 es real.
- **Modelo elegido:** Random Forest con SMOTE, bajo el criterio de que en un sistema de detección de intrusiones es más grave dejar pasar un ataque que revisar una falsa alarma. Si el equipo que revisa las alertas tiene poca capacidad, el Random Forest sin SMOTE es la opción más equilibrada.

![Matriz de Confusión del Modelo Final](MatrizDeConfusionFinal.png)

## Limitaciones y Siguientes Pasos

- **Simulación de laboratorio:** CIC-IDS-2017 se generó en un laboratorio con ataques programados por día. Los patrones por día describen el diseño del experimento, no el comportamiento de atacantes reales.
- **Evaluación optimista:** la división aleatoria entre entrenamiento y prueba deja copias idénticas en ambos lados. Siguiente paso: quitar los duplicados antes de dividir y evaluar con una división por tiempo (`src/temporal_validation.py`).
- **Clases con muy pocos casos:** Heartbleed (3 registros de prueba), SQL Injection (6) e Infiltration (11) no permiten conclusiones firmes.
- **Calidad de datos:** filtrar en el notebook 00 las 115 duraciones negativas y las 15 columnas sin información.

## Módulos de Machine Learning

### Módulos Reutilizables (`src/`)

- **`src/data_utils.py`**: Utilidades de carga, limpieza y optimización de datos. Operaciones inmutables (no modifica los datos originales).
- **`src/feature_engineering.py`**: Funciones de feature engineering, preprocesamiento y selección con `SelectFromModel`.
- **`src/evaluation.py`**: Evaluación de modelos con separación de métricas y visualización. Incluye análisis de gap train/test para detectar sobreajuste.
- **`src/model_persistence.py`**: Serialización y deserialización de modelos con `joblib`, incluyendo metadatos.
- **`src/inference.py`**: Pipeline de inferencia para clasificar tráfico nuevo con un modelo entrenado. Ejecutable desde CLI.
- **`src/cross_validation.py`**: Validación cruzada estratificada (`StratifiedKFold`) con múltiples métricas.
- **`src/hyperparameter_tuning.py`**: Optimización de hiperparámetros con `RandomizedSearchCV` para cualquier estimator (RF, Gradient Boosting, etc.).
- **`src/temporal_validation.py`**: Validación temporal (split por día y walk-forward validation) para evaluación realista de IDS.
- **`src/advanced_feature_selection.py`**: Selección avanzada de features con RFECV y permutation importance.
- **`src/drift_detection.py`**: Detección de data drift y prediction drift para monitoreo en producción.
- **`src/exceptions.py`**: Excepciones personalizadas del proyecto.

### Herramientas de Validación y Monitoreo

Estos módulos tienen pruebas automatizadas, pero todavía no se aplican a los resultados reportados en los notebooks:

- **Validación cruzada y optimización de hiperparámetros:** `StratifiedKFold` para estimaciones más robustas y `RandomizedSearchCV` para buscar parámetros de regularización (`max_depth`, `min_samples_leaf`, `min_samples_split`, `max_features`).
- **Validación temporal:** splits basados en el día de captura y **walk-forward validation**, para simular un escenario donde el modelo entrena con datos históricos y predice tráfico futuro.
- **Selección avanzada de características:** **RFECV** y **permutation importance**, con una tabla comparativa frente a `SelectFromModel`.
- **Detección de drift:** prueba de Kolmogorov-Smirnov por característica (data drift), prueba chi-cuadrado sobre las predicciones (prediction drift) y la clase `DriftMonitor` para monitoreo continuo por lotes.

## Cómo Ejecutar este Proyecto

### Prerrequisitos

Tener instalado `conda` o `pip`, y `git` con extensión `git-lfs`.

### Instalación

```bash
git clone https://github.com/mauucrv/Detector-De-Intrusiones.git
cd Detector-De-Intrusiones

# Opción 1: pip (recomendado)
python -m venv venv
source venv/bin/activate  # En Windows: venv\Scripts\activate
pip install -e ".[dev]"

# Opción 2: conda
conda env create -f environment.yml
conda activate cic_ids_env
```

### Uso

```bash
# Ejecutar tests
make test
# o: pytest tests/ -v

# Verificar estilo
make lint
# o: ruff check src/ tests/

# Ejecutar pipeline completo (notebooks 00 a 05)
make pipeline

# Inferencia CLI (requiere un modelo guardado; los notebooks no lo guardan)
python -m src.inference data/models/best_model.joblib datos_nuevos.csv
```

### Ejecutar Notebooks

Abrir la carpeta en VS Code o Jupyter Lab y ejecutar los notebooks en orden numérico (`00` a `05`). El notebook 04 usa los CSV originales y el Parquet del notebook 00; el 05 usa el archivo `.joblib` que genera el notebook 02.

## Herramientas Utilizadas

- **Lenguaje:** Python 3.11
- **Librerías Principales:** Pandas, NumPy, PyArrow, Scikit-learn, Imbalanced-learn, Matplotlib, Seaborn, Joblib, SciPy.
- **Testing:** Pytest.
- **Linting:** Ruff.
- **CI/CD:** GitHub Actions.
- **Control de Versiones:** Git y Git LFS.
- **Entorno:** Jupyter Notebook en VS Code.
