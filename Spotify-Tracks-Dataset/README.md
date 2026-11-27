# Predicción de Popularidad y Segmentación de Canciones en Spotify

Proyecto de Machine Learning (Caso C: Inteligencia musical) que **predice el porcentaje de popularidad (0-100) de una canción** a partir de sus atributos de audio y géneros, identifica candidatas al **top 20%** y **segmenta el catálogo** por perfil sonoro, para que una discográfica o plataforma priorice su inversión en promoción con datos.

El proyecto sigue la metodología **CRISP-DM** y se desarrolló en dos etapas:

| Etapa | Contenido | Notebook |
|---|---|---|
| EV1 | Análisis exploratorio, calidad de datos y consideraciones éticas | `notebooks/01_analisis_spotify.ipynb` |
| EV2 | Preparación para modelar, regresión (3 modelos), clasificación top 20%, clustering y evaluación | `notebooks/02_modelamiento_spotify.ipynb` |

El informe técnico completo está en [`docs/informe_tecnico.md`](docs/informe_tecnico.md).

## Resultados principales

| Componente | Resultado en el conjunto de prueba |
|---|---|
| **Regresión (modelo final: HistGradientBoosting)** | MAE = 8,7 puntos (línea base 15,0) · R² = 0,52 |
| Priorización (top 10% del ranking del modelo) | 75% son realmente top 20% (3,6 veces mejor que el azar) |
| Clasificación top 20% (popularidad ≥ 54) | ROC-AUC = 0,895 · Recall = 83% |
| Agrupamiento jerárquico de géneros | 114 géneros → 12 macro-géneros (útil para análisis; reduce el R² si se usa para predecir) |
| Segmentación K-Means (k = 7) | 7 perfiles sonoros con tasas de éxito entre 2,9% y 25,1% |

Los 5 KPIs definidos se cumplen (ver sección 10 del notebook 02).

## Estructura del proyecto

```
Spotify-Tracks-Dataset/
│
├── data/
│   ├── raw/dataset.csv                       # dataset original sin modificar (Kaggle)
│   └── processed/canciones_procesadas.csv    # 1 fila por canción, sin ceros, con split, segmento y macro-géneros
│
├── docs/
│   └── informe_tecnico.md                    # informe técnico completo (EV1 + EV2)
│
├── notebooks/
│   ├── 01_analisis_spotify.ipynb             # EV1: EDA y preparación inicial
│   └── 02_modelamiento_spotify.ipynb         # EV2: modelamiento y evaluación
│
├── models/
│   ├── modelo_regresion_popularidad.joblib   # modelo final (HistGradientBoosting)
│   ├── modelo_clasificacion_top20.joblib     # clasificador top 20%
│   ├── kmeans_segmentos.joblib               # escalador + K-Means + nombres de segmentos
│   └── metricas.json                         # métricas, hiperparámetros, KPIs y macro-géneros
│
├── images/                                   # gráficos exportados por el notebook 02
├── README.md
└── requirements.txt
```

## Cómo ejecutar

**En local (VS Code o Jupyter):**

```bash
git clone https://github.com/Starlitbloom/Spotify-Tracks-Dataset.git
cd Spotify-Tracks-Dataset
pip install -r requirements.txt
jupyter notebook notebooks/02_modelamiento_spotify.ipynb
```

Ejecutar todas las celdas en orden (*Run All*). El notebook lee `data/raw/dataset.csv` y regenera automáticamente `images/`, `models/` y `data/processed/`. Tiempo aproximado: 5 a 8 minutos.

**En Google Colab:** abrir el notebook, ejecutar todas las celdas y subir `dataset.csv` cuando se solicite.

**Usar el modelo entrenado sin reentrenar:**

```python
import joblib
modelo = joblib.load('models/modelo_regresion_popularidad.joblib')
# X debe tener las 130 columnas listadas en models/metricas.json -> "features"
popularidad_estimada = modelo.predict(X)
```

## Metodología (resumen)

1. **Una fila por canción:** las canciones repetidas por género se consolidan y sus géneros se codifican en formato *multi-hot* (114 columnas 0/1).
2. **Eliminación de ceros:** se excluyen las canciones con popularidad 0 (10,5%), que distorsionan la regresión.
3. **División 80/20 agrupada por canción** (artista + título), para que ninguna canción ni versión quede a la vez en entrenamiento y prueba.
4. **Regresión:** Ridge, Random Forest e HistGradientBoosting, con búsqueda de hiperparámetros por validación cruzada agrupada. El modelo final se elige por el MAE en validación cruzada.
5. **Clasificación top 20%** (cuantil 80) como complemento: regresión logística vs. HistGradientBoosting.
6. **No supervisado:** clustering jerárquico (Ward) de los 114 géneros y K-Means sobre los atributos de audio de las canciones.

## Dataset

[Spotify Tracks Dataset](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset), publicado en Kaggle por maharshipandya. Contiene 114.000 filas, 114 géneros y 21 columnas. Ya está incluido en `data/raw/dataset.csv`.

## Integrantes

- María Calfileo
- Stephanie Chamorro

**Asignatura:** Machine Learning (MLY1101) · **Docente:** Victor Trigo · **Institución:** Duoc UC, 2026
