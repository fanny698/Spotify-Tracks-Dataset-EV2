# Predicción de Popularidad y Segmentación de Canciones en Spotify

Proyecto de Machine Learning de Spotify que **predice el porcentaje de popularidad (0-100) de una canción** a partir de sus atributos de audio y géneros, identifica candidatas al **top 20%** y **segmenta el catálogo** por perfil sonoro, para que una discográfica o plataforma priorice su inversión en promoción con datos.

El proyecto sigue la metodología **CRISP-DM** y se desarrolló en dos etapas:

| Etapa | Contenido | Notebook |
|---|---|---|
| EV1 (+ actualización EV2) | Análisis exploratorio **sin las canciones de popularidad 0** (incluye el antes y después de eliminarlas), calidad de datos y consideraciones éticas | `notebooks/01_analisis_spotify.ipynb` |
| EV2 | Preparación para modelar, PCA de géneros, regresión (4 modelos), clasificación top 20%, clustering y evaluación | `notebooks/02_modelamiento_spotify.ipynb` |

El informe técnico completo está en [`docs/informe_tecnico.md`](Spotify-Tracks-Dataset/docs/informe_tecnico.md).

La entrega de la EV1 (análisis exploratorio) está en su propio repositorio: https://github.com/Starlitbloom/Spotify-Tracks-Dataset

## Resultados principales

| Componente | Resultado en el conjunto de prueba |
|---|---|
| **Regresión (modelo final: Gradient Boosting + PCA)** | MAE = 8,4 puntos (línea base 15,0) · R² = 0,54 |
| PCA de géneros | 114 columnas → 89 componentes (90% de la varianza); mejora el modelo |
| Priorización (top 10% del ranking del modelo) | 77% son realmente top 20% (3,7 veces mejor que el azar) |
| Clasificación top 20% (popularidad ≥ 54) | ROC-AUC = 0,901 · Recall = 83% |
| Agrupamiento jerárquico de géneros | 114 géneros → 12 macro-géneros (útil para análisis; como variables predicen peor que el PCA) |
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
│   ├── 01_analisis_spotify.ipynb             # EDA sin ceros (incluye el antes/después)
│   └── 02_modelamiento_spotify.ipynb         # EV2: PCA, modelamiento y evaluación
│
├── models/
│   ├── modelo_regresion_popularidad.joblib   # modelo final (PCA + Gradient Boosting)
│   ├── modelo_clasificacion_top20.joblib     # clasificador top 20%
│   ├── kmeans_segmentos.joblib               # escalador + K-Means + nombres de segmentos
│   └── metricas.json                         # métricas, hiperparámetros, KPIs y macro-géneros
│
├── images/                                   # gráficos exportados por los notebooks (eda_* = notebook 01)
├── README.md
└── requirements.txt
```

## Cómo ejecutar

**En local (VS Code o Jupyter):**

```bash
git clone https://github.com/fanny698/Spotify-Tracks-Dataset-EV2.git
cd Spotify-Tracks-Dataset-EV2
cd Spotify-Tracks-Dataset
pip install -r requirements.txt
jupyter notebook notebooks/02_modelamiento_spotify.ipynb
```

Ejecutar todas las celdas en orden (*Run All*). El notebook lee `data/raw/dataset.csv` y regenera automáticamente `images/`, `models/` y `data/processed/`. Tiempo aproximado: 5 a 9 minutos. El notebook 01 (EDA) se ejecuta en menos de un minuto.

**En Google Colab:** abrir el notebook, ejecutar todas las celdas y subir `dataset.csv` cuando se solicite.

**Usar el modelo entrenado sin reentrenar:**

```python
import joblib
modelo = joblib.load('models/modelo_regresion_popularidad.joblib')
# X debe tener las 130 columnas listadas en models/metricas.json -> "features" (el PCA se aplica dentro del modelo)
popularidad_estimada = modelo.predict(X)
```

## Metodología (resumen)

1. **Una fila por canción:** las canciones repetidas por género se consolidan y sus géneros se codifican en formato *multi-hot* (114 columnas 0/1).
2. **Eliminación de ceros:** se excluyen las canciones con popularidad 0 (10,5%), que distorsionan la regresión. El notebook 01 analiza el antes y después (30,5% de los ceros son versiones duplicadas; distribuciones y correlaciones de audio casi no cambian).
3. **División 80/20 agrupada por canción** (artista + título), para que ninguna canción ni versión quede a la vez en entrenamiento y prueba.
4. **PCA de géneros:** las 114 columnas se reducen a 89 componentes, elegidas por el criterio del 90% de varianza explicada.
5. **Regresión:** Ridge, Random Forest, Gradient Boosting y Gradient Boosting + PCA, con búsqueda de hiperparámetros por validación cruzada agrupada. El modelo final se elige por el MAE en validación cruzada.
6. **Clasificación top 20%** (cuantil 80) como complemento: regresión logística vs. Gradient Boosting + PCA.
7. **Clustering:** jerárquico (Ward) de los 114 géneros y K-Means sobre los atributos de audio de las canciones.

## Dataset

[Spotify Tracks Dataset](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset), publicado en Kaggle por maharshipandya. Contiene 114.000 filas, 114 géneros y 21 columnas. Ya está incluido en `data/raw/dataset.csv`.

## Integrantes

- María Calfileo
- Stephanie Chamorro

**Asignatura:** Machine Learning
**Docente:** Victor Trigo
**Institución:** Duoc UC, 2026
