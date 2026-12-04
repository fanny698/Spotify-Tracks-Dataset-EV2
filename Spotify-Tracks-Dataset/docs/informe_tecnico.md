# Informe Técnico: Predicción de Popularidad y Segmentación de Canciones en Spotify

**Asignatura:** Machine Learning
**Docente:** Victor Trigo
**Institución:** Duoc UC
**Integrantes:** María Calfileo, Stephanie Chamorro
**Evaluación:** Evaluación Parcial N°2 (continúa la EV1)
**Año:** 2026

---

## Resumen ejecutivo

Se desarrolló una solución de Machine Learning para **estimar el porcentaje de popularidad (0-100) de una canción en Spotify** y apoyar la decisión de en qué canciones invertir. A partir del Spotify Tracks Dataset (114.000 filas), los datos se reestructuraron a **una fila por canción**, con sus géneros en formato *multi-hot*. Además, se eliminaron las canciones con popularidad 0, después de analizar su impacto en el EDA. Los 114 géneros se redujeron con **PCA a 89 componentes** (90% de la varianza) y se compararon cuatro modelos de regresión.

El modelo final, **Gradient Boosting + PCA**, predice la popularidad con un **error medio de 8,4 puntos** (frente a 15,0 de una predicción ingenua) y **R² = 0,54**. Usado como ranking, **el 77% del 10% de canciones mejor evaluadas es realmente top 20%**, 3,7 veces más que eligiendo al azar. Como complemento, un clasificador del top 20% alcanza **ROC-AUC = 0,901**. En el ámbito no supervisado, un clustering jerárquico agrupó los 114 géneros en 12 familias, y K-Means segmentó el catálogo en **7 perfiles sonoros** con tasas de éxito entre 2,9% y 25,1%.

El hallazgo central es que **la popularidad depende mucho más del género (mercado) que del sonido**. Esto tiene implicancias éticas: un modelo así reproduce la desventaja de los géneros de nicho si se usa sin salvaguardas.

---

## 1. Descripción del problema de negocio

Las plataformas de streaming y discográficas deben decidir en qué canciones invertir, qué temas incluir en playlists destacadas y qué artistas priorizar en su promoción. Hoy, gran parte de esas decisiones se toma por intuición, con alto riesgo financiero y de oportunidad.

Este proyecto busca **predecir la popularidad de una canción** a partir de sus atributos de audio y sus géneros, para que la discográfica o plataforma pueda **priorizar la inversión con datos**: promocionar primero las canciones con mayor popularidad esperada, detectar candidatas a éxito y entender qué perfiles sonoros tienen más tracción en la plataforma.

## 2. Objetivos del proyecto

**Objetivo general:**
Construir un modelo de regresión que prediga la popularidad (0-100) de una canción y genere un ranking útil para priorizar la inversión en promoción.

**Objetivos específicos:**
1. Reestructurar el dataset a una fila por canción, con sus géneros codificados en *multi-hot*, y eliminar las canciones con popularidad 0, analizando el impacto de esa decisión en el EDA.
2. Reducir la dimensionalidad de los 114 géneros con PCA, eligiendo el número de componentes según la varianza explicada.
3. Implementar y comparar cuatro modelos de regresión (Ridge, Random Forest, Gradient Boosting y Gradient Boosting con PCA) con validación cruzada.
4. Complementar con un modelo de clasificación del top 20% (popularidad ≥ cuantil 80).
5. Aplicar clustering para agrupar los 114 géneros en familias y segmentar el catálogo por perfil sonoro.
6. Evaluar el desempeño con métricas técnicas y de negocio, incluido el análisis de sesgos por segmento.

## 3. Definición de KPIs

Los KPIs se definieron en la etapa de comprensión del negocio, antes de entrenar los modelos. En la EV1 se usaron indicadores descriptivos del dataset; en esta etapa se reemplazan por KPIs que miden si la solución resuelve el problema de negocio.

| KPI | Métrica | Meta | Resultado | ¿Cumple? |
|---|---|---|---|---|
| KPI 1: Error de predicción | MAE en el conjunto de prueba | ≤ 10 puntos | **8,44 puntos** (línea base 15,03) | Sí |
| KPI 2: Varianza explicada | R² en prueba | ≥ 0,40 | **0,539** | Sí |
| KPI 3: Priorización de inversión | % del top 10% del ranking que es realmente top 20% | ≥ 2 veces el azar (≥ 40%) | **77,4%** (azar 20,6%; lift 3,7x) | Sí |
| KPI 4: Detección de éxitos (complementario) | ROC-AUC de la clasificación top 20% | ≥ 0,80 | **0,901** | Sí |
| KPI 5: Segmentación accionable | Diferencia de % top 20% entre segmentos | ≥ 10 p.p. | **22,2 p.p.** | Sí |

## 4. Descripción de las fuentes de datos

- **Dataset:** [Spotify Tracks Dataset](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset), publicado en Kaggle por maharshipandya.
- **Formato y ubicación:** CSV, en `data/raw/dataset.csv` (se incluye en el proyecto, sin modificaciones).
- **Dimensiones:** 114.000 filas × 21 columnas, 114 géneros musicales (aproximadamente 1.000 canciones por género).
- **Variable objetivo:** `popularity`, índice de Spotify de 0 a 100 basado en reproducciones recientes.
- **Atributos de audio:** `danceability`, `energy`, `loudness`, `speechiness`, `acousticness`, `instrumentalness`, `liveness`, `valence`, `tempo`, `key`, `mode`, `time_signature`, `duration_ms` y `explicit`.
- **Identificadores y metadata:** `track_id`, `artists`, `album_name`, `track_name`, `track_genre`.
- **Datos generados por el proyecto:** `data/processed/canciones_procesadas.csv` (80.327 canciones únicas, con conjunto train/test, segmento sonoro y macro-géneros).

El dataset no contiene datos personales de usuarios.

## 5. Preparación y análisis exploratorio de los datos (EDA)

### 5.1 Calidad de los datos (EV1)

- **Registro corrupto:** una fila sin artista, álbum ni título y con `duration_ms = 0` (índice 65900). Se eliminó.
- **Columna residual:** `Unnamed: 0` (índice sin valor analítico). Se eliminó.
- **Duplicados exactos:** al quitar el índice residual aparecieron 450 filas idénticas. Se eliminaron, y el dataset quedó en 113.549 filas.
- **`tempo = 0`:** 157 filas en la EV1 (153 canciones en la base de modelamiento), principalmente de los géneros `sleep` y `ambient`. Un tempo de 0 BPM no es real, por lo que se imputa (ver 5.5).
- **Outliers:** duración máxima de ~87 minutos (mix de DJ), `loudness` positivo en 90 casos y valores extremos en `speechiness`, `acousticness` e `instrumentalness`. Corresponden a características reales del dominio musical y se mantienen.

### 5.2 Variable objetivo y canciones repetidas (todas las filas)

- **La misma canción aparece varias veces (hallazgo clave para modelar):** las 113.549 filas corresponden a **89.740 canciones únicas**. Hay 23.809 filas que repiten una canción en otro género, con los atributos de audio exactamente iguales (0 inconsistencias). El caso extremo aparece en 9 géneros.
- **Pico de ceros en la popularidad:** el **13,95% de las filas** (10,5% de las canciones únicas) tiene popularidad 0, un bloque que no sigue la forma del resto de la distribución, que es bimodal (jorobas cerca de 20-25 y 40-45). Los ceros se concentran en géneros como `jazz`, `iranian`, `soul`, `country` y `latin`.
- **Decisión:** como la regresión se entrena sin los ceros, el EDA debe describir esa misma población. Primero se analiza qué cambia al eliminarlos (5.3) y **todo el resto del EDA se realiza sin ceros** (5.4).

### 5.3 Impacto de eliminar las canciones con popularidad 0 (antes vs. después)

Como el modelo de regresión se entrena sin los ceros, en el notebook 01 se agregó una sección que compara los datos **antes y después** de esa decisión, con una fila por canción.

![Popularidad con y sin ceros](../images/eda_01_popularidad_con_sin_ceros.png)

| | Antes (con ceros) | Después (sin ceros) |
|---|---|---|
| Canciones | 89.740 | 80.327 |
| Media de popularidad | 33,2 | 37,1 |
| Mediana | 33 | 37 |
| Desviación estándar | 20,6 | 18,1 |
| Q1 / Q3 | 19 / 49 | 22 / 50 |

- **Los ceros son en buena parte un artefacto de catálogo:** el **30,5% de las canciones con popularidad 0 (2.869)** tiene otra versión de la misma canción (mismo artista y título) con popularidad mayor que 0. Casi siempre son recopilatorios (por ejemplo, "Weihnachtslieder 2022" o "Christmas Dinner 2022").
- **La eliminación se concentra en algunos géneros:** en promedio cada género pierde el 14% de sus canciones, pero 19 géneros pierden más del 30% (`jazz` 68%, `iranian` 66%, `romance` 61%, `soul` 61%, `latin` 59%, `country` 59%) y 18 pierden menos del 1%.

![Géneros más afectados](../images/eda_02_generos_mas_afectados.png)

- **Las distribuciones individuales de audio casi no cambian:** las medias varían 3% o menos. Las canciones con popularidad 0 tienen algo menos de energía, más acústica y menor duración, pero las diferencias son pequeñas (estadístico de Kolmogorov-Smirnov entre 0,03 y 0,13).

![Distribuciones con y sin ceros](../images/eda_03_distribuciones_con_sin_ceros.png)

- **La matriz de correlación se mantiene:** el mayor cambio entre dos variables de audio es de 0,034. La relación con la popularidad se vuelve algo más nítida (`instrumentalness` pasa de -0,13 a -0,19), pero ninguna variable de audio supera 0,20 en valor absoluto.

![Matrices de correlación con y sin ceros](../images/eda_04_correlacion_con_sin_ceros.png)

![Correlación con la popularidad con y sin ceros](../images/eda_05_correlacion_popularidad_con_sin_ceros.png)

**Conclusión:** eliminar los ceros quita un pico artificial, en gran parte compuesto por duplicados de catálogo, sin distorsionar las distribuciones ni las correlaciones de audio. El costo es la pérdida de canciones en algunos géneros de nicho, que se declara como limitación ética.

### 5.4 Hallazgos del EDA sin ceros

Desde aquí, el notebook 01 analiza solo las filas con popularidad mayor que 0: **97.706 filas (80.393 canciones únicas)**. Se mantiene una fila por canción y género, como en la EV1, para poder analizar los géneros.

- **Variable objetivo:** media de 38,7 (con ceros era 33,3), mediana de 39 y desviación estándar de 19,2. La distribución conserva su forma bimodal y es casi simétrica (asimetría 0,06), sin el pico en 0.
- **Ninguna variable de audio predice la popularidad por sí sola:** todas las correlaciones de Pearson y Spearman con `popularity` están por debajo de 0,20 en valor absoluto. La más asociada es `instrumentalness` (-0,18), que casi duplica su valor con ceros (-0,09): las canciones instrumentales tienden a ser menos populares. Le siguen `speechiness` (-0,09), `loudness` (0,07) y `danceability` (0,06). Por eso se necesitan modelos no lineales y el género como predictor.
- **Fuerte efecto del género:** `pop-film` (59,4), `k-pop` (59,2) y `pop` (58,4) lideran la popularidad media. Al quitar los ceros suben géneros masivos como `electro`, `house`, `edm` y `hip-hop`, porque muchos ceros eran copias en recopilatorios. En el otro extremo, `iranian` (6,5) y `romance` (9,2) quedan muy abajo **incluso sin ceros**.
- **Multicolinealidad:** `energy`-`loudness` (0,76), `energy`-`acousticness` (-0,72) y `loudness`-`acousticness` (-0,58).
- **El balance por género se rompe:** el dataset original tenía 1.000 canciones por género; sin ceros, cada género conserva entre 318 (`jazz`) y 999 (`sertanejo`) filas.
- **Distribuciones y outliers:** iguales en forma a las del dataset completo. `speechiness`, `acousticness` e `instrumentalness` están muy sesgadas hacia 0, y hay 153 canciones con `tempo = 0` (138 del género `sleep`), que se imputan en la preparación.

### 5.5 Preparación de los datos para el modelamiento (EV2)

| Paso | Decisión | Justificación |
|---|---|---|
| 1. Una fila por canción | Se agrupa por `track_id`. Los géneros se codifican en *multi-hot* con `MultiLabelBinarizer` (C1 → `1 1 1` en sus 3 géneros) | Evita que la misma canción pese varias veces y que quede a la vez en entrenamiento y prueba (fuga de datos) |
| 2. Popularidad de la canción | Promedio de sus filas, redondeado | En 720 canciones la popularidad difiere entre filas, con una diferencia mediana de 1 punto (capturas en momentos distintos) |
| 3. Eliminación de ceros | Se excluyen 9.413 canciones con popularidad 0 → **80.327 canciones** | Pico artificial, en buena parte duplicados de catálogo (sección 5.3) |
| 4. Ingeniería de variables | `duracion_min`, `explicit` (0/1), `n_artistas` (colaboraciones), `n_generos` (suma del *multi-hot*) | Variables más interpretables y nuevas señales (las canciones en 2-3 géneros tienen popularidad media de 47-49 vs. 35) |
| 5. División 80/20 agrupada | `GroupShuffleSplit` por artista + título: **64.260 entrenamiento / 16.067 prueba** | 7.083 canciones tienen otra versión (mismo artista y título, distinto `track_id`); todas las versiones quedan del mismo lado |
| 6. Imputación de `tempo = 0` | Mediana del género de la canción, calculada **solo con entrenamiento** | Evita filtrar información del conjunto de prueba |
| 7. Escalamiento | `StandardScaler` dentro del *pipeline*, solo para los modelos lineales | Los árboles no requieren escalamiento; el escalador se ajusta solo con entrenamiento |
| 8. Reducción con PCA | Las 114 columnas de género se reducen a **89 componentes** (90% de la varianza), dentro del *pipeline* | Menos dimensiones y mejor desempeño (sección 7) |
| 9. Variables finales | **105 predictoras en el modelo final:** 16 numéricas + 89 componentes PCA (130 sin PCA) | Se excluyen identificadores (`track_id`, `artists`, `album_name`, `track_name`) |

**Cambios respecto de la EV1:** (a) la EV1 mantenía las filas repetidas por género y aplicaba *one-hot* por fila; ahora se consolidan con *multi-hot*. (b) La EV1 dividía los datos al azar después de codificar; ahora la división es agrupada por canción y toda transformación se ajusta solo con entrenamiento. (c) Se eliminan los ceros, con su análisis de impacto. (d) Se reduce la dimensionalidad del género con PCA.

## 6. Metodología utilizada (CRISP-DM)

| Fase | Qué se hizo | Dónde |
|---|---|---|
| 1. Comprensión del negocio | Problema de inversión en promoción, objetivos y 5 KPIs con metas | Secciones 1-3 · Notebook 02, sección 1 |
| 2. Comprensión de los datos | Calidad, canciones repetidas, impacto de eliminar los ceros y EDA completo sin ceros (estadísticas, géneros, distribuciones, outliers, correlaciones) | Sección 5 · Notebook 01 y notebook 02 |
| 3. Preparación de los datos | Limpieza, *multi-hot*, eliminación de ceros, ingeniería de variables, división agrupada, imputación y PCA | Secciones 5.5 y 7 · Notebook 02, sección 4 |
| 4. Modelamiento | Regresión (Ridge, Random Forest, Gradient Boosting, Gradient Boosting + PCA), clasificación top 20%, clustering jerárquico de géneros y K-Means de canciones | Secciones 8 y 10 · Notebook 02, secciones 5, 7 y 8 |
| 5. Evaluación | Métricas técnicas y de negocio, error por rango, importancia de variables, sesgo por segmento y cumplimiento de KPIs | Secciones 9 y 10.4 · Notebook 02, secciones 6, 9 y 10 |
| 6. Despliegue (propuesta) | Modelos exportados en `models/`, datos procesados y recomendaciones de uso responsable | Secciones 11-13 · Notebook 02, sección 13 |

## 7. Reducción de dimensionalidad con PCA

Con el *multi-hot*, el género ocupa 114 de las 130 variables (88%). Se aplicó **PCA** sobre esas 114 columnas, ajustado solo con el conjunto de entrenamiento, y se graficó el porcentaje de varianza explicada para elegir cuántas componentes usar.

![Varianza explicada por el PCA de géneros](../images/02_pca_varianza_generos.png)

| % de varianza a conservar | 50% | 70% | 80% | **90%** | 95% | 99% |
|---|---|---|---|---|---|---|
| Componentes necesarias | 43 | 64 | 75 | **89** | 97 | 109 |

- **Ninguna componente domina:** la primera explica solo el 1,79% y la décima el 1,29%. La curva acumulada sube casi en línea recta, sin un "codo" claro, porque los géneros son casi independientes: el 82% de las canciones tiene un solo género.
- **Elección:** se usa el criterio del **90% de la varianza → 89 componentes** (90,4%). El género pasa de 114 a 89 columnas, y el total de variables de 130 a 105.
- **Qué representan las componentes:** cada una agrupa géneros que comparten canciones. Por ejemplo, una opone `songwriter`/`singer-songwriter`/`indie` a `dub`/`dubstep`/`reggaetón`; otra agrupa la familia `reggaetón`/`latino`/`reggae`/`latin`; otra, la familia `punk`/`punk-rock`/`hard-rock` frente a la electrónica.
- **Resultado:** con las mismas condiciones, el modelo con PCA **mejora** al que usa las 114 columnas (sección 8). La comparación con los macro-géneros está en la sección 10.2.

## 8. Modelamiento supervisado: regresión

### 8.1 Estrategia de validación

- **Validación cruzada agrupada** (`GroupKFold`, 3 particiones) dentro del conjunto de entrenamiento, para elegir hiperparámetros y el modelo final. El conjunto de prueba solo se usa para la evaluación final.
- **Métrica de selección:** MAE, porque se interpreta en "puntos de popularidad".
- **Línea base:** predecir siempre la popularidad media de entrenamiento.

### 8.2 Modelos implementados y justificación

| Modelo | Por qué se eligió | Hiperparámetros explorados | Mejor configuración |
|---|---|---|---|
| **Ridge** (regresión lineal regularizada) | Modelo base interpretable; la penalización L2 controla la multicolinealidad del audio y la colinealidad perfecta entre `n_generos` y el *multi-hot* | `alpha` ∈ {0,01; 0,1; 1; 10; 100} | `alpha = 0,01` |
| **Random Forest** | Captura relaciones no lineales e interacciones (la EV1 mostró que la relación audio-popularidad no es lineal); robusto a outliers | `max_depth`, `min_samples_leaf`, `max_features` (búsqueda aleatoria, 5 combinaciones) | 200 árboles, profundidad libre, `min_samples_leaf = 2`, `max_features = 0,3` |
| **Gradient Boosting** (HistGradientBoosting) | Árboles secuenciales que corrigen el error del anterior; estado del arte en datos tabulares, rápido y liviano | `learning_rate`, `max_iter`, `max_leaf_nodes`, `min_samples_leaf`, `l2_regularization` (búsqueda aleatoria, 8 combinaciones) | `learning_rate = 0,03`, 800 iteraciones, 127 hojas, `min_samples_leaf = 20`, sin L2 |
| **Gradient Boosting + PCA** | Mismo modelo y mismos hiperparámetros, con el género reducido a 89 componentes PCA, para medir solo el efecto de la reducción | Número de componentes según la varianza explicada (sección 7) | 16 numéricas + 89 componentes (PCA dentro del *pipeline*) |

El `alpha` óptimo de Ridge es pequeño porque, con 64 mil canciones y 130 variables, hay datos suficientes y el modelo casi no necesita regularización; basta una penalización mínima para resolver la colinealidad.

### 8.3 Resultados comparados (conjunto de prueba)

| Modelo | Variables | MAE | RMSE | R² | Spearman | Error ≤ 10 pts | Precisión top 10% | MAE validación cruzada | Tamaño en memoria |
|---|---|---|---|---|---|---|---|---|---|
| Línea base (media) | — | 15,03 | 17,98 | 0,00 | — | 35,0% | 19,4% | — | — |
| Ridge | 130 | 9,77 | 13,39 | 0,445 | 0,687 | 63,1% | 66,7% | 9,86 | < 0,1 MB |
| Random Forest | 130 | 8,70 | 12,39 | 0,525 | 0,739 | 69,3% | 77,8% | 9,08 | ~500 MB |
| Gradient Boosting | 130 | 8,67 | 12,42 | 0,522 | 0,738 | 69,5% | 75,3% | 8,90 | ~5 MB |
| **Gradient Boosting + PCA** | **105** | **8,44** | **12,20** | **0,539** | **0,749** | **71,2%** | 77,4% | **8,61** | ~4 MB |

![Comparación de modelos de regresión](../images/04_comparacion_modelos_regresion.png)

### 8.4 Selección del modelo final

- Los cuatro modelos superan ampliamente la línea base. Los modelos no lineales superan a Ridge (MAE 8,4-8,7 vs. 9,8), lo que confirma que la popularidad depende de combinaciones no lineales entre audio y género.
- **El PCA mejora el modelo:** con los mismos hiperparámetros, Gradient Boosting pasa de MAE 8,67 a **8,44** y de R² 0,52 a **0,54**, con 105 variables en vez de 130. Una posible explicación: con columnas 0/1, cada división de un árbol separa un solo género; las componentes PCA combinan géneros, así que una división puede agrupar una "familia" de géneros que se comportan parecido.
- Se selecciona **Gradient Boosting + PCA** porque tiene el **menor MAE en validación cruzada** (8,61), el criterio definido de antemano. Además, es el modelo de árboles más rápido de entrenar (~30 s) y ocupa ~4 MB, frente a ~500 MB del Random Forest.

![Efecto de las variables numéricas en Ridge](../images/03_coeficientes_ridge.png)

En el modelo Ridge, las variables de audio tienen efectos pequeños (menos de 1,5 puntos por desviación estándar), mientras que los géneros mueven la predicción en decenas de puntos: `k-pop` (+18,4), `pop-film` (+16,0), `pop`, `metal` y `piano` (~+14,5) suben; `romance` (-29,0), `iranian` (-28,1), `latin` (-26,9), `detroit-techno` y `chicago-house` (~-24) bajan. El coeficiente negativo de `n_generos` compensa la suma de los efectos de cada género y no debe interpretarse aislado.

## 9. Evaluación del modelo final

### 9.1 Predicción vs. real y error por rango

![Predicción vs. real y distribución de residuos](../images/05_prediccion_vs_real.png)

![Error por rango de popularidad](../images/06_error_por_rango.png)

| Rango de popularidad real | Canciones | MAE | Sesgo medio (predicho - real) |
|---|---|---|---|
| 1-20 | 3.076 | 9,9 | +9,5 |
| 21-40 | 5.986 | 6,4 | +4,1 |
| 41-60 | 5.265 | 7,4 | -5,2 |
| 61-80 | 1.644 | 15,0 | -14,8 |
| 81-100 | 96 | 30,8 | -30,8 |

El modelo presenta **regresión a la media**: sobreestima las canciones poco populares y **subestima los grandes éxitos**. El error es bajo donde se concentra la mayoría del catálogo (21-60). Para decidir inversión conviene usar el **ranking** o la **clasificación top 20%**, no el valor puntual.

### 9.2 Capacidad de priorización (uso de negocio)

![Capacidad de priorización](../images/07_priorizacion_top_k.png)

Si se promociona el 10% de canciones mejor rankeadas por el modelo final, el **77,4%** es realmente top 20%, frente a 20,6% al azar (**lift de 3,7 veces**). Los modelos no lineales superan a Ridge sobre todo en el tramo alto del ranking.

### 9.3 Importancia de variables

![Importancia de variables por permutación](../images/08_importancia_variables.png)

Con importancia por permutación (las 114 columnas de género se permutan juntas), el **género** es por lejos la variable más importante: el R² cae ~0,92 sin él. Los atributos de audio (`loudness`, `energy`, `duracion_min`, `acousticness`) aportan de forma secundaria, ajustando la predicción dentro de cada género. `n_generos` ya casi no aporta en el modelo final (~0,002), porque esa información queda dentro de las componentes PCA. `key`, `mode` y `time_signature` prácticamente no aportan.

### 9.4 Modelo complementario: clasificación del top 20% (cuantil 80)

La pregunta de negocio planteada directamente es: ¿la canción estará en el top 20% de popularidad (≥ 54)? Las clases están desbalanceadas (80/20), por lo que se usan pesos balanceados.

| Modelo | ROC-AUC | PR-AUC | Accuracy | Precisión | Recall | F1 |
|---|---|---|---|---|---|---|
| Regresión logística (`C = 10`) | 0,863 | 0,615 | 0,748 | 0,442 | 0,842 | 0,580 |
| **Gradient Boosting + PCA** | **0,901** | **0,720** | 0,811 | 0,527 | 0,829 | 0,644 |

![Curvas ROC y matriz de confusión](../images/09_clasificacion_roc_matriz.png)

El clasificador detecta el **83% de los éxitos reales** (recall), y el 53% de las canciones que marca como top lo son (precisión, frente a 20,6% al azar). Es una configuración que prioriza no perder éxitos; el umbral puede subirse si la promoción es costosa. El *accuracy* no es buena referencia: decir siempre "no top" daría 80%.

## 10. Modelamiento no supervisado

Además del PCA (sección 7), se aplicaron dos técnicas de clustering.

### 10.1 Agrupamiento jerárquico de los 114 géneros

Se construyó un **perfil sonoro por género** (promedio de 11 atributos estandarizados de sus canciones de entrenamiento) y se aplicó **clustering jerárquico aglomerativo con enlace de Ward**. Se eligió este método porque, con solo 114 elementos, entrega un dendrograma que muestra todas las agrupaciones posibles.

![Dendrograma de géneros](../images/10_dendrograma_generos.png)

La silueta es baja y casi plana (0,18-0,24 para k entre 4 y 30): los géneros forman un continuo sonoro, sin un número natural de grupos. Se eligió **k = 12** por interpretabilidad (con k = 10 aparece un grupo de 38 géneros mezclados). La mayoría de los grupos tiene sentido musical: techno/house/trance; metal extremo; ambient/new-age/sleep; clásica/piano/ópera; ritmos brasileños; música urbana y de baile; y `comedy` sola. El algoritmo también une géneros que culturalmente no se parecen (por ejemplo, `iranian` con la música ambiental), porque solo considera el promedio de audio.

### 10.2 ¿Sirven los macro-géneros para predecir? Comparación con PCA

![Representación del género: macro-géneros vs. PCA vs. 114 columnas](../images/11_representacion_genero.png)

En una partición de validación dentro de entrenamiento y con un mismo modelo rápido se obtuvo lo siguiente: solo audio da R² = 0,23; audio + 12 macro-géneros, 0,33; audio + 89 componentes PCA, **0,53**; y audio + 114 géneros, 0,50.

- **Los macro-géneros pierden información:** géneros que suenan parecido pueden tener popularidades muy distintas (por ejemplo, `k-pop` y `j-idol`), porque la popularidad de un género es un fenómeno de mercado y cultura, no acústico.
- **El PCA reduce dimensiones sin perder información útil**, porque no fuerza a cada género a un solo grupo.
- **Decisión:** el modelo final usa PCA; los macro-géneros se usan para análisis y organización del catálogo.

### 10.3 Segmentación de canciones con K-Means

Se aplicó K-Means sobre los 9 atributos de audio **estandarizados** de las 80.327 canciones. No se usó el género, para descubrir perfiles independientes de la etiqueta. K-Means es eficiente con este volumen y entrega centroides fáciles de explicar.

![Selección de k](../images/12_seleccion_k_kmeans.png)

**Selección de k = 7:** k = 2 tiene la mejor silueta, pero solo separa "acústico vs. eléctrico". k = 7 es un máximo local de la silueta (0,194), tiene uno de los Davies-Bouldin más bajos (1,38) y desde ahí la curva del codo se aplana. La silueta baja indica fronteras difusas entre estilos, algo esperable en música.

![Perfil sonoro de los segmentos](../images/13_perfil_segmentos.png)

![Segmentos proyectados con PCA](../images/14_segmentos_pca.png)

| Segmento | % del catálogo | Popularidad media | % top 20% | Rasgo distintivo | Géneros frecuentes |
|---|---|---|---|---|---|
| Bailable y alegre | 29,7% | 39,4 | 25,1% | Alta `danceability` y `valence` | dancehall, salsa, reggaetón |
| Alta energía | 22,9% | 38,5 | 23,4% | Alta `energy`, `loudness` y `tempo` | metalcore, heavy-metal, grunge |
| Acústico melódico | 20,1% | 38,8 | 23,0% | Alta `acousticness`, baja `energy` | tango, honky-tonk, cantopop |
| Ambiental / relajación | 7,0% | 33,7 | 17,0% | Muy baja `energy` y `loudness` | new-age, sleep, ambient |
| Electrónica instrumental | 11,9% | 28,6 | 8,9% | Alta `instrumentalness` con energía | minimal-techno, detroit-techno, techno |
| Grabaciones en vivo | 7,1% | 37,4 | 11,5% | Muy alta `liveness` | pagode, sertanejo, samba |
| Contenido hablado | 1,2% | 25,1 | 2,9% | `speechiness` extrema | comedy |

![Probabilidad de éxito por segmento](../images/15_exito_por_segmento.png)

**Uso de negocio:** los tres primeros segmentos concentran el 73% del catálogo y tienen la mayor probabilidad de éxito. La electrónica instrumental, las grabaciones en vivo y el contenido hablado tienen tasas muy por debajo del promedio (~20%). Los segmentos sirven para curar playlists por momento de escucha (fiesta, entrenamiento, relajo, concentración) y para decidir entre promoción masiva y estrategias de nicho.

### 10.4 Integración: desempeño del modelo por segmento

| Segmento | Canciones (prueba) | MAE | Sesgo medio | R² |
|---|---|---|---|---|
| Bailable y alegre | 4.785 | 9,12 | -0,03 | 0,47 |
| Alta energía | 3.668 | 8,82 | -0,04 | 0,53 |
| Acústico melódico | 3.177 | 8,66 | -0,16 | 0,50 |
| Ambiental / relajación | 1.165 | 8,10 | +0,02 | 0,63 |
| Electrónica instrumental | 1.912 | 8,04 | -0,36 | 0,59 |
| Grabaciones en vivo | 1.168 | 5,83 | +0,02 | 0,62 |
| Contenido hablado | 192 | 2,54 | +0,64 | 0,78 |

El sesgo medio es cercano a 0 en todos los segmentos: el modelo no favorece ni perjudica sistemáticamente a ningún perfil sonoro. Las diferencias de MAE se explican por la distinta dispersión de la popularidad en cada segmento.

## 11. Consideraciones éticas

1. **El modelo reproduce el sesgo por género.** El género explica casi toda la predicción, y Ridge castiga con 24-29 puntos a géneros como `romance`, `iranian` o `latin`. Si se usa para decidir inversión, esos géneros recibirían menos promoción, tendrían menos reproducciones y el modelo "acertaría" en el futuro: una **profecía autocumplida** (riesgo anticipado en la EV1 y ahora confirmado con evidencia).
2. **Sesgo de construcción del dataset.** Las canciones que aparecen en varios géneros son mucho más populares (47-49 vs. 35 puntos), probablemente por cómo se armó el dataset (las canciones populares aparecen en las búsquedas de varios géneros). En el modelo final esa señal queda dentro de las componentes PCA; debe validarse antes de usarlo con canciones nuevas.
3. **Exclusión de los ceros.** El modelo no representa a las canciones sin tracción, y la eliminación se concentra en algunos géneros de nicho (19 pierden más del 30% de sus canciones). No debe usarse para descartar canciones nuevas.
4. **Subestimación de los grandes éxitos.** La regresión es conservadora con las canciones muy populares; decidir solo con el número predicho podría dejar fuera a un éxito potencial.
5. **Balance artificial del dataset.** ~1.000 canciones por género no reflejan el catálogo real de Spotify (EV1).
6. **Privacidad.** No hay datos personales de usuarios; el impacto ético recae sobre artistas y géneros.

**Mitigaciones propuestas:** usar el modelo como apoyo y no como criterio único; reservar una cuota de inversión para géneros y artistas emergentes; monitorear periódicamente el error y las tasas de recomendación por género y segmento; reentrenar con datos recientes y representativos del catálogo real; y evitar optimizar solo popularidad en contenidos asociados a estados emocionales negativos (EV1).

## 12. Conclusiones y recomendaciones

**Conclusiones:**
1. La reestructuración a una fila por canción (*multi-hot*), la eliminación de ceros (con su análisis de impacto) y la división agrupada por canción entregan una evaluación honesta, sin fuga por canciones repetidas.
2. **PCA:** los 114 géneros no tienen direcciones dominantes, por lo que se eligieron **89 componentes con el criterio del 90% de varianza**. Con ellas el modelo mejora y usa 105 variables en vez de 130.
3. **Gradient Boosting + PCA** es el modelo final: MAE de 8,4 puntos (44% menos que la línea base) y R² de 0,54. Gana en validación cruzada a Ridge, Random Forest y Gradient Boosting sin PCA, y es el modelo de árboles más rápido y liviano.
4. Como herramienta de priorización, el modelo es valioso: el 77% de su top 10% es realmente top 20% (3,7 veces el azar). La clasificación top 20% alcanza ROC-AUC de 0,901.
5. La popularidad se explica sobre todo por el **género** (mercado), no por el sonido. Agrupar géneros por similitud sonora reduce la capacidad predictiva, mientras que el PCA la conserva.
6. K-Means identifica 7 segmentos sonoros con tasas de éxito entre 2,9% y 25,1%, útiles para estrategia de playlists y promoción.
7. El R² de ~0,5 indica que cerca de la mitad de la popularidad depende de factores externos al dataset (marketing, fama del artista, playlists editoriales, fecha de lanzamiento).

**Recomendaciones de negocio:**
- Usar el **ranking** para preseleccionar canciones a promocionar y la **clasificación top 20%** como alerta temprana, siempre con revisión humana.
- Concentrar la promoción masiva en los segmentos "Bailable y alegre", "Alta energía" y "Acústico melódico"; usar estrategias de nicho para electrónica instrumental, grabaciones en vivo y contenido hablado.
- Incorporar variables externas (seguidores del artista, fecha de lanzamiento, presencia en playlists editoriales) para mejorar el modelo.
- Aplicar las mitigaciones éticas antes de cualquier uso real.

## 13. Reproducibilidad

**Estructura del proyecto:**

```
Spotify-Tracks-Dataset/
├── data/raw/dataset.csv                     # datos originales
├── data/processed/canciones_procesadas.csv  # generado por el notebook 02
├── docs/informe_tecnico.md                  # este informe
├── notebooks/01_analisis_spotify.ipynb      # EDA sin ceros (incluye el antes/después de eliminarlos)
├── notebooks/02_modelamiento_spotify.ipynb  # EV2: PCA, modelamiento y evaluación
├── models/                                  # modelos .joblib y metricas.json
├── images/                                  # figuras de este informe
├── README.md
└── requirements.txt
```

**Ejecución:**

```bash
pip install -r requirements.txt
jupyter notebook notebooks/01_analisis_spotify.ipynb     # EDA (menos de 1 minuto)
jupyter notebook notebooks/02_modelamiento_spotify.ipynb  # modelamiento (5-9 minutos)
```

- Todos los procesos aleatorios usan la semilla `42`, por lo que los resultados son reproducibles.
- El notebook 02 es autocontenido: parte de `data/raw/dataset.csv`, reproduce la limpieza de la EV1 y regenera `models/`, `data/processed/` y sus figuras en `images/`. El notebook 01 genera las figuras `images/eda_*.png`.
- Funciona en local (VS Code / Jupyter) y en Google Colab (pide subir el CSV).
- Versiones utilizadas: Python 3.13, pandas 3.0.5, numpy 2.5.3, scipy 1.18.1, scikit-learn 1.9.1, matplotlib 3.11.2, seaborn 0.13.2. Con otras versiones de scikit-learn, las cifras pueden variar levemente en los decimales.

**Artefactos exportados:**

| Archivo | Contenido |
|---|---|
| `models/modelo_regresion_popularidad.joblib` | Modelo final: *pipeline* con PCA de géneros (89 componentes) + Gradient Boosting. Recibe las 130 columnas originales |
| `models/modelo_clasificacion_top20.joblib` | Clasificador top 20% (misma configuración con PCA) |
| `models/kmeans_segmentos.joblib` | Escalador + K-Means + nombres de los 7 segmentos |
| `models/metricas.json` | Métricas, hiperparámetros, componentes PCA, KPIs, lista de variables y macro-géneros |
| `data/processed/canciones_procesadas.csv` | Una fila por canción (sin ceros), con conjunto, segmento y macro-géneros |