# Scripts de calibración, entrenamiento y evaluación

## Propósito

Cinco scripts de `scripts/` cubren el ciclo completo de datos → umbrales → resultados.
Todos usan `BananaPipeline`, leen los umbrales de `config/thresholds.yaml` y nunca
modifican ese archivo por su cuenta. El orden en que se ejecutan y su justificación están en
[Metodología](../metodologia.md).

| Script | Qué hace | Lee | Escribe |
|---|---|---|---|
| `calibrate.py` | Histogramas y estadísticas HSV por clase; propone rangos | `data/train/` | `docs/img/` |
| `tune_thresholds.py` | Busca umbrales de clasificación con rejilla y validación cruzada | `data/train/` | `config/thresholds.proposed.yaml`, `docs/results/tuning.md` |
| `extract_dataset.py` | Convierte las imágenes de un split en un CSV de características | `data/<split>/` | `data/features_<split>.csv` |
| `train_tree.py` | Entrena el árbol, lo evalúa en test y lo compara con las reglas | `data/features_*.csv` | `docs/results/` |
| `evaluate.py` | Evalúa el clasificador de reglas sobre un dataset etiquetado | `data/test/` | `docs/results/` |

!!! warning "Qué conjunto puede leer cada script"
    `calibrate.py` y `tune_thresholds.py` trabajan **solo con `data/train/`** y nunca leen
    `data/test/`. `evaluate.py` y la parte de evaluación de `train_tree.py` son los únicos
    que miden sobre `test`, y no se debe volver a ajustar nada mirando esos resultados.

## Estructura de datos esperada

```text
data/
  train/
    inmaduro/*.jpg|png
    comestible/*.jpg|png
    no_comestible/*.jpg|png
  test/
    (misma estructura)
```

Si falta la carpeta o no hay imágenes, los scripts terminan con código 1 y un mensaje que
muestra esta estructura. Los datasets de origen están en [Datasets](../datasets.md).

## `calibrate.py`: mirar los datos y proponer rangos

Segmenta cada imagen de `data/train/<clase>/`, calcula la media, la mediana y los
percentiles 5 y 95 de H, S y V dentro de la máscara y guarda los histogramas por clase.
Imprime una propuesta de rangos HSV y umbrales; **no** sobrescribe `config/thresholds.yaml`.

```bash
python scripts/calibrate.py --dataset data/train
python scripts/calibrate.py --dataset data/train --output propuesta.yaml
```

| Opción | Por defecto | Significado |
|---|---|---|
| `--dataset` | `data/train` | Carpeta etiquetada a analizar |
| `--config` | `config/thresholds.yaml` | Configuración con la que se segmenta |
| `--img-dir` | `docs/img` | Dónde se guardan los histogramas (`hsv_por_clase.png`) |
| `--output` | ninguno | Guarda la propuesta en este YAML para revisión |

## `tune_thresholds.py`: ajustar los umbrales de clasificación

Evalúa una rejilla de `no_comestible_brown_ratio_min`, `no_comestible_dark_ratio_min` e
`inmaduro_green_ratio_min` con **validación cruzada estratificada de 5 particiones** sobre
`data/train/`, y elige la combinación que maximiza la puntuación

```text
score = F1_macro + 0.05 · recall(no_comestible) − 2.0 · max(0, 0.90 − recall(no_comestible))
```

Las características se calculan una sola vez y se guardan en `data/features_train.csv`;
`--refresh` fuerza a recalcularlas.

```bash
python scripts/tune_thresholds.py
python scripts/tune_thresholds.py --refresh --min-recall 0.92
```

| Opción | Por defecto | Significado |
|---|---|---|
| `--data-dir` | `data` | Carpeta que contiene `train/` |
| `--config` | `config/thresholds.yaml` | Configuración base |
| `--proposed-yaml` | `config/thresholds.proposed.yaml` | Dónde escribe la propuesta |
| `--report` | `docs/results/tuning.md` | Informe con la tabla y la justificación |
| `--refresh` | desactivado | Reextrae el CSV de características |
| `--min-recall` | `0.90` | Recall mínimo de `no_comestible` antes de penalizar |
| `--penalty-weight` | `2.0` | Peso de la penalización por debajo de ese recall |

El resultado es una **propuesta**: el equipo la revisa y copia a mano a
`config/thresholds.yaml`.

## `extract_dataset.py` y `train_tree.py`: árbol de decisión

1. `extract_dataset.py` convierte las imágenes de `data/<split>/` en un CSV de características.
2. `train_tree.py` entrena un árbol (`max_depth=3`, `random_state=42`) con el CSV de train,
   lo evalúa en test y lo compara con `classify_rules` sobre el mismo test.

```bash
python scripts/extract_dataset.py --split train   # → data/features_train.csv
python scripts/extract_dataset.py --split test    # → data/features_test.csv
python scripts/train_tree.py                      # → docs/results/
```

Las imágenes cuya segmentación falla se registran en `data/extract_<split>.log` y se omiten.

### Columnas del CSV

| Columna | Significado |
|---|---|
| `ruta`, `etiqueta` | Imagen y carpeta de clase (`inmaduro`, `comestible`, `no_comestible`) |
| `pct_verde`, `pct_amarillo`, `pct_marron` | Proporción de píxeles del plátano en cada rango HSV de `features` |
| `pct_oscuro` | Proporción con V menor que `features.dark_spot_value_max` |
| `n_manchas` | Número de manchas oscuras (componentes conexas tras una apertura morfológica) |
| `area_manchas_pct` | Área de esas manchas respecto al plátano |
| `other_ratio` | Proporción fuera de verde, amarillo y marrón |

Todas las `pct_*`, `area_manchas_pct` y `other_ratio` son **fracciones en [0, 1]**, igual que
en `FeatureSet` (no porcentajes 0-100). En el HSV de OpenCV, H va de 0 a 179.

## `evaluate.py`: evaluar el clasificador de reglas

Recorre `data/test/<clase>/*`, ejecuta el pipeline y calcula exactitud, precision, recall y
F1 por clase y la matriz de confusión, destacando el recall de `no_comestible`.

```bash
python scripts/evaluate.py --dataset data/test
```

| Opción | Por defecto | Significado |
|---|---|---|
| `--dataset` | `data/test` | Carpeta etiquetada a evaluar |
| `--config` | `config/thresholds.yaml` | Configuración que se evalúa (útil para comparar `thresholds.proposed.yaml`) |
| `--out-dir` | `docs/results` | Carpeta de salida de informes, matriz y errores |
| `--report` | ninguno | Si se indica, guarda en este CSV la predicción de **todas** las imágenes |

Genera `matriz_confusion_reglas.png`, `metricas_reglas.csv`, `reporte_reglas.md`,
`errores_reglas.csv` (imágenes mal clasificadas con su `FeatureSet`) y copia hasta 12 de las
peores imágenes en `errores/`.

## Resultados en `docs/results/`

| Archivo | Lo genera | Contenido |
|---|---|---|
| `reporte_reglas.md`, `metricas_reglas.csv`, `matriz_confusion_reglas.png`, `errores_reglas.csv`, `errores/` | `evaluate.py` | Métricas del clasificador de reglas y sus errores |
| `reporte_arbol.md`, `matriz_confusion_arbol.png`, `arbol.txt`, `arbol.png`, `importancia_caracteristicas.md`, `comparacion.md` | `train_tree.py` | Árbol, sus métricas y la tabla reglas contra árbol (con el recall de `no_comestible` destacado) |
| `tuning.md`, `../../config/thresholds.proposed.yaml` | `tune_thresholds.py` | Informe del ajuste y propuesta de umbrales |

La lectura de estos resultados está en [Resultados](../resultados.md).

## Decisiones de diseño

- **Sin umbrales nuevos:** los rangos de color y el umbral de manchas vienen de
  `config/thresholds.yaml`; el kernel de la apertura de manchas reutiliza
  `segmentation.morph_kernel`. Solo `max_depth` (`banana.classifier.TREE_MAX_DEPTH`), la
  semilla 42 y los parámetros de la rejilla son constantes de los scripts.
- **El ajuste nunca toca el archivo oficial:** `tune_thresholds.py` y `calibrate.py` solo
  proponen; el cambio de `config/thresholds.yaml` lo decide una persona.
- **Caché de características:** extraer características es lo más lento, así que el ajuste lo
  hace una vez y reutiliza `data/features_train.csv`.
- **El árbol usa las columnas de este CSV**, no `banana.classifier.train_tree`, que espera
  otras columnas (`hue_mean`, `green_ratio`, ...). No se modifica `classifier.py`.
- **Reglas sobre el CSV:** `classify_rules` solo usa verde, marrón y oscuro, que están en el
  CSV; los estadísticos HSV no usados se rellenan con 0.0.
- **Solo `BananaPipeline`:** los scripts obtienen HSV, máscara y características de
  `BananaPipeline.run`.

## Referencia

::: extract_dataset

::: train_tree

::: calibrate

::: tune_thresholds

::: evaluate
