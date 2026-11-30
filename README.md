# banana-ripeness

Clasificador de madurez de plátanos con **visión por computadora clásica** (OpenCV): espacio de color HSV, segmentación por color + morfología, extracción de características y reglas explicables (comparado frente a un árbol de decisión).

| Clase | Criterio principal |
|---|---|
| **Inmaduro** | Predomina el color verde (`green_ratio >= 0.42`) |
| **Comestible** | Predomina el amarillo, bajo marrón y pocas manchas oscuras |
| **No comestible** | Exceso de marrón (`brown_ratio >= 0.20`) o manchas oscuras (`dark_spot_ratio >= 0.28`) |

> Proyecto sin deep learning como método principal: transparente, explicable y ejecutable en CPU.

---

## Cómo funciona

```text
Imagen BGR ─▶ Preprocesamiento ─▶ Segmentación HSV ─▶ Características ─▶ Reglas ─▶ Veredicto
               (640px, blur,       (máscara 0/255 +    (H, S, V y %      (prioridad: No comestible
                gray-world, HSV)    morfología)         de color/manchas) > Inmaduro > Comestible)
```

- Todos los umbrales y rangos HSV (escala OpenCV: `H` en `0–179`, `S` y `V` en `0–255`) viven en [`config/thresholds.yaml`](config/thresholds.yaml).
- El pipeline completo se orquesta desde [`BananaPipeline`](src/banana/pipeline.py).

---

## Instalación y uso

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
```

Comandos principales:

```bash
streamlit run app/streamlit_app.py                 # demo web interactiva
pytest                                             # suite de pruebas unitarias e integración
ruff check . && ruff format --check .              # lint y formato
mkdocs serve                                       # documentación en http://127.0.0.1:8000
```

Scripts de calibración, entrenamiento y evaluación:

```bash
python scripts/calibrate.py --dataset data/train   # histogramas y estadísticos HSV
python scripts/tune_thresholds.py                  # búsqueda en rejilla CV-5 sobre train
python scripts/extract_dataset.py --split train    # extrae data/features_train.csv
python scripts/extract_dataset.py --split test     # extrae data/features_test.csv
python scripts/train_tree.py                       # entrena árbol (max_depth=3) y compara
python scripts/evaluate.py --dataset data/test     # matriz, métricas y errores de reglas
```

---

## Datos

Los conjuntos de calibración/entrenamiento y prueba provienen de **fuentes públicas distintas** (sin mezclar splits ni calibrar sobre `test`), filtrados para conservar fondos uniformes, descartar imágenes aumentadas (`aug_...`) y eliminar duplicados (detalle completo en `docs/datasets.md`):

| Fuente | Licencia | Rol | Imágenes usadas (`train` / `test`) |
|---|---|---|---:|
| [BananaID](https://data.mendeley.com/datasets/h6n5srjjyw) | CC BY 4.0 | Calibración / entrenamiento | `900` en `train` (`300` por clase) |
| [Kaggle: Fruit Ripeness (leftin)](https://www.kaggle.com/datasets/leftin/fruit-ripeness-unripe-ripe-and-rotten) | CC BY-SA 4.0 | Calibración / entrenamiento | `375` en `train` (`163` comestible, `212` no_comestible) |
| [Annotated Banana Ripeness Stage (`BANANA_DATASET75`)](https://data.mendeley.com/datasets/56c75hvm7r) | CC BY 4.0 | **Prueba externa principal** | `779` en `test` (`266` / `265` / `248`) |
| [Roboflow: banana-ripeness-4nbk9](https://universe.roboflow.com/rizkynli/banana-ripeness-4nbk9) | CC BY 4.0 | Prueba complementaria y `test_dificil` | `46` en `test` (`22` inmaduro, `24` no_comestible) + `81` en `test_dificil` |

Resumen de particiones locales en `data/` (ignoradas por git salvo `data/samples/`):
- `data/train/`: **1,275** (`300` inmaduro / `463` comestible / `512` no_comestible).
- `data/test/`: **825** (`288` inmaduro / `265` comestible / `272` no_comestible).
- `data/test_dificil/`: **81** (`42` comestible / `39` no_comestible).
- `data/samples/`: **3** muestras versionadas (`1` por clase).

Mapeo de clases aplicado: *unripe/verde* → `inmaduro`; *ripe/maduro/fresh* → `comestible`; *rotten/overripe* → `no_comestible`.

---

## Resultados (evaluación externa en `data/test`, 825 imágenes)

> **Métrica crítica — Recall de `no_comestible`:** **0.945 (94.5%)** con reglas manuales y **0.930 (93.0%)** con árbol de decisión (`0` fallos de lectura/segmentación en `test`).

| Clase | Métrica | Reglas manuales | Árbol (`max_depth=3`) |
|---|---|---:|---:|
| `inmaduro` | Precision / Recall / F1 | `1.000 / 0.882 / 0.937` | `1.000 / 1.000 / 1.000` |
| `comestible` | Precision / Recall / F1 | `0.903 / 0.528 / 0.667` | `0.917 / 0.792 / 0.850` |
| **`no_comestible`** | **Precision / Recall / F1** | `0.618 / **0.945** / 0.747` | `0.821 / **0.930** / 0.872` |
| **Global** | **Exactitud** | **0.789** | **0.910** |

Artefactos generados en [`docs/results/`](docs/results):
- Reglas: [reporte](docs/results/reporte_reglas.md), [métricas CSV](docs/results/metricas_reglas.csv), [matriz de confusión](docs/results/matriz_confusion_reglas.png) y [errores](docs/results/errores_reglas.csv).
- Comparación y árbol: [comparación reglas vs árbol](docs/results/comparacion.md), [reporte del árbol](docs/results/reporte_arbol.md), [reglas en texto](docs/results/arbol.txt), [árbol gráfico](docs/results/arbol.png), [matriz del árbol](docs/results/matriz_confusion_arbol.png) e [informe de ajuste CV-5](docs/results/tuning.md).

---

## Limitaciones y trabajo futuro

Del análisis manual de los 174 errores en `data/test` ([`docs/results/errores/`](docs/results/errores)):
1. **Podredumbre localizada o moho grisáceo (15 falsos negativos en `no_comestible`):** plátanos mayormente amarillos (`47–75%` amarillo) con daño concentrado en la punta o manchas desaturadas (`other_ratio` hasta `0.38`) no alcanzan el `20%` global de marrón ni el `28%` de oscuridad. Algunas imágenes de `rf4nbk9` además presentan bordes negros triangulares de rotación.
2. **Iluminación cálida sobre `comestible` (125 falsos positivos hacia `no_comestible`):** tonos amarillo-ámbar (`H <= 20`, `V <= 175`) caen en el rango `brown`, y las reglas actuales no verifican `yellow_ratio` como contrapeso (el árbol sí exige `pct_amarillo <= 0.623`).
3. **Sombras en `inmaduro` (34 errores hacia `no_comestible`):** al evaluarse primero la regla de `no_comestible`, sombras oscuras sobre plátanos verdes desvían la predicción.
4. **Trabajo futuro:** incorporar `yellow_ratio` o relación marrón/amarillo en las reglas de clasificación, mejorar la detección de manchas locales por densidad espacial (en lugar de solo promedio global) y validar con un lote propio en condiciones reales de cámara.

---

## Estructura del repositorio

```text
src/banana/          paquete principal: common, config, acquisition, preprocess,
                     segmentation, features, classifier, pipeline
app/                 interfaz web en Streamlit
scripts/             calibrate.py, tune_thresholds.py, extract_dataset.py,
                     train_tree.py, evaluate.py
config/              thresholds.yaml (oficial) y thresholds.proposed.yaml
tests/               pruebas unitarias y de integración (pytest)
docs/                documentación MkDocs, histogramas (docs/img/) y resultados (docs/results/)
data/samples/        muestras pequeñas versionadas (train/test están ignorados por git)
```

---

## Documentación

La documentación completa (MkDocs) se genera con `mkdocs serve` y está en [`docs/`](docs):

- [Manual de usuario](docs/usuario.md) de la aplicación.
- [Datasets](docs/datasets.md): fuentes, licencias, filtrado y mapeo de clases.
- [Metodología](docs/metodologia.md): calibración, ajuste de umbrales y validación.
- [Resultados](docs/resultados.md): métricas, comparación reglas contra árbol, errores y limitaciones.
- [Arquitectura](docs/arquitectura.md), [configuración](docs/configuracion.md) y referencia de módulos generada desde los docstrings.

---

## Contribuir y créditos

Consulta [CLAUDE.md](CLAUDE.md) y [docs/arquitectura.md](docs/arquitectura.md) para las reglas de código, type hints y formato de commits (`feat(modulo): descripción`).
Proyecto desarrollado por el equipo de 5 integrantes para la asignatura de Inteligencia Artificial.
