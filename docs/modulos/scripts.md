# Scripts de dataset y árbol de decisión

!!! tip "Importación"
    Para preparar `data/train` y `data/test` desde los datasets públicos, ver
    [Importación de datasets públicos](#importacion-de-datasets-publicos-import_public_datasetpy).

## Propósito

Dos scripts de `scripts/` que generan la comparación **reglas vs árbol de decisión**:

1. `extract_dataset.py` convierte las imágenes de `data/<split>/` en un CSV de características.
2. `train_tree.py` entrena un árbol (`max_depth=3`, `random_state=42`) con el CSV de train,
   lo evalúa en test y lo compara con `classify_rules` sobre el mismo test.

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
muestra esta estructura.

## Uso

```bash
python scripts/extract_dataset.py --split train   # → data/features_train.csv
python scripts/extract_dataset.py --split test    # → data/features_test.csv
python scripts/train_tree.py                      # → docs/results/
```

Las imágenes cuya segmentación falla se registran en `data/extract_<split>.log` y se omiten.

## Columnas del CSV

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

## Resultados en `docs/results/`

`matriz_confusion_arbol.png`, `reporte_arbol.md`, `importancia_caracteristicas.md`,
`arbol.txt`, `arbol.png` y `comparacion.md` (tabla reglas vs árbol con el recall de
`no_comestible` destacado).

## Decisiones de diseño

- **Sin umbrales nuevos:** los rangos de color y el umbral de manchas vienen de
  `config/thresholds.yaml`; el kernel de la apertura de manchas reutiliza
  `segmentation.morph_kernel`. Solo `max_depth` (`banana.classifier.TREE_MAX_DEPTH`) y la
  semilla 42 son constantes de los scripts.
- **El árbol usa las columnas de este CSV**, no `banana.classifier.train_tree`, que espera
  otras columnas (`hue_mean`, `green_ratio`, ...). No se modifica `classifier.py`.
- **Reglas sobre el CSV:** `classify_rules` solo usa verde, marrón y oscuro, que están en el
  CSV; los estadísticos HSV no usados se rellenan con 0.0.
- **Solo `BananaPipeline`:** los scripts obtienen HSV, máscara y características de
  `BananaPipeline.run`.

## Importación de datasets públicos (`import_public_dataset.py`)

Convierte las descargas de `data/raw/` en `data/train/`, `data/test/` y `data/test_dificil/`
con las tres clases del proyecto. Todo lo configurable (fuentes, mapeo de clases, roles y
valores de los filtros) vive en `config/dataset_mapping.yaml`; las fuentes y decisiones de
mapeo se explican en `docs/datasets.md`.

### Uso

```bash
python scripts/import_public_dataset.py --dry-run       # evalúa y resume; no escribe nada
python scripts/import_public_dataset.py                 # importa
# ...revisión visual: borrar a mano lo que no sirva en data/train y data/test...
python scripts/import_public_dataset.py --solo-resumen  # recuenta y rehace las hojas
```

Opciones: `--config` (YAML de mapeo), `--data-dir` (por defecto `data`) y `--raw-dir`
(por defecto `<data-dir>/raw`).

### Formatos de fuente

| `formato` | Estructura | De dónde sale la etiqueta |
|---|---|---|
| `carpetas` | `<carpeta>/<etiqueta>/*.jpg` | Nombre de la subcarpeta (las no mapeadas se ignoran) |
| `yolo` | `images/<particion>/*` y `labels/<particion>/*.txt` | Primer número de cada línea; si se mezclan clases → `etiqueta_ambigua` |
| `roboflow_csv` | `<particion>/*.jpg` y `<particion>/_classes.csv` | Columna one-hot con valor 1 |

Cada etiqueta se mapea a una clase y, opcionalmente, a un rol distinto del de la fuente
(`ripe: {clase: comestible, rol: prueba_dificil}`).

### Qué hace, en orden

1. **Filtros por nombre**: patrones como `aug_*`, `* - copy*` y las aumentaciones de Kaggle
   (`rotated_by_*`, `saltandpepper_*`, `translation_*`, `vertical_flip_*`).
2. **Tamaño y resolución**: `min_kb` y `min_lado_px` (con excepciones por fuente; las de
   Roboflow son 416x416 muy comprimidas).
3. **Fondo uniforme** (solo en `calibracion` y `prueba`): se mide una franja del 5 % en los
   bordes, se ignoran los píxeles negros de relleno de una rotación y se exige que la mayor
   parte del borde se parezca a su color mediano, que ese color sea poco saturado (S) y
   claro (V). En HSV de OpenCV, S y V van de 0 a 255.
4. **Duplicados por identificador** (Roboflow): de las versiones `*.rf.<hash>` de una misma
   foto se queda la que tiene menos relleno negro (la menos girada).
5. **Duplicados por hash perceptual**: dHash de 16x16 = 256 bits, comparando también giros
   de 90° y espejos. Las fuentes de calibración se procesan primero: si una imagen de prueba
   es casi igual a una de calibración, se descarta la de **prueba** (`duplicado_entre_roles`).
6. **Recorte de balance** opcional por (rol, clase, fuente), con semilla fija.
7. **Copia** como `<clase>_<fuente>_<n>.jpg` (JPEG, lado mayor máximo 1280 px).

### Salidas

| Archivo | Contenido |
|---|---|
| `data/<train\|test\|test_dificil>/<clase>/*.jpg` | Imágenes aceptadas |
| `data/manifest.csv` | Una fila por imagen candidata: ruta original y nueva, fuente, etiqueta original, clase, rol, hash, tamaño, medidas de fondo y `motivo_descarte` |
| `data/review/<carpeta>_<clase>_contacto_<k>.jpg` | Hojas de contacto; cada miniatura lleva `<fuente>_<n>` para encontrar el archivo |
| `data/review/resumen.md` | Conteos por carpeta, clase y fuente; **estilo por clase** (tamaño, kB, brillo del fondo) para la regla 6; descartes por motivo; avisos |
| `data/import.log` | Registro de la última ejecución |

Avisos: clases con menos de 60 imágenes en train o 30 en test, y proporción entre clases
peor que 2:1 dentro de un rol (valores en `avisos` del YAML).

### Idempotencia y revisión manual

- Ejecutarlo de nuevo con la misma configuración no cambia nada (no sobrescribe archivos).
- Si borras una imagen en la revisión visual, la siguiente ejecución la marca como
  `revision_manual` en el manifest y **no** la vuelve a copiar.
- Si cambias la configuración de forma que un nombre de destino apuntaría a otra imagen, el
  script se detiene sin escribir nada. Para reimportar desde cero borra `data/train`,
  `data/test`, `data/test_dificil` y `data/manifest.csv`.

### Motivos de descarte

`patron_excluido:<patrón>`, `archivo_pequeno`, `ilegible`, `resolucion_baja`,
`fondo_relleno`, `fondo_no_uniforme`, `fondo_saturado`, `fondo_oscuro`, `sin_etiqueta`,
`etiqueta_vacia`, `etiqueta_ambigua`, `etiqueta_no_mapeada:<id>`, `duplicado_id:<archivo>`,
`duplicado:<archivo>`, `duplicado_entre_roles:<archivo>`, `recorte_balance` y
`revision_manual`.

## Referencia

::: extract_dataset

::: train_tree

::: import_public_dataset
