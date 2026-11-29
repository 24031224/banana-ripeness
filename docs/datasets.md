# Datasets

Datos públicos usados para calibrar y evaluar el clasificador. No se tomaron fotos
propias para calibración ni prueba. Las imágenes **no se suben a Git** (`data/` está
ignorado); se descargan en `data/raw/<fuente>/`.

!!! note "Estado del documento"
    Los campos marcados con _pendiente_ los completa quien descargó los datos.
    Los conteos "estimados" se calcularon a partir de los nombres de archivo de los
    CSV, no revisando las imágenes una por una.

## Resumen de fuentes y roles

| Fuente (carpeta en `data/raw/`) | Rol | Clases que aporta |
|---|---|---|
| `bananaid` (solo *Banana Ripeness Classification Dataset*) | Calibración / entrenamiento | Inmaduro, Comestible, No comestible |
| `annotated_banana_ripeness_stage` (`BANANA_DATASET75`, las tres particiones juntas) | **Prueba externa principal** | Inmaduro, Comestible, No comestible |
| `fruit_ripeness_dataset` (Kaggle, solo carpeta `test`) | Prueba externa complementaria | Comestible, No comestible |
| `banana_ripeness_4nbk9` (`valid` + `test`, solo unripe y overripe) | Prueba externa complementaria | Inmaduro, No comestible (moho) |
| `banana_ripeness_4nbk9` (ripe y rotten) | Subconjunto "difícil", se reporta aparte | Comestible, No comestible |

Regla: ninguna imagen de prueba se usa para calibrar ni entrenar, y la prueba viene de
fuentes distintas a la calibración.


## Mapeo de clases

| Fuente | Carpeta / etiqueta original | Clase del proyecto |
|---|---|---|
| bananaid | `Unripe` | Inmaduro |
| bananaid | `Half_Ripe` | Inmaduro |
| bananaid | `Ripe` | Comestible |
| bananaid | `Overripe` | No comestible |
| annotated | id `0` (`unripe_*`) | Inmaduro |
| annotated | id `1` (`ripe_*`) | Comestible |
| annotated | id `2` (`overripe_*`) | No comestible |
| Kaggle | `freshbanana` | Comestible |
| Kaggle | `rottenbanana` | No comestible |
| 4nbk9 | `unripe` | Inmaduro |
| 4nbk9 | `ripe` | Comestible |
| 4nbk9 | `overripe` | No comestible |
| 4nbk9 | `rotten` | No comestible |

Decisiones del equipo:

- `Half_Ripe` se clasifica como **Inmaduro**.
- `Overripe` (bananaid y 4nbk9) se clasifica como **No comestible**. En 4nbk9 los
  nombres de archivo de esta clase contienen `mold` (moho).

## Fuentes

### bananaID

- Uso: calibración / entrenamiento.
- Licencia: **CC BY 4.0**.
- Enlace: <https://data.mendeley.com/datasets/h6n5srjjyw>
- Autores / cita: Mutrofin, Siti; Fatichah, Chastine; Yuniarti, Anny; Setiawan, Eko (2025), “BananaID: An image dataset of banana varieties and ripeness stages in Indonesia designed for classification”, Mendeley Data, V1, doi: 10.17632/h6n5srjjyw.1
- Se usa solo la carpeta `Banana Ripeness Classification Dataset` (no aumentada).

| Clase original | Imágenes |
|---|---|
| Unripe | 410 |
| Half_Ripe | 490 |
| Ripe | 618 |
| Overripe | 450 |

Se descartan: `Augmented Banana Ripeness Classification Dataset` (gran parte tiene
ruido), y las carpetas de variedad (`Mas`, `Saba`, `Raja`, `Cavendish`, `Ambon`),
que clasifican la variedad y no la madurez.

### Kaggle: Fruit Ripeness (leftin)

- Uso: prueba externa (solo `dataset/test`, clases `freshbanana` y `rottenbanana`).
- Licencia: **CC BY-SA 4.0** (las obras derivadas deben compartirse con la misma licencia).
- Enlace: <https://www.kaggle.com/datasets/leftin/fruit-ripeness-unripe-ripe-and-rotten>
- Autores / cita: leftin
- La carpeta `fruit_fresh_and_rotten` contiene el mismo dataset (verificado por el equipo);
  se usa una sola copia. Cada copia trae además un `dataset/dataset` interno con las
  mismas imágenes: se usa solo el nivel externo.
- Naranjas y manzanas se ignoran.

| Clase original | Imágenes en `test` |
|---|---|
| freshbanana | 1583|
| rottenbanana | 2226 |

Observaciones:

- `freshbanana` son plátanos completamente amarillos (sin verdes ni podridos).
- La mayoría de las fotos tienen fondo blanco; algunas traen fondo amarillo, rosa,
  flores rosas o superficie de madera.
- `train` y `test` comparten imágenes rotadas. Por eso **solo se usa `test`** y `train`
  queda fuera.

### Roboflow: banana-ripeness-4nbk9

- Uso: prueba externa (`valid` + `test`); `train` (1682 imágenes) no se usa.
- Licencia: **CC BY 4.0**.
- Enlace: <https://universe.roboflow.com/rizkynli/banana-ripeness-4nbk9>
- Autores / cita: RizKynli. (2025, septiembre). Banana Ripeness Dataset [Conjunto de datos]. Roboflow Universe. Recuperado el 28 de noviembre de 2026, de https://universe.roboflow.com/rizkynli/banana-ripeness-4nbk9
- La clase de cada imagen está en el `_classes.csv` de cada partición.

| Partición | Imágenes | Por clase |
|---|---|---|
| valid | 160 | 40 / 40 / 40 / 40 |
| test | 80 | 20 / 20 / 20 / 20 |
| train | 1682 | 420 / 420 / 420 / 420 |

(Clases: overripe, ripe, rotten, unripe.)

Observaciones (estimadas a partir de nombres de archivo):

- Los nombres con sufijo `.rf.<hash>` son versiones aumentadas de la misma foto.
  `valid` tiene 131 fotos base distintas de 160 filas y `test` 74 de 80.
- Alrededor de 32 identificadores de foto aparecen en `valid` y en `test`, así que las
  dos particiones **no son independientes**. Se deduplica por identificador del nombre
  además de por hash.
- Fotos base únicas por clase (`valid` + `test`): unripe 45, ripe 43, overripe 44,
  rotten 41.
- `unripe` (`freshunripe`) y `overripe` (`mold`) tienen entorno limpio. `ripe` y `rotten`
  (prefijo `banana`) tienen dedos, hojas, parte del racimo, luz variable y fondos de color
  (verificado por el equipo en `test`). Por eso no sirven como prueba para esas clases y
  se reportan aparte como subconjunto difícil.
- Las fotos de 4nbk9 y bananaID están tomadas de forma distinta y no se parecen.

### Mendeley: Annotated Banana Ripeness Stage

- Uso: **prueba externa principal**, con las tres particiones (`train`, `val`, `test`) de
  `BANANA_DATASET75` juntas, porque este dataset no se usa para calibrar.
- Licencia: **CC BY 4.0**.
- Enlace: <https://data.mendeley.com/datasets/56c75hvm7r>
- Autores / cita: Rohit, Natiq-Ul-Haque; Raihan, Abu; Mim, Afia Sarkar ; Fahima Tabassum, Fahima; Haque, Aziza (2026), “Annotated Banana Ripeness Stage Dataset”, Mendeley Data, V2, doi: 10.17632/56c75hvm7r.2
- Formato YOLO (`images/` + `labels/`), pero **no hace falta recortar**: cada imagen tiene
  una sola caja y una sola clase (573 de 573 en `train`, 125 de 125 en `test`; en `val`
  120 de 121 tienen una caja y la restante tiene dos de la misma clase). La clase de la
  caja se usa como clase de la imagen completa.
- No trae `data.yaml` ni `classes.txt`. Los ids se deducen de los nombres de archivo:
  `0` = unripe, `1` = ripe, `2` = overripe.
- Se usa solo `BANANA_DATASET75`. `BANANA_DATASET` tiene las mismas imágenes salvo muy
  pocas diferencias (verificado por el equipo), así que no se usa, para no duplicar.
| Partición | Imágenes |
|---|---|
| train | 573 |
| val | 121 |
| test | 125 |
 
Por nombre de archivo (coherente con su id): unripe 273, ripe 273, overripe 270.
 
Observaciones:
 
- El fondo es blanco o claro (verificado por el equipo). La caja ocupa en promedio un
  27-29 % de la imagen.
- Los `overripe` son plátanos muy maduros, sin moho.
- Ningún nombre contiene `.rf.`, pero hay **dos colecciones mezcladas**: una con nombres
  numerados (`ripe_001`) y otra con fecha y hora (`ripe_20260308_174317`; 72 de ripe,
  53 de unripe y 21 de overripe). Esta segunda parece de ráfagas de fotos (hay nombres a
  un segundo de distancia, p. ej. `ripe_20260308_174304` y `ripe_20260308_174305`), así
  que puede haber casi-duplicados repartidos entre particiones. La independencia real de
  la prueba es menor que el conteo bruto.
- Se **excluyen**:
  - `overripe_250`, `overripe_251` y `overripe_252`: sus nombres dicen overripe pero su id
    es `1` (ripe). Revisar a ojo; si hay duda, quedan fuera.
  - Archivos con ` - Copy` en el nombre (al menos `unripe_20260308_180107 - Copy` y
    `unripe_20260308_180036 - Copy` en `train`): copias de otras imágenes.


## Filtros de importación

- Descartar archivos `aug_...` e imágenes aumentadas o con ruido.
- Descartar imágenes pequeñas (lado menor o tamaño de archivo bajo el mínimo).
- Descartar imágenes cuyo fondo no sea uniforme **y de baja saturación** (blanco o gris).
  Los valores viven en `config/dataset_mapping.yaml`, no en el código.
- Eliminar duplicados con hash perceptual comparando también las rotaciones, y en 4nbk9
  por identificador del nombre de archivo.
- Revisión visual de las hojas de contacto antes de dar por buena una clase.

## Limitaciones conocidas

- La prueba de Comestible usa plátanos uniformemente amarillos (Kaggle), así que es
  probable que esa clase salga mejor de lo que saldría con plátanos con pecas.
- Los verdes y los muy maduros tienen una sola fuente de calibración (bananaID).
- El sistema asume fondo controlado. En el subconjunto difícil de 4nbk9 se espera un
  desempeño menor, y se reporta por separado.
- `Half_Ripe` clasificado como Inmaduro: no se revisó cuántas de esas fotos tienen un
  porcentaje de verde bajo el umbral de la regla de Inmaduro.

