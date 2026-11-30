# Datasets

El proyecto **no usa fotos propias**: la calibración, el entrenamiento del árbol y la
evaluación final se hicieron con imágenes de **datasets públicos**. Esta página registra de
dónde salió cada imagen, cómo se filtró y cómo se asignó su clase, para que los resultados
sean reproducibles y los datos estén debidamente atribuidos.

## Fuentes

| Fuente | Licencia | Rol en el proyecto | Imágenes usadas |
|---|---|---|---:|
| [BananaID](https://data.mendeley.com/datasets/h6n5srjjyw) (Mendeley Data) | CC BY 4.0 | Calibración y entrenamiento | 900 en `train` (300 por clase) |
| [Fruit Ripeness: Unripe, Ripe and Rotten](https://www.kaggle.com/datasets/leftin/fruit-ripeness-unripe-ripe-and-rotten) (Kaggle, `leftin`) | CC BY-SA 4.0 | Calibración y entrenamiento | 375 en `train` (163 `comestible`, 212 `no_comestible`) |
| [Annotated Banana Ripeness Stage Dataset](https://data.mendeley.com/datasets/56c75hvm7r) (`BANANA_DATASET75`, Mendeley Data) | CC BY 4.0 | **Prueba externa principal** | 779 en `test` (266 `inmaduro`, 265 `comestible`, 248 `no_comestible`) |
| [Roboflow: banana-ripeness-4nbk9](https://universe.roboflow.com/rizkynli/banana-ripeness-4nbk9) | CC BY 4.0 | Prueba complementaria y `test_dificil` | 46 en `test` (22 `inmaduro`, 24 `no_comestible`) y 81 en `test_dificil` |

!!! info "Por qué las fuentes de calibración y de prueba son distintas"
    Si el conjunto de prueba viniera de la misma fuente que el de calibración, las imágenes
    de ambos se parecerían demasiado (misma cámara, mismo fondo, a menudo variantes de la
    misma foto) y las métricas saldrían infladas. Calibrar con BananaID y *leftin* y medir
    con *Annotated Banana Ripeness Stage* y *Roboflow* permite afirmar que el sistema
    funciona sobre imágenes que **no vio** al ajustar los umbrales.

## Particiones

| Carpeta | Total | `inmaduro` | `comestible` | `no_comestible` | Uso |
|---|---:|---:|---:|---:|---|
| `data/train/` | 1 275 | 300 | 463 | 512 | Calibrar rangos HSV, ajustar umbrales y entrenar el árbol |
| `data/test/` | 825 | 288 | 265 | 272 | Evaluación final (nunca se usa para ajustar) |
| `data/test_dificil/` | 81 | 0 | 42 | 39 | Conjunto complementario de casos difíciles (no incluido en el informe de resultados) |
| `data/samples/` | 3 | 1 | 1 | 1 | Muestras versionadas para la demo de la app |

Composición de `train` por fuente: `inmaduro` sale íntegramente de BananaID;
`comestible` = 300 de BananaID + 163 de *leftin*; `no_comestible` = 300 de BananaID + 212
de *leftin*. BananaID aporta las tres clases en la misma cantidad, lo que reduce el riesgo
de que el modelo aprenda el estilo de una fuente en vez de la madurez del plátano.

!!! note "Cifra del informe de ajuste"
    `docs/results/tuning.md` registra **1 265** muestras (502 `no_comestible`) y no 1 275
    (512). Las imágenes cuya segmentación falla se registran en `data/extract_train.log` y
    se omiten al extraer características (ver [scripts](modulos/scripts.md)).

## Mapeo de clases

Cada fuente usa sus propias etiquetas. Se unificaron así:

| Etiqueta original | Clase del proyecto |
|---|---|
| `unripe`, verde | `inmaduro` |
| `ripe`, maduro, `fresh` | `comestible` |
| `rotten`, `overripe` | `no_comestible` |

!!! warning "Decisión que condiciona los resultados"
    Los plátanos **sobremaduros** (`overripe`) se asignaron a `no_comestible`. Es una
    decisión de criterio, no un hecho: un plátano muy maduro con muchas manchas puede ser
    comestible. Esa frontera ambigua explica buena parte de los errores del clasificador
    (ver [Resultados](resultados.md#analisis-de-errores)).

## Criterios de filtrado

Antes de usarlas, las imágenes se filtraron para que el pipeline clásico pueda
segmentarlas:

1. **Fondo uniforme.** La segmentación se basa en el color del plátano y asume un fondo
   liso; imágenes con tiendas, árboles, manos o mesas se descartaron.
2. **Sin imágenes aumentadas.** Se descartaron las variantes sintéticas (archivos
   `aug_...`: giradas, recortadas o con rayas de color), porque distorsionan el color y
   duplican fotos.
3. **Sin duplicados.** Se eliminaron imágenes repetidas o casi idénticas para que no haya
   fuga de información entre `train` y `test`.

## Estructura en disco

Los scripts esperan esta estructura (las carpetas `data/train`, `data/test` y
`data/test_dificil` **no se versionan**; están en `.gitignore`, salvo `data/samples/`):

```text
data/
  train/          inmaduro/  comestible/  no_comestible/
  test/           inmaduro/  comestible/  no_comestible/
  test_dificil/   comestible/  no_comestible/
  samples/        una imagen por clase (sí versionada)
```

Para reproducir el experimento hay que descargar las fuentes de la tabla, aplicar los
criterios de filtrado y mapeo anteriores y copiar el resultado a esa estructura. Después,
sigue el procedimiento de [Metodología](metodologia.md).

## Atribución

Los datasets se usan bajo sus licencias originales y deben citarse en cualquier entrega o
publicación derivada:

- BananaID. Mendeley Data. CC BY 4.0. <https://data.mendeley.com/datasets/h6n5srjjyw>
- Fruit Ripeness: Unripe, Ripe and Rotten (`leftin`). Kaggle. CC BY-SA 4.0.
  <https://www.kaggle.com/datasets/leftin/fruit-ripeness-unripe-ripe-and-rotten>
- Annotated Banana Ripeness Stage Dataset. Mendeley Data. CC BY 4.0.
  <https://data.mendeley.com/datasets/56c75hvm7r>
- banana-ripeness-4nbk9. Roboflow Universe. CC BY 4.0.
  <https://universe.roboflow.com/rizkynli/banana-ripeness-4nbk9>

La licencia CC BY-SA 4.0 de *leftin* exige compartir las obras derivadas bajo la misma
licencia; por eso las imágenes **no se redistribuyen** en este repositorio (solo se versionan
tres muestras pequeñas en `data/samples/`).
