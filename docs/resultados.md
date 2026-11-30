# Resultados

Evaluación externa sobre `data/test/` (**825 imágenes**) de fuentes distintas a las usadas
para calibrar (ver [Datasets](datasets.md)). El proceso está descrito en
[Metodología](metodologia.md). Ninguna imagen de `test` se usó para ajustar umbrales ni para
entrenar el árbol.

!!! success "Métrica prioritaria"
    **Recall de «No comestible»: 0.945 con reglas manuales y 0.930 con árbol de decisión.**
    Es el error que más importa: dejar pasar como comestible un plátano en mal estado.

## Resumen

| Clase | Métrica | Reglas manuales | Árbol (`max_depth=3`) |
|---|---|---:|---:|
| `inmaduro` | Precision / Recall / F1 | 1.000 / 0.882 / 0.937 | 1.000 / 1.000 / 1.000 |
| `comestible` | Precision / Recall / F1 | 0.903 / 0.528 / 0.667 | 0.917 / 0.792 / 0.850 |
| **`no_comestible`** | **Precision / Recall / F1** | 0.618 / **0.945** / 0.747 | 0.821 / **0.930** / 0.872 |
| **Global** | **Exactitud** | **0.789** | **0.910** |

Sin fallos de lectura ni de segmentación en las 825 imágenes.

### Matrices de confusión

| Reglas manuales | Árbol de decisión |
|---|---|
| ![Matriz de confusión de las reglas](results/matriz_confusion_reglas.png) | ![Matriz de confusión del árbol](results/matriz_confusion_arbol.png) |

Informes completos: [reglas](results/reporte_reglas.md), [árbol](results/reporte_arbol.md)
y [métricas en CSV](results/metricas_reglas.csv).

## Ajuste de umbrales (validación cruzada en `train`)

| Umbral | Inicial | Calibrado |
|---|---:|---:|
| `no_comestible_brown_ratio_min` | 0.40 | **0.20** |
| `no_comestible_dark_ratio_min` | 0.25 | **0.28** |
| `inmaduro_green_ratio_min` | 0.35 | **0.42** |

| Métrica (CV-5 en `train`) | Inicial | Calibrado |
|---|---:|---:|
| Recall `no_comestible` | 0.845 | **0.902** |
| F1 macro | 0.920 | 0.901 |
| Exactitud | 0.910 | 0.888 |

!!! note "Es un compromiso deliberado"
    Los umbrales calibrados **bajan** el F1 macro y la exactitud en validación cruzada, pero
    suben el recall de *No comestible* de 0.845 a 0.902. La función objetivo penaliza
    cualquier recall inferior a 0.90, así que se aceptó perder algo de exactitud global a
    cambio de dejar pasar menos plátanos en mal estado. Detalle y top 10 de combinaciones en
    el [informe de ajuste](results/tuning.md).

## Comparación: reglas contra árbol

El árbol (entrenado solo con `train`) usa únicamente tres proporciones de color:
`pct_verde` (importancia 0.535), `pct_amarillo` (0.431) y `pct_marron` (0.034). Ignora las
manchas oscuras, el número de manchas y `other_ratio`.

```text
|--- pct_verde <= 0.41
|   |--- pct_amarillo <= 0.62
|   |   |--- pct_marron <= 0.18
|   |   |   |--- class: comestible
|   |   |--- pct_marron >  0.18
|   |   |   |--- class: no_comestible
|   |--- pct_amarillo >  0.62
|   |   |--- pct_verde <= 0.00
|   |   |   |--- class: comestible
|   |   |--- pct_verde >  0.00
|   |   |   |--- class: comestible
|--- pct_verde >  0.41
|   |--- class: inmaduro
```

![Árbol de decisión](results/arbol.png)

Lo que se observa al contrastarlo con las reglas manuales:

- **Inmaduro:** el árbol encuentra casi el mismo umbral de verde (0.414) que las reglas
  calibradas (0.42). El árbol obtiene recall 1.000 y las reglas 0.882 porque las reglas
  evalúan *No comestible* primero y una sombra oscura sobre un plátano verde lo desvía.
- **No comestible:** el umbral de marrón del árbol (0.175) es muy parecido al de las reglas
  (0.20), pero el árbol **añade la condición `pct_amarillo <= 0.62`**: un plátano con más de
  62 % de amarillo se considera comestible aunque tenga marrón.
- **Comestible:** esa condición extra es lo que las reglas no tienen. Por eso los plátanos
  comestibles muy amarillos con sombras o pintas que superan el 20 % de marrón caen como
  *No comestible* en las reglas (recall de `comestible` 0.528 frente a 0.792 en el árbol).

Los umbrales de verde y marrón de ambos métodos coinciden, lo que sugiere que el modelo no
está aprendiendo un atajo de estilo de la imagen. La tabla completa está en la
[comparación reglas contra árbol](results/comparacion.md) y la
[importancia de características](results/importancia_caracteristicas.md).

### ¿Cuál conviene usar?

- Si la prioridad absoluta es **no dejar pasar ningún plátano en mal estado**, las reglas
  manuales logran el mayor recall de *No comestible* (0.945 frente a 0.930), a costa de
  falsas alarmas: su precision en esa clase es 0.618.
- Para un **uso general más equilibrado**, el árbol sube la exactitud de 0.789 a 0.910 y el
  F1 de `comestible` de 0.667 a 0.850 manteniendo un recall alto de *No comestible* (0.930).

La aplicación usa las **reglas manuales**, que son totalmente explicables: cada veredicto
muestra qué regla se cumplió y con qué valores.

## Análisis de errores

Las reglas cometieron 174 errores sobre 825 imágenes. Se agrupan en tres familias; el
listado completo está en [`errores_reglas.csv`](results/errores_reglas.csv).

| Familia | Errores | Qué ocurre |
|---|---:|---|
| `comestible` clasificado como `no_comestible` | 125 | Iluminación cálida: tonos amarillo-ámbar (`H <= 20`, `V <= 175`) caen en el rango de marrón, y las reglas no usan `yellow_ratio` como contrapeso |
| `inmaduro` clasificado como `no_comestible` | 34 | La regla de *No comestible* se evalúa primero, y las sombras oscuras sobre plátanos verdes la activan |
| `no_comestible` clasificado como `comestible` | 15 | Podredumbre localizada o moho grisáceo: plátanos mayormente amarillos (47 a 75 % de amarillo) con daño concentrado en la punta o manchas desaturadas (`other_ratio` hasta 0.38) que no alcanzan el 20 % de marrón ni el 28 % de oscuridad |

Los 15 errores de la última fila son los más peligrosos. Las 12 peores copias se guardan en
`docs/results/errores/`; por ejemplo:

| | |
|---|---|
| ![Error 01](results/errores/01_real-no_comestible_pred-comestible_no_comestible_rf4nbk9_0002.jpg) | ![Error 05](results/errores/05_real-no_comestible_pred-comestible_no_comestible_annotated_0164.jpg) |

Algunas imágenes de la fuente Roboflow además presentan bordes negros triangulares
producto de una rotación en origen, lo que ensucia la segmentación.

!!! note "Parte de los errores es un problema de etiquetado"
    Como los plátanos sobremaduros se etiquetaron `no_comestible` (ver
    [Datasets](datasets.md#mapeo-de-clases)), un plátano amarillo con muchas pintas marrones
    puede ser comestible para una persona y «no comestible» para la etiqueta. Esa frontera
    ambigua infla los 125 falsos positivos de la primera familia.

## Limitaciones

1. **Solo imágenes públicas.** No se probó con fotos tomadas con una cámara propia en
   condiciones reales; el rendimiento con otra cámara o iluminación puede ser menor.
2. **Fondo uniforme requerido.** El pipeline segmenta por color y falla con fondos
   complejos o de colores parecidos al plátano.
3. **Sensibilidad a la iluminación.** Las luces cálidas desplazan el amarillo hacia el rango
   de marrón. El balance de blancos *gray world* ayuda, pero no lo resuelve del todo.
4. **Clases por reglas de color global.** Las reglas usan proporciones globales, así que
   un daño localizado pasa desapercibido (ver la familia de 15 errores).
5. **La etiqueta «No comestible» incluye sobremaduros**, una decisión de criterio y no una
   verdad objetiva.

## Trabajo futuro

- Añadir una regla que use `yellow_ratio` (o la relación marrón/amarillo) como contrapeso,
  como ya hace el árbol de forma aprendida.
- Detectar manchas locales por densidad espacial, en lugar de usar solo el promedio global.
- Evaluar con un lote propio fotografiado con cámara y luz controladas.
- Distinguir un plátano sobremaduro-comestible de uno podrido con una clase intermedia.
