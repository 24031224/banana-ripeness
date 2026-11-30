# Metodología

Cómo se pasó de un clasificador con umbrales de partida a uno calibrado y evaluado, y cómo
repetir el proceso. Los datos y sus fuentes están en [Datasets](datasets.md); los números
resultantes, en [Resultados](resultados.md).

## Visión general

```mermaid
flowchart TD
    D[Datasets públicos] --> F[Filtrado: fondo uniforme, sin aug_, sin duplicados]
    F --> TR[(data/train)]
    F --> TE[(data/test)]
    TR --> CAL[calibrate.py<br/>histogramas HSV por clase]
    CAL --> RNG[Rangos HSV de verde, amarillo y marrón]
    TR --> TUN[tune_thresholds.py<br/>rejilla + validación cruzada 5]
    TUN --> PROP[thresholds.proposed.yaml]
    PROP -->|revisión del equipo| Y[(config/thresholds.yaml)]
    RNG --> Y
    TR --> EXT[extract_dataset.py] --> TREE[train_tree.py<br/>árbol max_depth=3]
    Y --> EVA[evaluate.py]
    TE --> EVA
    TE --> TREE
    EVA --> RES[docs/results/]
    TREE --> RES
```

## Reglas de validez

Estas reglas existen para que las métricas finales sean creíbles:

1. **Nunca se calibra ni se entrena con `data/test/`.** `tune_thresholds.py` solo lee
   `data/train/`; `data/test/` se usa únicamente en la evaluación final.
2. **El conjunto de prueba viene de fuentes distintas** a las de calibración
   (ver [Datasets](datasets.md)).
3. **Fondo uniforme, sin imágenes aumentadas y sin duplicados** en ambos conjuntos.
4. **Todos los umbrales viven en `config/thresholds.yaml`.** El código no contiene números
   mágicos; cada cambio de umbrales se justifica con un informe.
5. **Semillas fijas** (`random_state=42`) en la validación cruzada y en el árbol, para poder
   reproducir los resultados.

## Procedimiento reproducible

Desde la raíz del repositorio, con `data/train/` y `data/test/` ya organizados:

```bash
# 1. Mirar los datos: histogramas y estadísticas HSV por clase
python scripts/calibrate.py --dataset data/train

# 2. Buscar umbrales de clasificación (solo lee data/train)
python scripts/tune_thresholds.py

# 3. Revisar config/thresholds.proposed.yaml y copiar a mano lo acordado
#    a config/thresholds.yaml

# 4. Extraer características y entrenar el árbol de comparación
python scripts/extract_dataset.py --split train
python scripts/extract_dataset.py --split test
python scripts/train_tree.py

# 5. Evaluar el clasificador de reglas sobre el conjunto de prueba
python scripts/evaluate.py --dataset data/test
```

Salidas: los histogramas van a `docs/img/`; los informes, matrices de confusión y errores,
a `docs/results/`. El detalle de cada script está en [Scripts](modulos/scripts.md).

## Calibración de los rangos HSV

`calibrate.py` calcula, para cada clase, la media, la mediana y los percentiles 5 y 95 de
los canales H, S y V dentro de la máscara del plátano, y dibuja sus histogramas:

![Histogramas HSV por clase](img/hsv_por_clase.png)

Con esas estadísticas se fijaron los rangos de color de `config/thresholds.yaml`
(`features.green`, `features.yellow` y `features.brown`). Recuerda que **OpenCV usa H en
0-179** (grados / 2), y S y V en 0-255.

## Ajuste de umbrales de clasificación

`tune_thresholds.py` busca los tres umbrales que deciden la clase:

| Umbral | Efecto | Valores explorados |
|---|---|---|
| `no_comestible_brown_ratio_min` | Fracción de marrón desde la cual es *No comestible* | 0.10 a 0.60, paso 0.02 |
| `no_comestible_dark_ratio_min` | Fracción de manchas oscuras desde la cual es *No comestible* | 0.04 a 0.40, paso 0.02 |
| `inmaduro_green_ratio_min` | Fracción de verde desde la cual es *Inmaduro* | 0.10 a 0.60, paso 0.02 |

Son 26 × 19 × 26 = 12 844 combinaciones. Cada una se evalúa con **validación cruzada
estratificada de 5 particiones** sobre `data/train/`, y se elige la de mayor puntuación:

```text
score = F1_macro + 0.05 · recall(no_comestible) − 2.0 · max(0, 0.90 − recall(no_comestible))
```

El último término penaliza con fuerza cualquier combinación cuyo recall de *No comestible*
baje de 0.90. El resultado se escribe en `config/thresholds.proposed.yaml` (no sobrescribe
el archivo oficial) y el informe en `docs/results/tuning.md`.

### Por qué se prioriza el recall de «No comestible»

Los dos errores no cuestan lo mismo. Declarar *Comestible* un plátano en mal estado es el
error grave (un falso negativo de *No comestible*); declarar *No comestible* uno que estaba
bien es una falsa alarma que solo desperdicia fruta. Por eso la función objetivo prefiere
detectar casi todos los plátanos malos aunque aumenten las falsas alarmas, y esa métrica se
destaca en todos los informes.

## Árbol de decisión como punto de comparación

El árbol (`DecisionTreeClassifier`, `max_depth=3`, `random_state=42`) se entrena **solo con
`train`** a partir de las características que extrae `extract_dataset.py`, y se evalúa en
`test` junto a las reglas. No sustituye al clasificador de la app: sirve para comprobar que
los umbrales calibrados a mano coinciden con lo que un método aprendido descubre por sí
solo, y para detectar reglas que faltan (ver [Resultados](resultados.md#comparacion-reglas-contra-arbol)).

## Cómo se interpreta una mejora

Antes de dar por buena una mejora, comprobar:

- que el recall de *No comestible* no empeora;
- que la mejora se mantiene en `data/test/`, no solo en la validación cruzada de `train`;
- que no se calibró mirando los errores de `test`;
- que las métricas no salen "demasiado perfectas" (señal de duplicados entre conjuntos o de
  que el modelo aprende el estilo de la imagen en vez de la madurez).
