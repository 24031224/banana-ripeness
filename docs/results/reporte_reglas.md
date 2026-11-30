# Evaluación del clasificador de reglas

> **Recall de `no_comestible`:** **0.945** (94.5%). Es la métrica prioritaria: clasificar un plátano no comestible como comestible es el error más grave.

- Imágenes evaluadas: **825** (fallos de lectura/segmentación: **0**)
- **Exactitud global:** **0.789**

| Clase | Precision | Recall | F1 | Soporte |
|---|---:|---:|---:|---:|
| `inmaduro` | 1.000 | 0.882 | 0.937 | 288 |
| `comestible` | 0.903 | 0.528 | 0.667 | 265 |
| **`no_comestible`** | **0.618** | **0.945** | **0.747** | **272** |
