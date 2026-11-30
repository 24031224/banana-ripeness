# Informe de ajuste de umbrales (CV sobre train)

Ajuste ejecutado **exclusivamente sobre `data/train/`** (`data/features_train.csv`). `data/test/` no fue leído en ningún momento.

## Resumen del conjunto de entrenamiento

- Total de muestras: **1265**
- `inmaduro`: 300 | `comestible`: 463 | `no_comestible`: 502
- Validación cruzada: **5 particiones estratificadas** (`random_state=42`)
- Función objetivo: `F1_macro + 0.05 * recall(no_comestible) - 2.0 * max(0, 0.90 - recall(no_comestible))`

## Comparación: configuración base vs propuesta

| Métrica | Base (`thresholds.yaml`) | Propuesta (`thresholds.proposed.yaml`) |
|---|---:|---:|
| `no_comestible_brown_ratio_min` | 0.40 | **0.20** |
| `no_comestible_dark_ratio_min` | 0.25 | **0.28** |
| `inmaduro_green_ratio_min` | 0.35 | **0.42** |
| F1 macro (CV-5) | 0.920 | **0.901** |
| Exactitud (CV-5) | 0.910 | **0.888** |
| **Recall `no_comestible`** | 0.845 | **0.902** |
| Score penalizado | 0.852 | **0.946** |

### Métricas por clase de la propuesta (media CV)

| Clase | Precisión | Recall | F1 |
|---|---:|---:|---:|
| `inmaduro` | 1.000 | 0.990 | 0.995 |
| `comestible` | 0.882 | 0.806 | 0.842 |
| `no_comestible` | 0.832 | 0.902 | 0.865 |

## Top 10 combinaciones de la rejilla

| # | `brown_min` | `dark_min` | `green_min` | F1 macro | Recall `no_comestible` | Exactitud | Score |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.20 | 0.28 | 0.42 | 0.901 | 0.902 | 0.888 | 0.946 |
| 2 | 0.20 | 0.30 | 0.42 | 0.901 | 0.902 | 0.888 | 0.946 |
| 3 | 0.20 | 0.32 | 0.42 | 0.901 | 0.902 | 0.888 | 0.946 |
| 4 | 0.20 | 0.34 | 0.42 | 0.901 | 0.902 | 0.888 | 0.946 |
| 5 | 0.20 | 0.36 | 0.42 | 0.901 | 0.902 | 0.888 | 0.946 |
| 6 | 0.20 | 0.38 | 0.42 | 0.901 | 0.902 | 0.888 | 0.946 |
| 7 | 0.20 | 0.40 | 0.42 | 0.901 | 0.902 | 0.888 | 0.946 |
| 8 | 0.20 | 0.26 | 0.42 | 0.900 | 0.902 | 0.887 | 0.945 |
| 9 | 0.20 | 0.28 | 0.44 | 0.900 | 0.902 | 0.887 | 0.945 |
| 10 | 0.20 | 0.28 | 0.46 | 0.900 | 0.902 | 0.887 | 0.945 |

## Umbrales elegidos y justificación

- **`no_comestible_brown_ratio_min = 0.20`** y **`no_comestible_dark_ratio_min = 0.28`**: priorizan detectar plátanos no comestibles (recall medio en CV de **90.2%**), evitando clasificar un plátano en mal estado como comestible.
- **`inmaduro_green_ratio_min = 0.42`**: separa los plátanos verdes de los comestibles con el mejor equilibrio en F1 macro (**0.901**).
