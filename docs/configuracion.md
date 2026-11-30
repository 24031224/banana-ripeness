# Configuración de umbrales

Todos los umbrales viven en `config/thresholds.yaml` y se cargan con
`banana.config.load_thresholds()`.

!!! warning "OpenCV usa H en 0-179"
    Si tomas un tono de una herramienta que usa grados (0-360), divídelo entre 2.
    Un amarillo de 54° es `H = 27` en OpenCV.

| Sección | Clave | Significado |
|---|---|---|
| `preprocess` | `target_width` | Ancho al que se redimensiona la imagen |
| | `blur_kernel` | Kernel gaussiano (impar) |
| | `white_balance` | `none` o `gray_world` |
| `segmentation` | `banana_hsv` | Rango que cubre la cáscara verde, amarilla y café |
| | `morph_kernel`, `morph_iterations` | Limpieza morfológica |
| | `min_area_ratio` | Área mínima del plátano (fracción de la imagen) |
| `features` | `hue_bins` | Cubetas del histograma de H |
| | `green`, `yellow`, `brown` | Rangos HSV por color |
| | `dark_spot_value_max` | V por debajo del cual un píxel es mancha |
| `classifier` | `no_comestible_brown_ratio_min` | Fracción café mínima para "No comestible" |
| | `no_comestible_dark_ratio_min` | Fracción de manchas mínima para "No comestible" |
| | `inmaduro_green_ratio_min` | Fracción verde mínima para "Inmaduro" |

## Valores vigentes (calibrados)

Los valores actuales se calibraron con `data/train/` (1 275 imágenes) mediante
`scripts/calibrate.py` y `scripts/tune_thresholds.py` (validación cruzada de 5 particiones:
F1 macro 0.901, recall de `no_comestible` 0.902). El procedimiento está en
[Metodología](metodologia.md) y los números en [Resultados](resultados.md).

### Umbrales de clasificación

| Clave | Antes de calibrar | Vigente |
|---|---:|---:|
| `no_comestible_brown_ratio_min` | 0.40 | **0.20** |
| `no_comestible_dark_ratio_min` | 0.25 | **0.28** |
| `inmaduro_green_ratio_min` | 0.35 | **0.42** |

### Rangos HSV de color (escala OpenCV)

| Color | `lower` (H, S, V) | `upper` (H, S, V) | Nota |
|---|---|---|---|
| Plátano completo (`segmentation.banana_hsv`) | 0, 35, 15 | 90, 255, 255 | V mínimo bajo para no perder plátanos muy oscuros |
| Verde (`features.green`) | 29, 40, 40 | 85, 255, 255 | Mediana de H en `train`: 33 |
| Amarillo (`features.yellow`) | 20, 55, 105 | 28, 255, 255 | Mediana de H en `train`: 23, de V: 202 |
| Marrón (`features.brown`) | 0, 40, 15 | 20, 255, 175 | Tonos rojizo-anaranjados con V <= 175 |

Otros valores: `dark_spot_value_max = 60` (V por debajo de 60 cuenta como mancha oscura),
`white_balance = gray_world` y `target_width = 640`.

!!! note "Los rangos de amarillo y marrón se tocan"
    Ambos incluyen H = 20, así que un píxel con H = 20, S >= 55 y V entre 105 y 175 cuenta
    en los dos. Por eso `verde + amarillo + marrón + otros` puede sumar algo más de 100 %
    (`other_ratio` se calcula sobre la unión de los tres rangos, no como `1 - suma`).

## Recalibrar

Los pasos completos y las reglas para no sesgar el resultado están en
[Metodología](metodologia.md). En resumen:

```bash
python scripts/calibrate.py --dataset data/train      # mirar los datos (solo train)
python scripts/tune_thresholds.py                     # propone thresholds.proposed.yaml
```

1. Revisa `config/thresholds.proposed.yaml` y `docs/results/tuning.md`.
2. Copia a mano a `config/thresholds.yaml` solo lo que el equipo acuerde.
3. Mide con `python scripts/evaluate.py --dataset data/test` **una sola vez**, al final:
   no se vuelven a ajustar umbrales mirando los resultados de `test`.

Cada cambio de umbrales va en su propio commit, con el resultado de la evaluación en
la descripción.
