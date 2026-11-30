# Comparación: reglas vs árbol de decisión

> **Recall de `no_comestible`:** reglas 0.945 · árbol 0.930 (las reglas detectan 1.5% más). Es la métrica crítica: un plátano no comestible clasificado como comestible es el error más costoso.

| Clase | Métrica | Reglas | Árbol | Diferencia |
|---|---|---|---|---|
| `inmaduro` | precision | 1.000 | 1.000 | +0.000 |
| `inmaduro` | recall | 0.882 | 1.000 | +0.118 |
| `inmaduro` | f1 | 0.937 | 1.000 | +0.063 |
| `comestible` | precision | 0.903 | 0.917 | +0.014 |
| `comestible` | recall | 0.528 | 0.792 | +0.264 |
| `comestible` | f1 | 0.667 | 0.850 | +0.184 |
| `no_comestible` | precision | 0.618 | 0.821 | +0.204 |
| **`no_comestible`** | **recall** | **0.945** | **0.930** | **-0.015** |
| `no_comestible` | f1 | 0.747 | 0.872 | +0.125 |
| Global | exactitud | 0.789 | 0.910 | +0.121 |

## Reglas aprendidas por el árbol vs reglas manuales

El árbol (`max_depth=3`, entrenado solo en `train`) utilizó únicamente tres proporciones de color (`pct_verde` importancia `0.535`, `pct_amarillo` `0.431` y `pct_marron` `0.034`), ignorando `pct_oscuro`, `n_manchas`, `area_manchas_pct` y `other_ratio`:

1. **Inmaduro (`pct_verde > 0.414`):** el árbol descubre prácticamente el mismo umbral calibrado en las reglas manuales (`inmaduro_green_ratio_min = 0.42`). La diferencia en `test` (recall `1.000` en árbol vs `0.882` en reglas) se debe al orden de prioridad: las reglas evalúan primero `no_comestible` y desvían plátanos verdes con sombras o zonas oscuras.
2. **No comestible (`pct_verde <= 0.414`, `pct_amarillo <= 0.623` y `pct_marron > 0.175`):** el umbral de marrón del árbol (`0.175`) coincide de cerca con el de las reglas (`0.20`), pero el árbol añade la condición `pct_amarillo <= 0.623`.
3. **Comestible (`pct_amarillo > 0.623`):** al no usar `pct_amarillo` las reglas manuales, varios plátanos comestibles con más de 62% de amarillo pero con sombras o pintas de más de 20% marrón caen como `no_comestible` (recall de `comestible` `0.528` en reglas vs `0.792` en árbol).

No se observa "atajo de estilo": ambos modelos usan exactamente los mismos porcentajes de color calibrados y sus umbrales de verde y marrón coinciden.

## ¿Cuál conviene usar y por qué?

- Si la prioridad absoluta es **no dejar pasar ningún plátano en mal estado** (recall máximo de `no_comestible`), las **reglas manuales** obtienen el mayor recall (`0.945` frente a `0.930`), a costa de falsas alarmas sobre plátanos comestibles (`precision` `0.618` en `no_comestible`).
- Para un **uso general más equilibrado**, conviene **el árbol de decisión** (o incorporar en el futuro su regla de exigir también `pct_amarillo` bajo), porque eleva la exactitud global de `0.789` a `0.910` y el F1 de `comestible` de `0.667` a `0.850` manteniendo un recall alto de `no_comestible` (`0.930`).
