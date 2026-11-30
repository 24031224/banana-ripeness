# Clasificador de madurez de plátanos

Proyecto académico de IA que clasifica un plátano en **Inmaduro**, **Comestible** o
**No comestible** usando visión por computadora clásica: espacio de color HSV,
segmentación por color + morfología y un clasificador de reglas explicables.
No se usa deep learning como método principal.

## Inicio rápido

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
pytest
streamlit run app/streamlit_app.py
mkdocs serve                     # esta documentación en http://127.0.0.1:8000
```

## Resultados en una mirada

Evaluado sobre 825 imágenes de fuentes públicas **distintas** a las usadas para calibrar:

| | Reglas manuales | Árbol de decisión |
|---|---:|---:|
| **Recall de «No comestible»** (métrica prioritaria) | **0.945** | **0.930** |
| Exactitud global | 0.789 | 0.910 |

La aplicación usa las reglas manuales, que son explicables: cada veredicto indica qué regla
se cumplió. Detalle, análisis de errores y limitaciones en [Resultados](resultados.md).

## Mapa de la documentación

**Para usar el proyecto**

- [Manual de usuario](usuario.md): cómo usar la aplicación y leer el resultado.

**Cómo se hizo**

- [Datasets](datasets.md): fuentes, licencias, filtrado y mapeo de clases.
- [Metodología](metodologia.md): calibración, ajuste de umbrales y validación.
- [Resultados](resultados.md): métricas, comparación reglas contra árbol y errores.

**Para desarrollar**

- [Arquitectura y contrato](arquitectura.md): cómo se conectan los módulos.
- [Configuración](configuracion.md): qué significa cada umbral y sus valores vigentes.
- [Cómo contribuir](contribuir.md): reglas del proyecto y flujo de trabajo.
- *Referencia de módulos*: generada automáticamente desde los docstrings.
