# Manual de usuario de la aplicación

La aplicación web (Streamlit) analiza la foto de un plátano y responde si es **Inmaduro**,
**Comestible** o **No comestible**, y explica por qué.

## Ejecutar

Con el entorno instalado (ver [Inicio](index.md#inicio-rapido)):

```bash
streamlit run app/streamlit_app.py
```

Se abre en el navegador, normalmente en `http://localhost:8501`.

## Dar una imagen

La barra lateral ofrece tres maneras de entregar la imagen. Si hay más de una, se usa la
primera de esta lista:

1. **Subir una imagen** (JPG, PNG, BMP o WEBP): arrastra el archivo o pulsa *Upload*.
2. **Tomar una foto con la cámara**: pulsa *Take Photo*. El navegador pedirá permiso de
   cámara; si la pantalla sale negra, permite el acceso y cierra otras aplicaciones que la
   estén usando (Teams, Zoom).
3. **Elegir una imagen de ejemplo**: el desplegable *Imágenes de ejemplo* lista las
   muestras de `data/samples/` (una por clase).

!!! tip "Si la muestra elegida no cambia el resultado"
    Un archivo subido o una foto de cámara tienen prioridad sobre el ejemplo. Quita el
    archivo con la **X** para analizar la muestra.

### Cómo tomar una buena foto

El método segmenta por color, así que funciona mejor con:

- **un solo plátano (o un racimo pequeño) sobre un fondo liso**, blanco o gris;
- **luz blanca y difusa**, por ejemplo cerca de una ventana, **sin flash** ni sombras duras;
- el plátano completo dentro del encuadre y sin filtros de color.

## Leer el resultado

1. **Veredicto y confianza.** Arriba aparece la clase en grande, con un color distinto para
   cada una, y la confianza entre 0 % y 100 %.
2. **Imagen original y máscara.** A la derecha, el contorno magenta muestra la región que el
   sistema reconoció como plátano. Si el contorno no rodea el plátano, el resultado no es
   fiable: cambia la foto.
3. **Distribución de color.** Cuatro barras indican qué proporción del plátano es
   **verde**, **amarilla**, **marrón** y **otros** (píxeles que no caen en ningún rango).
4. **¿Por qué?** El desplegable lista las reglas disparadas con el valor medido y su umbral,
   por ejemplo `brown_ratio=0.22 < 0.20`.

### Cómo decide el sistema

Las reglas se evalúan por prioridad y gana la primera que se cumple:

| Prioridad | Clase | Condición |
|---|---|---|
| 1 | **No comestible** | Demasiado marrón o demasiadas manchas oscuras |
| 2 | **Inmaduro** | Predominio de verde |
| 3 | **Comestible** | Ninguna de las anteriores |

Los umbrales exactos están en [Configuración](configuracion.md).

### Qué significa la confianza

Indica **qué tan lejos estuvo la decisión de cambiar de clase**: una confianza alta significa
que los valores medidos están lejos de los umbrales de las otras clases; una baja, que el
plátano estaba cerca de la frontera. No es una probabilidad estadística. Su fórmula está en
la página de [`classifier`](modulos/classifier.md#confianza).

## Ajustes avanzados

El panel **⚙️ Avanzado** de la barra lateral permite mover los umbrales **solo en la sesión
actual**; no se guardan en el archivo de configuración.

| Control | Qué cambia |
|---|---|
| Umbral marrón → No comestible | Fracción de marrón desde la cual es *No comestible* |
| Umbral manchas → No comestible | Fracción de manchas oscuras desde la cual es *No comestible* |
| Umbral verde → Inmaduro | Fracción de verde desde la cual es *Inmaduro* |
| V máximo para manchas oscuras | Brillo (0-255) por debajo del cual un píxel cuenta como mancha |
| Área mínima del plátano | Fracción mínima de la imagen que debe ocupar el plátano |

Sirve para explorar qué pasaría con otros umbrales, por ejemplo en una demostración. Para
cambiar los valores oficiales hay que seguir el procedimiento de
[Metodología](metodologia.md).

## Mensajes de error

Los errores aparecen en un recuadro rojo (⚠️) junto con la imagen entregada.

| Mensaje | Causa probable | Qué hacer |
|---|---|---|
| `No se detectó un plátano en la imagen.` | El fondo se parece al plátano o la fruta no tiene color suficiente | Usar un fondo liso y buena luz |
| `El plátano ocupa solo X % de la imagen (mínimo Y %).` | El plátano es muy pequeño en el encuadre | Acercar la cámara o bajar el *Área mínima* en Avanzado |
| `No se pudo cargar la configuración` | Falta o está dañado `config/thresholds.yaml` | Restaurar el archivo desde Git |
| `Archivo vacío o no es una imagen válida` | Archivo corrupto o formato no admitido | Probar con otro JPG o PNG |

## Limitaciones conocidas

Con luz cálida un plátano comestible puede clasificarse como *No comestible*, y un daño
localizado (por ejemplo en la punta) puede pasar desapercibido. El detalle y las cifras
están en [Resultados](resultados.md#limitaciones).
