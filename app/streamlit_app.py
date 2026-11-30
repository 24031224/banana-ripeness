"""Interfaz web accesible de demostración: sube o captura una foto y obtén la madurez.

Ejecutar con::

    streamlit run app/streamlit_app.py

La app solo orquesta la interfaz: todo el procesamiento y la clasificación los hace
:class:`banana.pipeline.BananaPipeline`. Los controles avanzados de la barra lateral
sobrescriben en memoria copias de los umbrales (``dataclasses.replace``) que se pasan
al pipeline; el YAML nunca se modifica.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Final

import cv2
import numpy as np
import streamlit as st

from banana.common import BananaError, BGRImage, Mask, PipelineResult, Ripeness
from banana.config import Thresholds
from banana.pipeline import BananaPipeline

# ---------------------------------------------------------------------------
# Constantes visuales (colores con contraste WCAG AA >= 4.5:1)
# ---------------------------------------------------------------------------
_APP_DIR: Final[Path] = Path(__file__).resolve().parent
_SAMPLES_DIR: Final[Path] = _APP_DIR.parent / "data" / "samples"
_IMAGE_SUFFIXES: Final[frozenset[str]] = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp"})

_CONTOUR_COLOR_BGR: Final[tuple[int, int, int]] = (255, 0, 255)  # magenta (BGR)
_CONTOUR_THICKNESS: Final[int] = 3

_VERDICT_STYLES: Final[dict[Ripeness, dict[str, str]]] = {
    Ripeness.INMADURO: {
        "emoji": "🟢",
        "fg": "#0F5132",
        "bg": "#D1E7DD",
        "border": "#198754",
        "summary": "Aún está verde. Conviene esperar a que madure antes de consumirlo.",
    },
    Ripeness.COMESTIBLE: {
        "emoji": "🟡",
        "fg": "#664D03",
        "bg": "#FFF3CD",
        "border": "#CC9A06",
        "summary": "En buen estado y listo para consumir.",
    },
    Ripeness.NO_COMESTIBLE: {
        "emoji": "🔴",
        "fg": "#842029",
        "bg": "#F8D7DA",
        "border": "#DC3545",
        "summary": "Presenta exceso de oxidación o manchas oscuras. No recomendado para consumo.",
    },
}

_SAMPLE_LABELS: Final[dict[str, str]] = {
    "inmaduro_01.jpg": "🟢 Ejemplo: Inmaduro",
    "comestible_01.jpg": "🟡 Ejemplo: Comestible",
    "no_comestible_01.jpg": "🔴 Ejemplo: No comestible",
}


# ---------------------------------------------------------------------------
# Configuración y ejecución
# ---------------------------------------------------------------------------
@st.cache_resource
def _load_default_thresholds() -> Thresholds:
    """Carga los umbrales del YAML una sola vez por proceso.

    Returns:
        Umbrales de ``config/thresholds.yaml`` (inmutables).

    Raises:
        ConfigError: Si el YAML es inválido.

    Examples:
        >>> _load_default_thresholds().preprocess.target_width
        640
    """
    return BananaPipeline.from_yaml().thresholds


def _apply_overrides(
    base: Thresholds,
    *,
    brown_min: float,
    dark_min: float,
    green_min: float,
    dark_value_max: int,
    min_area_ratio: float,
) -> Thresholds:
    """Devuelve una copia de ``base`` con los valores de los sliders sobrescritos.

    Args:
        base: Umbrales originales (no se modifican).
        brown_min: ``no_comestible_brown_ratio_min``.
        dark_min: ``no_comestible_dark_ratio_min``.
        green_min: ``inmaduro_green_ratio_min``.
        dark_value_max: ``dark_spot_value_max`` (V en 0-255).
        min_area_ratio: ``min_area_ratio`` de la segmentación, en [0, 1].

    Returns:
        Nuevo ``Thresholds`` con los cambios aplicados.

    Examples:
        >>> th = _apply_overrides(
        ...     base, brown_min=0.5, dark_min=0.3, green_min=0.4,
        ...     dark_value_max=50, min_area_ratio=0.03,
        ... )
    """
    return replace(
        base,
        segmentation=replace(base.segmentation, min_area_ratio=min_area_ratio),
        features=replace(base.features, dark_spot_value_max=dark_value_max),
        classifier=replace(
            base.classifier,
            no_comestible_brown_ratio_min=brown_min,
            no_comestible_dark_ratio_min=dark_min,
            inmaduro_green_ratio_min=green_min,
        ),
    )


# ---------------------------------------------------------------------------
# Helpers de visualización y accesibilidad
# ---------------------------------------------------------------------------
def _inject_accessible_css(high_contrast: bool) -> None:
    """Inyecta estilos de legibilidad, foco visible y soporte de alto contraste."""
    base_font = "1.1rem" if high_contrast else "1rem"
    img_border = "3px solid #111111" if high_contrast else "1px solid rgba(128,128,128,0.35)"
    st.markdown(
        f"""
        <style>
        html, body, [class*="st-"] {{
            font-size: {base_font};
        }}
        [data-testid="stImage"] img {{
            border-radius: 10px;
            border: {img_border};
        }}
        button:focus-visible, [tabindex]:focus-visible, input:focus-visible {{
            outline: 3px solid #0B5ED7 !important;
            outline-offset: 2px !important;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def _bgr_to_rgb(image: BGRImage) -> np.ndarray:
    """Convierte BGR a RGB para mostrar en Streamlit.

    Args:
        image: Imagen BGR.

    Returns:
        Imagen RGB.

    Examples:
        >>> rgb = _bgr_to_rgb(bgr)
    """
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def _draw_mask_contour(bgr: BGRImage, mask: Mask) -> np.ndarray:
    """Dibuja el contorno magenta de la máscara sin teñir el interior.

    Args:
        bgr: Imagen BGR sobre la que dibujar (no se modifica).
        mask: Máscara 0/255 del plátano.

    Returns:
        Imagen RGB con el contorno magenta.

    Examples:
        >>> rgb = _draw_mask_contour(result.preprocessed.bgr, result.segmentation.mask)
    """
    canvas = bgr.copy()
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(canvas, contours, -1, _CONTOUR_COLOR_BGR, _CONTOUR_THICKNESS)
    return _bgr_to_rgb(canvas)


def _ratio_bar(name: str, ratio: float, bar_color: str, high_contrast: bool) -> None:
    """Dibuja una barra de porcentaje accesible con ``role="progressbar"``.

    Args:
        name: Nombre legible de la característica.
        ratio: Proporción en [0, 1].
        bar_color: Color CSS de la barra con contraste suficiente sobre el riel.
        high_contrast: Si es ``True``, refuerza bordes y tamaño del texto.

    Examples:
        >>> _ratio_bar("Verde", 0.8, "#198754", False)
    """
    pct = min(max(ratio * 100.0, 0.0), 100.0)
    track_bg = "#FFFFFF" if high_contrast else "#E9ECEF"
    track_border = "2px solid #111111" if high_contrast else "1px solid #ADB5BD"
    st.markdown(
        f"""
        <div style="margin-bottom: 0.7rem;" role="group" aria-label="{name}: {pct:.1f}%">
            <div style="display: flex; justify-content: space-between; font-weight: 600;
                margin-bottom: 0.2rem;">
                <span>{name}</span>
                <span>{pct:.1f}%</span>
            </div>
            <div role="progressbar" aria-label="{name}" aria-valuemin="0" aria-valuemax="100"
                aria-valuenow="{pct:.1f}"
                style="background: {track_bg}; border: {track_border}; border-radius: 8px;
                overflow: hidden; height: 24px;">
                <div style="width: {pct:.1f}%; background: {bar_color}; height: 100%;"></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _human_rules_summary(result: PipelineResult, thresholds: Thresholds) -> list[str]:
    """Traduce las características frente a los umbrales a frases en lenguaje claro."""
    f = result.verdict.features
    c = thresholds.classifier
    return [
        f"**Marrón detectado:** {f.brown_ratio:.1%} "
        f"(límite para *No comestible*: {c.no_comestible_brown_ratio_min:.0%})",
        f"**Manchas oscuras (`V < {thresholds.features.dark_spot_value_max}`):** "
        f"{f.dark_spot_ratio:.1%} (límite para *No comestible*: "
        f"{c.no_comestible_dark_ratio_min:.0%})",
        f"**Verde detectado:** {f.green_ratio:.1%} "
        f"(límite para *Inmaduro*: {c.inmaduro_green_ratio_min:.0%})",
        f"**Amarillo detectado:** {f.yellow_ratio:.1%}",
    ]


# ---------------------------------------------------------------------------
# Renderizado principal
# ---------------------------------------------------------------------------
def render_result(
    result: PipelineResult, thresholds: Thresholds, *, high_contrast: bool = False
) -> None:
    """Dibuja el veredicto accesible, imágenes, barras de color y explicación clara.

    Args:
        result: Resultado completo del pipeline.
        thresholds: Umbrales aplicados para explicar los límites al usuario.
        high_contrast: Activa bordes y tipografía reforzada.

    Examples:
        >>> render_result(pipeline.run(img), thresholds)
    """
    verdict = result.verdict
    features = verdict.features
    style = _VERDICT_STYLES[verdict.label]
    border_width = "8px" if high_contrast else "6px"

    st.markdown(
        f"""
        <div role="status" aria-live="polite"
            style="background: {style["bg"]}; color: {style["fg"]};
            border: 2px solid {style["border"]};
            border-left: {border_width} solid {style["border"]};
            border-radius: 12px; padding: 1.1rem 1.4rem; margin: 0.8rem 0 1.2rem 0;">
            <div style="display: flex; align-items: center; gap: 0.8rem; flex-wrap: wrap;">
                <span style="font-size: 2.4rem;" aria-hidden="true">{style["emoji"]}</span>
                <div>
                    <h2 style="margin: 0; color: {style["fg"]}; font-size: 1.9rem;">
                        Resultado: {verdict.label.value}
                    </h2>
                    <p style="margin: 0.15rem 0 0; font-weight: 700; font-size: 1.05rem;">
                        Confianza estimada: {verdict.confidence:.0%}
                    </p>
                </div>
            </div>
            <p style="margin: 0.7rem 0 0; font-size: 1.05rem; color: {style["fg"]};">
                {style["summary"]}
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    bgr = result.preprocessed.bgr
    area_pct = result.segmentation.area_ratio * 100.0
    col_orig, col_mask = st.columns(2)
    with col_orig:
        st.image(
            _bgr_to_rgb(bgr),
            caption="Imagen analizada (balanceada y redimensionada)",
            width="stretch",
        )
    with col_mask:
        st.image(
            _draw_mask_contour(bgr, result.segmentation.mask),
            caption=f"Región del plátano detectada ({area_pct:.1f}% de la imagen)",
            width="stretch",
        )

    st.subheader("🎨 Colores y manchas detectadas en el plátano")
    col_a, col_b = st.columns(2)
    with col_a:
        _ratio_bar("🟢 Verde (inmaduro)", features.green_ratio, "#198754", high_contrast)
        _ratio_bar("🟡 Amarillo (maduro)", features.yellow_ratio, "#CC9A06", high_contrast)
        _ratio_bar("🟤 Marrón (oxidado)", features.brown_ratio, "#795548", high_contrast)
    with col_b:
        _ratio_bar(
            "⚫ Manchas oscuras",
            features.dark_spot_ratio,
            "#212529",
            high_contrast,
        )
        _ratio_bar("⚪ Otros tonos / reflejos", features.other_ratio, "#6C757D", high_contrast)

    with st.expander("❓ ¿Por qué dio este resultado? (Explicación detallada)", expanded=True):
        st.markdown("**Resumen frente a los límites configurados:**")
        for line in _human_rules_summary(result, thresholds):
            st.markdown(f"- {line}")
        st.markdown("**Reglas evaluadas por el clasificador:**")
        for reason in verdict.reasons:
            st.markdown(f"- `{reason}`")
        st.info(
            "El clasificador evalúa en orden de seguridad: primero comprueba si es "
            "**No comestible** (por marrón o manchas oscuras), luego si es **Inmaduro** "
            "(predominio de verde) y, si ninguna aplica, lo clasifica como **Comestible**."
        )


# ---------------------------------------------------------------------------
# Sidebar (accesibilidad y ajuste avanzado) y entrada principal accesible
# ---------------------------------------------------------------------------
def _reset_thresholds(base: Thresholds) -> None:
    """Restablece en ``session_state`` los valores calibrados del YAML."""
    clf = base.classifier
    st.session_state["slider_brown"] = clf.no_comestible_brown_ratio_min
    st.session_state["slider_dark"] = clf.no_comestible_dark_ratio_min
    st.session_state["slider_green"] = clf.inmaduro_green_ratio_min
    st.session_state["slider_v_max"] = base.features.dark_spot_value_max
    st.session_state["slider_area"] = base.segmentation.min_area_ratio


def sidebar_settings(base: Thresholds) -> tuple[Thresholds, bool]:
    """Muestra opciones de accesibilidad y ajuste avanzado en la barra lateral.

    Args:
        base: Umbrales por defecto del archivo YAML.

    Returns:
        Tupla ``(umbrales_con_overrides, modo_alto_contraste)``.

    Examples:
        >>> thresholds, high_contrast = sidebar_settings(_load_default_thresholds())
    """
    with st.sidebar:
        st.header("♿ Accesibilidad")
        high_contrast = st.toggle(
            "Texto grande y alto contraste",
            value=False,
            help="Aumenta el tamaño de letra y refuerza bordes para facilitar la lectura.",
        )
        st.markdown("---")

        with st.expander("⚙️ Ajuste de umbrales (Avanzado)"):
            st.caption("Modifica los umbrales solo en memoria (no cambia el archivo oficial).")
            clf = base.classifier

            st.session_state.setdefault("slider_brown", clf.no_comestible_brown_ratio_min)
            st.session_state.setdefault("slider_dark", clf.no_comestible_dark_ratio_min)
            st.session_state.setdefault("slider_green", clf.inmaduro_green_ratio_min)
            st.session_state.setdefault("slider_v_max", base.features.dark_spot_value_max)
            st.session_state.setdefault("slider_area", base.segmentation.min_area_ratio)

            st.button(
                "↺ Restablecer valores calibrados",
                width="stretch",
                on_click=_reset_thresholds,
                args=(base,),
            )

            brown_min = st.slider(
                "Mínimo marrón → No comestible",
                0.0,
                1.0,
                step=0.01,
                key="slider_brown",
                help="Proporción mínima de color marrón para marcar No comestible.",
            )
            dark_min = st.slider(
                "Mínimo manchas → No comestible",
                0.0,
                1.0,
                step=0.01,
                key="slider_dark",
                help="Proporción mínima de manchas oscuras para marcar No comestible.",
            )
            green_min = st.slider(
                "Mínimo verde → Inmaduro",
                0.0,
                1.0,
                step=0.01,
                key="slider_green",
                help="Proporción mínima de verde para marcar Inmaduro.",
            )
            dark_value_max = st.slider(
                "Brillo máximo (V) de mancha oscura",
                0,
                255,
                step=1,
                key="slider_v_max",
                help="Píxeles con V menor a este valor cuentan como mancha oscura (0-255).",
            )
            min_area = st.slider(
                "Área mínima del plátano",
                0.0,
                0.5,
                step=0.005,
                format="%.3f",
                key="slider_area",
                help="Fracción mínima de la imagen que debe ocupar el plátano.",
            )

    thresholds = _apply_overrides(
        base,
        brown_min=brown_min,
        dark_min=dark_min,
        green_min=green_min,
        dark_value_max=dark_value_max,
        min_area_ratio=min_area,
    )
    return thresholds, high_contrast


def _select_sample(filename: str) -> None:
    """Guarda en ``session_state`` el ejemplo elegido."""
    st.session_state["selected_sample"] = filename


def _clear_sample() -> None:
    """Limpia el ejemplo seleccionado."""
    st.session_state.pop("selected_sample", None)


def main_image_input() -> BGRImage | None:
    """Renderiza el selector de imagen directamente en el área principal.

    Usa un selector de modo accesible con teclado (``st.radio``) para que cada
    fuente (ejemplos rápidos, subir foto o cámara) sea independiente y no se
    bloquee entre sí.

    Returns:
        Imagen BGR decodificada o ``None`` si aún no se selecciona ninguna.

    Examples:
        >>> img = main_image_input()
    """
    sample_files = sorted(p for p in _SAMPLES_DIR.glob("*") if p.suffix.lower() in _IMAGE_SUFFIXES)

    mode = st.radio(
        "¿Cómo quieres ingresar la imagen?",
        ["🍌 Ejemplos rápidos", "📁 Subir foto", "📷 Cámara"],
        horizontal=True,
        key="input_mode",
    )

    image_bytes: bytes | None = None
    if mode == "🍌 Ejemplos rápidos":
        if not sample_files:
            st.info("No hay imágenes de ejemplo disponibles en `data/samples/`.")
        else:
            st.write("Haz clic en un ejemplo para analizarlo de inmediato:")
            cols = st.columns(len(sample_files))
            for col, sample_path in zip(cols, sample_files, strict=True):
                label = _SAMPLE_LABELS.get(sample_path.name, sample_path.name)
                col.button(
                    label,
                    key=f"btn_{sample_path.name}",
                    width="stretch",
                    on_click=_select_sample,
                    args=(sample_path.name,),
                )

            selected_name = st.session_state.get("selected_sample")
            if selected_name:
                col_info, col_clear = st.columns([4, 1])
                col_info.caption(f"Ejemplo activo: `{selected_name}`")
                col_clear.button(
                    "✕ Quitar",
                    key="clear_sample",
                    width="stretch",
                    on_click=_clear_sample,
                )
                sample_file = _SAMPLES_DIR / str(selected_name)
                if sample_file.exists():
                    image_bytes = sample_file.read_bytes()

    elif mode == "📁 Subir foto":
        uploaded = st.file_uploader(
            "Selecciona o arrastra una fotografía de un plátano",
            type=[s.lstrip(".") for s in sorted(_IMAGE_SUFFIXES)],
            help=(
                "Funciona mejor sobre un fondo blanco o gris liso y sin manos u objetos alrededor."
            ),
        )
        if uploaded is not None:
            image_bytes = uploaded.getvalue()

    else:
        camera = st.camera_input(
            "Toma una foto del plátano sobre un fondo liso y con buena luz",
            help="Permite el acceso a la cámara en tu navegador si deseas capturar en vivo.",
        )
        if camera is not None:
            image_bytes = camera.getvalue()

    if image_bytes is None:
        return None

    decoded = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    if decoded is None:
        st.error("⚠️ No se pudo leer la imagen. Prueba con un archivo JPG o PNG válido.")
        return None
    return decoded


# ---------------------------------------------------------------------------
# Punto de entrada
# ---------------------------------------------------------------------------
def main() -> None:
    """Punto de entrada de la app: configura la página y orquesta la interacción.

    Los errores del dominio (``BananaError``) se muestran con mensajes claros.

    Examples:
        >>> main()
    """
    st.set_page_config(
        page_title="🍌 Clasificador de Plátanos",
        page_icon="🍌",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    st.title("🍌 Clasificador de Madurez de Plátanos")
    st.caption(
        "Visión por computadora clásica (OpenCV + reglas HSV) · "
        "Consejo: usa fondo blanco o gris liso y buena luz."
    )

    try:
        base = _load_default_thresholds()
    except BananaError as exc:
        st.error(f"⚠️ No se pudo cargar la configuración: {exc}")
        return

    thresholds, high_contrast = sidebar_settings(base)
    _inject_accessible_css(high_contrast)

    image = main_image_input()
    if image is None:
        st.info(
            "Haz clic en uno de los **Ejemplos rápidos** o cambia a **Subir foto** / **Cámara** "
            "para analizar un plátano."
        )
        return

    try:
        result = BananaPipeline(thresholds).run(image)
    except BananaError as exc:
        st.error(f"⚠️ {exc}")
        st.image(_bgr_to_rgb(image), caption="Imagen proporcionada", width="stretch")
        return

    render_result(result, thresholds, high_contrast=high_contrast)


if __name__ == "__main__":
    main()
