"""Calibración de umbrales a partir de un dataset etiquetado.

Recorre ``data/train/<clase>/`` (o la ruta indicada), segmenta cada imagen
mediante :class:`banana.pipeline.BananaPipeline`, calcula histogramas y
estadísticas (media, mediana, percentiles 5 y 95) de los canales H, S y V dentro
de la máscara por clase, guarda las gráficas en ``docs/img/`` e imprime una
propuesta de rangos HSV y umbrales de clasificación.

Este script **no** sobrescribe ``config/thresholds.yaml``; si se pasa
``--output``, guarda la propuesta en ese archivo para revisión del equipo.

Recordatorio: en OpenCV H va de 0 a 179 (grados / 2), y S/V de 0 a 255.

Uso::

    python scripts/calibrate.py --dataset data/train
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final

import cv2
import numpy as np
import numpy.typing as npt
import yaml

from banana.acquisition import iter_dataset, load_image
from banana.common import BananaError, FeatureSet, HSVImage, Mask, Ripeness
from banana.config import DEFAULT_THRESHOLDS_PATH, H_MAX, SV_MAX, Thresholds, load_thresholds
from banana.pipeline import BananaPipeline

if TYPE_CHECKING:
    from matplotlib.figure import Figure

DEFAULT_DATASET_DIR: Final[Path] = Path("data") / "train"
"""Carpeta por defecto del conjunto de entrenamiento (nunca usa ``data/test``)."""

DEFAULT_IMG_DIR: Final[Path] = Path("docs") / "img"
"""Carpeta donde se guardan los histogramas HSV por clase."""

HIST_FILENAME: Final[str] = "hsv_por_clase.png"
"""Nombre de la figura con los histogramas H, S y V por clase."""

_H_BINS: Final[int] = H_MAX + 1  # 180 cubetas: H en 0-179
_SV_BINS: Final[int] = SV_MAX + 1  # 256 cubetas: S y V en 0-255

_CHANNELS: Final[tuple[tuple[int, str, int], ...]] = (
    (0, "H (0-179)", _H_BINS),
    (1, "S (0-255)", _SV_BINS),
    (2, "V (0-255)", _SV_BINS),
)

_CLASS_COLORS: Final[dict[Ripeness, str]] = {
    Ripeness.INMADURO: "#2ECC40",
    Ripeness.COMESTIBLE: "#E6B800",
    Ripeness.NO_COMESTIBLE: "#8B4513",
}


@dataclass(frozen=True, slots=True)
class ChannelStats:
    """Estadísticos descriptivos de un canal HSV dentro de la máscara.

    Attributes:
        mean: Media aritmética.
        median: Mediana (percentil 50).
        p5: Percentil 5.
        p95: Percentil 95.
    """

    mean: float
    median: float
    p5: float
    p95: float


@dataclass(frozen=True, slots=True)
class CalibrationData:
    """Resultado completo de recorrer el dataset de calibración.

    Attributes:
        features_by_class: Lista de ``FeatureSet`` por clase.
        histograms_by_class: Conteo exacto de píxeles por valor de H, S y V para cada clase.
        stats_by_class: Estadísticos (media, mediana, p5, p95) de H, S y V por clase.
        processed_by_class: Número de imágenes procesadas correctamente por clase.
        failed_by_class: Número de imágenes con error de lectura o segmentación por clase.
    """

    features_by_class: dict[Ripeness, list[FeatureSet]]
    histograms_by_class: dict[Ripeness, dict[str, npt.NDArray[np.int64]]]
    stats_by_class: dict[Ripeness, dict[str, ChannelStats]]
    processed_by_class: dict[Ripeness, int]
    failed_by_class: dict[Ripeness, int]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Define y lee los argumentos de línea de comandos.

    Args:
        argv: Lista de argumentos; ``None`` usa ``sys.argv``.

    Returns:
        Namespace con ``dataset``, ``config``, ``img_dir`` y ``output``.

    Examples:
        >>> args = parse_args(["--dataset", "data/train"])
        >>> args.dataset.name
        'train'
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET_DIR,
        help="Carpeta con subcarpetas por clase (por defecto data/train).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_THRESHOLDS_PATH,
        help="YAML de configuración base.",
    )
    parser.add_argument(
        "--img-dir",
        type=Path,
        default=DEFAULT_IMG_DIR,
        help="Carpeta donde guardar los histogramas HSV (por defecto docs/img).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Ruta opcional para guardar la propuesta en YAML (no sobrescribe thresholds.yaml).",
    )
    return parser.parse_args(argv)


def _accumulate_hsv_histograms(
    counts: dict[str, npt.NDArray[np.int64]], hsv: HSVImage, mask: Mask
) -> None:
    """Suma los histogramas exactos de H (0-179), S (0-255) y V (0-255) dentro de ``mask``."""
    for channel_idx, name, bins in _CHANNELS:
        hist = cv2.calcHist([hsv], [channel_idx], mask, [bins], [0, bins]).ravel()
        counts[name] += hist.astype(np.int64)


def compute_channel_stats(counts: npt.NDArray[np.int64]) -> ChannelStats:
    """Calcula media, mediana y percentiles 5 y 95 a partir de conteos por valor entero.

    Args:
        counts: Vector de conteos donde el índice ``i`` corresponde al valor ``i``
            (0-179 para H, 0-255 para S y V).

    Returns:
        ``ChannelStats`` con media, mediana, p5 y p95; ceros si no hay píxeles.

    Examples:
        >>> st = compute_channel_stats(np.array([0, 10, 0], dtype=np.int64))
        >>> st.median
        1.0
    """
    total = int(counts.sum())
    if total == 0:
        return ChannelStats(mean=0.0, median=0.0, p5=0.0, p95=0.0)
    values = np.arange(len(counts), dtype=np.float64)
    mean = float((values * counts).sum() / total)
    cdf = np.cumsum(counts) / total
    p5 = float(np.searchsorted(cdf, 0.05, side="left"))
    median = float(np.searchsorted(cdf, 0.50, side="left"))
    p95 = float(np.searchsorted(cdf, 0.95, side="left"))
    return ChannelStats(mean=mean, median=median, p5=p5, p95=p95)


def collect_calibration_data(
    dataset_root: Path, thresholds: Thresholds, logger: logging.Logger | None = None
) -> CalibrationData:
    """Ejecuta el pipeline sobre el dataset y acumula características e histogramas HSV.

    Las imágenes que fallan en lectura o segmentación se registran y omiten.

    Args:
        dataset_root: Carpeta con subcarpetas por clase (``inmaduro``, ``comestible``, ...).
        thresholds: Umbrales para preprocesar y segmentar.
        logger: Logger opcional para advertencias de imágenes omitidas.

    Returns:
        ``CalibrationData`` con características, histogramas y conteos por clase.

    Raises:
        FileNotFoundError: Si ``dataset_root`` no existe.

    Examples:
        >>> data = collect_calibration_data(Path("data/train"), thresholds)  # doctest: +SKIP
    """
    log = logger or logging.getLogger("calibrate")
    pipeline = BananaPipeline(thresholds)

    features_by_class: dict[Ripeness, list[FeatureSet]] = {c: [] for c in Ripeness}
    histograms_by_class: dict[Ripeness, dict[str, npt.NDArray[np.int64]]] = {
        c: {name: np.zeros(bins, dtype=np.int64) for _, name, bins in _CHANNELS} for c in Ripeness
    }
    processed_by_class: dict[Ripeness, int] = {c: 0 for c in Ripeness}
    failed_by_class: dict[Ripeness, int] = {c: 0 for c in Ripeness}

    for sample in iter_dataset(dataset_root):
        try:
            image = load_image(sample.path)
            result = pipeline.run(image)
        except BananaError as exc:
            failed_by_class[sample.label] += 1
            log.warning("Se omite %s (%s): %s", sample.path.as_posix(), sample.label.value, exc)
            continue
        features_by_class[sample.label].append(result.verdict.features)
        _accumulate_hsv_histograms(
            histograms_by_class[sample.label], result.preprocessed.hsv, result.segmentation.mask
        )
        processed_by_class[sample.label] += 1

    stats_by_class: dict[Ripeness, dict[str, ChannelStats]] = {
        c: {name: compute_channel_stats(histograms_by_class[c][name]) for _, name, _ in _CHANNELS}
        for c in Ripeness
    }
    return CalibrationData(
        features_by_class=features_by_class,
        histograms_by_class=histograms_by_class,
        stats_by_class=stats_by_class,
        processed_by_class=processed_by_class,
        failed_by_class=failed_by_class,
    )


def collect_features(
    dataset_root: Path, thresholds: Thresholds
) -> dict[Ripeness, list[FeatureSet]]:
    """Ejecuta preprocesamiento, segmentación y extracción sobre todo el dataset.

    Las imágenes donde falla la segmentación se reportan y se omiten.

    Args:
        dataset_root: Carpeta con subcarpetas por clase.
        thresholds: Umbrales actuales (para preprocesar y segmentar).

    Returns:
        Diccionario clase → lista de características.

    Examples:
        >>> por_clase = collect_features(Path("data/train"), thresholds)  # doctest: +SKIP
    """
    return collect_calibration_data(dataset_root, thresholds).features_by_class


def _best_1d_threshold(pos: list[float], neg: list[float], fallback: float) -> float:
    """Encuentra el umbral en [0, 1] que maximiza F1 para ``valor >= t``."""
    if not pos or not neg:
        return fallback
    candidates = sorted({round(v, 3) for v in (*pos, *neg)})
    pos_arr = np.asarray(pos, dtype=np.float64)
    neg_arr = np.asarray(neg, dtype=np.float64)
    best_t = fallback
    best_f1 = -1.0
    for t in candidates:
        tp = int(np.count_nonzero(pos_arr >= t))
        fp = int(np.count_nonzero(neg_arr >= t))
        fn = len(pos_arr) - tp
        denom = 2 * tp + fp + fn
        f1 = (2 * tp / denom) if denom > 0 else 0.0
        if f1 > best_f1:
            best_f1 = f1
            best_t = float(t)
    return round(best_t, 3)


def suggest_thresholds(
    features_by_class: dict[Ripeness, list[FeatureSet]],
) -> dict[str, float]:
    """Propone umbrales de la sección ``classifier`` a partir de las distribuciones.

    Calcula por separado los umbrales que maximizan F1 unidimensional en:
    ``brown_ratio`` y ``dark_spot_ratio`` (``No comestible`` frente al resto) y
    ``green_ratio`` (``Inmaduro`` frente a ``Comestible``). Para un ajuste conjunto
    con validación cruzada y penalización de recall, usar ``tune_thresholds.py``.

    Args:
        features_by_class: Salida de :func:`collect_features`.

    Returns:
        Diccionario con las mismas claves que la sección ``classifier`` del YAML.

    Examples:
        >>> propuesta = suggest_thresholds(por_clase)  # doctest: +SKIP
    """
    no_com = features_by_class.get(Ripeness.NO_COMESTIBLE, [])
    inm = features_by_class.get(Ripeness.INMADURO, [])
    com = features_by_class.get(Ripeness.COMESTIBLE, [])
    edible_or_unripe = [*inm, *com]

    brown_t = _best_1d_threshold(
        [f.brown_ratio for f in no_com],
        [f.brown_ratio for f in edible_or_unripe],
        fallback=0.40,
    )
    dark_t = _best_1d_threshold(
        [f.dark_spot_ratio for f in no_com],
        [f.dark_spot_ratio for f in edible_or_unripe],
        fallback=0.25,
    )
    green_t = _best_1d_threshold(
        [f.green_ratio for f in inm],
        [f.green_ratio for f in com],
        fallback=0.35,
    )
    return {
        "no_comestible_brown_ratio_min": brown_t,
        "no_comestible_dark_ratio_min": dark_t,
        "inmaduro_green_ratio_min": green_t,
    }


def _clamp_int(value: float, low: int, high: int) -> int:
    return max(low, min(high, int(round(value))))


def suggest_hsv_ranges(
    stats_by_class: dict[Ripeness, dict[str, ChannelStats]],
) -> dict[str, dict[str, list[int]]]:
    """Propone rangos HSV (OpenCV: H 0-179, S/V 0-255) usando p5 y p95 por clase.

    Ajusta las fronteras de H entre ``brown``, ``yellow`` y ``green`` para evitar
    solapamientos cuando los percentiles vecinos se cruzan.

    Args:
        stats_by_class: Estadísticos H, S y V por clase.

    Returns:
        Diccionario con claves ``green``, ``yellow`` y ``brown`` en formato YAML.

    Examples:
        >>> rangos = suggest_hsv_ranges(data.stats_by_class)  # doctest: +SKIP
    """
    h_key, s_key, v_key = (name for _, name, _ in _CHANNELS)
    inm = stats_by_class[Ripeness.INMADURO]
    com = stats_by_class[Ripeness.COMESTIBLE]
    no_com = stats_by_class[Ripeness.NO_COMESTIBLE]

    # H en OpenCV va de 0 a 179 (marrón < amarillo < verde)
    brown_h_low = _clamp_int(no_com[h_key].p5, 0, H_MAX)
    brown_h_high = _clamp_int(no_com[h_key].p95, brown_h_low, H_MAX)
    yellow_h_low = _clamp_int(com[h_key].p5, 0, H_MAX)
    yellow_h_high = _clamp_int(com[h_key].p95, yellow_h_low, H_MAX)
    green_h_low = _clamp_int(inm[h_key].p5, 0, H_MAX)
    green_h_high = _clamp_int(inm[h_key].p95, green_h_low, H_MAX)

    # Evitar solapamiento severo usando puntos medios entre medianas cuando se cruzan
    if brown_h_high >= yellow_h_low:
        split_by = _clamp_int((no_com[h_key].median + com[h_key].median) / 2.0, 1, H_MAX - 1)
        brown_h_high = max(brown_h_low, min(brown_h_high, split_by))
        next_y = split_by + 1 if split_by + 1 <= yellow_h_high else split_by
        yellow_h_low = max(next_y, yellow_h_low)
    if yellow_h_high >= green_h_low:
        split_yg = _clamp_int((com[h_key].median + inm[h_key].median) / 2.0, 1, H_MAX - 1)
        yellow_h_high = max(yellow_h_low, min(yellow_h_high, split_yg))
        next_g = split_yg + 1 if split_yg + 1 <= green_h_high else split_yg
        green_h_low = max(next_g, green_h_low)

    return {
        "green": {
            "lower": [
                green_h_low,
                _clamp_int(inm[s_key].p5, 0, SV_MAX),
                _clamp_int(inm[v_key].p5, 0, SV_MAX),
            ],
            "upper": [green_h_high, SV_MAX, SV_MAX],
        },
        "yellow": {
            "lower": [
                yellow_h_low,
                _clamp_int(com[s_key].p5, 0, SV_MAX),
                _clamp_int(com[v_key].p5, 0, SV_MAX),
            ],
            "upper": [yellow_h_high, SV_MAX, SV_MAX],
        },
        "brown": {
            "lower": [
                brown_h_low,
                _clamp_int(no_com[s_key].p5, 0, SV_MAX),
                _clamp_int(no_com[v_key].p5, 0, SV_MAX),
            ],
            "upper": [brown_h_high, SV_MAX, _clamp_int(no_com[v_key].p95, 30, SV_MAX)],
        },
    }


def plot_hsv_histograms(
    histograms_by_class: dict[Ripeness, dict[str, npt.NDArray[np.int64]]],
    out_dir: Path,
) -> Path:
    """Genera y guarda los histogramas normalizados de H, S y V por clase.

    Args:
        histograms_by_class: Conteos de píxeles por canal y clase.
        out_dir: Carpeta destino (por defecto ``docs/img``).

    Returns:
        Ruta del archivo PNG guardado.

    Examples:
        >>> path = plot_hsv_histograms(data.histograms_by_class, Path("docs/img"))  # doctest: +SKIP
    """
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / HIST_FILENAME

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, (_, channel_name, bins) in zip(axes, _CHANNELS, strict=True):
        x = np.arange(bins)
        for ripeness in Ripeness:
            counts = histograms_by_class[ripeness][channel_name].astype(np.float64)
            total = counts.sum()
            density = counts / total if total > 0 else counts
            ax.plot(
                x,
                density,
                label=ripeness.value,
                color=_CLASS_COLORS[ripeness],
                linewidth=1.6,
            )
            ax.fill_between(x, density, color=_CLASS_COLORS[ripeness], alpha=0.12)
        ax.set_title(channel_name)
        ax.set_xlabel("Valor")
        ax.set_ylabel("Proporción de píxeles")
        ax.set_xlim(0, bins - 1)
        ax.grid(alpha=0.25)
    axes[0].legend(loc="upper right")
    fig.suptitle("Distribución HSV dentro de la máscara por clase (train)")
    _save_figure(fig, out_path)
    return out_path


def _save_figure(fig: Figure, path: Path) -> None:
    """Guarda y cierra una figura de matplotlib."""
    from matplotlib import pyplot as plt

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def format_stats_table(data: CalibrationData) -> str:
    """Formatea en Markdown la tabla de media, mediana y percentiles 5 y 95 por clase.

    Args:
        data: Datos de calibración recolectados.

    Returns:
        Texto con el resumen por clase y la tabla de estadísticos H, S y V.

    Examples:
        >>> tabla = format_stats_table(data)  # doctest: +SKIP
    """
    lines = ["### Resumen de imágenes (train)", ""]
    lines.append("| Clase | Procesadas | Fallidas |")
    lines.append("|---|---:|---:|")
    for ripeness in Ripeness:
        lines.append(
            f"| {ripeness.value} | {data.processed_by_class[ripeness]} "
            f"| {data.failed_by_class[ripeness]} |"
        )
    lines.extend(
        [
            "",
            "### Estadísticos HSV dentro de la máscara (H en 0-179, S y V en 0-255)",
            "",
            "| Clase | Canal | Media | Mediana | P5 | P95 |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for ripeness in Ripeness:
        for _, channel_name, _ in _CHANNELS:
            st = data.stats_by_class[ripeness][channel_name]
            lines.append(
                f"| {ripeness.value} | {channel_name} | {st.mean:.1f} | {st.median:.1f} "
                f"| {st.p5:.1f} | {st.p95:.1f} |"
            )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """Punto de entrada del script.

    Args:
        argv: Argumentos de línea de comandos; ``None`` usa ``sys.argv``.

    Returns:
        Código de salida (0 = éxito, 1 = error de configuración o datos).

    Examples:
        >>> main(["--dataset", "data/train"])  # doctest: +SKIP
        0
    """
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    log = logging.getLogger("calibrate")
    args = parse_args(argv)

    try:
        thresholds = load_thresholds(args.config)
        data = collect_calibration_data(args.dataset, thresholds, logger=log)
    except (BananaError, FileNotFoundError) as exc:
        log.error("%s", exc)
        return 1

    total_ok = sum(data.processed_by_class.values())
    if total_ok == 0:
        log.error("No se procesó ninguna imagen válida en %s", args.dataset.as_posix())
        return 1

    img_path = plot_hsv_histograms(data.histograms_by_class, args.img_dir)
    hsv_proposal = suggest_hsv_ranges(data.stats_by_class)
    classifier_proposal = suggest_thresholds(data.features_by_class)
    proposal = {"features": hsv_proposal, "classifier": classifier_proposal}

    print(format_stats_table(data))
    print(f"\nHistogramas guardados en: {img_path.as_posix()}")
    print("\nPropuesta de umbrales (NO escrita en config/thresholds.yaml):\n")
    print(yaml.safe_dump(proposal, sort_keys=False, allow_unicode=True))

    if args.output is not None:
        if args.output.resolve() == Path(args.config).resolve():
            log.error("Por seguridad --output no puede sobrescribir %s", args.config.as_posix())
            return 1
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            yaml.safe_dump(proposal, sort_keys=False, allow_unicode=True), encoding="utf-8"
        )
        log.info("Propuesta guardada en %s", args.output.as_posix())

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
