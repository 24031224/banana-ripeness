"""Evaluación del clasificador de reglas sobre un dataset etiquetado.

Recorre ``data/test/<clase>/*`` (o la carpeta indicada), ejecuta
:class:`banana.pipeline.BananaPipeline`, calcula exactitud, precisión/recall/F1
por clase y matriz de confusión (destacando el recall de ``no_comestible``),
y guarda en ``docs/results/``:

* ``matriz_confusion_reglas.png``: matriz de confusión en PNG.
* ``metricas_reglas.csv`` y ``reporte_reglas.md``: métricas por clase.
* ``errores_reglas.csv``: imágenes mal clasificadas con su ``FeatureSet``.
* ``errores/``: copias de hasta las 12 imágenes más fallidas.

Uso::

    python scripts/evaluate.py --dataset data/test
"""

from __future__ import annotations

import argparse
import csv
import logging
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final

import numpy as np

from banana.acquisition import iter_dataset, load_image
from banana.common import DATASET_FOLDERS, BananaError, LabeledSample, Ripeness, Verdict
from banana.pipeline import BananaPipeline

if TYPE_CHECKING:
    from matplotlib.figure import Figure

DEFAULT_DATASET_DIR: Final[Path] = Path("data") / "test"
"""Carpeta por defecto del conjunto de evaluación."""

DEFAULT_OUT_DIR: Final[Path] = Path("docs") / "results"
"""Carpeta por defecto donde se guardan reportes, matriz y errores."""

MAX_ERROR_COPIES: Final[int] = 12
"""Número máximo de imágenes fallidas que se copian en ``errores/``."""

EVAL_FILES: Final[dict[str, str]] = {
    "confusion": "matriz_confusion_reglas.png",
    "metrics_csv": "metricas_reglas.csv",
    "report_md": "reporte_reglas.md",
    "errors_csv": "errores_reglas.csv",
    "errors_dir": "errores",
}
"""Nombres de salida en ``--out-dir``."""

_FOLDER_BY_RIPENESS: Final[dict[Ripeness, str]] = {v: k for k, v in DATASET_FOLDERS.items()}
_RIPENESS_ORDER: Final[tuple[Ripeness, ...]] = tuple(Ripeness)

_PRED_CSV_COLUMNS: Final[tuple[str, ...]] = (
    "ruta",
    "verdadero",
    "predicho",
    "confianza",
    "hue_mean",
    "hue_std",
    "saturation_mean",
    "value_mean",
    "green_ratio",
    "yellow_ratio",
    "brown_ratio",
    "dark_spot_ratio",
    "other_ratio",
    "razones",
    "error",
)


@dataclass(frozen=True, slots=True)
class Prediction:
    """Predicción de una imagen del dataset.

    Attributes:
        sample: Imagen y etiqueta verdadera.
        verdict: Veredicto del pipeline, o ``None`` si falló (p. ej. segmentación).
        error: Mensaje de error si el pipeline falló; ``None`` en caso contrario.
    """

    sample: LabeledSample
    verdict: Verdict | None
    error: str | None


@dataclass(frozen=True, slots=True)
class EvaluationReport:
    """Métricas agregadas de una evaluación.

    Attributes:
        accuracy: Exactitud global en [0, 1] (los fallos cuentan como error).
        per_class: Clase → ``{"precision", "recall", "f1", "support"}``.
        confusion: Matriz de confusión; filas = verdadero, columnas = predicho,
            en el orden de ``Ripeness``.
        failures: Número de imágenes donde el pipeline lanzó excepción.
    """

    accuracy: float
    per_class: dict[Ripeness, dict[str, float]]
    confusion: list[list[int]]
    failures: int


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Define y lee los argumentos de línea de comandos.

    Args:
        argv: Lista de argumentos; ``None`` usa ``sys.argv``.

    Returns:
        Namespace con ``dataset``, ``config``, ``out_dir`` y ``report``.

    Examples:
        >>> args = parse_args(["--dataset", "data/test"])
        >>> args.dataset.name
        'test'
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--report", type=Path, default=None)
    return parser.parse_args(argv)


def predict_dataset(dataset_root: Path, pipeline: BananaPipeline) -> list[Prediction]:
    """Clasifica cada imagen del dataset sin detenerse ante errores individuales.

    Args:
        dataset_root: Carpeta con subcarpetas por clase.
        pipeline: Pipeline configurado.

    Returns:
        Una ``Prediction`` por imagen, en orden determinista.

    Raises:
        FileNotFoundError: Si ``dataset_root`` no existe.

    Examples:
        >>> preds = predict_dataset(Path("data/test"), pipe)  # doctest: +SKIP
    """
    predictions: list[Prediction] = []
    for sample in iter_dataset(dataset_root):
        try:
            verdict = pipeline.run(load_image(sample.path)).verdict
            predictions.append(Prediction(sample=sample, verdict=verdict, error=None))
        except BananaError as exc:
            predictions.append(Prediction(sample=sample, verdict=None, error=str(exc)))
    return predictions


def compute_metrics(predictions: list[Prediction]) -> EvaluationReport:
    """Calcula las métricas a partir de las predicciones.

    Los fallos de lectura o segmentación (``verdict is None``) cuentan como
    error en ``accuracy`` y en el ``support`` (y por tanto reducen el ``recall``)
    de su clase verdadera.

    Args:
        predictions: Salida de :func:`predict_dataset`.

    Returns:
        Reporte con exactitud, métricas por clase y matriz de confusión.

    Raises:
        ValueError: Si ``predictions`` está vacía.

    Examples:
        >>> rep = compute_metrics(preds)  # doctest: +SKIP
    """
    if not predictions:
        raise ValueError("predictions no puede estar vacía")

    idx_of = {r: i for i, r in enumerate(_RIPENESS_ORDER)}
    n_classes = len(_RIPENESS_ORDER)
    confusion = [[0] * n_classes for _ in range(n_classes)]
    support = [0] * n_classes
    correct = 0
    failures = 0

    for pred in predictions:
        true_i = idx_of[pred.sample.label]
        support[true_i] += 1
        if pred.verdict is None:
            failures += 1
            continue
        pred_i = idx_of[pred.verdict.label]
        confusion[true_i][pred_i] += 1
        if pred_i == true_i:
            correct += 1

    per_class: dict[Ripeness, dict[str, float]] = {}
    for i, ripeness in enumerate(_RIPENESS_ORDER):
        tp = confusion[i][i]
        pred_total = sum(confusion[row][i] for row in range(n_classes))
        true_total = support[i]
        precision = tp / pred_total if pred_total > 0 else 0.0
        recall = tp / true_total if true_total > 0 else 0.0
        denom = precision + recall
        f1 = (2.0 * precision * recall / denom) if denom > 0 else 0.0
        per_class[ripeness] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": float(true_total),
        }

    accuracy = correct / len(predictions)
    return EvaluationReport(
        accuracy=accuracy,
        per_class=per_class,
        confusion=confusion,
        failures=failures,
    )


def _prediction_to_row(pred: Prediction) -> dict[str, str]:
    """Serializa una ``Prediction`` (con ``FeatureSet`` si existe) para CSV."""
    base: dict[str, str] = {
        "ruta": pred.sample.path.as_posix(),
        "verdadero": _FOLDER_BY_RIPENESS[pred.sample.label],
        "predicho": _FOLDER_BY_RIPENESS[pred.verdict.label] if pred.verdict else "",
        "confianza": f"{pred.verdict.confidence:.4f}" if pred.verdict else "",
        "razones": " | ".join(pred.verdict.reasons) if pred.verdict else "",
        "error": pred.error or "",
    }
    if pred.verdict is not None:
        fs = pred.verdict.features
        base.update(
            {
                "hue_mean": f"{fs.hue_mean:.3f}",
                "hue_std": f"{fs.hue_std:.3f}",
                "saturation_mean": f"{fs.saturation_mean:.3f}",
                "value_mean": f"{fs.value_mean:.3f}",
                "green_ratio": f"{fs.green_ratio:.4f}",
                "yellow_ratio": f"{fs.yellow_ratio:.4f}",
                "brown_ratio": f"{fs.brown_ratio:.4f}",
                "dark_spot_ratio": f"{fs.dark_spot_ratio:.4f}",
                "other_ratio": f"{fs.other_ratio:.4f}",
            }
        )
    else:
        for col in _PRED_CSV_COLUMNS[4:13]:
            base[col] = ""
    return base


def save_predictions_csv(predictions: list[Prediction], path: Path) -> None:
    """Guarda una fila por imagen: ruta, verdadero, predicho, confianza, características, error.

    Args:
        predictions: Predicciones a guardar.
        path: Archivo CSV de salida (se crean las carpetas necesarias).

    Examples:
        >>> save_predictions_csv(preds, Path("data/reportes/eval.csv"))  # doctest: +SKIP
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=_PRED_CSV_COLUMNS)
        writer.writeheader()
        for pred in predictions:
            writer.writerow(_prediction_to_row(pred))


def _save_metrics_csv(report: EvaluationReport, path: Path) -> None:
    """Guarda precision, recall, F1 y soporte por clase en CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ("clase", "precision", "recall", "f1", "support")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for ripeness in _RIPENESS_ORDER:
            m = report.per_class[ripeness]
            writer.writerow(
                {
                    "clase": _FOLDER_BY_RIPENESS[ripeness],
                    "precision": f"{m['precision']:.4f}",
                    "recall": f"{m['recall']:.4f}",
                    "f1": f"{m['f1']:.4f}",
                    "support": int(m["support"]),
                }
            )


def _format_report_markdown(report: EvaluationReport, total: int) -> str:
    """Genera el informe Markdown destacando el recall de ``no_comestible``."""
    no_com_recall = report.per_class[Ripeness.NO_COMESTIBLE]["recall"]
    lines = [
        "# Evaluación del clasificador de reglas",
        "",
        f"> **Recall de `no_comestible`:** **{no_com_recall:.3f}** ({no_com_recall:.1%}). "
        "Es la métrica prioritaria: clasificar un plátano no comestible como comestible es el "
        "error más grave.",
        "",
        f"- Imágenes evaluadas: **{total}** "
        f"(fallos de lectura/segmentación: **{report.failures}**)",
        f"- **Exactitud global:** **{report.accuracy:.3f}**",
        "",
        "| Clase | Precision | Recall | F1 | Soporte |",
        "|---|---:|---:|---:|---:|",
    ]
    for ripeness in _RIPENESS_ORDER:
        m = report.per_class[ripeness]
        folder = _FOLDER_BY_RIPENESS[ripeness]
        row = (
            f"| `{folder}` | {m['precision']:.3f} | {m['recall']:.3f} "
            f"| {m['f1']:.3f} | {int(m['support'])} |"
        )
        if ripeness is Ripeness.NO_COMESTIBLE:
            row = (
                f"| **`{folder}`** | **{m['precision']:.3f}** | **{m['recall']:.3f}** "
                f"| **{m['f1']:.3f}** | **{int(m['support'])}** |"
            )
        lines.append(row)
    return "\n".join(lines) + "\n"


def _plot_confusion(report: EvaluationReport, path: Path) -> None:
    """Guarda la matriz de confusión de las reglas en PNG."""
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay

    labels = [_FOLDER_BY_RIPENESS[r] for r in _RIPENESS_ORDER]
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(
        np.asarray(report.confusion, dtype=np.int64), display_labels=labels
    ).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title("Matriz de confusión - reglas (test)")
    ax.set_xlabel("Predicho")
    ax.set_ylabel("Verdadero")
    _save_figure(fig, path)


def _save_figure(fig: Figure, path: Path) -> None:
    """Guarda y cierra una figura de matplotlib."""
    from matplotlib import pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _error_severity_key(pred: Prediction) -> tuple[int, float, str]:
    """Ordena los errores del más grave al menos grave.

    Prioridad: 0 = ``No comestible`` predicho como ``Comestible``, 1 = fallo de
    segmentación/lectura, 2 = otros errores (mayor confianza primero).
    """
    if pred.verdict is None:
        return (1, 1.0, pred.sample.path.as_posix())
    if pred.sample.label is Ripeness.NO_COMESTIBLE and pred.verdict.label is Ripeness.COMESTIBLE:
        return (0, -pred.verdict.confidence, pred.sample.path.as_posix())
    return (2, -pred.verdict.confidence, pred.sample.path.as_posix())


def save_error_artifacts(
    predictions: list[Prediction], out_dir: Path, max_copies: int = MAX_ERROR_COPIES
) -> list[Prediction]:
    """Guarda el CSV de errores y copia las ``max_copies`` imágenes más fallidas.

    Args:
        predictions: Todas las predicciones del dataset.
        out_dir: Carpeta de resultados (p. ej. ``docs/results``).
        max_copies: Máximo de imágenes a copiar en ``out_dir/errores/``.

    Returns:
        Lista de predicciones erróneas ordenadas por gravedad.

    Examples:
        >>> errs = save_error_artifacts(preds, Path("docs/results"))  # doctest: +SKIP
    """
    errors = [p for p in predictions if p.verdict is None or p.verdict.label is not p.sample.label]
    errors.sort(key=_error_severity_key)

    save_predictions_csv(errors, out_dir / EVAL_FILES["errors_csv"])

    err_dir = out_dir / EVAL_FILES["errors_dir"]
    if err_dir.exists():
        shutil.rmtree(err_dir)
    err_dir.mkdir(parents=True, exist_ok=True)

    for idx, pred in enumerate(errors[:max_copies], start=1):
        true_name = _FOLDER_BY_RIPENESS[pred.sample.label]
        pred_name = _FOLDER_BY_RIPENESS[pred.verdict.label] if pred.verdict else "error"
        dest_name = f"{idx:02d}_real-{true_name}_pred-{pred_name}_{pred.sample.path.name}"
        if pred.sample.path.is_file():
            shutil.copy2(pred.sample.path, err_dir / dest_name)

    return errors


def main(argv: list[str] | None = None) -> int:
    """Punto de entrada del script.

    Args:
        argv: Argumentos de línea de comandos; ``None`` usa ``sys.argv``.

    Returns:
        Código de salida (0 = éxito, 1 = error de configuración o datos).

    Examples:
        >>> main(["--dataset", "data/test"])  # doctest: +SKIP
        0
    """
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    log = logging.getLogger("evaluate")
    args = parse_args(argv)

    try:
        pipeline = (
            BananaPipeline.from_yaml(args.config)
            if args.config is not None
            else BananaPipeline.from_yaml()
        )
        predictions = predict_dataset(args.dataset, pipeline)
        report = compute_metrics(predictions)
    except (BananaError, FileNotFoundError, ValueError) as exc:
        log.error("%s", exc)
        return 1

    args.out_dir.mkdir(parents=True, exist_ok=True)
    _plot_confusion(report, args.out_dir / EVAL_FILES["confusion"])
    _save_metrics_csv(report, args.out_dir / EVAL_FILES["metrics_csv"])
    (args.out_dir / EVAL_FILES["report_md"]).write_text(
        _format_report_markdown(report, len(predictions)), encoding="utf-8"
    )
    errors = save_error_artifacts(predictions, args.out_dir)

    if args.report is not None:
        save_predictions_csv(predictions, args.report)

    no_com_recall = report.per_class[Ripeness.NO_COMESTIBLE]["recall"]
    log.info(
        "Evaluadas %d imágenes | Exactitud=%.3f | Recall no_comestible=%.3f | Errores=%d",
        len(predictions),
        report.accuracy,
        no_com_recall,
        len(errors),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
