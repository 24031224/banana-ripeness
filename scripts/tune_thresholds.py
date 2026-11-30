"""Ajuste automático de umbrales de clasificación mediante búsqueda en rejilla y CV-5.

Usa exclusivamente ``data/train/`` (cacheando las características en
``data/features_train.csv``) y **nunca** lee ``data/test/``. Evalúa combinaciones
de ``no_comestible_brown_ratio_min``, ``no_comestible_dark_ratio_min`` e
``inmaduro_green_ratio_min`` con validación cruzada estratificada de 5
particiones sobre train, maximizando F1 macro con penalización fuerte si cae el
recall de ``no_comestible``.

Escribe:
* ``config/thresholds.proposed.yaml`` (no sobrescribe ``config/thresholds.yaml``)
* ``docs/results/tuning.md`` con la tabla de resultados y la justificación.

Uso::

    python scripts/tune_thresholds.py
    python scripts/tune_thresholds.py --refresh
"""

from __future__ import annotations

import argparse
import copy
import csv
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np
import numpy.typing as npt
import yaml
from sklearn.model_selection import StratifiedKFold

from banana.common import DATASET_FOLDERS, BananaError
from banana.config import DEFAULT_THRESHOLDS_PATH, ClassifierConfig, load_thresholds
from banana.pipeline import BananaPipeline
from extract_dataset import (
    DEFAULT_DATA_DIR,
    LABEL_COLUMN,
    DatasetError,
    extract_dataset,
    save_csv,
)

DEFAULT_PROPOSED_PATH: Final[Path] = Path("config") / "thresholds.proposed.yaml"
"""Ruta de salida para la propuesta YAML (nunca sobrescribe el oficial)."""

DEFAULT_REPORT_PATH: Final[Path] = Path("docs") / "results" / "tuning.md"
"""Ruta del informe de ajuste en Markdown."""

CRITICAL_CLASS: Final[str] = "no_comestible"
"""Clase prioritaria cuyo recall se protege con penalización."""

CV_FOLDS: Final[int] = 5
"""Número de particiones de la validación cruzada estratificada sobre train."""

CV_RANDOM_STATE: Final[int] = 42
"""Semilla fija para reproducibilidad de las particiones."""

DEFAULT_MIN_RECALL: Final[float] = 0.90
"""Recall mínimo objetivo para ``no_comestible`` antes de aplicar penalización."""

DEFAULT_PENALTY_WEIGHT: Final[float] = 2.0
"""Peso de penalización cuando ``recall(no_comestible) < min_recall``."""

CLASS_ORDER: Final[tuple[str, ...]] = tuple(DATASET_FOLDERS)
"""Orden fijo de clases (carpetas): inmaduro, comestible, no_comestible."""

_REQUIRED_TUNING_COLUMNS: Final[tuple[str, ...]] = (
    LABEL_COLUMN,
    "pct_verde",
    "pct_marron",
    "pct_oscuro",
)

DEFAULT_BROWN_GRID: Final[tuple[float, ...]] = tuple(round(0.02 * i, 2) for i in range(5, 31))
DEFAULT_DARK_GRID: Final[tuple[float, ...]] = tuple(round(0.02 * i, 2) for i in range(2, 21))
DEFAULT_GREEN_GRID: Final[tuple[float, ...]] = tuple(round(0.02 * i, 2) for i in range(5, 31))


@dataclass(frozen=True, slots=True)
class TuningDataset:
    """Datos cacheados de train necesarios para evaluar reglas en rejilla.

    Attributes:
        green: Vector ``pct_verde`` en [0, 1].
        brown: Vector ``pct_marron`` en [0, 1].
        dark: Vector ``pct_oscuro`` en [0, 1].
        y: Arreglo de etiquetas enteras indexadas según ``CLASS_ORDER``.
    """

    green: npt.NDArray[np.float64]
    brown: npt.NDArray[np.float64]
    dark: npt.NDArray[np.float64]
    y: npt.NDArray[np.int64]


@dataclass(frozen=True, slots=True)
class CandidateResult:
    """Resultado agregado de validación cruzada para un trío de umbrales.

    Attributes:
        brown_min: Umbral ``no_comestible_brown_ratio_min``.
        dark_min: Umbral ``no_comestible_dark_ratio_min``.
        green_min: Umbral ``inmaduro_green_ratio_min``.
        score: Puntuación objetivo (F1 macro menos penalización por bajo recall).
        macro_f1: F1 macro medio en los folds de validación.
        accuracy: Exactitud global media en validación.
        no_comestible_recall: Recall medio de ``no_comestible`` en validación.
        per_class_f1: F1 medio por clase.
        per_class_recall: Recall medio por clase.
        per_class_precision: Precisión media por clase.
    """

    brown_min: float
    dark_min: float
    green_min: float
    score: float
    macro_f1: float
    accuracy: float
    no_comestible_recall: float
    per_class_f1: dict[str, float]
    per_class_recall: dict[str, float]
    per_class_precision: dict[str, float]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Define y lee los argumentos de línea de comandos.

    Args:
        argv: Lista de argumentos; ``None`` usa ``sys.argv``.

    Returns:
        Namespace con rutas de datos, configuración, salidas y parámetros de búsqueda.

    Examples:
        >>> args = parse_args([])
        >>> args.proposed_yaml.name
        'thresholds.proposed.yaml'
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--config", type=Path, default=DEFAULT_THRESHOLDS_PATH)
    parser.add_argument("--proposed-yaml", type=Path, default=DEFAULT_PROPOSED_PATH)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Reextrae data/features_train.csv desde data/train aunque ya exista en caché.",
    )
    parser.add_argument(
        "--min-recall",
        type=float,
        default=DEFAULT_MIN_RECALL,
        help="Recall mínimo objetivo de no_comestible antes de penalizar.",
    )
    parser.add_argument(
        "--penalty-weight",
        type=float,
        default=DEFAULT_PENALTY_WEIGHT,
        help="Factor de penalización por cada punto debajo de --min-recall.",
    )
    return parser.parse_args(argv)


def ensure_train_features_csv(
    data_dir: Path, config_path: Path, refresh: bool, logger: logging.Logger
) -> Path:
    """Devuelve la ruta a ``features_train.csv``, extrayéndolo de ``train`` si falta.

    Nunca accede a ``data/test``.

    Args:
        data_dir: Carpeta raíz de datos (contiene ``train/``).
        config_path: Ruta al YAML usado para extraer características.
        refresh: Si es ``True``, vuelve a extraer aunque exista el CSV en caché.
        logger: Logger de progreso.

    Returns:
        Ruta al archivo ``data/features_train.csv``.

    Raises:
        DatasetError: Si ``data/train`` falta o no produce filas válidas.
        ConfigError: Si el YAML es inválido.

    Examples:
        >>> p = ensure_train_features_csv(
        ...     Path("data"), Path("config/thresholds.yaml"), False, log
        ... )  # doctest: +SKIP
    """
    csv_path = data_dir / "features_train.csv"
    if csv_path.is_file() and not refresh:
        logger.info("Usando características en caché: %s", csv_path.as_posix())
        return csv_path

    thresholds = load_thresholds(config_path)
    pipeline = BananaPipeline(thresholds)
    rows = extract_dataset(data_dir / "train", pipeline, logger)
    save_csv(rows, csv_path)
    logger.info("Características cacheadas en %s (%d filas)", csv_path.as_posix(), len(rows))
    return csv_path


def load_tuning_dataset(csv_path: Path) -> TuningDataset:
    """Carga ``features_train.csv`` en vectores NumPy para búsqueda rápida en rejilla.

    Args:
        csv_path: Ruta al CSV generado desde ``data/train``.

    Returns:
        ``TuningDataset`` con vectores alineados y etiquetas enteras.

    Raises:
        DatasetError: Si el archivo falta, le faltan columnas, está vacío o tiene
            etiquetas desconocidas.

    Examples:
        >>> ds = load_tuning_dataset(Path("data/features_train.csv"))  # doctest: +SKIP
    """
    if not csv_path.is_file():
        raise DatasetError(f"No existe el CSV de train: {csv_path.as_posix()}")

    class_to_idx = {name: i for i, name in enumerate(CLASS_ORDER)}
    green: list[float] = []
    brown: list[float] = []
    dark: list[float] = []
    labels: list[int] = []

    with csv_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames or []
        missing = [c for c in _REQUIRED_TUNING_COLUMNS if c not in fieldnames]
        if missing:
            raise DatasetError(f"Faltan columnas en {csv_path}: {', '.join(missing)}")
        for row in reader:
            raw_label = row[LABEL_COLUMN].strip()
            if raw_label not in class_to_idx:
                raise DatasetError(f"Etiqueta desconocida en {csv_path}: {raw_label!r}")
            try:
                green.append(float(row["pct_verde"]))
                brown.append(float(row["pct_marron"]))
                dark.append(float(row["pct_oscuro"]))
            except (ValueError, TypeError) as exc:
                raise DatasetError(f"Valor no numérico en {csv_path}: {exc}") from exc
            labels.append(class_to_idx[raw_label])

    if not labels:
        raise DatasetError(f"El CSV está vacío: {csv_path.as_posix()}")

    return TuningDataset(
        green=np.asarray(green, dtype=np.float64),
        brown=np.asarray(brown, dtype=np.float64),
        dark=np.asarray(dark, dtype=np.float64),
        y=np.asarray(labels, dtype=np.int64),
    )


def predict_vectorized(
    dataset: TuningDataset, brown_min: float, dark_min: float, green_min: float
) -> npt.NDArray[np.int64]:
    """Aplica las reglas de :func:`banana.classifier.classify_rules` de forma vectorizada.

    Orden de prioridad: ``no_comestible`` (2) > ``inmaduro`` (0) > ``comestible`` (1).

    Args:
        dataset: Vectores de características de train.
        brown_min: Umbral ``no_comestible_brown_ratio_min``.
        dark_min: Umbral ``no_comestible_dark_ratio_min``.
        green_min: Umbral ``inmaduro_green_ratio_min``.

    Returns:
        Arreglo entero de predicciones con índices en ``CLASS_ORDER``.

    Examples:
        >>> preds = predict_vectorized(ds, 0.40, 0.25, 0.35)  # doctest: +SKIP
    """
    inm_idx, com_idx, no_com_idx = 0, 1, 2
    preds = np.full(len(dataset.y), com_idx, dtype=np.int64)
    is_inmaduro = dataset.green >= green_min
    is_no_comestible = (dataset.brown >= brown_min) | (dataset.dark >= dark_min)
    preds[is_inmaduro] = inm_idx
    preds[is_no_comestible] = no_com_idx  # prioridad alta: sobrescribe a inmaduro
    return preds


def objective_score(
    macro_f1: float,
    no_comestible_recall: float,
    min_recall: float = DEFAULT_MIN_RECALL,
    penalty_weight: float = DEFAULT_PENALTY_WEIGHT,
) -> float:
    """Calcula la puntuación objetivo penalizando caídas de recall en ``no_comestible``.

    Args:
        macro_f1: F1 macro promedio en [0, 1].
        no_comestible_recall: Recall de ``no_comestible`` en [0, 1].
        min_recall: Umbral de recall mínimo deseado para ``no_comestible``.
        penalty_weight: Penalización multiplicativa aplicada al déficit de recall.

    Returns:
        Puntuación escalar (mayor es mejor).

    Examples:
        >>> objective_score(0.85, 0.92) > objective_score(0.88, 0.70)
        True
    """
    deficit = max(0.0, min_recall - no_comestible_recall)
    return float(macro_f1 + 0.05 * no_comestible_recall - penalty_weight * deficit)


def _fold_metrics(
    y_true: npt.NDArray[np.int64], y_pred: npt.NDArray[np.int64]
) -> tuple[
    float,
    float,
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
]:
    """Calcula exactitud, F1 macro y precisión/recall/F1 por clase para 3 clases."""
    n_classes = len(CLASS_ORDER)
    cm = np.bincount(y_true * n_classes + y_pred, minlength=n_classes * n_classes).reshape(
        n_classes, n_classes
    )
    tp = np.diag(cm).astype(np.float64)
    pred_sum = cm.sum(axis=0).astype(np.float64)
    true_sum = cm.sum(axis=1).astype(np.float64)

    precision = np.divide(tp, pred_sum, out=np.zeros(n_classes), where=pred_sum > 0)
    recall = np.divide(tp, true_sum, out=np.zeros(n_classes), where=true_sum > 0)
    denom = precision + recall
    f1 = np.divide(2.0 * precision * recall, denom, out=np.zeros(n_classes), where=denom > 0)

    total = float(cm.sum())
    acc = float(tp.sum() / total) if total > 0 else 0.0
    macro_f1 = float(f1.mean())
    return acc, macro_f1, precision, recall, f1


def evaluate_candidate_cv(
    dataset: TuningDataset,
    folds: Sequence[tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]],
    brown_min: float,
    dark_min: float,
    green_min: float,
    min_recall: float = DEFAULT_MIN_RECALL,
    penalty_weight: float = DEFAULT_PENALTY_WEIGHT,
) -> CandidateResult:
    """Evalúa un trío de umbrales usando los folds de validación cruzada dados.

    Args:
        dataset: Conjunto de características de train.
        folds: Lista de pares ``(train_idx, val_idx)``.
        brown_min: Umbral ``no_comestible_brown_ratio_min``.
        dark_min: Umbral ``no_comestible_dark_ratio_min``.
        green_min: Umbral ``inmaduro_green_ratio_min``.
        min_recall: Recall mínimo objetivo para ``no_comestible``.
        penalty_weight: Peso de penalización si el recall cae bajo ``min_recall``.

    Returns:
        ``CandidateResult`` con promedios sobre los folds de validación.

    Examples:
        >>> res = evaluate_candidate_cv(ds, folds, 0.40, 0.25, 0.35)  # doctest: +SKIP
    """
    all_preds = predict_vectorized(dataset, brown_min, dark_min, green_min)

    macro_f1s: list[float] = []
    accs: list[float] = []
    precisions: list[npt.NDArray[np.float64]] = []
    recalls: list[npt.NDArray[np.float64]] = []
    f1s: list[npt.NDArray[np.float64]] = []

    for _, val_idx in folds:
        acc, macro_f1, p, r, f = _fold_metrics(dataset.y[val_idx], all_preds[val_idx])
        accs.append(acc)
        macro_f1s.append(macro_f1)
        precisions.append(p)
        recalls.append(r)
        f1s.append(f)

    mean_macro_f1 = float(np.mean(macro_f1s))
    mean_acc = float(np.mean(accs))
    mean_p = np.mean(precisions, axis=0)
    mean_r = np.mean(recalls, axis=0)
    mean_f = np.mean(f1s, axis=0)
    no_com_recall = float(mean_r[2])
    score = objective_score(mean_macro_f1, no_com_recall, min_recall, penalty_weight)

    return CandidateResult(
        brown_min=brown_min,
        dark_min=dark_min,
        green_min=green_min,
        score=score,
        macro_f1=mean_macro_f1,
        accuracy=mean_acc,
        no_comestible_recall=no_com_recall,
        per_class_f1={name: float(mean_f[i]) for i, name in enumerate(CLASS_ORDER)},
        per_class_recall={name: float(mean_r[i]) for i, name in enumerate(CLASS_ORDER)},
        per_class_precision={name: float(mean_p[i]) for i, name in enumerate(CLASS_ORDER)},
    )


def build_cv_folds(
    y: npt.NDArray[np.int64], n_splits: int = CV_FOLDS
) -> list[tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]]:
    """Construye particiones estratificadas sobre train respetando el mínimo por clase.

    Args:
        y: Vector de etiquetas enteras.
        n_splits: Número máximo de particiones (por defecto 5).

    Returns:
        Lista de pares ``(train_idx, val_idx)``.

    Raises:
        DatasetError: Si alguna clase tiene menos de 2 muestras para estratificar.

    Examples:
        >>> folds = build_cv_folds(np.array([0, 0, 1, 1, 2, 2]), n_splits=2)
        >>> len(folds)
        2
    """
    _, counts = np.unique(y, return_counts=True)
    min_class_count = int(counts.min()) if len(counts) else 0
    if len(counts) < len(CLASS_ORDER) or min_class_count < 2:
        raise DatasetError("Se requieren las 3 clases con al menos 2 muestras cada una para CV.")
    effective_splits = min(n_splits, min_class_count)
    skf = StratifiedKFold(n_splits=effective_splits, shuffle=True, random_state=CV_RANDOM_STATE)
    return list(skf.split(np.zeros(len(y)), y))


def grid_search_thresholds(
    dataset: TuningDataset,
    brown_grid: Sequence[float] = DEFAULT_BROWN_GRID,
    dark_grid: Sequence[float] = DEFAULT_DARK_GRID,
    green_grid: Sequence[float] = DEFAULT_GREEN_GRID,
    min_recall: float = DEFAULT_MIN_RECALL,
    penalty_weight: float = DEFAULT_PENALTY_WEIGHT,
    n_splits: int = CV_FOLDS,
) -> tuple[list[CandidateResult], int]:
    """Ejecuta búsqueda en rejilla con CV estratificada y devuelve candidatos ordenados.

    Args:
        dataset: Datos de train cargados.
        brown_grid: Valores candidatos de ``no_comestible_brown_ratio_min``.
        dark_grid: Valores candidatos de ``no_comestible_dark_ratio_min``.
        green_grid: Valores candidatos de ``inmaduro_green_ratio_min``.
        min_recall: Recall mínimo objetivo para ``no_comestible``.
        penalty_weight: Peso de penalización bajo ``min_recall``.
        n_splits: Particiones de validación cruzada.

    Returns:
        Tupla ``(resultados_ordenados_desc, n_folds_usados)``.

    Examples:
        >>> ranked, k = grid_search_thresholds(
        ...     ds, [0.3, 0.4], [0.2], [0.3, 0.4], n_splits=2
        ... )  # doctest: +SKIP
    """
    folds = build_cv_folds(dataset.y, n_splits=n_splits)
    results = [
        evaluate_candidate_cv(
            dataset,
            folds,
            brown_min=b,
            dark_min=d,
            green_min=g,
            min_recall=min_recall,
            penalty_weight=penalty_weight,
        )
        for b in brown_grid
        for d in dark_grid
        for g in green_grid
    ]
    results.sort(
        key=lambda r: (r.score, r.no_comestible_recall, r.macro_f1),
        reverse=True,
    )
    return results, len(folds)


def write_proposed_yaml(base_config_path: Path, proposed_path: Path, best: CandidateResult) -> Path:
    """Genera ``config/thresholds.proposed.yaml`` sin modificar ``config/thresholds.yaml``.

    Args:
        base_config_path: Ruta al YAML base.
        proposed_path: Ruta destino de la propuesta.
        best: Mejor candidato encontrado en la rejilla.

    Returns:
        Ruta del YAML propuesto escrito.

    Raises:
        ValueError: Si ``proposed_path`` apunta al archivo oficial ``base_config_path``.

    Examples:
        >>> write_proposed_yaml(
        ...     Path("config/thresholds.yaml"), Path("config/thresholds.proposed.yaml"), best
        ... )  # doctest: +SKIP
    """
    if proposed_path.resolve() == base_config_path.resolve():
        raise ValueError("proposed_path no puede sobrescribir el YAML oficial.")

    raw: dict[str, Any] = copy.deepcopy(
        yaml.safe_load(base_config_path.read_text(encoding="utf-8"))
    )
    raw["classifier"] = {
        "no_comestible_brown_ratio_min": round(best.brown_min, 3),
        "no_comestible_dark_ratio_min": round(best.dark_min, 3),
        "inmaduro_green_ratio_min": round(best.green_min, 3),
    }
    proposed_path.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "# Propuesta de umbrales generada por scripts/tune_thresholds.py (CV-5 sobre train).\n"
        "# Revisa este archivo y copia al config/thresholds.yaml lo que acuerde el equipo.\n\n"
    )
    proposed_path.write_text(
        header + yaml.safe_dump(raw, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    return proposed_path


def format_tuning_report(
    dataset: TuningDataset,
    baseline: CandidateResult,
    ranked: Sequence[CandidateResult],
    n_folds: int,
    min_recall: float,
    penalty_weight: float,
    top_n: int = 10,
) -> str:
    """Construye el informe Markdown ``docs/results/tuning.md``.

    Args:
        dataset: Conjunto de train evaluado.
        baseline: Resultado del ``config/thresholds.yaml`` actual en los mismos folds.
        ranked: Candidatos ordenados de mejor a peor.
        n_folds: Número de folds usados.
        min_recall: Recall mínimo objetivo para ``no_comestible``.
        penalty_weight: Peso de penalización usado.
        top_n: Cantidad de candidatos a mostrar en la tabla.

    Returns:
        Documento Markdown completo.

    Examples:
        >>> md = format_tuning_report(ds, base, ranked, 5, 0.90, 2.0)  # doctest: +SKIP
    """
    best = ranked[0]
    counts = {name: int(np.count_nonzero(dataset.y == i)) for i, name in enumerate(CLASS_ORDER)}
    lines = [
        "# Informe de ajuste de umbrales (CV sobre train)",
        "",
        "Ajuste ejecutado **exclusivamente sobre `data/train/`** (`data/features_train.csv`). "
        "`data/test/` no fue leído en ningún momento.",
        "",
        "## Resumen del conjunto de entrenamiento",
        "",
        f"- Total de muestras: **{len(dataset.y)}**",
        f"- `inmaduro`: {counts['inmaduro']} | `comestible`: {counts['comestible']} "
        f"| `no_comestible`: {counts['no_comestible']}",
        f"- Validación cruzada: **{n_folds} particiones estratificadas** "
        f"(`random_state={CV_RANDOM_STATE}`)",
        f"- Función objetivo: `F1_macro + 0.05 * recall(no_comestible) "
        f"- {penalty_weight:.1f} * max(0, {min_recall:.2f} - recall(no_comestible))`",
        "",
        "## Comparación: configuración base vs propuesta",
        "",
        "| Métrica | Base (`thresholds.yaml`) | Propuesta (`thresholds.proposed.yaml`) |",
        "|---|---:|---:|",
        f"| `no_comestible_brown_ratio_min` | {baseline.brown_min:.2f} "
        f"| **{best.brown_min:.2f}** |",
        f"| `no_comestible_dark_ratio_min` | {baseline.dark_min:.2f} | **{best.dark_min:.2f}** |",
        f"| `inmaduro_green_ratio_min` | {baseline.green_min:.2f} | **{best.green_min:.2f}** |",
        f"| F1 macro (CV-{n_folds}) | {baseline.macro_f1:.3f} | **{best.macro_f1:.3f}** |",
        f"| Exactitud (CV-{n_folds}) | {baseline.accuracy:.3f} | **{best.accuracy:.3f}** |",
        f"| **Recall `no_comestible`** | {baseline.no_comestible_recall:.3f} "
        f"| **{best.no_comestible_recall:.3f}** |",
        f"| Score penalizado | {baseline.score:.3f} | **{best.score:.3f}** |",
        "",
        "### Métricas por clase de la propuesta (media CV)",
        "",
        "| Clase | Precisión | Recall | F1 |",
        "|---|---:|---:|---:|",
    ]
    for name in CLASS_ORDER:
        lines.append(
            f"| `{name}` | {best.per_class_precision[name]:.3f} "
            f"| {best.per_class_recall[name]:.3f} | {best.per_class_f1[name]:.3f} |"
        )

    lines.extend(
        [
            "",
            f"## Top {min(top_n, len(ranked))} combinaciones de la rejilla",
            "",
            "| # | `brown_min` | `dark_min` | `green_min` "
            "| F1 macro | Recall `no_comestible` | Exactitud | Score |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for rank, cand in enumerate(ranked[:top_n], start=1):
        lines.append(
            f"| {rank} | {cand.brown_min:.2f} | {cand.dark_min:.2f} | {cand.green_min:.2f} "
            f"| {cand.macro_f1:.3f} | {cand.no_comestible_recall:.3f} "
            f"| {cand.accuracy:.3f} | {cand.score:.3f} |"
        )

    lines.extend(
        [
            "",
            "## Umbrales elegidos y justificación",
            "",
            f"- **`no_comestible_brown_ratio_min = {best.brown_min:.2f}`** y "
            f"**`no_comestible_dark_ratio_min = {best.dark_min:.2f}`**: priorizan detectar "
            f"plátanos no comestibles (recall medio en CV de **{best.no_comestible_recall:.1%}**), "
            "evitando clasificar un plátano en mal estado como comestible.",
            f"- **`inmaduro_green_ratio_min = {best.green_min:.2f}`**: separa los plátanos verdes "
            f"de los comestibles con el mejor equilibrio en F1 macro (**{best.macro_f1:.3f}**).",
        ]
    )
    return "\n".join(lines) + "\n"


def _evaluate_baseline(
    dataset: TuningDataset,
    cfg: ClassifierConfig,
    n_splits: int,
    min_recall: float,
    penalty_weight: float,
) -> CandidateResult:
    folds = build_cv_folds(dataset.y, n_splits=n_splits)
    return evaluate_candidate_cv(
        dataset,
        folds,
        brown_min=cfg.no_comestible_brown_ratio_min,
        dark_min=cfg.no_comestible_dark_ratio_min,
        green_min=cfg.inmaduro_green_ratio_min,
        min_recall=min_recall,
        penalty_weight=penalty_weight,
    )


def main(argv: list[str] | None = None) -> int:
    """Punto de entrada del script.

    Args:
        argv: Argumentos de línea de comandos; ``None`` usa ``sys.argv``.

    Returns:
        Código de salida (0 = éxito, 1 = error).

    Examples:
        >>> main([])  # doctest: +SKIP
        0
    """
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    log = logging.getLogger("tune_thresholds")
    args = parse_args(argv)

    try:
        thresholds = load_thresholds(args.config)
        csv_path = ensure_train_features_csv(args.data_dir, args.config, args.refresh, log)
        dataset = load_tuning_dataset(csv_path)
        ranked, n_folds = grid_search_thresholds(
            dataset,
            min_recall=args.min_recall,
            penalty_weight=args.penalty_weight,
        )
        baseline = _evaluate_baseline(
            dataset,
            thresholds.classifier,
            n_splits=n_folds,
            min_recall=args.min_recall,
            penalty_weight=args.penalty_weight,
        )
        best = ranked[0]
        write_proposed_yaml(args.config, args.proposed_yaml, best)
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(
            format_tuning_report(
                dataset,
                baseline,
                ranked,
                n_folds,
                args.min_recall,
                args.penalty_weight,
            ),
            encoding="utf-8",
        )
    except (BananaError, ValueError) as exc:
        log.error("%s", exc)
        return 1

    log.info(
        "Mejor propuesta: brown=%.2f, dark=%.2f, green=%.2f | F1=%.3f | recall no_com=%.3f",
        best.brown_min,
        best.dark_min,
        best.green_min,
        best.macro_f1,
        best.no_comestible_recall,
    )
    log.info("YAML propuesto: %s", args.proposed_yaml.as_posix())
    log.info("Informe escrito: %s", args.report.as_posix())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
