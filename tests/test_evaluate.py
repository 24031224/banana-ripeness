"""Tests de scripts/evaluate.py con un mini-dataset sintético."""

from __future__ import annotations

import csv
from pathlib import Path

import cv2
import pytest

from banana.common import BGRImage, LabeledSample, Ripeness
from banana.config import Thresholds
from banana.pipeline import BananaPipeline
from conftest import HSV_BROWN, HSV_GREEN, HSV_YELLOW, make_banana_image
from evaluate import (
    EVAL_FILES,
    Prediction,
    compute_metrics,
    main,
    parse_args,
    predict_dataset,
    save_error_artifacts,
    save_predictions_csv,
)

CONFIG_PATH = Path(__file__).resolve().parents[1] / "config" / "thresholds.yaml"


def _write_png(path: Path, image: BGRImage) -> None:
    """Guarda PNG sintético usando imencode + tofile (seguro en Windows)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", image)
    assert ok
    buf.tofile(path)


@pytest.fixture
def eval_dataset(tmp_path: Path) -> Path:
    root = tmp_path / "test"
    colors = {
        "inmaduro": HSV_GREEN,
        "comestible": HSV_YELLOW,
        "no_comestible": HSV_BROWN,
    }
    for folder, (h, s, v) in colors.items():
        for i in range(3):
            _write_png(root / folder / f"{i}.png", make_banana_image((h + i, s, v)))
    return root


def test_parse_args_defaults() -> None:
    args = parse_args([])
    assert args.dataset == Path("data") / "test"
    assert args.out_dir == Path("docs") / "results"
    assert args.report is None


def test_predict_and_compute_metrics_with_failure(
    eval_dataset: Path, thresholds: Thresholds, empty_image: BGRImage
) -> None:
    _write_png(eval_dataset / "comestible" / "vacia.png", empty_image)
    pipe = BananaPipeline(thresholds)
    preds = predict_dataset(eval_dataset, pipe)
    assert len(preds) == 10

    report = compute_metrics(preds)
    assert report.failures == 1
    assert report.accuracy == pytest.approx(0.9)
    assert report.per_class[Ripeness.NO_COMESTIBLE]["recall"] == pytest.approx(1.0)
    assert report.per_class[Ripeness.COMESTIBLE]["recall"] == pytest.approx(0.75)


def test_compute_metrics_empty_raises() -> None:
    with pytest.raises(ValueError):
        compute_metrics([])


def test_save_predictions_and_errors(
    eval_dataset: Path, thresholds: Thresholds, tmp_path: Path
) -> None:
    # Ponemos una imagen amarilla dentro de no_comestible para forzar un error grave
    _write_png(eval_dataset / "no_comestible" / "falso_ok.png", make_banana_image(HSV_YELLOW))
    pipe = BananaPipeline(thresholds)
    preds = predict_dataset(eval_dataset, pipe)

    csv_path = tmp_path / "all.csv"
    save_predictions_csv(preds, csv_path)
    with csv_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 10

    out_dir = tmp_path / "results"
    errors = save_error_artifacts(preds, out_dir, max_copies=12)
    assert len(errors) == 1
    copied = list((out_dir / EVAL_FILES["errors_dir"]).iterdir())
    assert len(copied) == 1
    assert "real-no_comestible_pred-comestible" in copied[0].name


def test_main_writes_all_outputs(eval_dataset: Path, empty_image: BGRImage, tmp_path: Path) -> None:
    _write_png(eval_dataset / "comestible" / "vacia.png", empty_image)
    out_dir = tmp_path / "results"
    full_csv = tmp_path / "full.csv"
    code = main(
        [
            "--dataset",
            str(eval_dataset),
            "--config",
            str(CONFIG_PATH),
            "--out-dir",
            str(out_dir),
            "--report",
            str(full_csv),
        ]
    )
    assert code == 0
    assert (out_dir / EVAL_FILES["confusion"]).stat().st_size > 0
    assert (out_dir / EVAL_FILES["metrics_csv"]).is_file()
    assert (out_dir / EVAL_FILES["errors_csv"]).is_file()
    assert full_csv.is_file()
    md = (out_dir / EVAL_FILES["report_md"]).read_text(encoding="utf-8")
    assert "Recall de `no_comestible`" in md


def test_main_missing_dataset_returns_1(tmp_path: Path) -> None:
    assert main(["--dataset", str(tmp_path / "missing")]) == 1


def test_compute_metrics_tracks_missing_verdict_only() -> None:
    p = Prediction(
        sample=LabeledSample(path=Path("x.png"), label=Ripeness.INMADURO),
        verdict=None,
        error="fallo",
    )
    rep = compute_metrics([p])
    assert rep.failures == 1
    assert rep.accuracy == 0.0
