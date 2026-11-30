"""Tests de scripts/tune_thresholds.py con datos sintéticos en tmp_path."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from banana.classifier import classify_rules
from banana.common import DATASET_FOLDERS, BGRImage, FeatureSet
from banana.config import ClassifierConfig, load_thresholds
from conftest import HSV_BROWN, HSV_GREEN, HSV_YELLOW, make_banana_image
from tune_thresholds import (
    CLASS_ORDER,
    TuningDataset,
    grid_search_thresholds,
    load_tuning_dataset,
    main,
    objective_score,
    parse_args,
    predict_vectorized,
    write_proposed_yaml,
)

CONFIG_PATH = Path(__file__).resolve().parents[1] / "config" / "thresholds.yaml"


def _write_png(path: Path, image: BGRImage) -> None:
    """Guarda PNG sintético usando imencode + tofile (seguro en Windows)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", image)
    assert ok
    buf.tofile(path)


@pytest.fixture
def synthetic_train(tmp_path: Path) -> Path:
    data_dir = tmp_path / "data"
    colors = {
        "inmaduro": HSV_GREEN,
        "comestible": HSV_YELLOW,
        "no_comestible": HSV_BROWN,
    }
    for folder, (h, s, v) in colors.items():
        for i in range(5):
            _write_png(data_dir / "train" / folder / f"{i}.png", make_banana_image((h + i, s, v)))
    return data_dir


def test_parse_args_defaults() -> None:
    args = parse_args([])
    assert args.proposed_yaml == Path("config") / "thresholds.proposed.yaml"
    assert args.report == Path("docs") / "results" / "tuning.md"
    assert not args.refresh


def test_predict_vectorized_matches_classify_rules() -> None:
    samples = [
        (0.05, 0.02, 0.80),
        (0.50, 0.05, 0.60),  # prioridad no_comestible sobre inmaduro
        (0.10, 0.30, 0.05),
        (0.10, 0.05, 0.10),
        (0.40, 0.25, 0.35),
    ]
    ds = TuningDataset(
        green=np.array([s[2] for s in samples]),
        brown=np.array([s[0] for s in samples]),
        dark=np.array([s[1] for s in samples]),
        y=np.zeros(len(samples), dtype=np.int64),
    )
    cfg = ClassifierConfig(
        no_comestible_brown_ratio_min=0.40,
        no_comestible_dark_ratio_min=0.25,
        inmaduro_green_ratio_min=0.35,
    )
    preds = predict_vectorized(ds, 0.40, 0.25, 0.35)
    folder_by_ripeness = {v: k for k, v in DATASET_FOLDERS.items()}
    for idx, (brown, dark, green) in enumerate(samples):
        fs = FeatureSet(0.0, 0.0, 0.0, 0.0, green, 0.0, brown, dark, (1.0,))
        expected_folder = folder_by_ripeness[classify_rules(fs, cfg).label]
        assert CLASS_ORDER[int(preds[idx])] == expected_folder


def test_objective_score_penalizes_low_recall() -> None:
    assert objective_score(0.85, 0.92, min_recall=0.90) > objective_score(
        0.95, 0.70, min_recall=0.90
    )


def test_grid_search_finds_separating_thresholds() -> None:
    ds = TuningDataset(
        green=np.array([0.8, 0.7, 0.75, 0.1, 0.05, 0.1, 0.05, 0.1, 0.0]),
        brown=np.array([0.05, 0.05, 0.0, 0.1, 0.05, 0.1, 0.6, 0.7, 0.55]),
        dark=np.array([0.0, 0.02, 0.01, 0.02, 0.01, 0.02, 0.2, 0.15, 0.25]),
        y=np.array([0, 0, 0, 1, 1, 1, 2, 2, 2], dtype=np.int64),
    )
    ranked, n_folds = grid_search_thresholds(
        ds,
        brown_grid=[0.30, 0.45],
        dark_grid=[0.20],
        green_grid=[0.30, 0.50],
        n_splits=3,
    )
    assert n_folds == 3
    best = ranked[0]
    assert best.macro_f1 == pytest.approx(1.0)
    assert best.no_comestible_recall == pytest.approx(1.0)


def test_write_proposed_yaml_never_overwrites_official(tmp_path: Path) -> None:
    ranked, _ = grid_search_thresholds(
        TuningDataset(
            green=np.array([0.8, 0.8, 0.1, 0.1, 0.0, 0.0]),
            brown=np.array([0.0, 0.0, 0.0, 0.0, 0.7, 0.7]),
            dark=np.array([0.0, 0.0, 0.0, 0.0, 0.3, 0.3]),
            y=np.array([0, 0, 1, 1, 2, 2], dtype=np.int64),
        ),
        brown_grid=[0.35],
        dark_grid=[0.20],
        green_grid=[0.35],
        n_splits=2,
    )
    with pytest.raises(ValueError, match="sobrescribir"):
        write_proposed_yaml(CONFIG_PATH, CONFIG_PATH, ranked[0])

    out = tmp_path / "thresholds.proposed.yaml"
    write_proposed_yaml(CONFIG_PATH, out, ranked[0])
    loaded = load_thresholds(out)
    assert loaded.classifier.no_comestible_brown_ratio_min == pytest.approx(0.35)


def test_main_caches_csv_and_writes_outputs(synthetic_train: Path, tmp_path: Path) -> None:
    proposed = tmp_path / "thresholds.proposed.yaml"
    report = tmp_path / "results" / "tuning.md"
    code = main(
        [
            "--data-dir",
            str(synthetic_train),
            "--config",
            str(CONFIG_PATH),
            "--proposed-yaml",
            str(proposed),
            "--report",
            str(report),
        ]
    )
    assert code == 0
    assert (synthetic_train / "features_train.csv").is_file()
    assert proposed.is_file()
    assert report.is_file()
    assert not (synthetic_train / "features_test.csv").exists()
    md = report.read_text(encoding="utf-8")
    assert "Recall `no_comestible`" in md
    assert load_tuning_dataset(synthetic_train / "features_train.csv").y.size == 15
