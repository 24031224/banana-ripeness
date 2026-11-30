"""Tests de scripts/calibrate.py con un mini-dataset sintético."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from banana.common import BGRImage, Ripeness
from banana.config import Thresholds
from calibrate import (
    HIST_FILENAME,
    collect_calibration_data,
    collect_features,
    compute_channel_stats,
    main,
    parse_args,
    plot_hsv_histograms,
    suggest_hsv_ranges,
    suggest_thresholds,
)
from conftest import HSV_BROWN, HSV_GREEN, HSV_YELLOW, make_banana_image

CONFIG_PATH = Path(__file__).resolve().parents[1] / "config" / "thresholds.yaml"


def _write_png(path: Path, image: BGRImage) -> None:
    """Guarda una imagen sintética como PNG usando imencode + tofile (seguro en Windows)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", image)
    assert ok
    buf.tofile(path)


@pytest.fixture
def train_dir(tmp_path: Path) -> Path:
    root = tmp_path / "train"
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
    assert args.dataset == Path("data") / "train"
    assert args.img_dir == Path("docs") / "img"
    assert args.output is None


def test_compute_channel_stats_exact() -> None:
    counts = np.zeros(10, dtype=np.int64)
    counts[2] = 5
    counts[6] = 5
    stats = compute_channel_stats(counts)
    assert stats.mean == pytest.approx(4.0)
    assert stats.p5 == 2.0
    assert stats.median == 2.0
    assert stats.p95 == 6.0

    empty = compute_channel_stats(np.zeros(10, dtype=np.int64))
    assert (empty.mean, empty.median, empty.p5, empty.p95) == (0.0, 0.0, 0.0, 0.0)


def test_collect_features_and_skips_bad(
    train_dir: Path, thresholds: Thresholds, empty_image: BGRImage
) -> None:
    _write_png(train_dir / "comestible" / "vacia.png", empty_image)
    features_by_class = collect_features(train_dir, thresholds)
    assert len(features_by_class[Ripeness.INMADURO]) == 3
    assert len(features_by_class[Ripeness.COMESTIBLE]) == 3
    assert len(features_by_class[Ripeness.NO_COMESTIBLE]) == 3


def test_collect_calibration_data_and_suggestions(
    train_dir: Path, thresholds: Thresholds, tmp_path: Path
) -> None:
    data = collect_calibration_data(train_dir, thresholds)
    assert data.processed_by_class[Ripeness.INMADURO] == 3
    assert data.failed_by_class[Ripeness.INMADURO] == 0

    hsv_ranges = suggest_hsv_ranges(data.stats_by_class)
    assert set(hsv_ranges) == {"green", "yellow", "brown"}
    for bounds in hsv_ranges.values():
        assert 0 <= bounds["lower"][0] <= bounds["upper"][0] <= 179  # H en OpenCV 0-179

    cls_proposal = suggest_thresholds(data.features_by_class)
    assert set(cls_proposal) == {
        "no_comestible_brown_ratio_min",
        "no_comestible_dark_ratio_min",
        "inmaduro_green_ratio_min",
    }
    assert all(0.0 <= v <= 1.0 for v in cls_proposal.values())

    img_path = plot_hsv_histograms(data.histograms_by_class, tmp_path / "img")
    assert img_path == tmp_path / "img" / HIST_FILENAME
    assert img_path.stat().st_size > 0


def test_main_writes_histograms_and_optional_output(
    train_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    img_dir = tmp_path / "docs_img"
    out_yaml = tmp_path / "proposal.yaml"
    code = main(
        [
            "--dataset",
            str(train_dir),
            "--config",
            str(CONFIG_PATH),
            "--img-dir",
            str(img_dir),
            "--output",
            str(out_yaml),
        ]
    )
    assert code == 0
    assert (img_dir / HIST_FILENAME).is_file()
    assert out_yaml.is_file()
    parsed = yaml.safe_load(out_yaml.read_text(encoding="utf-8"))
    assert "features" in parsed and "classifier" in parsed
    captured = capsys.readouterr().out
    assert "Estadísticos HSV" in captured


def test_main_refuses_to_overwrite_config(train_dir: Path, tmp_path: Path) -> None:
    code = main(
        [
            "--dataset",
            str(train_dir),
            "--config",
            str(CONFIG_PATH),
            "--img-dir",
            str(tmp_path / "img"),
            "--output",
            str(CONFIG_PATH),
        ]
    )
    assert code == 1


def test_main_missing_dataset_returns_1(tmp_path: Path) -> None:
    assert main(["--dataset", str(tmp_path / "no_existe")]) == 1
