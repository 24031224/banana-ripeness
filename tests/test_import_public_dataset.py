"""Tests de scripts/import_public_dataset.py con un ``data/raw`` sintético en tmp_path.

Se construyen tres fuentes pequeñas (carpetas, YOLO y CSV de Roboflow) con imágenes
generadas en HSV (H en 0-179) y convertidas a BGR, y se comprueba el flujo completo:
filtros, duplicados, roles, manifest, hojas de contacto, idempotencia y revisión manual.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
import yaml

from banana.common import BGRImage
from import_public_dataset import (
    DEFAULT_CONFIG_PATH,
    MANIFEST_COLUMNS,
    DatasetImportError,
    EtiquetaError,
    FondoConfig,
    IndiceHashes,
    MedidaFondo,
    _merge,
    dhash,
    fuente_de_archivo,
    generar_avisos,
    hash_hex,
    leer_clase_yolo,
    leer_classes_csv,
    load_import_config,
    main,
    medir_fondo,
    motivo_fondo,
    patron_excluido,
    variantes_dhash,
)

# Colores HSV de prueba (H en 0-179, escala OpenCV)
HSV_VERDE = (55, 200, 170)
HSV_AMARILLO = (27, 200, 230)
HSV_CAFE = (12, 180, 90)
CLASE_COLOR = {"inmaduro": HSV_VERDE, "comestible": HSV_AMARILLO, "no_comestible": HSV_CAFE}

FONDO = FondoConfig(
    franja_borde=0.05,
    lado_medicion_px=600,
    relleno_negro_max=12,
    relleno_fraccion_max=0.5,
    tolerancia_color=35,
    fraccion_uniforme_min=0.75,
    s_max=60,
    v_min=120,
    roles=("calibracion", "prueba"),
)


def _platano(
    semilla: int, hsv: tuple[int, int, int], fondo_hsv: tuple[int, int, int] = (0, 0, 245)
) -> BGRImage:
    """Imagen 320x240 con un 'plátano' de forma y posición distintas según la semilla."""
    rng = np.random.default_rng(semilla)
    img = np.full((240, 320, 3), fondo_hsv, dtype=np.uint8)
    centro = (int(rng.integers(110, 210)), int(rng.integers(90, 150)))
    ejes = (int(rng.integers(60, 120)), int(rng.integers(20, 45)))
    cv2.ellipse(img, centro, ejes, float(rng.integers(0, 180)), 0, 360, hsv, -1)
    for _ in range(4):  # manchas para que cada imagen tenga textura propia
        p = (int(rng.integers(40, 280)), int(rng.integers(40, 200)))
        cv2.circle(img, p, int(rng.integers(5, 15)), (hsv[0], hsv[1], max(20, hsv[2] - 80)), -1)
    return cv2.cvtColor(img, cv2.COLOR_HSV2BGR)


def _escribir(ruta: Path, img: BGRImage) -> None:
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(ruta.suffix, img)
    assert ok
    buf.tofile(ruta)


def _config(tmp: Path, **extra: Any) -> Path:  # noqa: ANN401
    """Escribe un YAML de prueba basado en el real, con filtros de tamaño relajados."""
    with DEFAULT_CONFIG_PATH.open(encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    raw["filtros"]["min_kb"] = 0
    raw["avisos"]["min_por_clase"] = {"calibracion": 2, "prueba": 1}
    raw["fuentes"] = [
        {
            "nombre": "fa",
            "carpeta": "fa",
            "formato": "carpetas",
            "rol": "calibracion",
            "clases": {"Unripe": "inmaduro", "Ripe": "comestible", "Rotten": "no_comestible"},
        },
        {
            "nombre": "fb",
            "carpeta": "fb",
            "formato": "yolo",
            "rol": "prueba",
            "particiones": ["train", "val"],
            "clases": {"0": "inmaduro", "1": "comestible", "2": "no_comestible"},
            "excluir_patrones": ["malo_*"],
        },
        {
            "nombre": "fc",
            "carpeta": "fc",
            "formato": "roboflow_csv",
            "rol": "prueba",
            "particiones": ["valid"],
            "id_regex": "^(.+?)_jpg\\.rf\\.",
            "clases": {
                "unripe": "inmaduro",
                "ripe": {"clase": "comestible", "rol": "prueba_dificil"},
            },
        },
    ]
    raw = _merge(raw, extra)
    ruta = tmp / "mapping.yaml"
    ruta.write_text(yaml.safe_dump(raw, allow_unicode=True), encoding="utf-8")
    return ruta


@pytest.fixture
def raw(tmp_path: Path) -> Path:
    """data/raw sintético con casos buenos y malos en las tres fuentes."""
    r = tmp_path / "data" / "raw"
    semilla = 0
    # Fuente A (carpetas, calibración): 3 por clase + casos a descartar
    for etiqueta, clase in (
        ("Unripe", "inmaduro"),
        ("Ripe", "comestible"),
        ("Rotten", "no_comestible"),
    ):
        for i in range(3):
            semilla += 1
            _escribir(r / "fa" / etiqueta / f"{i}.png", _platano(semilla, CLASE_COLOR[clase]))
    _escribir(r / "fa" / "Ripe" / "aug_9.png", _platano(99, HSV_AMARILLO))
    _escribir(r / "fa" / "Ripe" / "chica.png", cv2.resize(_platano(98, HSV_AMARILLO), (150, 100)))
    _escribir(r / "fa" / "Ripe" / "rosa.png", _platano(97, HSV_AMARILLO, fondo_hsv=(160, 180, 220)))
    _escribir(r / "fa" / "Otra" / "x.png", _platano(96, HSV_AMARILLO))  # carpeta no mapeada
    # Fuente B (YOLO, prueba)
    yolo = r / "fb"
    for particion, nombre, clase_id, sem in (
        ("train", "unripe_1", "0", 201),
        ("train", "ripe_1", "1", 202),
        ("val", "overripe_1", "2", 203),
        ("val", "malo_1", "2", 204),
    ):
        color = (HSV_VERDE, HSV_AMARILLO, HSV_CAFE)[int(clase_id)]
        _escribir(yolo / "images" / particion / f"{nombre}.jpg", _platano(sem, color))
        (yolo / "labels" / particion).mkdir(parents=True, exist_ok=True)
        (yolo / "labels" / particion / f"{nombre}.txt").write_text(
            f"{clase_id} 0.5 0.5 0.4 0.3\r\n{clase_id} 0.5 0.5 0.4 0.3", encoding="utf-8"
        )
    _escribir(yolo / "images" / "val" / "sin_label.jpg", _platano(205, HSV_CAFE))
    # Duplicado de una imagen de calibración dentro de prueba → fuga, se descarta
    _escribir(
        yolo / "images" / "val" / "copia.jpg", cv2.rotate(_platano(1, HSV_VERDE), cv2.ROTATE_180)
    )
    (yolo / "labels" / "val" / "copia.txt").write_text("0 0.5 0.5 0.4 0.3\n", encoding="utf-8")
    # Fuente C (Roboflow): dos versiones de la misma foto, una girada con esquinas negras
    rf = r / "fc" / "valid"
    base = _platano(301, HSV_VERDE)
    _escribir(rf / "u1_jpg.rf.aaa.jpg", base)
    girada = cv2.warpAffine(base, cv2.getRotationMatrix2D((160, 120), 20, 1.0), (320, 240))
    _escribir(rf / "u1_jpg.rf.bbb.jpg", girada)
    _escribir(rf / "r1_jpg.rf.ccc.jpg", _platano(302, HSV_AMARILLO, fondo_hsv=(100, 200, 60)))
    (rf / "_classes.csv").write_text(
        "filename, ripe, unripe\n"
        "u1_jpg.rf.aaa.jpg,0,1\nu1_jpg.rf.bbb.jpg,0,1\nr1_jpg.rf.ccc.jpg,1,0\n",
        encoding="utf-8",
    )
    return r


def _manifest(data: Path) -> dict[str, dict[str, str]]:
    with (data / "manifest.csv").open(newline="", encoding="utf-8") as handle:
        return {row["ruta_original"].split("/raw/", 1)[1]: row for row in csv.DictReader(handle)}


# --------------------------------------------------------------------------- #
# Configuración
# --------------------------------------------------------------------------- #
def test_config_real_se_carga() -> None:
    cfg = load_import_config(DEFAULT_CONFIG_PATH)
    assert [f.nombre for f in cfg.fuentes][0] == "bananaid"
    assert cfg.fuentes[0].rol == "calibracion"
    rf = next(f for f in cfg.fuentes if f.nombre == "rf4nbk9")
    assert rf.filtros.min_kb < cfg.fuentes[0].filtros.min_kb  # excepción por fuente
    assert rf.clases["ripe"].rol == "prueba_dificil"
    assert cfg.carpetas["prueba_dificil"] == "test_dificil"


def test_config_ordena_calibracion_primero(tmp_path: Path) -> None:
    ruta = _config(tmp_path)
    raw_cfg = yaml.safe_load(ruta.read_text(encoding="utf-8"))
    raw_cfg["fuentes"].reverse()
    ruta.write_text(yaml.safe_dump(raw_cfg), encoding="utf-8")
    assert load_import_config(ruta).fuentes[0].nombre == "fa"


@pytest.mark.parametrize(
    ("cambio", "mensaje"),
    [
        ({"clases": {"Ripe": "maduro"}}, "Clase desconocida"),
        ({"rol": "entrenamiento"}, "Rol desconocido"),
        ({"formato": "coco"}, "Formato desconocido"),
        ({"nombre": "con_guion"}, "solo letras"),
    ],
)
def test_config_invalida(tmp_path: Path, cambio: dict[str, Any], mensaje: str) -> None:
    ruta = _config(tmp_path)
    raw_cfg = yaml.safe_load(ruta.read_text(encoding="utf-8"))
    raw_cfg["fuentes"][0].update(cambio)
    ruta.write_text(yaml.safe_dump(raw_cfg), encoding="utf-8")
    with pytest.raises(DatasetImportError, match=mensaje):
        load_import_config(ruta)


def test_config_inexistente(tmp_path: Path) -> None:
    with pytest.raises(DatasetImportError, match="No existe"):
        load_import_config(tmp_path / "nada.yaml")


# --------------------------------------------------------------------------- #
# Piezas sueltas
# --------------------------------------------------------------------------- #
def test_patron_excluido() -> None:
    patrones = ("aug_*", "* - copy*", "rotated_by_*")
    assert patron_excluido("AUG_001.jpg", patrones) == "aug_*"
    assert patron_excluido("foto - Copy.jpg", patrones) == "* - copy*"
    assert patron_excluido("Screen Shot 1.png", patrones) == ""


def test_leer_clase_yolo(tmp_path: Path) -> None:
    caja = tmp_path / "a.txt"
    caja.write_text("2 0.5 0.5 0.4 0.3", encoding="utf-8")
    assert leer_clase_yolo(caja) == "2"
    poligono = tmp_path / "b.txt"
    poligono.write_text("1 0.1 0.2 0.6 0.2 0.6 0.8 0.1 0.8\r\n1 0.1 0.2 0.6 0.2 0.6 0.8\r\n")
    assert leer_clase_yolo(poligono) == "1"
    mezcla = tmp_path / "c.txt"
    mezcla.write_text("0 0.5 0.5 0.1 0.1\n2 0.5 0.5 0.1 0.1\n", encoding="utf-8")
    with pytest.raises(EtiquetaError, match="etiqueta_ambigua"):
        leer_clase_yolo(mezcla)
    vacia = tmp_path / "d.txt"
    vacia.write_text("\n", encoding="utf-8")
    with pytest.raises(EtiquetaError, match="etiqueta_vacia"):
        leer_clase_yolo(vacia)
    with pytest.raises(EtiquetaError, match="sin_etiqueta"):
        leer_clase_yolo(tmp_path / "no.txt")


def test_leer_classes_csv(tmp_path: Path) -> None:
    ruta = tmp_path / "_classes.csv"
    ruta.write_text("filename, a, b\nx.jpg,1,0\ny.jpg,1,1\n", encoding="utf-8")
    assert leer_classes_csv(ruta) == {"x.jpg": "a", "y.jpg": ""}
    ruta.write_text("nombre,a\n", encoding="utf-8")
    with pytest.raises(DatasetImportError, match="filename"):
        leer_classes_csv(ruta)


def test_medir_fondo_blanco_es_aceptado() -> None:
    m = medir_fondo(_platano(1, HSV_VERDE), FONDO)
    assert m.fraccion_uniforme > 0.9 and m.v > 200 and m.s < 20
    assert motivo_fondo(m, FONDO) == ""


def test_medir_fondo_saturado_y_oscuro() -> None:
    rosa = medir_fondo(_platano(1, HSV_VERDE, fondo_hsv=(160, 180, 220)), FONDO)
    assert motivo_fondo(rosa, FONDO) == "fondo_saturado"
    oscuro = medir_fondo(_platano(1, HSV_VERDE, fondo_hsv=(0, 0, 60)), FONDO)
    assert motivo_fondo(oscuro, FONDO) == "fondo_oscuro"


def test_medir_fondo_ruidoso_no_uniforme() -> None:
    ruido = np.random.default_rng(0).integers(0, 256, (240, 320, 3), dtype=np.uint8)
    assert motivo_fondo(medir_fondo(ruido, FONDO), FONDO) == "fondo_no_uniforme"


def test_medir_fondo_ignora_esquinas_negras() -> None:
    img = _platano(1, HSV_VERDE)
    girada = cv2.warpAffine(img, cv2.getRotationMatrix2D((160, 120), 20, 1.0), (320, 240))
    m = medir_fondo(girada, FONDO)
    assert 0.0 < m.relleno < 0.5
    assert motivo_fondo(m, FONDO) == ""
    assert motivo_fondo(MedidaFondo(1.0, relleno=0.8, s=0, v=255), FONDO) == "fondo_relleno"


def test_dhash_detecta_giros_y_distingue_imagenes() -> None:
    a = _platano(1, HSV_VERDE)
    variantes = variantes_dhash(a, 16, rotaciones=True)
    assert variantes.shape == (8, 256)
    idx = IndiceHashes()
    idx.agregar(variantes, "a")
    girada = dhash(cv2.rotate(a, cv2.ROTATE_90_CLOCKWISE), 16)
    espejo = dhash(cv2.flip(a, 1), 16)
    assert idx.buscar(girada, 12) == "a"
    assert idx.buscar(espejo, 12) == "a"
    assert idx.buscar(dhash(_platano(2, HSV_VERDE), 16), 12) is None
    assert variantes_dhash(a, 16, rotaciones=False).shape == (1, 256)
    assert hash_hex(np.ones(8, dtype=bool)) == "ff"


def test_fuente_de_archivo() -> None:
    assert fuente_de_archivo("no_comestible_kaggle_0007.jpg", "no_comestible") == "kaggle"
    assert fuente_de_archivo("otra.jpg", "inmaduro") == "?"


def test_generar_avisos(tmp_path: Path) -> None:
    cfg = load_import_config(_config(tmp_path))
    conteos = {
        ("train", "inmaduro", "fa"): 10,
        ("train", "comestible", "fa"): 2,
        ("train", "no_comestible", "fa"): 1,
        ("test", "inmaduro", "fb"): 1,
        ("test", "comestible", "fb"): 1,
        ("test", "no_comestible", "fb"): 1,
    }
    avisos = generar_avisos(conteos, cfg)
    assert "train/no_comestible: 1 imágenes (mínimo 2)" in avisos
    assert any(a.startswith("train: proporción entre clases 10.0:1") for a in avisos)
    assert not any(a.startswith("test") for a in avisos)


# --------------------------------------------------------------------------- #
# Flujo completo
# --------------------------------------------------------------------------- #
def test_dry_run_no_escribe(raw: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    data = raw.parent
    assert main(["--config", str(_config(tmp_path)), "--data-dir", str(data), "--dry-run"]) == 0
    assert sorted(p.name for p in data.iterdir()) == ["raw"]
    assert "Resumen de la importación" in capsys.readouterr().out


def test_importacion_completa(raw: Path, tmp_path: Path) -> None:
    data = raw.parent
    assert main(["--config", str(_config(tmp_path)), "--data-dir", str(data)]) == 0

    for clase in ("inmaduro", "comestible", "no_comestible"):
        assert len(list((data / "train" / clase).glob(f"{clase}_fa_*.jpg"))) == 3
    assert (data / "train" / "inmaduro" / "inmaduro_fa_0001.jpg").is_file()
    assert sorted(p.name for p in (data / "test" / "inmaduro").iterdir()) == [
        "inmaduro_fb_0001.jpg",
        "inmaduro_fc_0001.jpg",
    ]
    assert (data / "test" / "no_comestible" / "no_comestible_fb_0001.jpg").is_file()
    # El subconjunto difícil no exige fondo uniforme
    assert (data / "test_dificil" / "comestible" / "comestible_fc_0001.jpg").is_file()

    filas = _manifest(data)
    assert tuple(next(iter(filas.values())).keys()) == MANIFEST_COLUMNS
    assert filas["fa/Ripe/aug_9.png"]["motivo_descarte"] == "patron_excluido:aug_*"
    assert filas["fa/Ripe/chica.png"]["motivo_descarte"] == "resolucion_baja"
    assert filas["fa/Ripe/rosa.png"]["motivo_descarte"] == "fondo_saturado"
    assert filas["fb/images/val/malo_1.jpg"]["motivo_descarte"] == "patron_excluido:malo_*"
    assert filas["fb/images/val/sin_label.jpg"]["motivo_descarte"] == "sin_etiqueta"
    assert filas["fb/images/val/copia.jpg"]["motivo_descarte"] == "duplicado_entre_roles:0.png"
    assert (
        filas["fc/valid/u1_jpg.rf.bbb.jpg"]["motivo_descarte"] == "duplicado_id:u1_jpg.rf.aaa.jpg"
    )
    assert "fa/Otra/x.png" not in filas  # carpeta no mapeada: ni siquiera es candidato
    assert len(filas["fa/Unripe/0.png"]["hash"]) == 64  # 256 bits en hexadecimal

    review = data / "review"
    assert (review / "resumen.md").is_file()
    assert (review / "train_inmaduro_contacto_01.jpg").is_file()
    assert (review / "test_dificil_comestible_contacto_01.jpg").is_file()
    assert (data / "import.log").is_file()


def test_reimportar_es_idempotente_y_respeta_revision_manual(raw: Path, tmp_path: Path) -> None:
    data = raw.parent
    args = ["--config", str(_config(tmp_path)), "--data-dir", str(data)]
    assert main(args) == 0
    antes = (data / "manifest.csv").read_bytes()
    assert main(args) == 0
    assert (data / "manifest.csv").read_bytes() == antes

    borrada = data / "train" / "comestible" / "comestible_fa_0002.jpg"
    borrada.unlink()  # revisión visual: el equipo la descarta a mano
    assert main(args) == 0
    assert not borrada.exists()
    assert _manifest(data)["fa/Ripe/1.png"]["motivo_descarte"] == "revision_manual"
    assert main(args) == 0  # sigue sin restaurarse en ejecuciones posteriores
    assert not borrada.exists()

    assert main([*args, "--solo-resumen"]) == 0
    resumen = (data / "review" / "resumen.md").read_text(encoding="utf-8")
    assert "| train | comestible | 2 |" in resumen
    assert "revision_manual" in resumen


def test_conflicto_si_cambia_la_configuracion(raw: Path, tmp_path: Path) -> None:
    data = raw.parent
    assert main(["--config", str(_config(tmp_path)), "--data-dir", str(data)]) == 0
    (raw / "fa" / "Unripe" / "0.png").unlink()  # cambia la numeración de inmaduro_fa_*
    assert main(["--config", str(_config(tmp_path)), "--data-dir", str(data)]) == 1


def test_recorte_balance(raw: Path, tmp_path: Path) -> None:
    data = raw.parent
    cfg = _config(tmp_path, balance={"max_por_clase_fuente": {"calibracion": 2}})
    assert main(["--config", str(cfg), "--data-dir", str(data)]) == 0
    for clase in ("inmaduro", "comestible", "no_comestible"):
        assert len(list((data / "train" / clase).iterdir())) == 2
    motivos = [f["motivo_descarte"] for f in _manifest(data).values()]
    assert motivos.count("recorte_balance") == 3


def test_falta_carpeta_de_fuente(raw: Path, tmp_path: Path) -> None:
    data = raw.parent
    for f in (raw / "fc" / "valid").iterdir():
        f.unlink()
    (raw / "fc" / "valid").rmdir()
    (raw / "fc").rmdir()
    assert main(["--config", str(_config(tmp_path)), "--data-dir", str(data)]) == 1


def test_falta_data_raw(tmp_path: Path) -> None:
    assert main(["--config", str(_config(tmp_path)), "--data-dir", str(tmp_path / "x")]) == 1
