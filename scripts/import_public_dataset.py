"""Importa datasets públicos de ``data/raw`` a ``data/train``, ``data/test`` y ``test_dificil``.

Lee ``config/dataset_mapping.yaml``, que dice para cada fuente cómo se obtiene la
etiqueta (carpetas, YOLO o CSV de Roboflow), a qué clase del proyecto corresponde y a
qué rol va (``calibracion``, ``prueba`` o ``prueba_dificil``). Después:

1. Descarta archivos por nombre (aumentaciones, copias), tamaño, resolución y fondo
   no uniforme. Cada descarte queda registrado con su motivo.
2. Elimina duplicados: por identificador de foto (Roboflow) y por hash perceptual
   dHash, comparando también giros y espejos. Si una imagen de prueba es casi igual a
   una de calibración, se descarta la de prueba (evita fuga de datos).
3. Copia las aceptadas como ``<clase>_<fuente>_<n>.jpg`` sin sobrescribir nada.
4. Escribe ``data/manifest.csv``, hojas de contacto en ``data/review/`` y un resumen
   con conteos, estilo por clase (regla 6 de la guía) y avisos.

Uso::

    python scripts/import_public_dataset.py --dry-run      # solo muestra qué haría
    python scripts/import_public_dataset.py                # importa
    python scripts/import_public_dataset.py --solo-resumen # tras la revisión visual

Es idempotente: si se ejecuta otra vez con la misma configuración no cambia nada, y
las imágenes borradas a mano en la revisión visual no se vuelven a copiar (el
manifest anterior las marca como ``revision_manual``).

Recordatorio OpenCV: H va de 0 a 179; S y V de 0 a 255.
"""

from __future__ import annotations

import argparse
import csv
import fnmatch
import logging
import random
import re
import sys
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import cv2
import numpy as np
import numpy.typing as npt
import yaml

from banana.acquisition import IMAGE_EXTENSIONS, load_image
from banana.common import DATASET_FOLDERS, BananaError, BGRImage

DEFAULT_CONFIG_PATH: Final[Path] = (
    Path(__file__).resolve().parents[1] / "config" / "dataset_mapping.yaml"
)
"""Ruta por defecto del YAML de mapeo."""

DEFAULT_DATA_DIR: Final[Path] = Path("data")
"""Carpeta raíz de los datos (ignorada por git salvo ``data/samples``)."""

CLASES: Final[tuple[str, ...]] = tuple(DATASET_FOLDERS)
"""Clases del proyecto, como nombres de carpeta (``inmaduro``, ``comestible``, ...)."""

ROLES: Final[tuple[str, ...]] = ("calibracion", "prueba", "prueba_dificil")
"""Roles posibles de una fuente, en orden de prioridad para la deduplicación."""

FORMATOS: Final[tuple[str, ...]] = ("carpetas", "yolo", "roboflow_csv")
"""Formatos de dataset que sabe leer el script."""

MANIFEST_COLUMNS: Final[tuple[str, ...]] = (
    "ruta_original",
    "ruta_nueva",
    "fuente",
    "etiqueta_original",
    "clase",
    "rol",
    "hash",
    "ancho",
    "alto",
    "kb",
    "fondo_uniforme",
    "fondo_v",
    "motivo_descarte",
)
"""Encabezado de ``data/manifest.csv``."""

REVIEW_DIRNAME: Final[str] = "review"
"""Subcarpeta de ``data/`` con hojas de contacto y resumen."""


class DatasetImportError(BananaError):
    """La configuración es inválida o la importación no puede continuar sin riesgo."""


class EtiquetaError(BananaError):
    """No se pudo deducir una etiqueta única para una imagen (el mensaje es el motivo)."""


# --------------------------------------------------------------------------- #
# Configuración
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class FondoConfig:
    """Criterios para decidir si el fondo de una imagen es uniforme y claro.

    Attributes:
        franja_borde: Fracción del lado menor que se mide en cada borde.
        lado_medicion_px: La imagen se reduce a este lado mayor antes de medir.
        relleno_negro_max: Píxeles con B, G y R menores o iguales cuentan como relleno.
        relleno_fraccion_max: Fracción máxima de relleno tolerada en el borde.
        tolerancia_color: Distancia máxima por canal al color mediano del borde.
        fraccion_uniforme_min: Fracción mínima del borde cercana al color mediano.
        s_max: Saturación máxima (0-255) del color mediano del borde.
        v_min: Brillo mínimo (0-255) del color mediano del borde.
        roles: Roles en los que se aplica el filtro de fondo.
    """

    franja_borde: float
    lado_medicion_px: int
    relleno_negro_max: int
    relleno_fraccion_max: float
    tolerancia_color: int
    fraccion_uniforme_min: float
    s_max: int
    v_min: int
    roles: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class FiltrosConfig:
    """Filtros de archivo e imagen.

    Attributes:
        min_lado_px: Lado menor mínimo de la imagen original.
        min_kb: Tamaño mínimo del archivo original, en kB.
        excluir_patrones: Patrones ``fnmatch`` (sin mayúsculas) de nombres a descartar.
        fondo: Criterios de fondo uniforme.
    """

    min_lado_px: int
    min_kb: float
    excluir_patrones: tuple[str, ...]
    fondo: FondoConfig


@dataclass(frozen=True, slots=True)
class Destino:
    """Clase y rol a los que va una etiqueta original.

    Attributes:
        clase: Clase del proyecto (``inmaduro``, ``comestible`` o ``no_comestible``).
        rol: ``calibracion``, ``prueba`` o ``prueba_dificil``.
    """

    clase: str
    rol: str


@dataclass(frozen=True, slots=True)
class FuenteConfig:
    """Una fuente de ``data/raw/`` y cómo leerla.

    Attributes:
        nombre: Nombre corto; aparece en los nombres de archivo de salida.
        carpeta: Ruta relativa a ``data/raw``.
        formato: ``carpetas``, ``yolo`` o ``roboflow_csv``.
        rol: Rol por defecto de la fuente.
        clases: Etiqueta original → destino (clase y rol).
        particiones: Subcarpetas a recorrer (formatos ``yolo`` y ``roboflow_csv``).
        excluir_patrones: Patrones de nombre propios de la fuente.
        id_regex: Expresión cuyo primer grupo identifica la foto base (o ``None``).
        filtros: Filtros efectivos (globales con las excepciones de la fuente).
    """

    nombre: str
    carpeta: str
    formato: str
    rol: str
    clases: Mapping[str, Destino]
    particiones: tuple[str, ...]
    excluir_patrones: tuple[str, ...]
    id_regex: str | None
    filtros: FiltrosConfig


@dataclass(frozen=True, slots=True)
class ImportConfig:
    """Configuración completa de la importación (``config/dataset_mapping.yaml``).

    Attributes:
        carpetas: Rol → subcarpeta de ``data/`` (``train``, ``test``, ``test_dificil``).
        calidad_jpg: Calidad JPEG de las copias.
        max_lado_px: Lado mayor máximo de las copias.
        dhash_lado: Lado del dHash (bits = lado²).
        distancia_max: Bits distintos para considerar dos imágenes casi idénticas.
        comparar_rotaciones: Si se comparan giros de 90° y espejos.
        semilla: Semilla del recorte aleatorio de balance.
        max_por_clase_fuente: Rol → máximo de imágenes por (clase, fuente) o ``None``.
        min_por_clase: Rol → mínimo de imágenes por clase antes de avisar.
        proporcion_max: Proporción máxima entre la clase más grande y la más chica.
        miniatura_px: Lado de cada miniatura de las hojas de contacto.
        columnas: Miniaturas por fila.
        max_por_hoja: Miniaturas por hoja.
        fuentes: Fuentes en el orden en que se procesan.
    """

    carpetas: Mapping[str, str]
    calidad_jpg: int
    max_lado_px: int
    dhash_lado: int
    distancia_max: int
    comparar_rotaciones: bool
    semilla: int
    max_por_clase_fuente: Mapping[str, int | None]
    min_por_clase: Mapping[str, int]
    proporcion_max: float
    miniatura_px: int
    columnas: int
    max_por_hoja: int
    fuentes: tuple[FuenteConfig, ...]


def _req(data: Mapping[str, Any], key: str, ctx: str) -> Any:  # noqa: ANN401
    """Devuelve ``data[key]`` o lanza un error que dice dónde falta.

    Args:
        data: Sección del YAML.
        key: Clave obligatoria.
        ctx: Ruta de la sección, para el mensaje.

    Returns:
        El valor de la clave.

    Raises:
        DatasetImportError: Si la clave no existe.
    """
    if not isinstance(data, Mapping) or key not in data:
        raise DatasetImportError(f"Falta '{ctx}.{key}' en el YAML de mapeo")
    return data[key]


def _parse_filtros(raw: Mapping[str, Any], ctx: str) -> FiltrosConfig:
    """Convierte la sección ``filtros`` (ya combinada) en :class:`FiltrosConfig`.

    Args:
        raw: Diccionario con las claves de ``filtros``.
        ctx: Ruta de la sección, para los mensajes.

    Returns:
        Filtros validados.

    Raises:
        DatasetImportError: Si falta una clave o un rol del fondo no existe.
    """
    fondo = _req(raw, "fondo", ctx)
    roles = tuple(str(r) for r in _req(fondo, "roles", f"{ctx}.fondo"))
    for rol in roles:
        if rol not in ROLES:
            raise DatasetImportError(f"Rol desconocido '{rol}' en {ctx}.fondo.roles")
    return FiltrosConfig(
        min_lado_px=int(_req(raw, "min_lado_px", ctx)),
        min_kb=float(_req(raw, "min_kb", ctx)),
        excluir_patrones=tuple(str(p).lower() for p in raw.get("excluir_patrones") or ()),
        fondo=FondoConfig(
            franja_borde=float(_req(fondo, "franja_borde", f"{ctx}.fondo")),
            lado_medicion_px=int(_req(fondo, "lado_medicion_px", f"{ctx}.fondo")),
            relleno_negro_max=int(_req(fondo, "relleno_negro_max", f"{ctx}.fondo")),
            relleno_fraccion_max=float(_req(fondo, "relleno_fraccion_max", f"{ctx}.fondo")),
            tolerancia_color=int(_req(fondo, "tolerancia_color", f"{ctx}.fondo")),
            fraccion_uniforme_min=float(_req(fondo, "fraccion_uniforme_min", f"{ctx}.fondo")),
            s_max=int(_req(fondo, "s_max", f"{ctx}.fondo")),
            v_min=int(_req(fondo, "v_min", f"{ctx}.fondo")),
            roles=roles,
        ),
    )


def _merge(base: Mapping[str, Any], extra: Mapping[str, Any]) -> dict[str, Any]:
    """Combina dos diccionarios; las subsecciones se combinan de forma recursiva.

    Args:
        base: Valores por defecto.
        extra: Valores que reemplazan a los de ``base``.

    Returns:
        Un diccionario nuevo con la combinación.

    Examples:
        >>> _merge({"a": 1, "f": {"x": 1, "y": 2}}, {"f": {"y": 3}})
        {'a': 1, 'f': {'x': 1, 'y': 3}}
    """
    out = dict(base)
    for key, value in extra.items():
        if isinstance(value, Mapping) and isinstance(out.get(key), Mapping):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


def _parse_destino(value: Any, rol_fuente: str, ctx: str) -> Destino:  # noqa: ANN401
    """Interpreta ``etiqueta: clase`` o ``etiqueta: {clase: ..., rol: ...}``.

    Args:
        value: Valor del YAML.
        rol_fuente: Rol por defecto de la fuente.
        ctx: Ruta, para los mensajes.

    Returns:
        Destino validado.

    Raises:
        DatasetImportError: Si la clase o el rol no existen.
    """
    if isinstance(value, Mapping):
        clase = str(_req(value, "clase", ctx))
        rol = str(value.get("rol", rol_fuente))
    else:
        clase, rol = str(value), rol_fuente
    if clase not in CLASES:
        raise DatasetImportError(f"Clase desconocida '{clase}' en {ctx}; usa una de {CLASES}")
    if rol not in ROLES:
        raise DatasetImportError(f"Rol desconocido '{rol}' en {ctx}; usa uno de {ROLES}")
    return Destino(clase=clase, rol=rol)


def load_import_config(path: Path | str = DEFAULT_CONFIG_PATH) -> ImportConfig:
    """Lee y valida ``config/dataset_mapping.yaml``.

    Args:
        path: Ruta del YAML.

    Returns:
        Configuración validada, con las fuentes ordenadas por rol
        (calibración primero) para que la deduplicación favorezca a train.

    Raises:
        DatasetImportError: Si el archivo no existe o tiene claves o valores inválidos.

    Examples:
        >>> cfg = load_import_config("config/dataset_mapping.yaml")
        >>> cfg.fuentes[0].rol
        'calibracion'
    """
    config_path = Path(path)
    if not config_path.is_file():
        raise DatasetImportError(f"No existe el YAML de mapeo: {config_path}")
    with config_path.open(encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}

    salida = _req(raw, "salida", "raiz")
    carpetas = {str(k): str(v) for k, v in _req(salida, "carpetas", "salida").items()}
    for rol in ROLES:
        if rol not in carpetas:
            raise DatasetImportError(f"Falta 'salida.carpetas.{rol}' en el YAML de mapeo")

    filtros_raw = _req(raw, "filtros", "raiz")
    duplicados = _req(raw, "duplicados", "raiz")
    balance = _req(raw, "balance", "raiz")
    avisos = _req(raw, "avisos", "raiz")
    revision = _req(raw, "revision", "raiz")

    fuentes: list[FuenteConfig] = []
    nombres: set[str] = set()
    for i, fuente in enumerate(_req(raw, "fuentes", "raiz") or ()):
        ctx = f"fuentes[{i}]"
        nombre = str(_req(fuente, "nombre", ctx))
        if nombre in nombres or not re.fullmatch(r"[A-Za-z0-9]+", nombre):
            raise DatasetImportError(
                f"{ctx}.nombre '{nombre}' debe ser único y solo letras/números "
                "(aparece en los nombres de archivo)"
            )
        nombres.add(nombre)
        formato = str(_req(fuente, "formato", ctx))
        if formato not in FORMATOS:
            raise DatasetImportError(f"Formato desconocido '{formato}' en {ctx}; usa {FORMATOS}")
        rol = str(_req(fuente, "rol", ctx))
        if rol not in ROLES:
            raise DatasetImportError(f"Rol desconocido '{rol}' en {ctx}; usa uno de {ROLES}")
        clases = {
            str(etiqueta): _parse_destino(valor, rol, f"{ctx}.clases.{etiqueta}")
            for etiqueta, valor in (_req(fuente, "clases", ctx) or {}).items()
        }
        if not clases:
            raise DatasetImportError(f"{ctx}.clases está vacío")
        particiones = tuple(str(p) for p in fuente.get("particiones") or ())
        if formato != "carpetas" and not particiones:
            raise DatasetImportError(f"{ctx}.particiones es obligatorio para el formato {formato}")
        id_regex = fuente.get("id_regex")
        if id_regex is not None:
            try:
                re.compile(str(id_regex))
            except re.error as exc:
                raise DatasetImportError(f"{ctx}.id_regex no es válida: {exc}") from exc
        fuentes.append(
            FuenteConfig(
                nombre=nombre,
                carpeta=str(_req(fuente, "carpeta", ctx)),
                formato=formato,
                rol=rol,
                clases=clases,
                particiones=particiones,
                excluir_patrones=tuple(
                    str(p).lower() for p in fuente.get("excluir_patrones") or ()
                ),
                id_regex=None if id_regex is None else str(id_regex),
                filtros=_parse_filtros(
                    _merge(filtros_raw, fuente.get("filtros") or {}), f"{ctx}.filtros"
                ),
            )
        )
    if not fuentes:
        raise DatasetImportError("El YAML de mapeo no define ninguna fuente")
    fuentes.sort(key=lambda f: ROLES.index(f.rol))  # sort estable: respeta el orden del YAML

    max_raw = balance.get("max_por_clase_fuente") or {}
    return ImportConfig(
        carpetas=carpetas,
        calidad_jpg=int(_req(salida, "calidad_jpg", "salida")),
        max_lado_px=int(_req(salida, "max_lado_px", "salida")),
        dhash_lado=int(_req(duplicados, "dhash_lado", "duplicados")),
        distancia_max=int(_req(duplicados, "distancia_max", "duplicados")),
        comparar_rotaciones=bool(_req(duplicados, "comparar_rotaciones", "duplicados")),
        semilla=int(_req(balance, "semilla", "balance")),
        max_por_clase_fuente={
            rol: None if max_raw.get(rol) is None else int(max_raw[rol]) for rol in ROLES
        },
        min_por_clase={
            str(k): int(v) for k, v in (_req(avisos, "min_por_clase", "avisos") or {}).items()
        },
        proporcion_max=float(_req(avisos, "proporcion_max", "avisos")),
        miniatura_px=int(_req(revision, "miniatura_px", "revision")),
        columnas=int(_req(revision, "columnas", "revision")),
        max_por_hoja=int(_req(revision, "max_por_hoja", "revision")),
        fuentes=tuple(fuentes),
    )


# --------------------------------------------------------------------------- #
# Lectura de fuentes
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class Candidato:
    """Imagen encontrada en ``data/raw`` con su etiqueta ya traducida.

    Attributes:
        ruta: Ruta del archivo original.
        fuente: Nombre de la fuente.
        etiqueta_original: Etiqueta tal como viene en el dataset.
        clase: Clase del proyecto (vacía si no se pudo deducir).
        rol: Rol de destino.
        id_grupo: Identificador de la foto base (Roboflow) o cadena vacía.
        motivo: Motivo de descarte detectado al leer (p. ej. ``etiqueta_ambigua``).
    """

    ruta: Path
    fuente: str
    etiqueta_original: str
    clase: str
    rol: str
    id_grupo: str = ""
    motivo: str = ""


def _imagenes(carpeta: Path) -> list[Path]:
    """Lista ordenada de imágenes (por extensión) directamente dentro de ``carpeta``.

    Args:
        carpeta: Carpeta a recorrer (no recursivo).

    Returns:
        Rutas ordenadas; lista vacía si la carpeta no existe.
    """
    if not carpeta.is_dir():
        return []
    return sorted(
        f for f in carpeta.iterdir() if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS
    )


def _id_grupo(fuente: FuenteConfig, nombre: str) -> str:
    """Aplica ``fuente.id_regex`` al nombre del archivo.

    Args:
        fuente: Fuente con la expresión.
        nombre: Nombre del archivo.

    Returns:
        El primer grupo capturado, o cadena vacía si no hay expresión o no coincide.
    """
    if fuente.id_regex is None:
        return ""
    match = re.match(fuente.id_regex, nombre)
    return match.group(1) if match else ""


def listar_carpetas(fuente: FuenteConfig, raiz: Path) -> list[Candidato]:
    """Lee una fuente organizada en una subcarpeta por etiqueta.

    Solo se recorren las subcarpetas que aparecen en ``fuente.clases``; las demás
    (p. ej. naranjas y manzanas) se ignoran.

    Args:
        fuente: Configuración de la fuente.
        raiz: Carpeta de la fuente (``data/raw/<fuente.carpeta>``).

    Returns:
        Candidatos en orden determinista.

    Examples:
        >>> cands = listar_carpetas(cfg.fuentes[0], Path("data/raw/bananaid/..."))
        >>> cands[0].clase
        'inmaduro'
    """
    out: list[Candidato] = []
    for etiqueta, destino in fuente.clases.items():
        for ruta in _imagenes(raiz / etiqueta):
            out.append(
                Candidato(
                    ruta=ruta,
                    fuente=fuente.nombre,
                    etiqueta_original=etiqueta,
                    clase=destino.clase,
                    rol=destino.rol,
                    id_grupo=_id_grupo(fuente, ruta.name),
                )
            )
    return out


def leer_clase_yolo(ruta_txt: Path) -> str:
    """Devuelve la clase de un archivo de etiquetas YOLO con una sola clase.

    Acepta cajas (5 números) y polígonos (más números), líneas repetidas y saltos de
    línea de Windows. La clase es el primer número de cada línea.

    Args:
        ruta_txt: Archivo ``labels/<particion>/<nombre>.txt``.

    Returns:
        El id de clase como texto, p. ej. ``"2"``.

    Raises:
        EtiquetaError: ``sin_etiqueta`` si no existe el archivo, ``etiqueta_vacia`` si
            no tiene líneas, ``etiqueta_ambigua`` si mezcla clases.

    Examples:
        >>> leer_clase_yolo(Path("labels/val/overripe_032.txt"))
        '2'
    """
    if not ruta_txt.is_file():
        raise EtiquetaError("sin_etiqueta")
    ids = {
        line.split()[0]
        for line in ruta_txt.read_text(encoding="utf-8", errors="replace").splitlines()
        if line.strip()
    }
    if not ids:
        raise EtiquetaError("etiqueta_vacia")
    if len(ids) > 1:
        raise EtiquetaError("etiqueta_ambigua")
    return ids.pop()


def listar_yolo(fuente: FuenteConfig, raiz: Path) -> list[Candidato]:
    """Lee una fuente YOLO: ``images/<particion>/*`` con ``labels/<particion>/*.txt``.

    Args:
        fuente: Configuración de la fuente.
        raiz: Carpeta de la fuente.

    Returns:
        Candidatos; los que no tienen una etiqueta única llevan ``motivo``.

    Examples:
        >>> cands = listar_yolo(fuente_annotated, Path("data/raw/annotated/..."))
        >>> {c.rol for c in cands}
        {'prueba'}
    """
    out: list[Candidato] = []
    for particion in fuente.particiones:
        for ruta in _imagenes(raiz / "images" / particion):
            etiqueta, motivo = "", ""
            try:
                etiqueta = leer_clase_yolo(raiz / "labels" / particion / f"{ruta.stem}.txt")
            except EtiquetaError as exc:
                motivo = str(exc)
            destino = fuente.clases.get(etiqueta)
            if not motivo and destino is None:
                motivo = f"etiqueta_no_mapeada:{etiqueta}"
            out.append(
                Candidato(
                    ruta=ruta,
                    fuente=fuente.nombre,
                    etiqueta_original=etiqueta,
                    clase=destino.clase if destino else "",
                    rol=destino.rol if destino else fuente.rol,
                    id_grupo=_id_grupo(fuente, ruta.name),
                    motivo=motivo,
                )
            )
    return out


def leer_classes_csv(ruta_csv: Path) -> dict[str, str]:
    """Lee el ``_classes.csv`` de Roboflow (columnas one-hot por clase).

    Args:
        ruta_csv: Ruta del CSV.

    Returns:
        Nombre de archivo → etiqueta; cadena vacía si la fila no tiene exactamente un 1.

    Raises:
        DatasetImportError: Si el archivo no existe o no tiene columna ``filename``.

    Examples:
        >>> leer_classes_csv(Path("valid/_classes.csv"))["foto.jpg"]
        'unripe'
    """
    if not ruta_csv.is_file():
        raise DatasetImportError(f"No existe {ruta_csv}")
    with ruta_csv.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.reader(handle)
        header = [h.strip() for h in next(reader, [])]
        if not header or header[0] != "filename":
            raise DatasetImportError(f"{ruta_csv} no empieza con la columna 'filename'")
        out: dict[str, str] = {}
        for row in reader:
            if not row:
                continue
            activas = [h for h, v in zip(header[1:], row[1:], strict=False) if v.strip() == "1"]
            out[row[0].strip()] = activas[0] if len(activas) == 1 else ""
    return out


def listar_roboflow(fuente: FuenteConfig, raiz: Path) -> list[Candidato]:
    """Lee una fuente Roboflow con ``<particion>/_classes.csv``.

    Las etiquetas que no están en ``fuente.clases`` se ignoran.

    Args:
        fuente: Configuración de la fuente.
        raiz: Carpeta de la fuente.

    Returns:
        Candidatos con ``id_grupo`` según ``fuente.id_regex``.

    Examples:
        >>> cands = listar_roboflow(fuente_4nbk9, Path("data/raw/banana_ripeness_4nbk9"))
        >>> cands[0].id_grupo
        'musa-acuminata-freshunripe-1f2c3846-...'
    """
    out: list[Candidato] = []
    for particion in fuente.particiones:
        etiquetas = leer_classes_csv(raiz / particion / "_classes.csv")
        for ruta in _imagenes(raiz / particion):
            etiqueta = etiquetas.get(ruta.name)
            if etiqueta is None:
                motivo = "sin_etiqueta"
            elif etiqueta == "":
                motivo = "etiqueta_ambigua"
            elif etiqueta not in fuente.clases:
                continue
            else:
                motivo = ""
            destino = fuente.clases.get(etiqueta or "")
            out.append(
                Candidato(
                    ruta=ruta,
                    fuente=fuente.nombre,
                    etiqueta_original=etiqueta or "",
                    clase=destino.clase if destino else "",
                    rol=destino.rol if destino else fuente.rol,
                    id_grupo=_id_grupo(fuente, ruta.name),
                    motivo=motivo,
                )
            )
    return out


def listar_candidatos(fuente: FuenteConfig, raw_dir: Path) -> list[Candidato]:
    """Lista los candidatos de una fuente según su formato.

    Args:
        fuente: Configuración de la fuente.
        raw_dir: Carpeta ``data/raw``.

    Returns:
        Candidatos de la fuente.

    Raises:
        DatasetImportError: Si la carpeta de la fuente no existe.

    Examples:
        >>> len(listar_candidatos(cfg.fuentes[0], Path("data/raw"))) > 0
        True
    """
    raiz = raw_dir / fuente.carpeta
    if not raiz.is_dir():
        raise DatasetImportError(
            f"No existe la carpeta de la fuente '{fuente.nombre}': {raiz}. "
            "Revisa 'carpeta' en config/dataset_mapping.yaml."
        )
    if fuente.formato == "yolo":
        return listar_yolo(fuente, raiz)
    if fuente.formato == "roboflow_csv":
        return listar_roboflow(fuente, raiz)
    return listar_carpetas(fuente, raiz)


# --------------------------------------------------------------------------- #
# Medidas de imagen: fondo y hash perceptual
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class MedidaFondo:
    """Mediciones de la franja del borde de una imagen.

    Attributes:
        fraccion_uniforme: Fracción del borde (sin relleno) cercana al color mediano.
        relleno: Fracción del borde que es relleno negro (esquinas de una rotación).
        s: Saturación del color mediano (0-255).
        v: Brillo del color mediano (0-255).
    """

    fraccion_uniforme: float
    relleno: float
    s: int
    v: int


def _reducir(image: BGRImage, lado_max: int) -> BGRImage:
    """Reduce la imagen para que su lado mayor no pase de ``lado_max`` (no amplía).

    Args:
        image: Imagen BGR.
        lado_max: Lado mayor permitido.

    Returns:
        La misma imagen o una copia reducida con ``INTER_AREA``.
    """
    escala = lado_max / max(image.shape[:2])
    if escala >= 1:
        return image
    return cv2.resize(image, None, fx=escala, fy=escala, interpolation=cv2.INTER_AREA)


def medir_fondo(image: BGRImage, cfg: FondoConfig) -> MedidaFondo:
    """Mide qué tan uniforme, claro y poco saturado es el borde de la imagen.

    Se toma una franja de ``cfg.franja_borde`` del lado menor en los cuatro bordes,
    se ignoran los píxeles casi negros de relleno y se compara cada píxel con el color
    mediano de la franja.

    Args:
        image: Imagen BGR ``uint8``.
        cfg: Criterios de fondo.

    Returns:
        Mediciones del borde (S y V en escala OpenCV 0-255).

    Examples:
        >>> m = medir_fondo(foto_fondo_blanco, cfg.fuentes[0].filtros.fondo)
        >>> m.v > 200
        True
    """
    small = _reducir(image, cfg.lado_medicion_px)
    h, w = small.shape[:2]
    b = max(1, round(cfg.franja_borde * min(h, w)))
    borde = np.zeros((h, w), dtype=bool)
    borde[:b] = borde[-b:] = True
    borde[:, :b] = borde[:, -b:] = True
    px = small[borde].astype(np.int16)
    es_relleno = px.max(axis=1) <= cfg.relleno_negro_max
    relleno = float(es_relleno.mean())
    util = px[~es_relleno]
    if util.size == 0:
        return MedidaFondo(fraccion_uniforme=0.0, relleno=relleno, s=0, v=0)
    mediana = np.median(util, axis=0)
    cerca = np.abs(util - mediana).max(axis=1) <= cfg.tolerancia_color
    hsv = cv2.cvtColor(mediana.astype(np.uint8).reshape(1, 1, 3), cv2.COLOR_BGR2HSV)[0, 0]
    return MedidaFondo(
        fraccion_uniforme=float(cerca.mean()), relleno=relleno, s=int(hsv[1]), v=int(hsv[2])
    )


def motivo_fondo(medida: MedidaFondo, cfg: FondoConfig) -> str:
    """Traduce una :class:`MedidaFondo` en un motivo de descarte.

    Args:
        medida: Mediciones del borde.
        cfg: Criterios de fondo.

    Returns:
        Cadena vacía si el fondo es aceptable; si no, ``fondo_relleno``,
        ``fondo_no_uniforme``, ``fondo_saturado`` o ``fondo_oscuro``.

    Examples:
        >>> motivo_fondo(MedidaFondo(0.95, 0.0, s=5, v=240), cfg_fondo)
        ''
    """
    if medida.relleno > cfg.relleno_fraccion_max:
        return "fondo_relleno"
    if medida.fraccion_uniforme < cfg.fraccion_uniforme_min:
        return "fondo_no_uniforme"
    if medida.s > cfg.s_max:
        return "fondo_saturado"
    if medida.v < cfg.v_min:
        return "fondo_oscuro"
    return ""


def dhash(image: BGRImage, lado: int) -> npt.NDArray[np.bool_]:
    """Calcula el hash perceptual dHash (diferencias horizontales de gris).

    Args:
        image: Imagen BGR ``uint8``.
        lado: Lado del hash; el resultado tiene ``lado * lado`` bits.

    Returns:
        Vector booleano de ``lado * lado`` bits.

    Examples:
        >>> dhash(img, 16).shape
        (256,)
    """
    gris = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gris, (lado + 1, lado), interpolation=cv2.INTER_AREA)
    return (small[:, 1:] > small[:, :-1]).ravel()


def variantes_dhash(image: BGRImage, lado: int, rotaciones: bool) -> npt.NDArray[np.bool_]:
    """Calcula el dHash de la imagen y, si se pide, de sus giros de 90° y espejos.

    Args:
        image: Imagen BGR ``uint8``.
        lado: Lado del hash.
        rotaciones: Si se incluyen 3 giros y los 4 espejos.

    Returns:
        Matriz ``(k, lado*lado)``: fila 0 es la imagen tal cual; ``k`` es 1 u 8.

    Examples:
        >>> variantes_dhash(img, 16, rotaciones=True).shape
        (8, 256)
    """
    base = _reducir(image, lado * 16)
    if not rotaciones:
        return dhash(base, lado)[np.newaxis]
    variantes: list[npt.NDArray[np.bool_]] = []
    for espejo in (False, True):
        actual = cv2.flip(base, 1) if espejo else base
        for _ in range(4):
            variantes.append(dhash(actual, lado))
            actual = cv2.rotate(actual, cv2.ROTATE_90_CLOCKWISE)
    return np.stack(variantes)


def hash_hex(bits: npt.NDArray[np.bool_]) -> str:
    """Representa un hash de bits como texto hexadecimal (para el manifest).

    Args:
        bits: Vector booleano.

    Returns:
        Hexadecimal en minúsculas.

    Examples:
        >>> hash_hex(np.array([True] * 8))
        'ff'
    """
    return np.packbits(bits.astype(np.uint8)).tobytes().hex()


class IndiceHashes:
    """Índice en memoria para buscar imágenes casi idénticas por distancia de Hamming.

    Examples:
        >>> idx = IndiceHashes()
        >>> idx.agregar(variantes, "a.jpg")
        >>> idx.buscar(variantes[0], distancia_max=12)
        'a.jpg'
    """

    def __init__(self) -> None:
        """Crea un índice vacío."""
        self._hashes: list[npt.NDArray[np.bool_]] = []
        self._duenos: list[int] = []
        self._nombres: list[str] = []
        self._matriz: npt.NDArray[np.bool_] | None = None

    def agregar(self, variantes: npt.NDArray[np.bool_], nombre: str) -> None:
        """Agrega todas las variantes de una imagen aceptada.

        Args:
            variantes: Matriz ``(k, bits)`` de :func:`variantes_dhash`.
            nombre: Texto que identifica a la imagen (se devuelve en ``buscar``).
        """
        idx = len(self._nombres)
        self._nombres.append(nombre)
        for fila in variantes:
            self._hashes.append(fila)
            self._duenos.append(idx)
        self._matriz = None

    def buscar(self, bits: npt.NDArray[np.bool_], distancia_max: int) -> str | None:
        """Busca una imagen del índice a distancia de Hamming <= ``distancia_max``.

        Args:
            bits: Hash de la imagen nueva (sin girar).
            distancia_max: Bits distintos tolerados.

        Returns:
            Nombre de la imagen más parecida, o ``None`` si ninguna está cerca.
        """
        if not self._hashes:
            return None
        if self._matriz is None:
            self._matriz = np.stack(self._hashes)
        distancias = (self._matriz != bits).sum(axis=1)
        mejor = int(distancias.argmin())
        if distancias[mejor] > distancia_max:
            return None
        return self._nombres[self._duenos[mejor]]


# --------------------------------------------------------------------------- #
# Evaluación de candidatos
# --------------------------------------------------------------------------- #
@dataclass(slots=True)
class Registro:
    """Estado de un candidato durante la importación (una fila del manifest).

    Attributes:
        cand: Candidato original.
        ancho: Ancho de la imagen original (0 si no se leyó).
        alto: Alto de la imagen original.
        kb: Tamaño del archivo original en kB.
        fondo: Mediciones del borde, si se midió.
        variantes: Variantes de dHash, si se calculó.
        motivo: Motivo de descarte; vacío si la imagen sigue aceptada.
        destino: Ruta de la copia en ``data/``, si se aceptó.
    """

    cand: Candidato
    ancho: int = 0
    alto: int = 0
    kb: float = 0.0
    fondo: MedidaFondo | None = None
    variantes: npt.NDArray[np.bool_] | None = None
    motivo: str = ""
    destino: Path | None = None

    @property
    def aceptado(self) -> bool:
        """``True`` si la imagen no tiene motivo de descarte."""
        return not self.motivo


def patron_excluido(nombre: str, patrones: Sequence[str]) -> str:
    """Devuelve el primer patrón ``fnmatch`` que coincide con el nombre (sin mayúsculas).

    Args:
        nombre: Nombre del archivo.
        patrones: Patrones en minúsculas.

    Returns:
        El patrón que coincide o cadena vacía.

    Examples:
        >>> patron_excluido("aug_001.jpg", ("aug_*",))
        'aug_*'
    """
    bajo = nombre.lower()
    return next((p for p in patrones if fnmatch.fnmatchcase(bajo, p)), "")


def evaluar_candidato(cand: Candidato, fuente: FuenteConfig, cfg: ImportConfig) -> Registro:
    """Aplica los filtros de nombre, tamaño, resolución y fondo, y calcula el dHash.

    La imagen no se guarda en memoria: solo sus medidas y su hash.

    Args:
        cand: Candidato a evaluar.
        fuente: Fuente del candidato (sus filtros efectivos).
        cfg: Configuración global.

    Returns:
        Registro con ``motivo`` vacío si pasó todos los filtros.

    Examples:
        >>> reg = evaluar_candidato(cands[0], cfg.fuentes[0], cfg)
        >>> reg.aceptado
        True
    """
    reg = Registro(cand=cand, motivo=cand.motivo)
    if reg.motivo:
        return reg
    filtros = fuente.filtros
    patron = patron_excluido(cand.ruta.name, (*filtros.excluir_patrones, *fuente.excluir_patrones))
    if patron:
        reg.motivo = f"patron_excluido:{patron}"
        return reg
    reg.kb = cand.ruta.stat().st_size / 1024
    if reg.kb < filtros.min_kb:
        reg.motivo = "archivo_pequeno"
        return reg
    try:
        image = load_image(cand.ruta)
    except BananaError:
        reg.motivo = "ilegible"
        return reg
    reg.alto, reg.ancho = image.shape[:2]
    if min(reg.alto, reg.ancho) < filtros.min_lado_px:
        reg.motivo = "resolucion_baja"
        return reg
    reg.fondo = medir_fondo(image, filtros.fondo)
    if cand.rol in filtros.fondo.roles:
        reg.motivo = motivo_fondo(reg.fondo, filtros.fondo)
        if reg.motivo:
            return reg
    reg.variantes = variantes_dhash(image, cfg.dhash_lado, cfg.comparar_rotaciones)
    return reg


def deduplicar_por_id(registros: Sequence[Registro]) -> None:
    """Deja una sola imagen por foto base (mismo ``id_grupo`` en la misma fuente).

    Se conserva la de menor relleno negro en el borde (la menos girada) y, a igualdad,
    la de nombre menor. Modifica ``motivo`` de las demás.

    Args:
        registros: Registros a revisar (se modifican en el lugar).

    Examples:
        >>> deduplicar_por_id(registros)
    """
    grupos: dict[tuple[str, str], list[Registro]] = defaultdict(list)
    for reg in registros:
        if reg.aceptado and reg.cand.id_grupo:
            grupos[(reg.cand.fuente, reg.cand.id_grupo)].append(reg)
    for grupo in grupos.values():
        grupo.sort(key=lambda r: (r.fondo.relleno if r.fondo else 1.0, r.cand.ruta.name))
        for otro in grupo[1:]:
            otro.motivo = f"duplicado_id:{grupo[0].cand.ruta.name}"


def deduplicar_por_hash(registros: Sequence[Registro], distancia_max: int) -> None:
    """Descarta imágenes casi idénticas a otra ya aceptada antes.

    El orden de ``registros`` decide cuál se queda: como las fuentes de calibración van
    primero, una imagen de prueba igual a una de calibración se descarta con motivo
    ``duplicado_entre_roles`` (sería fuga de datos).

    Args:
        registros: Registros en orden de prioridad (se modifican en el lugar).
        distancia_max: Bits distintos tolerados.

    Examples:
        >>> deduplicar_por_hash(registros, distancia_max=12)
    """
    indice = IndiceHashes()
    roles: dict[str, str] = {}
    for reg in registros:
        if not reg.aceptado or reg.variantes is None:
            continue
        nombre = reg.cand.ruta.as_posix()
        previo = indice.buscar(reg.variantes[0], distancia_max)
        if previo is None:
            indice.agregar(reg.variantes, nombre)
            roles[nombre] = reg.cand.rol
        elif roles[previo] != reg.cand.rol:
            reg.motivo = f"duplicado_entre_roles:{Path(previo).name}"
        else:
            reg.motivo = f"duplicado:{Path(previo).name}"


def recortar_balance(registros: Sequence[Registro], cfg: ImportConfig) -> None:
    """Recorta al azar (semilla fija) cada (rol, clase, fuente) que supere su máximo.

    Args:
        registros: Registros (se modifican en el lugar).
        cfg: Configuración con ``max_por_clase_fuente`` y ``semilla``.

    Examples:
        >>> recortar_balance(registros, cfg)
    """
    grupos: dict[tuple[str, str, str], list[Registro]] = defaultdict(list)
    for reg in registros:
        if reg.aceptado:
            grupos[(reg.cand.rol, reg.cand.clase, reg.cand.fuente)].append(reg)
    rng = random.Random(cfg.semilla)
    for (rol, _, _), grupo in sorted(grupos.items(), key=lambda kv: kv[0]):
        maximo = cfg.max_por_clase_fuente.get(rol)
        if maximo is None or len(grupo) <= maximo:
            continue
        elegidos = {id(r) for r in rng.sample(grupo, maximo)}
        for reg in grupo:
            if id(reg) not in elegidos:
                reg.motivo = "recorte_balance"


def asignar_destinos(registros: Sequence[Registro], cfg: ImportConfig, data_dir: Path) -> None:
    """Asigna ``data/<carpeta>/<clase>/<clase>_<fuente>_<n>.jpg`` a los aceptados.

    La numeración es por (rol, clase, fuente) y sigue el orden de ``registros``, así que
    es la misma en cada ejecución con la misma configuración.

    Args:
        registros: Registros (se modifican en el lugar).
        cfg: Configuración con las carpetas de salida.
        data_dir: Carpeta ``data``.

    Examples:
        >>> asignar_destinos(registros, cfg, Path("data"))
        >>> registros[0].destino.name
        'inmaduro_bananaid_0001.jpg'
    """
    contador: Counter[tuple[str, str, str]] = Counter()
    for reg in registros:
        if not reg.aceptado:
            continue
        c = reg.cand
        contador[(c.rol, c.clase, c.fuente)] += 1
        n = contador[(c.rol, c.clase, c.fuente)]
        reg.destino = data_dir / cfg.carpetas[c.rol] / c.clase / f"{c.clase}_{c.fuente}_{n:04d}.jpg"


# --------------------------------------------------------------------------- #
# Escritura: copias, manifest
# --------------------------------------------------------------------------- #
def guardar_jpg(image: BGRImage, ruta: Path, calidad: int, max_lado: int) -> None:
    """Guarda la imagen como JPEG, reducida si su lado mayor pasa de ``max_lado``.

    Usa ``imencode`` + ``tofile`` para que funcione con tildes y espacios en Windows.

    Args:
        image: Imagen BGR.
        ruta: Ruta de destino (se crean las carpetas).
        calidad: Calidad JPEG (0-100).
        max_lado: Lado mayor máximo.

    Raises:
        DatasetImportError: Si OpenCV no puede codificar la imagen.

    Examples:
        >>> guardar_jpg(img, Path("data/train/inmaduro/x.jpg"), 95, 1280)
    """
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".jpg", _reducir(image, max_lado), [cv2.IMWRITE_JPEG_QUALITY, calidad])
    if not ok:
        raise DatasetImportError(f"No se pudo codificar {ruta}")
    buf.tofile(ruta)


def leer_manifest(ruta: Path) -> dict[str, str]:
    """Lee un manifest previo y devuelve ``ruta_nueva → ruta_original`` de los aceptados.

    Args:
        ruta: Ruta de ``data/manifest.csv``.

    Returns:
        Diccionario vacío si no existe.

    Examples:
        >>> leer_manifest(Path("data/manifest.csv")).get("data/train/...jpg")
        'data/raw/bananaid/.../Ambon_Unripe_Top_0001.jpg'
    """
    if not ruta.is_file():
        return {}
    with ruta.open(newline="", encoding="utf-8") as handle:
        return {
            row["ruta_nueva"]: row["ruta_original"]
            for row in csv.DictReader(handle)
            if row.get("ruta_nueva") and row.get("motivo_descarte", "") in ("", "revision_manual")
        }


def exportar(
    registros: Sequence[Registro], cfg: ImportConfig, manifest_previo: Mapping[str, str]
) -> int:
    """Copia las imágenes aceptadas a su destino sin sobrescribir nada.

    - Si el destino ya existe y el manifest anterior dice que viene del mismo original,
      no se toca (idempotencia).
    - Si el manifest anterior lo tenía y el archivo ya no está, se marca
      ``revision_manual`` (se borró en la revisión visual) y no se vuelve a copiar.

    Args:
        registros: Registros con ``destino`` asignado.
        cfg: Configuración (calidad y tamaño de las copias).
        manifest_previo: Resultado de :func:`leer_manifest`.

    Returns:
        Número de imágenes escritas en esta ejecución.

    Raises:
        DatasetImportError: Si algún destino existe con otra imagen (la configuración
            cambió): no se escribe nada y se pide reimportar desde cero.

    Examples:
        >>> exportar(registros, cfg, leer_manifest(Path("data/manifest.csv")))
        0
    """
    conflictos = [
        reg.destino
        for reg in registros
        if reg.destino is not None
        and reg.destino.exists()
        and manifest_previo.get(reg.destino.as_posix()) != reg.cand.ruta.as_posix()
    ]
    if conflictos:
        lista = "\n  ".join(p.as_posix() for p in conflictos[:5])
        raise DatasetImportError(
            f"{len(conflictos)} destinos ya existen con otra imagen (¿cambió la configuración?):"
            f"\n  {lista}\nPara reimportar desde cero borra data/train, data/test, "
            "data/test_dificil y data/manifest.csv."
        )
    escritas = 0
    for reg in registros:
        if reg.destino is None or reg.destino.exists():
            continue
        if manifest_previo.get(reg.destino.as_posix()) == reg.cand.ruta.as_posix():
            reg.motivo = "revision_manual"
            continue
        guardar_jpg(load_image(reg.cand.ruta), reg.destino, cfg.calidad_jpg, cfg.max_lado_px)
        escritas += 1
    return escritas


def escribir_manifest(registros: Sequence[Registro], ruta: Path) -> None:
    """Escribe ``data/manifest.csv`` con una fila por candidato.

    Args:
        registros: Registros finales.
        ruta: Ruta del CSV.

    Examples:
        >>> escribir_manifest(registros, Path("data/manifest.csv"))
    """
    ruta.parent.mkdir(parents=True, exist_ok=True)
    with ruta.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(MANIFEST_COLUMNS)
        for reg in registros:
            c = reg.cand
            writer.writerow(
                (
                    c.ruta.as_posix(),
                    reg.destino.as_posix() if reg.destino else "",
                    c.fuente,
                    c.etiqueta_original,
                    c.clase,
                    c.rol,
                    hash_hex(reg.variantes[0]) if reg.variantes is not None else "",
                    reg.ancho,
                    reg.alto,
                    f"{reg.kb:.1f}",
                    f"{reg.fondo.fraccion_uniforme:.3f}" if reg.fondo else "",
                    reg.fondo.v if reg.fondo else "",
                    reg.motivo,
                )
            )


# --------------------------------------------------------------------------- #
# Revisión: conteos, estilo, avisos, hojas de contacto
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class EstiloClase:
    """Estadísticos de "estilo" de una clase (para detectar el atajo de estilo).

    Attributes:
        n: Número de imágenes.
        ancho: Ancho medio en píxeles.
        alto: Alto medio en píxeles.
        kb: Tamaño medio del archivo en kB.
        fondo_v: Brillo medio (V, 0-255) del color mediano del borde.
    """

    n: int
    ancho: float
    alto: float
    kb: float
    fondo_v: float


def fuente_de_archivo(nombre: str, clase: str) -> str:
    """Extrae la fuente de un nombre ``<clase>_<fuente>_<n>.jpg``.

    Args:
        nombre: Nombre del archivo.
        clase: Clase (carpeta) a la que pertenece.

    Returns:
        Nombre de la fuente, o ``"?"`` si el nombre no sigue el formato.

    Examples:
        >>> fuente_de_archivo("no_comestible_kaggle_0007.jpg", "no_comestible")
        'kaggle'
    """
    stem = Path(nombre).stem
    if not stem.startswith(f"{clase}_"):
        return "?"
    partes = stem[len(clase) + 1 :].rsplit("_", 1)
    return partes[0] if len(partes) == 2 else "?"


def contar_desde_registros(
    registros: Sequence[Registro], cfg: ImportConfig
) -> dict[tuple[str, str, str], int]:
    """Cuenta aceptados por (carpeta, clase, fuente) sin mirar el disco (``--dry-run``).

    Args:
        registros: Registros evaluados.
        cfg: Configuración con las carpetas de salida.

    Returns:
        Conteos por (carpeta, clase, fuente).

    Examples:
        >>> contar_desde_registros(registros, cfg)[("train", "inmaduro", "bananaid")]
        870
    """
    conteo: Counter[tuple[str, str, str]] = Counter()
    for reg in registros:
        if reg.aceptado:
            conteo[(cfg.carpetas[reg.cand.rol], reg.cand.clase, reg.cand.fuente)] += 1
    return dict(conteo)


def contar_en_disco(data_dir: Path, cfg: ImportConfig) -> dict[tuple[str, str, str], int]:
    """Cuenta las imágenes que hay ahora en ``data/<carpeta>/<clase>/`` por fuente.

    Refleja los borrados hechos a mano en la revisión visual.

    Args:
        data_dir: Carpeta ``data``.
        cfg: Configuración con las carpetas de salida.

    Returns:
        Conteos por (carpeta, clase, fuente).

    Examples:
        >>> contar_en_disco(Path("data"), cfg)[("test", "comestible", "kaggle")]
        40
    """
    conteo: Counter[tuple[str, str, str]] = Counter()
    for carpeta in cfg.carpetas.values():
        for clase in CLASES:
            for ruta in _imagenes(data_dir / carpeta / clase):
                conteo[(carpeta, clase, fuente_de_archivo(ruta.name, clase))] += 1
    return dict(conteo)


def generar_avisos(conteos: Mapping[tuple[str, str, str], int], cfg: ImportConfig) -> list[str]:
    """Avisa de clases con pocas imágenes o desbalanceadas dentro de un rol.

    Args:
        conteos: Conteos por (carpeta, clase, fuente).
        cfg: Configuración con ``min_por_clase`` y ``proporcion_max``.

    Returns:
        Mensajes de aviso (lista vacía si todo está bien).

    Examples:
        >>> generar_avisos({("train", "inmaduro", "x"): 10}, cfg)[0]
        'train/inmaduro: 10 imágenes (mínimo 60)'
    """
    avisos: list[str] = []
    for rol, minimo in cfg.min_por_clase.items():
        carpeta = cfg.carpetas.get(rol)
        if carpeta is None:
            continue
        por_clase = {
            clase: sum(n for (c, k, _), n in conteos.items() if c == carpeta and k == clase)
            for clase in CLASES
        }
        for clase, n in por_clase.items():
            if n < minimo:
                avisos.append(f"{carpeta}/{clase}: {n} imágenes (mínimo {minimo})")
        mayor, menor = max(por_clase.values()), min(por_clase.values())
        if menor > 0 and mayor / menor > cfg.proporcion_max:
            avisos.append(
                f"{carpeta}: proporción entre clases {mayor / menor:.1f}:1 "
                f"(máximo {cfg.proporcion_max:g}:1)"
            )
    return avisos


def revisar_carpetas(
    data_dir: Path, cfg: ImportConfig, review_dir: Path, fondo_cfg: FondoConfig
) -> dict[tuple[str, str], EstiloClase]:
    """Genera las hojas de contacto y calcula el estilo de cada (carpeta, clase).

    Cada miniatura lleva ``<fuente>_<n>`` del archivo para poder encontrarlo y borrarlo.
    Hojas: ``data/review/<carpeta>_<clase>_contacto_<k>.jpg``.

    Args:
        data_dir: Carpeta ``data``.
        cfg: Configuración (tamaño de miniaturas y carpetas).
        review_dir: Carpeta de salida de las hojas.
        fondo_cfg: Criterios para medir el brillo del fondo.

    Returns:
        Estilo por (carpeta, clase) de las carpetas con imágenes.

    Examples:
        >>> estilos = revisar_carpetas(Path("data"), cfg, Path("data/review"), fondo)
        >>> estilos[("train", "inmaduro")].n
        870
    """
    review_dir.mkdir(parents=True, exist_ok=True)
    for vieja in review_dir.glob("*_contacto_*.jpg"):
        vieja.unlink()
    lado = cfg.miniatura_px
    estilos: dict[tuple[str, str], EstiloClase] = {}
    for carpeta in dict.fromkeys(cfg.carpetas.values()):
        for clase in CLASES:
            rutas = _imagenes(data_dir / carpeta / clase)
            if not rutas:
                continue
            medidas: list[tuple[int, int, float, int]] = []
            miniaturas: list[BGRImage] = []
            for ruta in rutas:
                image = load_image(ruta)
                h, w = image.shape[:2]
                medidas.append((w, h, ruta.stat().st_size / 1024, medir_fondo(image, fondo_cfg).v))
                miniaturas.append(_miniatura(image, lado, ruta.stem[len(clase) + 1 :]))
            arr = np.array(medidas, dtype=np.float64)
            estilos[(carpeta, clase)] = EstiloClase(
                n=len(rutas),
                ancho=float(arr[:, 0].mean()),
                alto=float(arr[:, 1].mean()),
                kb=float(arr[:, 2].mean()),
                fondo_v=float(arr[:, 3].mean()),
            )
            for k in range(0, len(miniaturas), cfg.max_por_hoja):
                hoja = _mosaico(miniaturas[k : k + cfg.max_por_hoja], cfg.columnas, lado)
                guardar_jpg(
                    hoja,
                    review_dir / f"{carpeta}_{clase}_contacto_{k // cfg.max_por_hoja + 1:02d}.jpg",
                    cfg.calidad_jpg,
                    max(hoja.shape[:2]),
                )
    return estilos


def _miniatura(image: BGRImage, lado: int, texto: str) -> BGRImage:
    """Miniatura cuadrada con la imagen centrada y un rótulo abajo.

    Args:
        image: Imagen BGR.
        lado: Lado de la miniatura.
        texto: Rótulo (``<fuente>_<n>`` del archivo).

    Returns:
        Imagen ``lado x lado``.
    """
    escala = lado / max(image.shape[:2])
    small = cv2.resize(image, None, fx=escala, fy=escala, interpolation=cv2.INTER_AREA)
    lienzo = np.full((lado, lado, 3), 64, dtype=np.uint8)
    y = (lado - small.shape[0]) // 2
    x = (lado - small.shape[1]) // 2
    lienzo[y : y + small.shape[0], x : x + small.shape[1]] = small
    cv2.rectangle(lienzo, (0, lado - 16), (lado, lado), (0, 0, 0), -1)
    cv2.putText(lienzo, texto, (3, lado - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    return lienzo


def _mosaico(miniaturas: Sequence[BGRImage], columnas: int, lado: int) -> BGRImage:
    """Acomoda miniaturas en una cuadrícula.

    Args:
        miniaturas: Miniaturas ``lado x lado``.
        columnas: Miniaturas por fila.
        lado: Lado de cada miniatura.

    Returns:
        Imagen de la hoja de contacto.
    """
    filas = -(-len(miniaturas) // columnas)
    hoja = np.zeros((filas * lado, columnas * lado, 3), dtype=np.uint8)
    for i, mini in enumerate(miniaturas):
        f, c = divmod(i, columnas)
        hoja[f * lado : (f + 1) * lado, c * lado : (c + 1) * lado] = mini
    return hoja


def formatear_resumen(
    conteos: Mapping[tuple[str, str, str], int],
    motivos: Mapping[str, int],
    estilos: Mapping[tuple[str, str], EstiloClase],
    avisos: Sequence[str],
) -> str:
    """Arma el resumen en Markdown (se imprime y se guarda en ``data/review/resumen.md``).

    Args:
        conteos: Imágenes por (carpeta, clase, fuente).
        motivos: Descartes por motivo (sin el detalle tras ``:``).
        estilos: Estilo por (carpeta, clase); puede estar vacío en ``--dry-run``.
        avisos: Mensajes de :func:`generar_avisos`.

    Returns:
        Texto Markdown.

    Examples:
        >>> print(formatear_resumen(conteos, motivos, {}, []))
        # Resumen de la importación
        ...
    """
    lineas = ["# Resumen de la importación", "", "## Imágenes por carpeta, clase y fuente", ""]
    lineas += ["| Carpeta | Clase | Fuente | Imágenes |", "|---|---|---|---|"]
    totales: Counter[tuple[str, str]] = Counter()
    for (carpeta, clase, fuente), n in sorted(conteos.items()):
        lineas.append(f"| {carpeta} | {clase} | {fuente} | {n} |")
        totales[(carpeta, clase)] += n
    lineas += ["", "| Carpeta | Clase | Total |", "|---|---|---|"]
    lineas += [f"| {c} | {k} | {n} |" for (c, k), n in sorted(totales.items())]
    if estilos:
        lineas += ["", "## Estilo por clase (regla 6: las clases deben parecerse)", ""]
        lineas += [
            "| Carpeta | Clase | n | Ancho medio | Alto medio | kB medio | V del fondo |",
            "|---|---|---|---|---|---|---|",
        ]
        for (carpeta, clase), e in sorted(estilos.items()):
            lineas.append(
                f"| {carpeta} | {clase} | {e.n} | {e.ancho:.0f} | {e.alto:.0f} "
                f"| {e.kb:.0f} | {e.fondo_v:.0f} |"
            )
    lineas += ["", "## Descartes por motivo", "", "| Motivo | Imágenes |", "|---|---|"]
    lineas += [f"| {m} | {n} |" for m, n in sorted(motivos.items(), key=lambda kv: -kv[1])]
    lineas += ["", "## Avisos", ""]
    lineas += [f"- ⚠ {a}" for a in avisos] or ["- Ninguno."]
    return "\n".join(lineas) + "\n"


def contar_motivos(registros: Sequence[Registro]) -> dict[str, int]:
    """Agrupa los motivos de descarte quitando el detalle tras ``:``.

    Args:
        registros: Registros evaluados.

    Returns:
        Motivo → número de imágenes.

    Examples:
        >>> contar_motivos(registros)["patron_excluido"]
        1543
    """
    return dict(Counter(r.motivo.split(":", 1)[0] for r in registros if r.motivo))


# --------------------------------------------------------------------------- #
# Orquestación y CLI
# --------------------------------------------------------------------------- #
def importar(cfg: ImportConfig, raw_dir: Path, logger: logging.Logger) -> list[Registro]:
    """Lee, filtra y deduplica todas las fuentes (sin escribir nada en disco).

    Args:
        cfg: Configuración de importación.
        raw_dir: Carpeta ``data/raw``.
        logger: Logger para el progreso.

    Returns:
        Un registro por candidato, en orden de prioridad (calibración primero), con
        ``motivo`` vacío en los aceptados.

    Raises:
        DatasetImportError: Si ``raw_dir`` o la carpeta de alguna fuente no existe.

    Examples:
        >>> registros = importar(cfg, Path("data/raw"), logging.getLogger())
    """
    if not raw_dir.is_dir():
        raise DatasetImportError(f"No existe la carpeta de datos crudos: {raw_dir}")
    registros: list[Registro] = []
    for fuente in cfg.fuentes:
        candidatos = listar_candidatos(fuente, raw_dir)
        logger.info("Fuente %s: %d candidatos", fuente.nombre, len(candidatos))
        for i, cand in enumerate(candidatos, start=1):
            registros.append(evaluar_candidato(cand, fuente, cfg))
            if i % 500 == 0:
                logger.info("  %s: %d/%d evaluadas", fuente.nombre, i, len(candidatos))
    deduplicar_por_id(registros)
    deduplicar_por_hash(registros, cfg.distancia_max)
    recortar_balance(registros, cfg)
    return registros


def _build_parser() -> argparse.ArgumentParser:
    """Crea el parser de argumentos de la línea de comandos.

    Returns:
        Parser configurado.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="YAML de mapeo")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR, help="carpeta data/")
    parser.add_argument(
        "--raw-dir", type=Path, default=None, help="carpeta de datos crudos (data/raw)"
    )
    modo = parser.add_mutually_exclusive_group()
    modo.add_argument(
        "--dry-run", action="store_true", help="evalúa y resume, pero no escribe nada"
    )
    modo.add_argument(
        "--solo-resumen",
        action="store_true",
        help="no importa: recuenta data/, rehace hojas de contacto y resumen",
    )
    return parser


def _logger(log_path: Path | None) -> logging.Logger:
    """Logger a consola y, si se indica, a archivo.

    Args:
        log_path: Archivo de log o ``None``.

    Returns:
        Logger ``import_public_dataset``.
    """
    logger = logging.getLogger("import_public_dataset")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    consola = logging.StreamHandler(sys.stdout)
    consola.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(consola)
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        archivo = logging.FileHandler(log_path, mode="w", encoding="utf-8")
        archivo.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        logger.addHandler(archivo)
    return logger


def main(argv: Sequence[str] | None = None) -> int:
    """Punto de entrada de la línea de comandos.

    Args:
        argv: Argumentos (por defecto ``sys.argv[1:]``).

    Returns:
        0 si todo salió bien; 1 si hubo un error de configuración o de datos.

    Examples:
        >>> main(["--dry-run"])
        0
    """
    args = _build_parser().parse_args(argv)
    data_dir: Path = args.data_dir
    raw_dir: Path = args.raw_dir or data_dir / "raw"
    review_dir = data_dir / REVIEW_DIRNAME
    manifest_path = data_dir / "manifest.csv"
    escribe = not args.dry_run
    logger = _logger(data_dir / "import.log" if escribe else None)
    try:
        cfg = load_import_config(args.config)
        fondo_cfg = cfg.fuentes[0].filtros.fondo
        motivos: dict[str, int] = {}
        if args.solo_resumen:
            motivos = _motivos_de_manifest(manifest_path)
        else:
            registros = importar(cfg, raw_dir, logger)
            asignar_destinos(registros, cfg, data_dir)
            if escribe:
                escritas = exportar(registros, cfg, leer_manifest(manifest_path))
                escribir_manifest(registros, manifest_path)
                logger.info("Imágenes nuevas copiadas: %d", escritas)
            motivos = contar_motivos(registros)
        if escribe:
            conteos = contar_en_disco(data_dir, cfg)
            estilos = revisar_carpetas(data_dir, cfg, review_dir, fondo_cfg)
        else:
            conteos, estilos = contar_desde_registros(registros, cfg), {}
        resumen = formatear_resumen(conteos, motivos, estilos, generar_avisos(conteos, cfg))
    except BananaError as exc:
        logger.error("ERROR: %s", exc)
        return 1
    logger.info("\n%s", resumen)
    if escribe:
        (review_dir / "resumen.md").write_text(resumen, encoding="utf-8")
        logger.info("Hojas de contacto y resumen en %s", review_dir.as_posix())
    else:
        logger.info("(--dry-run: no se escribió nada)")
    return 0


def _motivos_de_manifest(ruta: Path) -> dict[str, int]:
    """Cuenta los motivos de descarte guardados en un manifest existente.

    Args:
        ruta: Ruta de ``data/manifest.csv``.

    Returns:
        Motivo → número de imágenes (vacío si no hay manifest).
    """
    if not ruta.is_file():
        return {}
    with ruta.open(newline="", encoding="utf-8") as handle:
        return dict(
            Counter(
                row["motivo_descarte"].split(":", 1)[0]
                for row in csv.DictReader(handle)
                if row.get("motivo_descarte")
            )
        )


if __name__ == "__main__":
    raise SystemExit(main())
