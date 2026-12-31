"""Lo único de `vispyx.lidar` que toca el disco."""

import os
import shutil
import uuid

import numpy as np

from vispyx.lidar._data import LasData
from vispyx.lidar._formats import record_dtype
from vispyx.lidar._header import (
    HEADER_SIZE,
    check_fixed_header,
    offset_to_points,
    pack_header,
    parse_header,
)


def read_header(path):
    """
    Lee el header y los VLRs de un archivo LAS 1.2, sin cargar los puntos.

    Como los puntos no se leen, un archivo con los puntos truncados no falla aquí.

    :param path: Ruta del archivo `.las`.
    :raises FileNotFoundError: si no hay ningún archivo en `path`.
    :raises ValueError: si el archivo no es un LAS 1.2 válido con formato de
        punto 0, 1, 2 o 3.
    :return: `LasHeader`.
    """
    with open(path, "rb") as file:
        return _read_header(file)


def read(path):
    """
    Lee un archivo LAS 1.2 completo.

    :param path: Ruta del archivo `.las`.
    :raises FileNotFoundError: si no hay ningún archivo en `path`.
    :raises ValueError: si `read_header` lo rechazaría, si los registros son más
        cortos que su formato, o si faltan puntos.
    :return: `LasData`.
    """
    with open(path, "rb") as file:
        header = _read_header(file)
        records = _read_records(file, header)
        return LasData(header, records, trailing=file.read())


def write(path, las):
    """
    Guarda una nube como archivo LAS 1.2.

    El número de puntos, los puntos por retorno, los mínimos y los máximos se
    recalculan; el resto del header y los VLRs salen como se leyeron.

    Si algo falla a la mitad, lo que hubiera en `path` queda intacto: se escribe
    en un archivo temporal de la misma carpeta, y solo al final toma su lugar.

    :param path: Ruta de destino. Si ya existe, se reemplaza.
    :param las: `LasData`.
    :raises ValueError: si hay más puntos de los que admite LAS 1.2.
    :raises OSError: si no se puede escribir en esa carpeta.
    """
    header = pack_header(las._current_header())
    # Si es un enlace, se reemplaza el archivo al que apunta y no el enlace.
    target = os.path.realpath(path)
    temporary = f"{target}.{uuid.uuid4().hex}.tmp"
    try:
        with open(temporary, "xb") as file:
            file.write(header)
            file.write(las._records.tobytes())
            file.write(las._trailing)
        if os.path.exists(target):
            shutil.copymode(target, temporary)
        os.replace(temporary, target)
    except BaseException:
        if os.path.exists(temporary):
            os.remove(temporary)
        raise


def _read_header(file):
    """Deja el archivo posicionado en el primer punto."""
    data = file.read(HEADER_SIZE)
    check_fixed_header(data)
    # Se lee solo hasta donde empiezan los puntos. Si el offset es menor que el
    # propio header, `parse_header` lo rechaza.
    remaining = max(0, offset_to_points(data) - HEADER_SIZE)
    data += file.read(remaining)
    return parse_header(data)


def _read_records(file, header):
    dtype = record_dtype(header.point_format, header.point_record_length)
    # El conteo lo declara el archivo y puede mentir: se compara con lo que hay en
    # disco antes de pedir memoria.
    available = (os.fstat(file.fileno()).st_size - header.offset_to_points) // dtype.itemsize
    if available < header.point_count:
        raise ValueError(
            f"truncated point data: expected {header.point_count} points, found {available}"
        )
    if header.point_count == 0:
        return np.empty(0, dtype=dtype)
    return np.frombuffer(file.read(header.point_count * dtype.itemsize), dtype=dtype)
