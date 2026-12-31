"""El contenedor LAZ: qué trae de más que un LAS, y cómo se recorren sus bloques.

Un LAZ es un LAS con tres diferencias: el bit alto del formato de punto encendido,
un VLR que describe la compresión, y los puntos en bloques independientes con una
tabla que dice cuánto mide cada uno.

    offset_to_points   posición de la tabla de bloques (int64)
    + 8                bloque 0, bloque 1, ...
    tabla              versión, número de bloques, y sus tamaños comprimidos
"""

import struct
from dataclasses import replace
from typing import NamedTuple

import numpy as np

from vispyx import _backend
from vispyx.lidar._header import VLR_HEADER_SIZE
from vispyx.lidar._laz_coder import ArithmeticDecoder, IntegerDecoder
from vispyx.lidar._laz_items import decode_chunk

LASZIP_USER_ID = "laszip encoded"
LASZIP_RECORD_ID = 22204

LASZIP_STRUCT = struct.Struct(
    "<"
    "H"     # 0    compresor
    "H"     # 2    codificador
    "BBH"   # 4    versión de LASzip: mayor, menor, revisión
    "I"     # 8    opciones
    "I"     # 12   puntos por bloque
    "q"     # 16   número de EVLRs especiales
    "q"     # 24   posición de los EVLRs especiales
    "H"     # 32   número de items
)
ITEM_STRUCT = struct.Struct("<3H")  # tipo, tamaño, versión

BLOCKWISE_COMPRESSOR = 2
ARITHMETIC_CODER = 0
VARIABLE_CHUNKS = 0xFFFFFFFF

POINT10 = (6, 20, 2)
GPSTIME11 = (7, 8, 2)
SUPPORTED_ITEMS = {0: (POINT10,), 1: (POINT10, GPSTIME11)}
ITEM_NAMES = {
    0: "BYTE", 6: "POINT10", 7: "GPSTIME11", 8: "RGB12", 9: "WAVEPACKET13",
    10: "POINT14", 11: "RGB14", 12: "RGBNIR14", 13: "WAVEPACKET14", 14: "BYTE14",
}

POSITION_STRUCT = struct.Struct("<q")
TABLE_STRUCT = struct.Struct("<II")  # versión, número de bloques

# Un punto cuesta como mínimo una fracción de bit. Más puntos por byte que esto no
# salen de ningún compresor: el conteo es falso, y pediría memoria sin límite.
MAX_POINTS_PER_BYTE = 10_000


class LazLayout(NamedTuple):
    """Lo que hace falta para descomprimir, y que el header devuelto ya no dice."""

    offset: int
    chunk_size: int


def split_compression(header):
    """
    Separa de un header lo que solo tiene sentido en el archivo comprimido.

    :param header: `LasHeader` de un archivo con el bit de LAZ encendido.
    :raises ValueError: si la compresión no es una de las soportadas.
    :return: El header que tendría el mismo archivo en LAS, y su `LazLayout`.
    """
    index = next((i for i, vlr in enumerate(header.vlrs) if _is_laszip(vlr)), None)
    if index is None:
        raise ValueError("invalid LAZ file: it has no laszip VLR")
    laszip = header.vlrs[index]
    chunk_size = _check_laszip(laszip.data, header.point_format, header.point_record_length)
    plain = replace(
        header,
        vlrs=header.vlrs[:index] + header.vlrs[index + 1:],
        offset_to_points=header.offset_to_points - VLR_HEADER_SIZE - len(laszip.data),
    )
    return plain, LazLayout(header.offset_to_points, chunk_size)


def _is_laszip(vlr):
    return vlr.user_id == LASZIP_USER_ID and vlr.record_id == LASZIP_RECORD_ID


def _check_laszip(data, point_format, record_length):
    """Comprueba la descripción de la compresión y devuelve los puntos por bloque."""
    if len(data) < LASZIP_STRUCT.size:
        raise ValueError("invalid LAZ file: its laszip VLR is truncated")
    compressor, coder, _, _, _, _, chunk_size, _, _, item_count = LASZIP_STRUCT.unpack_from(data)
    if len(data) < LASZIP_STRUCT.size + item_count * ITEM_STRUCT.size:
        raise ValueError("invalid LAZ file: its laszip VLR is truncated")
    if compressor != BLOCKWISE_COMPRESSOR:
        raise ValueError(f"unsupported LAZ compressor {compressor}; expected {BLOCKWISE_COMPRESSOR}")
    if coder != ARITHMETIC_CODER:
        raise ValueError(f"unsupported LAZ coder {coder}; expected {ARITHMETIC_CODER}")
    if chunk_size == VARIABLE_CHUNKS:
        raise ValueError("unsupported LAZ file: its chunks have a variable size")
    if chunk_size == 0:
        raise ValueError("invalid LAZ chunk size 0")

    items = tuple(
        ITEM_STRUCT.unpack_from(data, LASZIP_STRUCT.size + i * ITEM_STRUCT.size)
        for i in range(item_count)
    )
    if items not in SUPPORTED_ITEMS.values():
        raise ValueError(
            f"unsupported LAZ items {_describe(items)}; "
            "expected POINT10 v2, alone or followed by GPSTIME11 v2"
        )
    if items != SUPPORTED_ITEMS.get(point_format):
        raise ValueError(
            f"invalid LAZ file: point format {point_format} does not match items {_describe(items)}"
        )
    item_bytes = sum(size for _, size, _ in items)
    if record_length != item_bytes:
        raise ValueError(
            f"invalid point record length {record_length}; the LAZ items add up to {item_bytes}"
        )
    return chunk_size


def _describe(items):
    names = [
        "{} v{} ({} bytes)".format(ITEM_NAMES.get(kind, f"type {kind}"), version, size)
        for kind, size, version in items
    ]
    return ", ".join(names) or "none"


def read_compressed_records(file, file_size, header, layout, dtype):
    """
    Descomprime todos los puntos.

    :param file: Archivo abierto en binario.
    :param header: El header que devolvió `split_compression`.
    :param dtype: El dtype de un registro.
    :raises ValueError: si el archivo está truncado o sus datos no cuadran.
    :return: Arreglo de registros.
    """
    if header.point_count == 0:
        return np.empty(0, dtype=dtype)
    sizes = _read_chunk_table(file, file_size, header.point_count, layout)
    last = len(sizes) - 1
    counts = [layout.chunk_size] * last + [header.point_count - last * layout.chunk_size]
    for index, (size, count) in enumerate(zip(sizes, counts)):
        if size < dtype.itemsize or count > size * MAX_POINTS_PER_BYTE:
            raise _corrupt(index, len(sizes))

    decode = _chunk_decoder()
    has_gps_time = header.point_format == 1
    records = np.empty(header.point_count, dtype=dtype)
    file.seek(layout.offset + POSITION_STRUCT.size)
    start = 0
    for index, (size, count) in enumerate(zip(sizes, counts)):
        decoded, used = decode(file.read(size), count, has_gps_time)
        # El compresor cierra cada bloque de modo que se lea hasta el último byte:
        # si no coincide, algo se desvió por el camino.
        if used != size:
            raise _corrupt(index, len(sizes))
        records[start:start + count] = np.frombuffer(decoded, dtype=dtype)
        start += count
    return records


def _corrupt(index, count):
    return ValueError(f"truncated or corrupt LAZ data: chunk {index + 1} of {count} does not decode")


def _chunk_decoder():
    """El nativo si está activo y sabe hacerlo; si no, la referencia en Python."""
    # Un vispyx-native 0.1 se instala junto a este vispyx, y no trae esta función.
    return getattr(_backend.native(), "laz_chunk", decode_chunk)


def _read_chunk_table(file, file_size, point_count, layout):
    """Los bytes que mide cada bloque comprimido."""
    first_chunk = layout.offset + POSITION_STRUCT.size
    if file_size < first_chunk:
        raise ValueError("truncated LAZ data: the position of the chunk table is missing")
    file.seek(layout.offset)
    position, = POSITION_STRUCT.unpack(file.read(POSITION_STRUCT.size))
    if position == -1:
        # Quien escribió no podía volver atrás, y dejó la posición al final.
        file.seek(file_size - POSITION_STRUCT.size)
        position, = POSITION_STRUCT.unpack(file.read(POSITION_STRUCT.size))
    if not first_chunk <= position <= file_size - TABLE_STRUCT.size:
        raise ValueError(
            f"truncated or corrupt LAZ data: chunk table at byte {position} "
            f"of a {file_size}-byte file"
        )

    file.seek(position)
    version, count = TABLE_STRUCT.unpack(file.read(TABLE_STRUCT.size))
    if version != 0:
        raise ValueError(f"unsupported LAZ chunk table version {version}; expected 0")
    # Se comprueba antes de recorrer la tabla: el conteo podría ser cualquiera.
    expected = -(-point_count // layout.chunk_size)
    if count != expected:
        raise ValueError(f"corrupt LAZ data: expected {expected} chunks, found {count}")

    data = file.read()
    decoder = ArithmeticDecoder(data)
    # Cada tamaño se guarda como diferencia con el del bloque anterior.
    size_decoder = IntegerDecoder(decoder, 32, 2)
    sizes = []
    for _ in range(count):
        sizes.append(size_decoder.decode(sizes[-1] if sizes else 0, 1))
        if decoder.position > len(data):
            raise ValueError("truncated LAZ data: the chunk table is incomplete")
    if min(sizes) <= 0 or first_chunk + sum(sizes) != position:
        raise ValueError("corrupt LAZ data: the chunks do not end where the chunk table starts")
    return sizes
