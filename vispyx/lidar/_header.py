"""El header de un archivo LAS 1.2 y sus VLRs: de bytes a objetos, y de vuelta.

Este módulo no abre archivos, solo interpreta bytes; el disco es asunto de
`_io.py`. Todo en LAS es little-endian y sin relleno entre campos, y por eso
cada formato de `struct` empieza con `<`.
"""

import struct
from dataclasses import dataclass
from typing import Tuple

SIGNATURE = b"LASF"
SUPPORTED_VERSION = (1, 2)
SUPPORTED_POINT_FORMATS = (0, 1, 2, 3)

# LASzip marca un archivo comprimido encendiendo el bit alto del formato de punto.
LAZ_FLAG = 0x80

VERSION_OFFSET = 24

HEADER_STRUCT = struct.Struct(
    "<"
    "4s"    # 0    firma, "LASF"
    "H"     # 4    file source ID
    "H"     # 6    global encoding
    "16s"   # 8    project ID (GUID)
    "BB"    # 24   versión: mayor, menor
    "32s"   # 26   system identifier
    "32s"   # 58   generating software
    "HH"    # 90   fecha de creación: día del año, año
    "H"     # 94   tamaño del header
    "I"     # 96   offset a los puntos
    "I"     # 100  número de VLRs
    "B"     # 104  formato de punto
    "H"     # 105  longitud de cada registro de punto
    "I"     # 107  número de puntos
    "5I"    # 111  puntos por retorno
    "3d"    # 131  escalas x, y, z
    "3d"    # 155  offsets x, y, z
    "6d"    # 179  max x, min x, max y, min y, max z, min z
)
HEADER_SIZE = HEADER_STRUCT.size  # 227

VLR_STRUCT = struct.Struct(
    "<"
    "H"     # 0    reserved
    "16s"   # 2    user ID
    "H"     # 18   record ID
    "H"     # 20   longitud del contenido, sin contar este encabezado
    "32s"   # 22   description
)
VLR_HEADER_SIZE = VLR_STRUCT.size  # 54


def _decode_text(raw):
    """Texto de un campo de longitud fija: termina en el primer byte nulo."""
    return raw.split(b"\0", 1)[0].decode("ascii", errors="replace")


@dataclass(frozen=True)
class Vlr:
    """
    Un registro de longitud variable: metadatos que van entre el header y los puntos.

    Los textos se guardan como los bytes originales (`*_raw`), porque hay
    programas que dejan basura después del byte nulo y sin ella no se podría
    reescribir el archivo idéntico.
    """

    reserved: int
    user_id_raw: bytes
    record_id: int
    description_raw: bytes
    data: bytes

    @property
    def user_id(self) -> str:
        return _decode_text(self.user_id_raw)

    @property
    def description(self) -> str:
        return _decode_text(self.description_raw)


@dataclass(frozen=True)
class LasHeader:
    """
    Todo lo que un archivo LAS declara antes de su primer punto.

    Son los valores que dice el archivo, no valores comprobados contra los
    puntos. Las ternas van siempre en orden x, y, z.
    """

    file_source_id: int
    global_encoding: int
    project_id: bytes
    version: Tuple[int, int]
    system_identifier_raw: bytes
    generating_software_raw: bytes
    creation_day: int
    creation_year: int
    header_size: int
    offset_to_points: int
    point_format: int
    point_record_length: int
    point_count: int
    points_by_return: Tuple[int, ...]
    scales: Tuple[float, float, float]
    offsets: Tuple[float, float, float]
    mins: Tuple[float, float, float]
    maxs: Tuple[float, float, float]
    vlrs: Tuple[Vlr, ...]
    # Bytes que ningún campo describe: los del header más allá de los 227, y los
    # que quedan entre el último VLR y el primer punto.
    extra_header: bytes
    vlr_padding: bytes

    @property
    def system_identifier(self) -> str:
        return _decode_text(self.system_identifier_raw)

    @property
    def generating_software(self) -> str:
        return _decode_text(self.generating_software_raw)


def check_fixed_header(data):
    """
    Comprueba que `data` empiece con un header LAS 1.2 completo.

    :param data: Los primeros bytes del archivo, al menos 227 si los tiene.
    :raises ValueError: si no es LAS, está truncado o es de otra versión.
    """
    signature = data[:len(SIGNATURE)]
    if signature != SIGNATURE:
        raise ValueError(f"not a LAS file: expected signature {SIGNATURE!r}, found {signature!r}")
    if len(data) < HEADER_SIZE:
        raise ValueError(f"truncated LAS header: expected {HEADER_SIZE} bytes, found {len(data)}")
    major, minor = data[VERSION_OFFSET], data[VERSION_OFFSET + 1]
    if (major, minor) != SUPPORTED_VERSION:
        raise ValueError(f"unsupported LAS version {major}.{minor}; expected 1.2")


def offset_to_points(data):
    """Offset al primer punto, leído de un header ya comprobado."""
    return struct.unpack_from("<I", data, 96)[0]


def parse_header(data):
    """
    Interpreta el header y los VLRs.

    :param data: Los bytes del archivo desde el inicio hasta el primer punto. Si
        son menos de los que declara el header, el archivo está truncado.
    :raises ValueError: si los bytes no forman un header LAS 1.2 soportado.
    :return: El `LasHeader`, y si los puntos están comprimidos. En ese caso el
        header todavía incluye el VLR de la compresión.
    """
    check_fixed_header(data)
    (
        _signature, file_source_id, global_encoding, project_id, major, minor,
        system_identifier, generating_software, creation_day, creation_year,
        header_size, points_start, vlr_count, point_format, point_record_length,
        point_count, *numbers
    ) = HEADER_STRUCT.unpack_from(data)
    points_by_return = tuple(numbers[:5])
    scales = tuple(numbers[5:8])
    offsets = tuple(numbers[8:11])
    # El archivo alterna máximo y mínimo por eje, y el máximo va primero.
    maxs = tuple(numbers[11:17:2])
    mins = tuple(numbers[12:17:2])

    # La compresión no es otro formato: es una marca encima del formato de punto.
    compressed = bool(point_format & LAZ_FLAG)
    point_format &= ~LAZ_FLAG
    if point_format not in SUPPORTED_POINT_FORMATS:
        raise ValueError(f"unsupported point format {point_format}; expected 0, 1, 2 or 3")
    if header_size < HEADER_SIZE:
        raise ValueError(f"invalid header size {header_size}; expected at least {HEADER_SIZE}")
    if points_start < header_size:
        raise ValueError(
            f"invalid offset to point data {points_start}: it falls inside the "
            f"{header_size}-byte header"
        )
    if points_start > len(data):
        raise ValueError(
            f"invalid offset to point data {points_start}: the file has only {len(data)} bytes"
        )

    vlrs, vlrs_end = _parse_vlrs(data, header_size, points_start, vlr_count)
    header = LasHeader(
        file_source_id=file_source_id,
        global_encoding=global_encoding,
        project_id=project_id,
        version=(major, minor),
        system_identifier_raw=system_identifier,
        generating_software_raw=generating_software,
        creation_day=creation_day,
        creation_year=creation_year,
        header_size=header_size,
        offset_to_points=points_start,
        point_format=point_format,
        point_record_length=point_record_length,
        point_count=point_count,
        points_by_return=points_by_return,
        scales=scales,
        offsets=offsets,
        mins=mins,
        maxs=maxs,
        vlrs=vlrs,
        extra_header=data[HEADER_SIZE:header_size],
        vlr_padding=data[vlrs_end:points_start],
    )
    return header, compressed


def pack_header(header):
    """
    Los bytes del header y de todo lo que va antes del primer punto.

    Es la inversa exacta de `parse_header`, siempre sin comprimir.
    """
    # El archivo alterna máximo y mínimo por eje, y el máximo va primero.
    bounds = [value for pair in zip(header.maxs, header.mins) for value in pair]
    fixed = HEADER_STRUCT.pack(
        SIGNATURE, header.file_source_id, header.global_encoding, header.project_id,
        *header.version, header.system_identifier_raw, header.generating_software_raw,
        header.creation_day, header.creation_year, header.header_size,
        header.offset_to_points, len(header.vlrs), header.point_format,
        header.point_record_length, header.point_count, *header.points_by_return,
        *header.scales, *header.offsets, *bounds
    )
    vlrs = [
        VLR_STRUCT.pack(
            vlr.reserved, vlr.user_id_raw, vlr.record_id, len(vlr.data), vlr.description_raw
        ) + vlr.data
        for vlr in header.vlrs
    ]
    return b"".join([fixed, header.extra_header, *vlrs, header.vlr_padding])


def _parse_vlrs(data, start, end, count):
    """
    Recorre los VLRs uno tras otro: cada uno dice dónde empieza el siguiente.

    :return: La tupla de VLRs y la posición donde termina el último.
    """
    vlrs = []
    position = start
    for index in range(count):
        content_start = position + VLR_HEADER_SIZE
        if content_start > end:
            raise ValueError(f"VLR {index + 1} of {count} runs past the start of the point data")
        reserved, user_id, record_id, length, description = VLR_STRUCT.unpack_from(data, position)
        position = content_start + length
        if position > end:
            raise ValueError(f"VLR {index + 1} of {count} runs past the start of the point data")
        vlrs.append(Vlr(reserved, user_id, record_id, description, data[content_start:position]))
    return tuple(vlrs), position
