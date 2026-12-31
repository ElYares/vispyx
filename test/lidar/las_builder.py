"""Arma archivos LAS 1.2 byte a byte, para los tests.

Escrito desde la especificación y a propósito **sin importar nada de vispyx**: si
usara los mismos formatos de `struct` que el lector, un error en ellos quedaría
en los dos lados y ningún test lo vería. Cada campo se escribe en su offset.
"""

import struct

# (offset, formato, valor). Todos los valores son distintos entre sí, para que
# leer un campo en el lugar de otro nunca pase inadvertido.
DEFAULTS = {
    "signature": (0, "4s", b"LASF"),
    "file_source_id": (4, "H", 258),
    "global_encoding": (6, "H", 1),
    "project_id": (8, "16s", bytes(range(16, 32))),
    "version_major": (24, "B", 1),
    "version_minor": (25, "B", 2),
    "system_identifier": (26, "32s", b"SCANNER"),
    "generating_software": (58, "32s", b"BUILDER"),
    "creation_day": (90, "H", 45),
    "creation_year": (92, "H", 2026),
    "header_size": (94, "H", 227),
    "offset_to_points": (96, "I", 227),
    "vlr_count": (100, "I", 0),
    "point_format": (104, "B", 3),
    "point_record_length": (105, "H", 34),
    "point_count": (107, "I", 0),
    "points_by_return": (111, "5I", (11, 12, 13, 14, 15)),
    "scales": (131, "3d", (0.5, 0.25, 0.125)),
    "offsets": (155, "3d", (100.0, 200.0, 300.0)),
    "max_x": (179, "d", 6.0),
    "min_x": (187, "d", 1.0),
    "max_y": (195, "d", 5.0),
    "min_y": (203, "d", 2.0),
    "max_z": (211, "d", 4.0),
    "min_z": (219, "d", 3.0),
}


def build_vlr(user_id, record_id, description, data, reserved=0, length=None):
    length = len(data) if length is None else length
    return (
        struct.pack("<H", reserved)
        + user_id.ljust(16, b"\0")
        + struct.pack("<HH", record_id, length)
        + description.ljust(32, b"\0")
        + data
    )


def build_las(vlrs=(), extra_header=b"", padding=b"", points=b"", **fields):
    """Un LAS con tamaños coherentes; `fields` pisa cualquier campo, también para romperlo."""
    body = extra_header + b"".join(vlrs) + padding
    values = {name: default for name, (_, _, default) in DEFAULTS.items()}
    values["header_size"] = 227 + len(extra_header)
    values["offset_to_points"] = 227 + len(body)
    values["vlr_count"] = len(vlrs)
    unknown = set(fields) - set(values)
    assert not unknown, unknown
    values.update(fields)

    header = bytearray(227)
    for name, (offset, code, _) in DEFAULTS.items():
        value = values[name]
        struct.pack_into("<" + code, header, offset, *(value if isinstance(value, tuple) else (value,)))
    return bytes(header) + body + points
