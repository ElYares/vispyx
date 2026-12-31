"""La forma en memoria de cada registro de punto, formatos 0 a 3.

Cada formato es el 0 más unos campos al final. Los dtypes van sin relleno y en
little-endian, así que un arreglo se superpone directamente a los bytes del
archivo, sin recorrer los puntos.
"""

import numpy as np

_CORE = [
    ("X", "<i4"),                    # 0   entero crudo, sin escala ni offset
    ("Y", "<i4"),                    # 4
    ("Z", "<i4"),                    # 8
    ("intensity", "<u2"),            # 12
    ("return_byte", "u1"),           # 14  retornos, dirección y borde, en bits
    ("classification_byte", "u1"),   # 15  clase y banderas, en bits
    ("scan_angle_rank", "i1"),       # 16  grados, con signo
    ("user_data", "u1"),             # 17
    ("point_source_id", "<u2"),      # 18
]
_GPS_TIME = [("gps_time", "<f8")]
_COLOR = [("red", "<u2"), ("green", "<u2"), ("blue", "<u2")]

POINT_FIELDS = {
    0: _CORE,                        # 20 bytes
    1: _CORE + _GPS_TIME,            # 28
    2: _CORE + _COLOR,               # 26
    3: _CORE + _GPS_TIME + _COLOR,   # 34
}


def record_dtype(point_format, record_length):
    """
    El dtype de un registro completo.

    Un archivo puede declarar registros más largos que su formato. Lo que sobra
    son bytes extra que define cada programa, y quedan en el campo `extra_bytes`.

    :raises ValueError: si el registro es más corto que lo que exige el formato.
    """
    fields = POINT_FIELDS[point_format]
    needed = np.dtype(fields).itemsize
    if record_length < needed:
        raise ValueError(
            f"invalid point record length {record_length}; "
            f"point format {point_format} needs at least {needed}"
        )
    if record_length > needed:
        fields = fields + [("extra_bytes", "u1", (record_length - needed,))]
    return np.dtype(fields)
