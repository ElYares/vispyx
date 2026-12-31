"""Nubes de puntos LiDAR en formato LAS, leídas y escritas desde cero.

Este subpaquete no usa ninguna librería que entienda LAS: los bytes se
interpretan aquí, siguiendo la especificación de la ASPRS. `import vispyx` no lo
carga; se pide con `from vispyx import lidar`.
"""

from vispyx.lidar._data import LasData
from vispyx.lidar._header import LasHeader, Vlr
from vispyx.lidar._io import read, read_header, write
from vispyx.lidar._raster import fill_gaps, height_map

__all__ = [
    "LasData",
    "LasHeader",
    "Vlr",
    "fill_gaps",
    "height_map",
    "read",
    "read_header",
    "write",
]
