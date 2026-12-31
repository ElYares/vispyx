"""Nubes de puntos LiDAR en formato LAS, leídas desde cero.

Este subpaquete no usa ninguna librería que entienda LAS: los bytes se
interpretan aquí, siguiendo la especificación de la ASPRS. `import vispyx` no lo
carga; se pide con `from vispyx import lidar`.
"""

from vispyx.lidar._header import LasHeader, Vlr
from vispyx.lidar._io import read_header

__all__ = ["LasHeader", "Vlr", "read_header"]
