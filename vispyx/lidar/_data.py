"""Los puntos de una nube LAS, como arreglos de NumPy."""

import numpy as np


def _raw_field(name, doc):
    """Propiedad que entrega un campo del registro tal como está en el archivo."""
    def getter(self):
        return self._field(name)

    return property(getter, doc=doc)


def _coordinate(axis, name):
    """Propiedad que convierte el entero crudo de un eje en su coordenada real."""
    def getter(self):
        raw = self._field(name)
        values = raw * self.header.scales[axis] + self.header.offsets[axis]
        values.flags.writeable = False
        return values

    return property(getter, doc=f"Coordenada real, float64: `{name} * escala + offset`.")


class LasData:
    """
    Una nube de puntos: su header y un arreglo por cada campo.

    La devuelve `vispyx.lidar.read`. Los arreglos son **de solo lectura**: las
    coordenadas reales se calculan al pedirlas, y escribir sobre ese resultado se
    perdería sin aviso. Para trabajar sobre los valores, usar `.copy()`.

    `X`, `Y`, `Z` son los enteros del archivo; `x`, `y`, `z`, las coordenadas.
    """

    def __init__(self, header, records):
        self.header = header
        self._records = records.view()
        self._records.flags.writeable = False

    def __len__(self):
        return len(self._records)

    def _field(self, name):
        if name not in self._records.dtype.names:
            raise ValueError(f"point format {self.header.point_format} has no {name}")
        return self._records[name]

    x = _coordinate(0, "X")
    y = _coordinate(1, "Y")
    z = _coordinate(2, "Z")

    X = _raw_field("X", "Entero crudo del eje x, int32.")
    Y = _raw_field("Y", "Entero crudo del eje y, int32.")
    Z = _raw_field("Z", "Entero crudo del eje z, int32.")
    intensity = _raw_field("intensity", "Intensidad del retorno, uint16.")
    return_byte = _raw_field("return_byte", "Retornos, dirección y borde, sin separar, uint8.")
    classification_byte = _raw_field("classification_byte", "Clase y banderas, sin separar, uint8.")
    scan_angle_rank = _raw_field("scan_angle_rank", "Ángulo de escaneo en grados, int8.")
    user_data = _raw_field("user_data", "Dato libre de cada programa, uint8.")
    point_source_id = _raw_field("point_source_id", "Origen del punto, uint16.")
    gps_time = _raw_field("gps_time", "Tiempo GPS, float64. Solo en los formatos 1 y 3.")
    red = _raw_field("red", "Rojo, uint16. Solo en los formatos 2 y 3.")
    green = _raw_field("green", "Verde, uint16. Solo en los formatos 2 y 3.")
    blue = _raw_field("blue", "Azul, uint16. Solo en los formatos 2 y 3.")

    @property
    def extra_bytes(self):
        """Bytes extra de cada punto, uint8 de forma `(puntos, bytes)`; 0 columnas si no hay."""
        if "extra_bytes" not in self._records.dtype.names:
            return np.empty((len(self), 0), dtype=np.uint8)
        return self._records["extra_bytes"]
