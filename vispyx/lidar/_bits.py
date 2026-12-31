"""Los valores que LAS empaca dentro de un solo byte, formatos de punto 0 a 3.

Un campo ocupa unos bits seguidos del byte. Para leerlo, se recorre a la derecha
hasta que su primer bit queda en la posición 0 y se borra lo que sobra. Para
escribirlo, se borran sus bits y se ponen los nuevos, sin tocar los demás.

    bit:    7      6      5 4 3      2 1 0
            borde  direc  retornos   número de retorno
"""

from typing import NamedTuple

import numpy as np


class BitField(NamedTuple):
    """Un campo dentro de un byte."""

    byte_name: str
    shift: int
    width: int

    @property
    def max_value(self):
        return (1 << self.width) - 1

    @property
    def mask(self):
        """Los bits del campo encendidos, en su lugar dentro del byte."""
        return self.max_value << self.shift


BIT_FIELDS = {
    "return_number": BitField("return_byte", 0, 3),
    "number_of_returns": BitField("return_byte", 3, 3),
    "scan_direction_flag": BitField("return_byte", 6, 1),
    "edge_of_flight_line": BitField("return_byte", 7, 1),
    "classification": BitField("classification_byte", 0, 5),
    "synthetic": BitField("classification_byte", 5, 1),
    "key_point": BitField("classification_byte", 6, 1),
    "withheld": BitField("classification_byte", 7, 1),
}


def extract(packed, field):
    """
    Lee un campo de cada byte.

    :param packed: Arreglo uint8 con los bytes empacados.
    :return: Arreglo nuevo: `bool` si el campo mide un bit, `uint8` si mide más.
    """
    values = (packed >> field.shift) & field.max_value
    return values.astype(bool if field.width == 1 else np.uint8)


def insert(packed, field, values):
    """
    Escribe un campo en cada byte, sin cambiar los demás.

    `values` tiene que caber en el campo: aquí no se comprueba.

    :param packed: Arreglo uint8 con los bytes empacados. No se modifica.
    :param values: Un valor por byte, o uno solo para todos.
    :return: Arreglo uint8 nuevo.
    """
    others = packed & np.uint8(0xFF ^ field.mask)
    return others | (np.asarray(values).astype(np.uint8) << field.shift).astype(np.uint8)
