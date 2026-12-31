"""Los puntos de una nube LAS, como arreglos de NumPy."""

from dataclasses import replace

import numpy as np

from vispyx.lidar._bits import BIT_FIELDS, extract, insert

INT32_MIN, INT32_MAX = -2**31, 2**31 - 1
MAX_POINTS = 2**32 - 1  # el conteo del header LAS 1.2 mide 32 bits


def _raw_field(name, doc):
    """Propiedad que entrega un campo del registro tal como está en el archivo."""
    def getter(self):
        return self._field(name)

    return property(getter, doc=doc)


def _coordinate(axis, name):
    """Propiedad que convierte el entero crudo de un eje en su coordenada real, y al revés."""
    def getter(self):
        raw = self._field(name)
        values = raw * self.header.scales[axis] + self.header.offsets[axis]
        values.flags.writeable = False
        return values

    def setter(self, values):
        scale, offset = self.header.scales[axis], self.header.offsets[axis]
        self._replace(name, _to_raw(name.lower(), values, len(self), scale, offset))

    return property(getter, setter, doc=f"Coordenada real, float64: `{name} * escala + offset`.")


def _bit_field(name, doc):
    """Propiedad que separa un campo de su byte, y lo vuelve a empacar al asignarlo."""
    field = BIT_FIELDS[name]

    def getter(self):
        values = extract(self._field(field.byte_name), field)
        values.flags.writeable = False
        return values

    def setter(self, values):
        values = _check_integers(name, values, len(self), field.max_value)
        self._replace(field.byte_name, insert(self._field(field.byte_name), field, values))

    return property(getter, setter, doc=doc)


def _check_shape(name, values, count):
    """Un valor por punto, o uno solo para todos."""
    values = np.asarray(values)
    if values.shape not in ((), (count,)):
        raise ValueError(
            f"{name} needs a single value or shape ({count},), found shape {values.shape}"
        )
    return values


def _to_raw(name, values, count, scale, offset):
    """
    Los enteros que mejor aproximan esas coordenadas.

    Se redondea al más cercano: truncar movería toda la nube hacia un lado.
    """
    values = _check_shape(name, values, count)
    if values.dtype.kind not in "iuf":
        raise ValueError(f"{name} must be numbers, found {values.dtype}")
    values = values.astype(np.float64)
    if not np.isfinite(values).all():
        raise ValueError(f"{name} must be finite")
    if scale == 0:
        raise ValueError(f"{name} cannot be stored: its scale is 0")
    # Un desborde de float64 da infinito, y la comparación de abajo lo rechaza.
    with np.errstate(over="ignore", invalid="ignore"):
        raw = np.rint((values - offset) / scale)
    fits = (raw >= INT32_MIN) & (raw <= INT32_MAX)
    if not fits.all():
        raise ValueError(
            f"{name} value {values[~fits].flat[0]} does not fit "
            f"with scale {scale} and offset {offset}"
        )
    return raw.astype(np.int32)


def _check_integers(name, values, count, max_value):
    """Un entero entre 0 y `max_value` por punto, o uno solo para todos."""
    values = _check_shape(name, values, count)
    # Una lista vacía llega como float64, y no hay nada que comprobar en ella.
    if values.size == 0:
        return values
    if values.dtype.kind not in "biu":
        raise ValueError(f"{name} must be integers, found {values.dtype}")
    for value in (int(values.min()), int(values.max())):
        if not 0 <= value <= max_value:
            raise ValueError(f"{name} must be between 0 and {max_value}, found {value}")
    return values


class LasData:
    """
    Una nube de puntos: su header y un arreglo por cada campo.

    La devuelve `vispyx.lidar.read`. Los arreglos son **de solo lectura**: las
    coordenadas reales se calculan al pedirlas, y escribir sobre ese resultado se
    perdería sin aviso. Para trabajar sobre los valores, usar `.copy()`.

    Las coordenadas `x`, `y`, `z` y los campos de bits (`classification`,
    `return_number`...) se modifican asignando el arreglo entero, o un solo valor
    para todos los puntos. El header no cambia al hacerlo: sigue siendo el que
    declaró el archivo, y `vispyx.lidar.write` lo pone al día al guardar.

    `nube[mascara]` da una nube nueva con solo esos puntos.

    `X`, `Y`, `Z` son los enteros del archivo; `x`, `y`, `z`, las coordenadas.
    """

    def __init__(self, header, records, trailing=b""):
        self._header = header
        self._records = records.view()
        self._records.flags.writeable = False
        # Lo que el archivo traía después del último punto.
        self._trailing = trailing

    @property
    def header(self):
        """El `LasHeader` del archivo. No se reasigna: da sentido a los registros."""
        return self._header

    def __len__(self):
        return len(self._records)

    def __getitem__(self, key):
        """
        Una nube nueva con parte de los puntos.

        :param key: Un slice, una máscara booleana o un arreglo de posiciones.
        :raises ValueError: si `key` es de otro tipo, como una posición suelta.
        :raises IndexError: si la máscara mide otra cosa o una posición no existe.
        """
        if not isinstance(key, slice):
            key = np.asarray(key)
            if key.ndim != 1 or key.dtype.kind not in "biu":
                raise ValueError("a cloud is indexed with a slice, a mask or an array of positions")
        return LasData(self._header, self._records[key], self._trailing)

    def _field(self, name):
        if name not in self._records.dtype.names:
            raise ValueError(f"point format {self.header.point_format} has no {name}")
        return self._records[name]

    def _current_header(self):
        """El header con los conteos y los límites que tienen los puntos ahora."""
        if len(self) > MAX_POINTS:
            raise ValueError(f"LAS 1.2 holds at most {MAX_POINTS} points, found {len(self)}")
        # El header solo cuenta los retornos 1 a 5.
        by_return = np.bincount(self.return_number, minlength=6)[1:6]
        bounds = [self._bounds(axis, name) for axis, name in enumerate("XYZ")]
        return replace(
            self._header,
            point_count=len(self),
            points_by_return=tuple(int(count) for count in by_return),
            mins=tuple(low for low, _ in bounds),
            maxs=tuple(high for _, high in bounds),
        )

    def _bounds(self, axis, name):
        if len(self) == 0:
            return 0.0, 0.0
        raw = self._field(name)
        scale, offset = self._header.scales[axis], self._header.offsets[axis]
        # Con una escala negativa, el entero menor da la coordenada mayor.
        ends = [int(end) * scale + offset for end in (raw.min(), raw.max())]
        return min(ends), max(ends)

    def _replace(self, name, values):
        # Se copia en vez de escribir en el lugar para que los arreglos que ya se
        # entregaron no cambien por detrás.
        records = self._records.copy()
        records[name] = values
        records.flags.writeable = False
        self._records = records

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

    return_number = _bit_field("return_number", "Qué retorno del pulso es, uint8 de 0 a 7.")
    number_of_returns = _bit_field("number_of_returns", "Retornos del pulso, uint8 de 0 a 7.")
    scan_direction_flag = _bit_field("scan_direction_flag", "Dirección del espejo, bool.")
    edge_of_flight_line = _bit_field("edge_of_flight_line", "Último punto de la línea, bool.")
    classification = _bit_field("classification", "Clase del punto, uint8 de 0 a 31; 2 es suelo.")
    synthetic = _bit_field("synthetic", "No viene de un pulso láser, bool.")
    key_point = _bit_field("key_point", "Punto clave del modelo, bool.")
    withheld = _bit_field("withheld", "Punto que no debería usarse, bool.")

    @property
    def extra_bytes(self):
        """Bytes extra de cada punto, uint8 de forma `(puntos, bytes)`; 0 columnas si no hay."""
        if "extra_bytes" not in self._records.dtype.names:
            return np.empty((len(self), 0), dtype=np.uint8)
        return self._records["extra_bytes"]
