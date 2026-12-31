"""Los puntos de un bloque LAZ, uno por uno: POINT10 v2 y GPSTIME11 v2.

Es la implementación de referencia: `vispyx-native` hace lo mismo en Rust y tiene
que dar los mismos bytes. Cada campo se predice con los puntos anteriores del
mismo bloque y en el archivo solo está la corrección.
"""

import struct

from vispyx.lidar._laz_coder import ArithmeticDecoder, IntegerDecoder, SymbolModel, wrap_int32

POINT10_STRUCT = struct.Struct("<3iHBBBBH")
GPSTIME_STRUCT = struct.Struct("<q")

# Agrupa los puntos según su retorno, [retornos del pulso][número de retorno]:
# los del mismo grupo se parecen entre sí y comparten predicción.
RETURN_GROUP = (
    (15, 14, 13, 12, 11, 10, 9, 8),
    (14, 0, 1, 3, 6, 10, 10, 9),
    (13, 1, 2, 4, 7, 11, 11, 10),
    (12, 3, 4, 5, 8, 12, 12, 11),
    (11, 6, 7, 8, 9, 13, 13, 12),
    (10, 10, 11, 12, 13, 14, 14, 13),
    (9, 10, 11, 12, 13, 14, 15, 14),
    (8, 9, 10, 11, 12, 13, 14, 15),
)

# Qué cambió respecto al punto anterior.
CHANGED_SOURCE, CHANGED_USER, CHANGED_ANGLE, CHANGED_CLASS, CHANGED_INTENSITY, CHANGED_RETURN = (
    1, 2, 4, 8, 16, 32
)


def decode_chunk(data, count, has_gps_time):
    """
    Descomprime un bloque.

    :param data: Los bytes del bloque. Empieza con un punto sin comprimir.
    :param count: Cuántos puntos tiene, al menos 1.
    :param has_gps_time: Si cada punto lleva GPSTIME11 además de POINT10.
    :return: Los registros como `bytearray`, y cuántos bytes se leyeron. Si son más
        que `len(data)`, el bloque está incompleto y los registros no sirven.
    """
    record_length = POINT10_STRUCT.size + (GPSTIME_STRUCT.size if has_gps_time else 0)
    records = bytearray(count * record_length)
    records[:record_length] = data[:record_length]
    decoder = ArithmeticDecoder(data, record_length)
    point = Point10Decoder(decoder, POINT10_STRUCT.unpack_from(data))
    # Los dos campos comparten el flujo de bits: hay que leerlos alternados.
    gps_time = None
    if has_gps_time:
        gps_time = GpsTimeDecoder(decoder, *GPSTIME_STRUCT.unpack_from(data, POINT10_STRUCT.size))
    for start in range(record_length, len(records), record_length):
        POINT10_STRUCT.pack_into(records, start, *point.next())
        if gps_time is not None:
            GPSTIME_STRUCT.pack_into(records, start + POINT10_STRUCT.size, gps_time.next())
        if decoder.position > len(data):
            break
    return records, decoder.position


class RunningMedian:
    """
    Mediana aproximada de los últimos valores, con cinco guardados en orden.

    Cada valor nuevo expulsa alternadamente al mayor o al menor.
    """

    __slots__ = ("values", "drop_highest")

    def __init__(self):
        self.values = [0, 0, 0, 0, 0]
        self.drop_highest = True

    @property
    def median(self):
        return self.values[2]

    def add(self, value):
        values = self.values
        middle = values[2]
        if self.drop_highest:
            # Si el nuevo cae en la mitad alta, el próximo expulsado es el menor.
            self.drop_highest = value < middle
            del values[4]
        else:
            self.drop_highest = not middle < value
            del values[0]
        index = 0
        while index < 4 and values[index] <= value:
            index += 1
        values.insert(index, value)


class Point10Decoder:
    """Coordenadas, intensidad, retornos, clase, ángulo, dato libre y origen."""

    def __init__(self, decoder, first):
        self.decoder = decoder
        (
            self.x, self.y, self.z, _intensity, self.return_byte,
            self.classification, self.angle, self.user_data, self.source,
        ) = first
        self.changed_model = SymbolModel(64)
        self.return_models = {}
        self.class_models = {}
        self.user_models = {}
        self.angle_models = (SymbolModel(256), SymbolModel(256))
        self.intensity_decoder = IntegerDecoder(decoder, 16, 4)
        self.source_decoder = IntegerDecoder(decoder, 16)
        self.dx_decoder = IntegerDecoder(decoder, 32, 2)
        self.dy_decoder = IntegerDecoder(decoder, 32, 22)
        self.z_decoder = IntegerDecoder(decoder, 32, 20)
        # Todo arranca en cero, también la intensidad: la del primer punto no cuenta.
        self.intensities = [0] * 16
        self.dx_medians = [RunningMedian() for _ in range(16)]
        self.dy_medians = [RunningMedian() for _ in range(16)]
        self.heights = [0] * 8

    def _byte(self, models, previous):
        """Un byte cuyo modelo depende del valor anterior."""
        model = models.get(previous)
        if model is None:
            model = models[previous] = SymbolModel(256)
        return self.decoder.symbol(model)

    def next(self):
        changed = self.decoder.symbol(self.changed_model)
        if changed & CHANGED_RETURN:
            self.return_byte = self._byte(self.return_models, self.return_byte)
        number = self.return_byte & 7
        returns = (self.return_byte >> 3) & 7
        group = RETURN_GROUP[returns][number]
        level = abs(returns - number)

        if changed & CHANGED_INTENSITY:
            self.intensities[group] = self.intensity_decoder.decode(
                self.intensities[group], min(group, 3)
            )
        if changed & CHANGED_CLASS:
            self.classification = self._byte(self.class_models, self.classification)
        if changed & CHANGED_ANGLE:
            direction = (self.return_byte >> 6) & 1
            self.angle = (self.angle + self.decoder.symbol(self.angle_models[direction])) & 0xFF
        if changed & CHANGED_USER:
            self.user_data = self._byte(self.user_models, self.user_data)
        if changed & CHANGED_SOURCE:
            self.source = self.source_decoder.decode(self.source)

        # x e y se predicen con la mediana de los últimos pasos; z, con la última
        # altura del mismo nivel. El tamaño de una corrección anticipa la siguiente.
        single = 1 if returns == 1 else 0
        median = self.dx_medians[group]
        step = self.dx_decoder.decode(median.median, single)
        self.x = wrap_int32(self.x + step)
        median.add(step)

        median = self.dy_medians[group]
        k = self.dx_decoder.k
        step = self.dy_decoder.decode(median.median, single + min(k & ~1, 20))
        self.y = wrap_int32(self.y + step)
        median.add(step)

        k = (self.dx_decoder.k + self.dy_decoder.k) // 2
        self.z = self.z_decoder.decode(self.heights[level], single + min(k & ~1, 18))
        self.heights[level] = self.z

        return (
            self.x, self.y, self.z, self.intensities[group], self.return_byte,
            self.classification, self.angle, self.user_data, self.source,
        )


class GpsTimeDecoder:
    """
    Tiempo GPS, tratado como un entero de 64 bits y no como flotante.

    El láser dispara a ritmo casi fijo, así que el paso suele ser un múltiplo del
    anterior. Se siguen hasta cuatro secuencias a la vez, porque un archivo mezcla
    líneas de vuelo.
    """

    MULTIPLE = 500          # múltiplos 0 a 500 del paso anterior
    MINUS = -10             # y -1 a -10, en los códigos 501 a 510
    UNCHANGED = 511
    FULL = 512              # el tiempo completo, en una secuencia nueva
    CODES = 516             # 513 a 515 cambian de secuencia

    def __init__(self, decoder, first):
        self.decoder = decoder
        self.multiple_model = SymbolModel(self.CODES)
        self.no_step_model = SymbolModel(6)
        self.step_decoder = IntegerDecoder(decoder, 32, 9)
        self.current = 0
        self.newest = 0
        self.times = [first, 0, 0, 0]
        self.steps = [0, 0, 0, 0]
        self.outliers = [0, 0, 0, 0]

    def next(self):
        # Un cambio de secuencia no da un tiempo: el código que sigue sí.
        while self.decoder.position <= len(self.decoder.data):
            if self.steps[self.current] == 0:
                code = self.decoder.symbol(self.no_step_model)
                if code <= 2:
                    self._without_step(code)
                    break
                self.current = (self.current + code - 2) & 3
            else:
                code = self.decoder.symbol(self.multiple_model)
                if code <= self.FULL:
                    self._with_step(code)
                    break
                self.current = (self.current + code - self.FULL) & 3
        return self.times[self.current]

    def _without_step(self, code):
        if code == 1:
            step = self.step_decoder.decode(0, 0)
            self._set_step(step)
            self._advance(step)
        elif code == 2:
            self._full_time()

    def _with_step(self, code):
        previous = self.steps[self.current]
        if code == self.UNCHANGED:
            return
        if code == self.FULL:
            self._full_time()
        elif code == 1:
            self._advance(self.step_decoder.decode(previous, 1))
            self.outliers[self.current] = 0
        elif code == 0:
            self._outlier(self.step_decoder.decode(0, 7))
        elif code < self.MULTIPLE:
            context = 2 if code < 10 else 3
            self._advance(self.step_decoder.decode(wrap_int32(code * previous), context))
        elif code == self.MULTIPLE:
            self._outlier(self.step_decoder.decode(wrap_int32(code * previous), 4))
        else:
            multiple = self.MULTIPLE - code
            prediction = wrap_int32(multiple * previous)
            if multiple > self.MINUS:
                self._advance(self.step_decoder.decode(prediction, 5))
            else:
                self._outlier(self.step_decoder.decode(prediction, 6))

    def _set_step(self, step):
        self.steps[self.current] = step
        self.outliers[self.current] = 0

    def _outlier(self, step):
        """Un paso raro no cambia la predicción hasta que se repite cuatro veces."""
        self.outliers[self.current] += 1
        if self.outliers[self.current] > 3:
            self._set_step(step)
        self._advance(step)

    def _advance(self, step):
        time = self.times[self.current] + step
        self.times[self.current] = ((time + (1 << 63)) & ((1 << 64) - 1)) - (1 << 63)

    def _full_time(self):
        high = self.step_decoder.decode(wrap_int32(self.times[self.current] >> 32), 8)
        self.newest = self.current = (self.newest + 1) & 3
        self.times[self.current] = (high << 32) | self.decoder.raw_int32()
        self._set_step(0)
