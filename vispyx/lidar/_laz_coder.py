"""El decodificador aritmético de LAZ y sus modelos adaptativos.

La idea: el flujo comprimido es un solo número larguísimo dentro de un intervalo.
Cada símbolo posible ocupa una tajada del intervalo proporcional a su
probabilidad; ver en cuál cae el número dice qué símbolo era, y esa tajada pasa a
ser el nuevo intervalo. Lo frecuente ocupa tajadas grandes y por eso cuesta pocos
bits.

Las probabilidades no van en el archivo: cada modelo cuenta los símbolos que ya
salieron, igual que hizo el compresor. Un solo conteo distinto desvía todo lo que
sigue, así que las constantes y los redondeos de aquí son parte del formato.
"""

from bisect import bisect_right
from itertools import accumulate

MIN_LENGTH = 1 << 24
MAX_LENGTH = 0xFFFFFFFF

BIT_SHIFT = 13
BIT_MAX_COUNT = 1 << BIT_SHIFT
SYMBOL_SHIFT = 15
SYMBOL_MAX_COUNT = 1 << SYMBOL_SHIFT

INT32_MIN = -(1 << 31)


def wrap_int32(value):
    """El entero de 32 bits con signo que queda al desbordar, como en C."""
    return ((value + 0x80000000) & 0xFFFFFFFF) - 0x80000000


class BitModel:
    """Probabilidad adaptativa de un bit."""

    __slots__ = ("zeros", "total", "zero_probability", "cycle", "until_update")

    def __init__(self):
        self.zeros = 1
        self.total = 2
        self.zero_probability = 1 << (BIT_SHIFT - 1)
        self.cycle = self.until_update = 4

    def update(self):
        self.total += self.cycle
        if self.total > BIT_MAX_COUNT:
            self.total = (self.total + 1) >> 1
            self.zeros = (self.zeros + 1) >> 1
            if self.zeros == self.total:
                self.total += 1
        scale = 0x80000000 // self.total
        self.zero_probability = (self.zeros * scale) >> (31 - BIT_SHIFT)
        self.cycle = self.until_update = min((5 * self.cycle) >> 2, 64)


class SymbolModel:
    """Probabilidades adaptativas de `size` símbolos."""

    __slots__ = ("size", "counts", "starts", "total", "cycle", "until_update")

    def __init__(self, size):
        self.size = size
        self.counts = [1] * size
        self.total = 0
        self.cycle = size
        self.update()
        self.cycle = self.until_update = (size + 6) >> 1

    def update(self):
        """Recalcula dónde empieza la tajada de cada símbolo, en 1/32768 del intervalo."""
        self.total += self.cycle
        if self.total > SYMBOL_MAX_COUNT:
            # Olvidar la mitad deja que el modelo siga los cambios de los datos.
            self.counts = [(count + 1) >> 1 for count in self.counts]
            self.total = sum(self.counts)
        scale = 0x80000000 // self.total
        before = accumulate([0] + self.counts[:-1])
        self.starts = [(scale * count) >> (31 - SYMBOL_SHIFT) for count in before]
        self.cycle = self.until_update = min((5 * self.cycle) >> 2, (self.size + 6) << 3)


class ArithmeticDecoder:
    """
    Lee símbolos de un flujo comprimido.

    Al pasarse del final lee ceros, y `position` queda más allá de los datos: es
    como quien llama detecta que faltan bytes.
    """

    __slots__ = ("data", "position", "value", "length")

    def __init__(self, data, position=0):
        self.data = data
        self.position = position
        self.value = 0
        for _ in range(4):
            self.value = (self.value << 8) | self._byte()
        self.length = MAX_LENGTH

    def _byte(self):
        position = self.position
        self.position = position + 1
        return self.data[position] if position < len(self.data) else 0

    def _renormalize(self):
        while self.length < MIN_LENGTH:
            # Solo un flujo corrupto pasa de 32 bits; ahí se recorta igual que en Rust.
            self.value = ((self.value << 8) | self._byte()) & 0xFFFFFFFF
            self.length <<= 8

    def bit(self, model):
        split = model.zero_probability * (self.length >> BIT_SHIFT)
        if self.value >= split:
            result = 1
            self.value -= split
            self.length -= split
        else:
            result = 0
            self.length = split
            model.zeros += 1
        if self.length < MIN_LENGTH:
            self._renormalize()
        model.until_update -= 1
        if model.until_update == 0:
            model.update()
        return result

    def symbol(self, model):
        unit = self.length >> SYMBOL_SHIFT
        starts = model.starts
        # El último símbolo cuya tajada empieza en `value` o antes.
        result = bisect_right(starts, self.value // unit) - 1
        start = starts[result] * unit
        # El último símbolo se queda además con lo que sobró del redondeo.
        end = self.length if result == model.size - 1 else starts[result + 1] * unit
        self.value -= start
        self.length = end - start
        if self.length < MIN_LENGTH:
            self._renormalize()
        model.counts[result] += 1
        model.until_update -= 1
        if model.until_update == 0:
            model.update()
        return result

    def raw_bits(self, count):
        """`count` bits sin modelo: todos los valores son igual de probables."""
        if count > 19:
            low = self.raw_bits(16)
            return (self.raw_bits(count - 16) << 16) | low
        self.length >>= count
        result = self.value // self.length
        self.value -= self.length * result
        if self.length < MIN_LENGTH:
            self._renormalize()
        return result

    def raw_int32(self):
        """32 bits sin signo, la mitad baja primero."""
        low = self.raw_bits(16)
        return (self.raw_bits(16) << 16) | low


class IntegerDecoder:
    """
    Enteros guardados como corrección a una predicción.

    Primero viene `k`, cuántos bits mide la corrección, y luego la corrección. Los
    8 bits altos llevan modelo; los demás van crudos, porque son casi ruido.
    `context` elige qué modelo predice `k`.
    """

    MODELED_BITS = 8

    __slots__ = ("decoder", "bits", "k", "k_models", "zero_model", "models")

    def __init__(self, decoder, bits, contexts=1):
        self.decoder = decoder
        self.bits = bits
        self.k = 0
        # Los modelos se crean al usarlos: la mayoría no hace falta en un bloque.
        self.k_models = [None] * contexts
        self.zero_model = BitModel()
        self.models = [None] * (bits + 1)

    def decode(self, prediction, context=0):
        value = prediction + self._correction(context)
        return wrap_int32(value) if self.bits == 32 else value & 0xFFFF

    def _correction(self, context):
        decoder = self.decoder
        model = self.k_models[context]
        if model is None:
            model = self.k_models[context] = SymbolModel(self.bits + 1)
        k = self.k = decoder.symbol(model)
        if k == 0:
            return decoder.bit(self.zero_model)
        if k == 32:
            return INT32_MIN
        model = self.models[k]
        if model is None:
            model = self.models[k] = SymbolModel(1 << min(k, self.MODELED_BITS))
        value = decoder.symbol(model)
        if k > self.MODELED_BITS:
            low_bits = k - self.MODELED_BITS
            value = (value << low_bits) | decoder.raw_bits(low_bits)
        # Con k bits caben los positivos desde 2^(k-1)+1 y los negativos desde
        # -(2^k-1); los más chicos ya tienen un k menor.
        if value >= 1 << (k - 1):
            return value + 1
        return value - ((1 << k) - 1)
