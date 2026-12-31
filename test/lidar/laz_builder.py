"""Comprime archivos LAZ, solo para los tests. No importa nada de vispyx.

Es el camino inverso del decodificador: sirve para llegar a los casos raros que un
archivo real no trae juntos. Pero comparte con él la misma lectura del formato, así
que por sí solo no prueba que esa lectura sea correcta. Eso lo hacen los datos
reales de `test_laz.py`.
"""

import struct

from las_builder import build_las, build_vlr

MIN_LENGTH = 1 << 24
POINT10, GPSTIME11 = (6, 20, 2), (7, 8, 2)
RETURN_GROUP = [
    [15, 14, 13, 12, 11, 10, 9, 8], [14, 0, 1, 3, 6, 10, 10, 9],
    [13, 1, 2, 4, 7, 11, 11, 10], [12, 3, 4, 5, 8, 12, 12, 11],
    [11, 6, 7, 8, 9, 13, 13, 12], [10, 10, 11, 12, 13, 14, 14, 13],
    [9, 10, 11, 12, 13, 14, 15, 14], [8, 9, 10, 11, 12, 13, 14, 15],
]


def int32(value):
    return (value + 2**31) % 2**32 - 2**31


class Bit:
    def __init__(self):
        self.zeros, self.total, self.p, self.cycle, self.left = 1, 2, 4096, 4, 4

    def seen(self, bit):
        self.zeros += bit == 0
        self.left -= 1
        if self.left:
            return
        self.total += self.cycle
        if self.total > 8192:
            self.total, self.zeros = (self.total + 1) // 2, (self.zeros + 1) // 2
            self.total += self.zeros == self.total
        self.p = self.zeros * (2**31 // self.total) >> 18
        self.cycle = self.left = min(self.cycle * 5 // 4, 64)


class Symbols:
    def __init__(self, size):
        self.counts, self.total, self.cycle = [1] * size, size, (size + 6) // 2
        self.left = self.cycle
        self.rebuild()

    def rebuild(self):
        scale, before, self.starts = 2**31 // self.total, 0, []
        for count in self.counts:
            self.starts.append(scale * before >> 16)
            before += count

    def seen(self, symbol):
        self.counts[symbol] += 1
        self.left -= 1
        if self.left:
            return
        self.total += self.cycle
        if self.total > 32768:
            self.counts = [(count + 1) // 2 for count in self.counts]
            self.total = sum(self.counts)
        self.rebuild()
        self.cycle = self.left = min(self.cycle * 5 // 4, (len(self.counts) + 6) * 8)


class Encoder:
    def __init__(self):
        self.out, self.base, self.length = bytearray(), 0, 2**32 - 1

    def _narrow(self, start, length):
        self.base += start
        self.length = length
        if self.base >= 2**32:
            self.base -= 2**32
            at = len(self.out) - 1
            while self.out[at] == 255:
                self.out[at] = 0
                at -= 1
            self.out[at] += 1
        while self.length < MIN_LENGTH:
            self.out.append(self.base >> 24)
            self.base = self.base << 8 & 0xFFFFFFFF
            self.length <<= 8

    def bit(self, model, bit):
        split = model.p * (self.length >> 13)
        self._narrow(split if bit else 0, self.length - split if bit else split)
        model.seen(bit)

    def symbol(self, model, symbol):
        unit = self.length >> 15
        start = model.starts[symbol] * unit
        last = symbol == len(model.starts) - 1
        self._narrow(start, (self.length if last else model.starts[symbol + 1] * unit) - start)
        model.seen(symbol)

    def raw(self, count, value):
        if count > 19:
            self.raw(16, value & 0xFFFF)
            count, value = count - 16, value >> 16
        unit = self.length >> count
        self._narrow(value * unit, unit)

    def finish(self):
        """Cierra el flujo de modo que quien lo lea consuma justo el último byte."""
        if self.length > 2 * MIN_LENGTH:
            self._narrow(MIN_LENGTH, MIN_LENGTH >> 1)
            return bytes(self.out) + b"\0\0\0"
        self._narrow(MIN_LENGTH >> 1, MIN_LENGTH >> 9)
        return bytes(self.out) + b"\0\0"


class Integers:
    def __init__(self, encoder, bits, contexts=1):
        self.encoder, self.bits, self.k, self.zero = encoder, bits, 0, Bit()
        self.k_models = [Symbols(bits + 1) for _ in range(contexts)]
        self.models = [Symbols(1 << min(k, 8)) for k in range(bits + 1)]

    def encode(self, prediction, value, context=0):
        half = 1 << (self.bits - 1)
        c = (value - prediction + half) % (2 * half) - half
        k = self.k = (-c if c <= 0 else c - 1).bit_length()
        self.encoder.symbol(self.k_models[context], k)
        if k == 0:
            self.encoder.bit(self.zero, c)
        elif k < 32:
            c += (1 << k) - 1 if c < 0 else -1
            low = max(k - 8, 0)
            self.encoder.symbol(self.models[k], c >> low)
            if low:
                self.encoder.raw(low, c & ((1 << low) - 1))


class Median:
    def __init__(self):
        self.values, self.high = [0] * 5, True

    def add(self, value):
        middle = self.values[2]
        self.values = self.values[:4] if self.high else self.values[1:]
        self.high = value < middle if self.high else value <= middle
        self.values = sorted(self.values + [value])


class Points:
    def __init__(self, encoder, first):
        self.encoder = encoder
        self.last = list(struct.unpack("<3iHBBBBH", first))
        self.changed = Symbols(64)
        self.bytes = {}
        self.intensity, self.source = Integers(encoder, 16, 4), Integers(encoder, 16)
        self.dx, self.dy, self.dz = (Integers(encoder, 32, n) for n in (2, 22, 20))
        self.intensities, self.heights = [0] * 16, [0] * 8
        self.steps = [[Median() for _ in range(16)] for _ in range(2)]

    def _byte(self, field, context, value):
        self.encoder.symbol(self.bytes.setdefault((field, context), Symbols(256)), value)

    def encode(self, record):
        new, old = struct.unpack("<3iHBBBBH", record), self.last
        x, y, z, intensity, flags, kind, angle, user, source = new
        number, returns = flags & 7, flags >> 3 & 7
        group, level = RETURN_GROUP[returns][number], abs(returns - number)
        changes = [
            source != old[8], user != old[7], angle != old[6], kind != old[5],
            intensity != self.intensities[group], flags != old[4],
        ]
        self.encoder.symbol(self.changed, sum(bit << i for i, bit in enumerate(changes)))
        if changes[5]:
            self._byte("flags", old[4], flags)
        if changes[4]:
            self.intensity.encode(self.intensities[group], intensity, min(group, 3))
            self.intensities[group] = intensity
        if changes[3]:
            self._byte("kind", old[5], kind)
        if changes[2]:
            self._byte("angle", flags >> 6 & 1, (angle - old[6]) % 256)
        if changes[1]:
            self._byte("user", old[7], user)
        if changes[0]:
            self.source.encode(old[8], source)

        single = int(returns == 1)
        for axis, integers in enumerate((self.dx, self.dy)):
            step, median = int32(new[axis] - old[axis]), self.steps[axis][group]
            context = single if axis == 0 else single + min(self.dx.k // 2 * 2, 20)
            integers.encode(median.values[2], step, context)
            median.add(step)
        k = (self.dx.k + self.dy.k) // 2
        self.dz.encode(self.heights[level], z, single + min(k // 2 * 2, 18))
        self.heights[level] = z
        self.last = list(new)


class Times:
    """`codes` junta los códigos usados, para comprobar que un test los recorre."""

    def __init__(self, encoder, first, codes):
        self.encoder, self.codes = encoder, codes
        self.multiple, self.still = Symbols(516), Symbols(6)
        self.integers = Integers(encoder, 32, 9)
        self.at = self.newest = 0
        self.times, self.steps, self.odd = [struct.unpack("<q", first)[0], 0, 0, 0], [0] * 4, [0] * 4

    def _code(self, code):
        moving = self.steps[self.at] != 0
        self.codes.add((moving, code))
        self.encoder.symbol(self.multiple if moving else self.still, code)

    def encode(self, record):
        time, = struct.unpack("<q", record)
        previous, diff = self.steps[self.at], time - self.times[self.at]
        full = 512 if previous else 2
        if diff == 0:
            self._code(511 if previous else 0)
            return
        if diff != int32(diff):
            for i in range(1, 4):
                other = (self.at + i) % 4
                if time - self.times[other] == int32(time - self.times[other]):
                    self._code(full + i)
                    self.at = other
                    self.encode(record)
                    return
            self._code(full)
            self.integers.encode(int32(self.times[self.at] >> 32), time >> 32, 8)
            self.encoder.raw(16, time & 0xFFFF)
            self.encoder.raw(16, time >> 16 & 0xFFFF)
            self.at = self.newest = (self.newest + 1) % 4
            self.times[self.at], self.steps[self.at], self.odd[self.at] = time, 0, 0
            return
        self.times[self.at] = time
        if previous == 0:
            self._code(1)
            self.integers.encode(0, diff, 0)
            self.steps[self.at], self.odd[self.at] = diff, 0
            return
        multiple = max(-10, min(500, round(diff / previous)))
        self._code(multiple if multiple >= 0 else 500 - multiple)
        context = (
            7 if multiple == 0 else 1 if multiple == 1 else 6 if multiple == -10 else 5 if multiple < 0
            else 4 if multiple == 500 else 2 if multiple < 10 else 3
        )
        self.integers.encode(int32(multiple * previous), diff, context)
        if multiple == 1:
            self.odd[self.at] = 0
        elif multiple in (0, 500, -10):
            self.odd[self.at] += 1
            if self.odd[self.at] > 3:
                self.steps[self.at], self.odd[self.at] = diff, 0


def compress_chunk(points, codes=None):
    encoder = Encoder()
    first = points[0]
    body = Points(encoder, first[:20])
    times = Times(encoder, first[20:], set() if codes is None else codes) if len(first) == 28 else None
    for point in points[1:]:
        body.encode(point[:20])
        if times:
            times.encode(point[20:])
    return first + encoder.finish()


def chunk_table(sizes, count=None, version=0):
    encoder = Encoder()
    integers = Integers(encoder, 32, 2)
    for previous, size in zip([0] + sizes, sizes):
        integers.encode(previous, size, 1)
    return struct.pack("<II", version, len(sizes) if count is None else count) + encoder.finish()


def laszip_vlr(items, chunk_size, compressor=2, coder=0, data=None):
    if data is None:
        data = struct.pack("<HHBBHIIqqH", compressor, coder, 3, 1, 0, 0, chunk_size, -1, -1, len(items))
        data += b"".join(struct.pack("<3H", *item) for item in items)
    return build_vlr(b"laszip encoded", 22204, b"compression", data)


def build_laz(
    point_format, points, chunk_size=50, vlrs=(), vlrs_after=(), items=None, laszip=None,
    table=None, position=None, position_at_end=False, codes=None, **fields
):
    """Un LAZ con esos registros. Lo que no son `points` ni `chunk_size` sirve para romperlo."""
    items = [POINT10, GPSTIME11][: point_format + 1] if items is None else items
    chunks = [
        compress_chunk(points[at:at + chunk_size], codes) for at in range(0, len(points), chunk_size)
    ]
    table = chunk_table([len(chunk) for chunk in chunks]) if table is None else table
    laszip = {} if laszip is None else laszip
    all_vlrs = [*vlrs, laszip_vlr(items, laszip.pop("chunk_size", chunk_size), **laszip), *vlrs_after]
    fields = {
        "point_format": point_format | 0x80, "point_count": len(points),
        "point_record_length": 20 + 8 * point_format, **fields,
    }
    start = len(build_las(vlrs=all_vlrs, **fields))
    if position is None:
        position = start + 8 + sum(map(len, chunks))
    where = struct.pack("<q", position)
    tail = table + where if position_at_end else table
    where = struct.pack("<q", -1) if position_at_end else where
    return build_las(vlrs=all_vlrs, points=where + b"".join(chunks) + tail, **fields)
