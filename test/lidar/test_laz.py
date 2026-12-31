"""Leer LAZ: contra su gemelo LAS, contra datos reales, y roto de todas las formas.

`VISPYX_LAZ_TILE` apunta al tile del USGS descrito en `docs/lidar.md`. Mide 48 MB,
así que no está en el repo y sus tests se saltan sin él.
"""

import hashlib
import os
import random
import struct
from pathlib import Path

import numpy as np
import pytest
from las_builder import build_cloud, build_point, build_vlr
from laz_builder import GPSTIME11, POINT10, build_laz, chunk_table, compress_chunk

from vispyx import _backend, lidar
from vispyx.lidar import _laz
from vispyx.lidar._laz_items import decode_chunk

HAS_NATIVE = _backend.available()
# Con VISPYX_BACKEND=rust no se salta nada: sin el nativo tiene que fallar.
needs_native = pytest.mark.skipif(
    not HAS_NATIVE and _backend._MODE != "rust", reason="vispyx-native no esta instalado"
)
TILE = os.environ.get("VISPYX_LAZ_TILE")
needs_tile = pytest.mark.skipif(not TILE, reason="VISPYX_LAZ_TILE no apunta al tile del USGS")


@pytest.fixture(params=["python", pytest.param("rust", marks=needs_native)])
def engine(request):
    with _backend.override(request.param):
        yield request.param


@pytest.fixture
def load(tmp_path):
    def _load(data, reader=lidar.read):
        path = tmp_path / "cloud.laz"
        path.write_bytes(data)
        return reader(path)

    return _load


def _walk(point_format, count, seed=0):
    """Puntos parecidos a los de un vuelo: pasos chicos, y de vez en cuando un salto."""
    rng = random.Random(seed)
    x, y, z, time = 50_000_000, 440_000_000, 160_000, 67_536_563.0
    points = []
    for _ in range(count):
        returns = rng.choice([1, 1, 1, 2, 3, 5])
        flags = rng.randint(1, returns) | returns << 3 | rng.getrandbits(1) << 6
        x, y, z = x + rng.randint(-90, 120), y + rng.randint(-40, 40), z + rng.randint(-300, 300)
        time += rng.choice([0, 1e-5, 1e-5, 1e-5, 2e-5, 3e-4, -5e-5])
        if rng.random() < 0.03:
            x, time = x - rng.randint(0, 200_000), time + rng.randint(-900, 900)
        points.append(build_point(
            point_format, X=x, Y=y, Z=z, intensity=rng.randint(0, 200), return_byte=flags,
            classification_byte=rng.choice([1, 2, 2, 2, 9]), scan_angle_rank=rng.randint(-9, 9),
            user_data=rng.choice([0, 0, 0, 4]), point_source_id=rng.choice([1039, 1039, 1040]), gps_time=time,
        ))
    return points


def _noise(point_format, count, seed=0):
    """Registros de bytes al azar: todos los campos en todo su rango."""
    rng = random.Random(seed)
    return [bytes(rng.getrandbits(8) for _ in range(20 + 8 * point_format)) for _ in range(count)]


def _mixed_steps(point_format, count, seed=0):
    """Pasos de todos los tamaños, de un bit a 31, mezclados en el mismo bloque."""
    rng = random.Random(seed)
    x = y = z = time = 0
    points = []
    for _ in range(count):
        x, y = (_int32(value + rng.randint(-1, 1) * rng.getrandbits(rng.randint(1, 31))) for value in (x, y))
        z = rng.getrandbits(rng.randint(1, 31))
        time += 1000 * rng.randint(-12, 12) + rng.randint(0, 3)
        flags = rng.choice([1 | 1 << 3, 1 | 2 << 3, 2 | 2 << 3])
        points.append(
            build_point(0, X=x, Y=y, Z=z, return_byte=flags) + struct.pack("<q", time)[:8 * point_format]
        )
    return points


def _int32(value):
    return (value + 2**31) % 2**32 - 2**31


# --- Contra el mismo archivo en LAS ---------------------------------------


@pytest.mark.parametrize("point_format", [0, 1])
@pytest.mark.parametrize("make", [_walk, _noise, _mixed_steps])
@pytest.mark.parametrize("count, chunk_size", [(1, 50), (2, 1), (100, 50), (101, 50), (600, 5000)])
def test_same_as_the_las_twin(engine, load, make, point_format, count, chunk_size):
    points = make(point_format, count)
    before, after = build_vlr(b"A", 1, b"first", b"data"), build_vlr(b"B", 2, b"last", b"")
    twin = load(build_cloud(point_format, points, vlrs=[before, after]))

    las = load(build_laz(point_format, points, chunk_size, vlrs=[before], vlrs_after=[after]))

    assert las.header == twin.header
    assert las._records.dtype == twin._records.dtype
    assert las._records.tobytes() == twin._records.tobytes()


def test_long_chunk(engine, load):
    # Suficientes puntos para que los modelos lleguen a su máximo y olviden la
    # mitad, incluido el de un bit que siempre vale cero.
    still, other = build_point(1, gps_time=5.0), build_point(1, X=1, gps_time=6.0)
    points = [still] * 9000 + [other, still] * 10 + [still] * 25_000 + [other, still]

    las = load(build_laz(1, points, 50_000))

    assert las._records.tobytes() == b"".join(points)


def test_the_largest_step(engine, load):
    points = [build_point(0, X=x) for x in (0, -(2**31), 0, 2**31 - 1, -(2**31), 5)]

    assert load(build_laz(0, points)).X.tolist() == [0, -(2**31), 0, 2**31 - 1, -(2**31), 5]


def test_no_points(engine, load):
    las = load(build_laz(1, []))

    assert len(las) == 0
    assert las.header == load(build_cloud(1, [])).header


def test_position_of_the_table_at_the_end(engine, load):
    points = _walk(1, 120)

    las = load(build_laz(1, points, position_at_end=True))

    assert las._records.tobytes() == b"".join(points)


def test_every_gps_time_code(engine, load):
    step = 1000
    times = [10**15]

    def advance(*steps):
        for delta in steps:
            times.append(times[-1] + delta)

    advance(0, step, step, step + 1, 0)                         # sin paso, y pasos iguales
    advance(*(step * n for n in (2, 9, 10, 499, 500, 700)))     # múltiplos
    advance(*(step * n for n in (-1, -9, -10, -40)), 3, 1, 2, step)
    advance(5, 6, 7, 8, 9, 8)                                   # cuatro raros: cambia el paso
    for base in (2 * 10**15, 3 * 10**15, 4 * 10**15):           # tres secuencias nuevas
        times.append(base)
        advance(step, step)
    for base in (1, 3, 2, 4, 1, 4, 3, 2, 1):                    # saltar entre las cuatro
        times.append(base * 10**15 + 50_000)
    times += [5 * 10**15, 2 * 10**15 + 60_000, 6 * 10**15, 7 * 10**15]
    times += [5 * 10**15 + 1, 7 * 10**15 + 1, 6 * 10**15 + 1, 7 * 10**15 + 2]
    times += [8 * 10**15, 7 * 10**15 + 3]                       # volver recién llegado
    times += [-(2**63), 2**63 - 1]
    points = [build_point(0) + struct.pack("<q", time) for time in times]
    codes = set()

    las = load(build_laz(1, points, 5000, codes=codes))

    assert las._records["gps_time"].tobytes() == struct.pack(f"<{len(times)}q", *times)
    assert {code for moving, code in codes if not moving} == {0, 1, 2, 3, 4, 5}
    assert {code for moving, code in codes if moving} >= {
        0, 1, 2, 9, 10, 499, 500, 501, 509, 510, 511, 512, 513, 514, 515,
    }


@pytest.mark.parametrize("point_format", [0, 1])
def test_header_is_the_one_of_the_las_twin(load, point_format):
    points = _walk(point_format, 60)
    extra = dict(extra_header=b"HEAD", padding=b"PAD")

    header = load(build_laz(point_format, points, **extra), lidar.read_header)

    assert header == load(build_cloud(point_format, points, **extra), lidar.read_header)
    assert header.point_format == point_format
    assert header.vlrs == ()


def test_written_as_a_plain_las(engine, load, tmp_path):
    points = _walk(1, 130)
    vlr = build_vlr(b"A", 1, b"first", b"data")
    lidar.write(tmp_path / "from_las.las", load(build_cloud(1, points, vlrs=[vlr])))

    las = load(build_laz(1, points, vlrs=[vlr]))
    lidar.write(tmp_path / "from_laz.las", las)

    # Mismos bytes que si nunca hubiera estado comprimido: sin tabla ni VLR de más.
    written = (tmp_path / "from_laz.las").read_bytes()
    assert written == (tmp_path / "from_las.las").read_bytes()
    assert written.endswith(b"".join(points))
    assert lidar.read(tmp_path / "from_laz.las")._records.tobytes() == b"".join(points)


# --- Datos reales ----------------------------------------------------------


def test_real_points(engine):
    """
    El principio del primer bloque del tile del USGS, de dominio público.

    Es lo que ancla el formato a la realidad: si los modelos se desviaran, los
    puntos saldrían del área del tile, 502500-504000 por 4398000-4399500.
    """
    data = (Path(__file__).parent / "data" / "usgs_first_points.bin").read_bytes()

    records, used = _laz._chunk_decoder()(data, 800, True)

    assert used <= len(data)
    points = np.frombuffer(records, dtype=np.dtype([("xyz", "<i4", 3), ("rest", "V8"), ("gps", "<f8")]))
    xyz = points["xyz"] * 0.01
    assert (xyz >= [502500.01, 4398000.0, 1492.79]).all()
    assert (xyz <= [503999.99, 4399499.99, 2168.31]).all()
    assert (np.abs(points["gps"] - 67_537_000) < 1000).all()
    assert hashlib.sha256(bytes(records)).hexdigest() == REAL_POINTS_SHA256


REAL_POINTS_SHA256 = "77d7acc6eb16f28c4739459a47fda7863239ac6f107b4c6771a8c5ef6e0d9509"


@needs_tile
@needs_native
def test_real_tile(tmp_path):
    with _backend.override("rust"):
        las = lidar.read(TILE)
    header = las.header

    assert len(las) == header.point_count == 13_795_551
    current = las._current_header()
    assert current.points_by_return == header.points_by_return == (9397207, 2528525, 1295128, 574691, 0)
    np.testing.assert_allclose(current.mins, header.mins, rtol=0, atol=1e-6)
    np.testing.assert_allclose(current.maxs, header.maxs, rtol=0, atol=1e-6)

    lidar.write(tmp_path / "tile.las", las)
    again = lidar.read(tmp_path / "tile.las")
    assert np.array_equal(again._records.view(np.uint8), las._records.view(np.uint8))


@needs_tile
@needs_native
def test_real_tile_engines_agree():
    import vispyx_native

    with open(TILE, "rb") as file:
        header, layout = lidar._io._read_header(file)
        sizes = _laz._read_chunk_table(file, os.path.getsize(TILE), header.point_count, layout)
        assert (layout.offset, layout.chunk_size, len(sizes)) == (1132, 50_000, 276)
        assert layout.offset + 8 + sum(sizes) == 48_299_826
        for index in (0, 137, 275):
            count = 50_000 if index < 275 else 45_551
            file.seek(layout.offset + 8 + sum(sizes[:index]))
            data = file.read(sizes[index])
            expected, used = decode_chunk(data, count, True)
            records, native_used = vispyx_native.laz_chunk(data, count, True)
            assert used == native_used == len(data)
            assert bytes(records) == bytes(expected)


# --- Los dos motores -------------------------------------------------------


@needs_native
@pytest.mark.parametrize("seed", range(6))
def test_engines_agree_on_corrupt_data(seed):
    import vispyx_native

    rng = random.Random(seed)
    good = compress_chunk(_walk(1, 150, seed))
    for _ in range(25):
        broken = bytearray(good)
        broken[rng.randrange(28, len(good))] ^= 1 << rng.randrange(8)
        noise = bytes(rng.getrandbits(8) for _ in range(rng.randint(28, 300)))
        cut = good[:rng.randint(28, len(good))]
        for data in (bytes(broken), cut, noise, noise[:28] + b"\xff" * 60):
            for has_gps_time in (True, False):
                expected, used = decode_chunk(data, 150, has_gps_time)
                records, native_used = vispyx_native.laz_chunk(data, 150, has_gps_time)
                assert (bytes(records), native_used) == (bytes(expected), used)


def test_an_older_native_falls_back_to_python(load, monkeypatch):
    monkeypatch.setattr(_backend, "_ACTIVE", object())

    assert _laz._chunk_decoder() is decode_chunk


@needs_native
def test_the_native_engine_is_used():
    import vispyx_native

    with _backend.override("rust"):
        assert _laz._chunk_decoder() is vispyx_native.laz_chunk
    with _backend.override("python"):
        assert _laz._chunk_decoder() is decode_chunk


# --- Archivos que no se pueden leer ----------------------------------------


@pytest.mark.parametrize("options, message", [
    (dict(laszip=dict(compressor=1)), "unsupported LAZ compressor 1; expected 2"),
    (dict(laszip=dict(compressor=3)), "unsupported LAZ compressor 3; expected 2"),
    (dict(laszip=dict(coder=1)), "unsupported LAZ coder 1; expected 0"),
    (dict(laszip=dict(chunk_size=0)), "invalid LAZ chunk size 0"),
    (dict(laszip=dict(chunk_size=0xFFFFFFFF)), "its chunks have a variable size"),
    (dict(laszip=dict(data=b"\x02")), "its laszip VLR is truncated"),
    # Declara dos items y solo trae el principio del primero.
    (
        dict(laszip=dict(data=struct.pack("<HHBBHIIqqH", 2, 0, 3, 1, 0, 0, 50, -1, -1, 2) + b"\6")),
        "its laszip VLR is truncated",
    ),
    (dict(items=[]), "unsupported LAZ items none; expected POINT10 v2"),
    (
        dict(items=[POINT10, (8, 6, 2)]),
        r"unsupported LAZ items POINT10 v2 \(20 bytes\), RGB12 v2 \(6 bytes\)",
    ),
    (dict(items=[POINT10, (7, 8, 1)]), r"unsupported LAZ items .*GPSTIME11 v1"),
    (dict(items=[(99, 20, 2)]), r"unsupported LAZ items type 99 v2"),
    (dict(items=[POINT10]), "point format 1 does not match items POINT10 v2"),
    (dict(point_format=0x80), "point format 0 does not match items"),
    (dict(point_format=0x86), "unsupported point format 6; expected 0, 1, 2 or 3"),
    (dict(point_record_length=30), "invalid point record length 30; the LAZ items add up to 28"),
])
def test_unsupported_compression(load, options, message):
    data = build_laz(1, _walk(1, 60), **options) if "point_format" not in options else _with_format(options)

    for reader in (lidar.read, lidar.read_header):
        with pytest.raises(ValueError, match=message):
            load(data, reader)


def _with_format(options):
    data = bytearray(build_laz(1, _walk(1, 60)))
    data[104] = options["point_format"]
    return bytes(data)


def test_without_the_laszip_vlr(load):
    others = [build_vlr(b"laszip encoded", 1, b"", b""), build_vlr(b"other", 22204, b"", b"")]
    data = bytearray(build_cloud(1, _walk(1, 5), vlrs=others))
    data[104] |= 0x80

    with pytest.raises(ValueError, match="invalid LAZ file: it has no laszip VLR"):
        load(bytes(data))


@pytest.mark.parametrize("options, message", [
    (dict(position=10), "chunk table at byte 10 of a"),
    (dict(position=10**12), "chunk table at byte 1000000000000 of a"),
    (dict(position=-2), "chunk table at byte -2 of a"),
    (dict(table=chunk_table([900, 900, 900], version=1)), "unsupported LAZ chunk table version 1; expected 0"),
    (dict(table=chunk_table([900, 900])), "expected 3 chunks, found 2"),
    (dict(table=chunk_table([900], count=4294967295)), "expected 3 chunks, found 4294967295"),
    (dict(point_count=4294967295), "expected 85899346 chunks, found 3"),
    (dict(table=chunk_table([900, 900, 900])), "the chunks do not end where the chunk table starts"),
    (dict(table=chunk_table([900, 900, 900])[:9]), "the chunk table is incomplete"),
])
def test_invalid_chunk_table(engine, load, options, message):
    with pytest.raises(ValueError, match=message):
        load(build_laz(1, _walk(1, 120), **options))


def test_negative_chunk_sizes(load):
    data = build_laz(1, _walk(1, 120))
    total = struct.unpack_from("<q", data, _start(data))[0] - _start(data) - 8

    with pytest.raises(ValueError, match="the chunks do not end where the chunk table starts"):
        load(build_laz(1, _walk(1, 120), table=chunk_table([total + 500, -1000, 500])))


def _start(data):
    return struct.unpack_from("<I", data, 96)[0]


@pytest.mark.parametrize("extra", [
    pytest.param(lambda size: -1, id="le falta un byte"),
    pytest.param(lambda size: 1, id="le sobra un byte"),
    pytest.param(lambda size: 27 - size, id="no cabe ni el primer punto"),
])
def test_a_damaged_chunk_is_named(engine, load, extra):
    points = _walk(1, 120)
    sizes = [len(compress_chunk(points[at:at + 50])) for at in (0, 50, 100)]
    # Los bytes pasan de un bloque al siguiente: la suma cuadra, el bloque no.
    moved = extra(sizes[1])
    table = chunk_table([sizes[0], sizes[1] + moved, sizes[2] - moved])

    with pytest.raises(ValueError, match="truncated or corrupt LAZ data: chunk 2 of 3 does not decode"):
        load(build_laz(1, points, table=table))


def test_a_false_point_count_does_not_reserve_memory(engine, load, monkeypatch):
    # El conteo cabe en un solo bloque declarado enorme, así que la tabla cuadra.
    points = _walk(1, 50)
    data = build_laz(1, points, laszip=dict(chunk_size=2**31), point_count=2**31)
    monkeypatch.setattr(_laz.np, "empty", lambda *_, **__: pytest.fail("pidio memoria"))

    with pytest.raises(ValueError, match="chunk 1 of 1 does not decode"):
        load(data)


def test_every_truncation_is_a_value_error(engine, load):
    data = build_laz(1, _walk(1, 25), 10)

    for length in range(len(data)):
        with pytest.raises(ValueError):
            load(data[:length])
    assert len(load(data)) == 25


def test_truncated_points_do_not_matter_for_the_header(load):
    data = build_laz(1, _walk(1, 60))

    assert load(data[:_start(data)], lidar.read_header).point_count == 60
