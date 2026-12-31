"""Guardar nubes LAS: ida y vuelta, coordenadas nuevas, filtrado y fallos.

Lo escrito se compara con bytes armados por `las_builder`, no solo releyéndolo:
un error compartido por el lector y el escritor daría una ida y vuelta perfecta.
"""

import os
import stat

import numpy as np
import pytest
from las_builder import build_cloud, build_point, build_vlr

from vispyx import lidar
from vispyx.lidar import _data, _io

# Escalas 0.5, 0.25, 0.125 y offsets 100, 200, 300 de `las_builder`.
POINTS = [
    dict(X=4, Y=-4, Z=8, return_byte=0b00001001, classification_byte=2),    # retorno 1
    dict(X=-2, Y=12, Z=0, return_byte=0b00001010, classification_byte=1),   # retorno 2
    dict(X=10, Y=0, Z=-16, return_byte=0b00001001, classification_byte=2),  # retorno 1
]
COHERENT = dict(
    points_by_return=(2, 1, 0, 0, 0),
    min_x=99.0, max_x=105.0, min_y=199.0, max_y=203.0, min_z=298.0, max_z=301.0,
)


def _cloud(point_format=0, points=POINTS, extra=b"", **fields):
    return build_cloud(
        point_format, [build_point(point_format, extra, **point) for point in points],
        **{**COHERENT, **fields},
    )


@pytest.fixture
def load(tmp_path):
    def _load(data):
        path = tmp_path / "source.las"
        path.write_bytes(data)
        return lidar.read(path)

    return _load


@pytest.fixture
def saved(tmp_path):
    def _saved(las):
        path = tmp_path / "saved.las"
        lidar.write(path, las)
        return path.read_bytes()

    return _saved


@pytest.mark.parametrize("point_format", [0, 1, 2, 3])
def test_round_trip_is_byte_identical(load, saved, point_format):
    data = _cloud(
        point_format,
        extra=b"\x01\x02",
        extra_header=b"HEAD",
        vlrs=[build_vlr(b"A\0junk", 1, b"first", b"data", reserved=43707), build_vlr(b"B", 2, b"", b"")],
        padding=b"PAD",
        system_identifier=b"ALS50\0garbage",
    ) + b"TRAILING"

    assert saved(load(data)) == data


def test_round_trip_without_points(load, saved):
    zeros = dict.fromkeys(["min_x", "max_x", "min_y", "max_y", "min_z", "max_z"], 0.0)
    data = _cloud(points=[], points_by_return=(0,) * 5, **zeros)

    assert saved(load(data)) == data


def test_the_header_is_recomputed(load, saved):
    wrong = _cloud(points_by_return=(9, 9, 9, 9, 9), min_x=-1.0, max_z=999.0)

    assert saved(load(wrong)) == _cloud()


def test_returns_outside_one_to_five_are_not_counted(load, saved):
    points = [dict(X=0, Y=0, Z=0, return_byte=number) for number in range(8)]
    bounds = dict(min_x=100.0, max_x=100.0, min_y=200.0, max_y=200.0, min_z=300.0, max_z=300.0)

    assert saved(load(_cloud(points=points))) == _cloud(
        points=points, points_by_return=(1, 1, 1, 1, 1), **bounds
    )


def test_negative_scale_keeps_min_below_max(load, saved):
    scales = (-0.5, 0.25, 0.125)

    assert saved(load(_cloud(scales=scales))) == _cloud(scales=scales, min_x=95.0, max_x=101.0)


@pytest.mark.parametrize("key", [
    np.array([True, False, True]), [True, False, True], np.array([0, 2]), [0, -1], slice(None, None, 2),
])
def test_filtering(load, saved, key):
    las = load(_cloud() + b"TRAILING")

    subset = las[key]

    assert (len(subset), len(las)) == (2, 3)
    assert saved(subset) == _cloud(
        points=[POINTS[0], POINTS[2]], points_by_return=(2, 0, 0, 0, 0),
        min_x=102.0, max_y=200.0, min_y=199.0,
    ) + b"TRAILING"


def test_filtering_by_class(load):
    las = load(_cloud())

    np.testing.assert_array_equal(las[las.classification == 2].X, [4, 10])
    assert len(las[las.classification == 9]) == 0


@pytest.mark.parametrize("key", [0, "X", ["X"], None, 1.0, [[0, 1]], [0.5]])
def test_invalid_index(load, key):
    with pytest.raises(ValueError, match="a cloud is indexed with a slice, a mask or an array of positions"):
        load(_cloud())[key]


def test_mask_of_another_length(load):
    with pytest.raises(IndexError):
        load(_cloud())[np.array([True, False])]


def test_new_coordinates(load, saved):
    las = load(_cloud())

    las.x = [102.0, 99.0, 110.0]
    las.y = 200
    las.z = np.array([300.125, 300.0, 299.875], dtype=np.float32)

    points = [
        dict(POINTS[0], X=4, Y=0, Z=1), dict(POINTS[1], X=-2, Y=0, Z=0), dict(POINTS[2], X=20, Y=0, Z=-1),
    ]
    assert saved(las) == _cloud(
        points=points, min_x=99.0, max_x=110.0, min_y=200.0, max_y=200.0, min_z=299.875, max_z=300.125,
    )


def test_coordinates_round_to_the_nearest(load):
    las = load(_cloud())

    las.x = [100.4, 99.6, 100.1]  # en pasos de 0.5: 0.8, -0.8 y 0.2

    np.testing.assert_array_equal(las.X, [1, -1, 0])


def test_error_is_at_most_half_a_scale(load, tmp_path):
    count = 2000
    scales = (0.01, 0.001, 0.01)
    las = load(_cloud(points=[POINTS[0]] * count, scales=scales, offsets=(600000.0, -5.5, 0.0)))
    rng = np.random.default_rng(16)
    wanted = {"x": rng.uniform(6e5, 7e5, count), "y": rng.uniform(-900, 900, count), "z": rng.uniform(-50, 4000, count)}
    for name, values in wanted.items():
        setattr(las, name, values)

    lidar.write(tmp_path / "new.las", las)

    again = lidar.read(tmp_path / "new.las")
    for (name, values), scale in zip(wanted.items(), scales):
        error = np.abs(getattr(again, name) - values).max()
        assert error <= scale / 2 + 1e-9, name


def test_int32_limits(load):
    las = load(_cloud())

    las.x = [100 + 0.5 * (2**31 - 1), 100 - 0.5 * 2**31, 100]

    np.testing.assert_array_equal(las.X, [2**31 - 1, -(2**31), 0])


@pytest.mark.parametrize("value, message", [
    (np.nan, "^x must be finite$"),
    (np.inf, "^x must be finite$"),
    (100 + 0.5 * 2**31, r"^x value 1073741924\.0 does not fit with scale 0\.5 and offset 100\.0$"),
    (100 - 0.5 * (2**31 + 1), "^x value -1073741724.5 does not fit"),
    (1.7e308, "does not fit"),
])
def test_coordinates_that_cannot_be_stored(load, value, message):
    las = load(_cloud())

    with pytest.raises(ValueError, match=message):
        las.x = [100.0, value, 100.0]
    with pytest.raises(ValueError, match=message):
        las.x = value

    np.testing.assert_array_equal(las.X, [4, -2, 10])


@pytest.mark.parametrize("values, message", [
    ("1", "x must be numbers, found"),
    ([None] * 3, "x must be numbers, found object"),
    ([1.0, 2.0], r"x needs a single value or shape \(3,\), found shape \(2,\)"),
])
def test_invalid_coordinate_arrays(load, values, message):
    with pytest.raises(ValueError, match=message):
        load(_cloud()).x = values


def test_scale_zero(load):
    las = load(_cloud(scales=(0.5, 0.0, 0.125)))

    with pytest.raises(ValueError, match="^y cannot be stored: its scale is 0$"):
        las.y = 200.0


def test_too_many_points(load, tmp_path, monkeypatch):
    assert _data.MAX_POINTS == 4294967295
    # Con el límite real, un fallo de esta comprobación llenaría la memoria.
    monkeypatch.setattr(_data, "MAX_POINTS", 2)

    with pytest.raises(ValueError, match="LAS 1.2 holds at most 2 points, found 3"):
        lidar.write(tmp_path / "huge.las", load(_cloud()))


def test_header_cannot_be_replaced(load):
    las = load(_cloud())

    with pytest.raises(AttributeError):
        las.header = las.header


def test_overwriting_the_source(load, tmp_path):
    las = load(_cloud())
    las.classification = 7

    lidar.write(str(tmp_path / "source.las"), las)

    np.testing.assert_array_equal(lidar.read(tmp_path / "source.las").classification, [7, 7, 7])
    assert os.listdir(tmp_path) == ["source.las"]


@pytest.mark.parametrize("failing_write", [1, 2, 3])
def test_a_failed_write_leaves_the_destination_alone(load, tmp_path, monkeypatch, failing_write):
    las = load(_cloud())
    target = tmp_path / "target.las"
    target.write_bytes(b"previous")

    def failing_open(path, mode):
        file = open(path, mode)
        real_write, calls = file.write, []

        class Failing:
            def __enter__(self):
                return self

            def __exit__(self, *_):
                file.close()

            def write(self, data):
                calls.append(data)
                if len(calls) == failing_write:
                    raise OSError("disk full")
                return real_write(data)

        return Failing()

    monkeypatch.setattr(_io, "open", failing_open, raising=False)
    with pytest.raises(OSError, match="disk full"):
        lidar.write(target, las)

    assert target.read_bytes() == b"previous"
    assert sorted(os.listdir(tmp_path)) == ["source.las", "target.las"]


def test_missing_folder(load, tmp_path):
    with pytest.raises(FileNotFoundError):
        lidar.write(tmp_path / "missing" / "cloud.las", load(_cloud()))


@pytest.mark.skipif(os.name == "nt", reason="permisos y enlaces de POSIX")
def test_permissions_and_links_survive(load, tmp_path):
    las = load(_cloud())
    target, link = tmp_path / "target.las", tmp_path / "link.las"
    target.write_bytes(b"previous")
    target.chmod(0o640)
    link.symlink_to(target)

    lidar.write(link, las)

    assert link.is_symlink()
    assert target.read_bytes() == _cloud()
    assert stat.S_IMODE(target.stat().st_mode) == 0o640
