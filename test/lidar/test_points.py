"""Los puntos LAS, formatos 0 a 3, contra bytes armados desde la especificación."""

import numpy as np
import pytest
from las_builder import build_cloud, build_point, build_vlr

from vispyx import lidar

CORE_DTYPES = {
    "X": np.int32, "Y": np.int32, "Z": np.int32, "intensity": np.uint16,
    "return_byte": np.uint8, "classification_byte": np.uint8,
    "scan_angle_rank": np.int8, "user_data": np.uint8, "point_source_id": np.uint16,
}
GPS_DTYPES = {"gps_time": np.float64}
COLOR_DTYPES = {"red": np.uint16, "green": np.uint16, "blue": np.uint16}
FORMAT_DTYPES = {
    0: CORE_DTYPES,
    1: {**CORE_DTYPES, **GPS_DTYPES},
    2: {**CORE_DTYPES, **COLOR_DTYPES},
    3: {**CORE_DTYPES, **GPS_DTYPES, **COLOR_DTYPES},
}

# Extremos de cada tipo: distinguen con signo de sin signo.
FIRST = {
    "X": -2147483648, "Y": 2147483647, "Z": -5, "intensity": 65535, "return_byte": 255,
    "classification_byte": 254, "scan_angle_rank": -90, "user_data": 253,
    "point_source_id": 65534, "gps_time": -1234.5, "red": 65533, "green": 65532, "blue": 65531,
}
SECOND = {
    "X": 10, "Y": 20, "Z": 30, "intensity": 40, "return_byte": 50, "classification_byte": 60,
    "scan_angle_rank": 70, "user_data": 80, "point_source_id": 90, "gps_time": 100.25,
    "red": 110, "green": 120, "blue": 130,
}


@pytest.fixture
def read(tmp_path):
    def _read(data):
        path = tmp_path / "cloud.las"
        path.write_bytes(data)
        return lidar.read(path)

    return _read


def test_handwritten_point(read):
    point = bytes.fromhex(
        "01000000" "feffffff" "03000000"  # X 1, Y -2, Z 3
        "0400" "05" "06" "f9" "08" "0900"  # intensidad 4, 5, 6, ángulo -7, 8, origen 9
        "0000000000002540"                 # tiempo GPS 10.5
        "0b00" "0c00" "0d00"               # rojo 11, verde 12, azul 13
    )
    assert build_point(3, Y=-2, scan_angle_rank=-7) == point

    las = read(build_cloud(3, [point]))

    values = [getattr(las, name)[0] for name in FORMAT_DTYPES[3]]
    assert values == [1, -2, 3, 4, 5, 6, -7, 8, 9, 10.5, 11, 12, 13]


@pytest.mark.parametrize("point_format", [0, 1, 2, 3])
def test_every_field_and_its_dtype(read, point_format):
    las = read(build_cloud(point_format, [
        build_point(point_format, **FIRST), build_point(point_format, **SECOND),
    ]))

    assert len(las) == 2
    assert las.header.point_format == point_format
    for name, dtype in FORMAT_DTYPES[point_format].items():
        values = getattr(las, name)
        assert values.dtype == dtype, name
        np.testing.assert_array_equal(values, [FIRST[name], SECOND[name]], err_msg=name)


def test_real_coordinates(read):
    # Escalas 0.5, 0.25, 0.125 y offsets 100, 200, 300: exactos en float64.
    las = read(build_cloud(0, [build_point(0, X=4, Y=4, Z=4), build_point(0, X=-2, Y=-4, Z=-8)]))

    np.testing.assert_array_equal(las.x, [102.0, 99.0])
    np.testing.assert_array_equal(las.y, [201.0, 199.0])
    np.testing.assert_array_equal(las.z, [300.5, 299.0])
    assert las.x.dtype == las.y.dtype == las.z.dtype == np.float64


@pytest.mark.parametrize("point_format, missing", [
    (0, ["gps_time", "red", "green", "blue"]),
    (1, ["red", "green", "blue"]),
    (2, ["gps_time"]),
])
def test_fields_the_format_does_not_have(read, point_format, missing):
    las = read(build_cloud(point_format, [build_point(point_format)]))

    for name in missing:
        with pytest.raises(ValueError, match=f"^point format {point_format} has no {name}$"):
            getattr(las, name)


@pytest.mark.parametrize("point_format", [0, 1, 2, 3])
def test_no_points(read, point_format):
    las = read(build_cloud(point_format, []))

    assert len(las) == 0
    for name, dtype in FORMAT_DTYPES[point_format].items():
        assert getattr(las, name).shape == (0,)
        assert getattr(las, name).dtype == dtype
    assert las.x.shape == (0,)
    assert las.extra_bytes.shape == (0, 0)


def test_points_start_after_vlrs_and_padding(read):
    las = read(build_cloud(
        1, [build_point(1, **SECOND)], vlrs=[build_vlr(b"A", 1, b"B", b"data")], padding=b"PAD",
    ))

    assert las.X[0] == 10
    assert las.gps_time[0] == 100.25


def test_bytes_after_the_last_point_are_not_points(read):
    las = read(build_cloud(0, [build_point(0), build_point(0, X=99)], point_count=1))

    np.testing.assert_array_equal(las.X, [1])


def test_extra_bytes(read):
    las = read(build_cloud(2, [build_point(2, b"\x01\x02\x03"), build_point(2, b"\x04\x05\x06", X=7)]))

    np.testing.assert_array_equal(las.extra_bytes, [[1, 2, 3], [4, 5, 6]])
    np.testing.assert_array_equal(las.X, [1, 7])
    np.testing.assert_array_equal(las.blue, [13, 13])


def test_no_extra_bytes(read):
    las = read(build_cloud(0, [build_point(0)] * 2))

    assert las.extra_bytes.shape == (2, 0)
    assert las.extra_bytes.dtype == np.uint8


@pytest.mark.parametrize("point_format, needed", [(0, 20), (1, 28), (2, 26), (3, 34)])
def test_record_shorter_than_its_format(read, point_format, needed):
    message = f"invalid point record length {needed - 1}; point format {point_format} needs at least {needed}"

    with pytest.raises(ValueError, match=message):
        read(build_cloud(point_format, [build_point(point_format)], point_record_length=needed - 1))


def test_truncated_points(read):
    data = build_cloud(0, [build_point(0)] * 3)

    with pytest.raises(ValueError, match="truncated point data: expected 3 points, found 2"):
        read(data[:-1])


def test_a_false_point_count_does_not_reserve_memory(read):
    with pytest.raises(ValueError, match="expected 4294967295 points, found 1"):
        read(build_cloud(0, [build_point(0)], point_count=4294967295))


@pytest.mark.parametrize("name", ["X", "x", "intensity", "extra_bytes"])
def test_arrays_are_read_only(read, name):
    values = getattr(read(build_cloud(0, [build_point(0, b"\x01")])), name)

    with pytest.raises(ValueError, match="read-only"):
        values[0] = 1


def test_read_rejects_what_read_header_rejects(read, tmp_path):
    with pytest.raises(ValueError, match="not a LAS file"):
        read(b"nope")
    with pytest.raises(FileNotFoundError):
        lidar.read(tmp_path / "missing.las")
