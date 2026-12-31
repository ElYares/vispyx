"""Los campos de bits de los puntos LAS, formatos 0 a 3."""

import numpy as np
import pytest
from las_builder import build_cloud, build_point

from vispyx import lidar

# Cada campo como (byte, divisor, cantidad de valores). Con divisiones y restos en
# vez de máscaras, para no repetir aquí la misma cuenta que hace el código.
FIELDS = {
    "return_number": ("return_byte", 1, 8),
    "number_of_returns": ("return_byte", 8, 8),
    "scan_direction_flag": ("return_byte", 64, 2),
    "edge_of_flight_line": ("return_byte", 128, 2),
    "classification": ("classification_byte", 1, 32),
    "synthetic": ("classification_byte", 32, 2),
    "key_point": ("classification_byte", 64, 2),
    "withheld": ("classification_byte", 128, 2),
}
ALL_BYTES = range(256)


@pytest.fixture
def read(tmp_path):
    def _read(points):
        path = tmp_path / "cloud.las"
        path.write_bytes(build_cloud(0, points))
        return lidar.read(path)

    return _read


@pytest.fixture
def every_byte(read):
    """256 puntos: cada byte posible, en orden contrario en los dos campos."""
    return read([
        build_point(0, return_byte=value, classification_byte=255 - value) for value in ALL_BYTES
    ])


def _expected(name):
    byte_name, divisor, size = FIELDS[name]
    packed = ALL_BYTES if byte_name == "return_byte" else reversed(ALL_BYTES)
    return [value // divisor % size for value in packed]


def test_handwritten_bytes(read):
    # 0b1_0_101_011: borde, sin dirección, 5 retornos, retorno 3.
    # 0b0_1_1_00110: clave y sintético, clase 6.
    las = read([build_point(0, return_byte=0b10101011, classification_byte=0b01100110)])

    assert [las.edge_of_flight_line[0], las.scan_direction_flag[0]] == [True, False]
    assert [las.number_of_returns[0], las.return_number[0]] == [5, 3]
    assert [las.withheld[0], las.key_point[0], las.synthetic[0]] == [False, True, True]
    assert las.classification[0] == 6


@pytest.mark.parametrize("name", FIELDS)
def test_every_byte(every_byte, name):
    values = getattr(every_byte, name)

    np.testing.assert_array_equal(values, _expected(name))
    assert values.dtype == (np.bool_ if FIELDS[name][2] == 2 else np.uint8)


@pytest.mark.parametrize("name", FIELDS)
def test_assigning_a_field_to_itself_keeps_every_byte(every_byte, name):
    setattr(every_byte, name, getattr(every_byte, name))

    np.testing.assert_array_equal(every_byte.return_byte, list(ALL_BYTES))
    np.testing.assert_array_equal(every_byte.classification_byte, list(reversed(ALL_BYTES)))


@pytest.mark.parametrize("name", FIELDS)
def test_assigning_changes_only_that_field(every_byte, name):
    size = FIELDS[name][2]
    # Recorre todos los valores del campo, siempre distintos del que ya había.
    new = [(value + 1) % size for value in _expected(name)]

    setattr(every_byte, name, new)

    for other in FIELDS:
        expected = new if other == name else _expected(other)
        np.testing.assert_array_equal(getattr(every_byte, other), expected, err_msg=other)
    np.testing.assert_array_equal(every_byte.X, [1] * 256)


@pytest.mark.parametrize("name", FIELDS)
def test_one_value_for_every_point(every_byte, name):
    top = FIELDS[name][2] - 1

    setattr(every_byte, name, top)

    np.testing.assert_array_equal(getattr(every_byte, name), [top] * 256)


@pytest.mark.parametrize("name", FIELDS)
@pytest.mark.parametrize("dtype", [np.uint8, np.int64])
def test_out_of_range_changes_nothing(every_byte, name, dtype):
    top = FIELDS[name][2] - 1
    values = np.zeros(256, dtype=dtype)
    values[100] = top + 1

    with pytest.raises(ValueError, match=f"^{name} must be between 0 and {top}, found {top + 1}$"):
        setattr(every_byte, name, values)

    np.testing.assert_array_equal(getattr(every_byte, name), _expected(name))


def test_negative_values(every_byte):
    with pytest.raises(ValueError, match="classification must be between 0 and 31, found -1"):
        every_byte.classification = [-1] + [0] * 255


@pytest.mark.parametrize("values", [2.0, [2.5] * 256, "2", None])
def test_only_integers(every_byte, values):
    with pytest.raises(ValueError, match="classification must be integers, found"):
        every_byte.classification = values


@pytest.mark.parametrize("values, shape", [([1, 2], r"\(2,\)"), ([], r"\(0,\)"), ([[1] * 256], r"\(1, 256\)")])
def test_wrong_shape(every_byte, values, shape):
    message = rf"classification needs a single value or shape \(256,\), found shape {shape}"

    with pytest.raises(ValueError, match=message):
        every_byte.classification = values


def test_fields_are_read_only(every_byte):
    with pytest.raises(ValueError, match="read-only"):
        every_byte.classification[0] = 2

    every_byte.classification = 2

    with pytest.raises(ValueError, match="read-only"):
        every_byte.classification_byte[0] = 2


def test_arrays_already_handed_out_do_not_change(every_byte):
    original = every_byte.classification_byte
    every_byte.classification = 0
    after_first = every_byte.classification_byte
    expected = after_first.copy()

    every_byte.classification = 1

    np.testing.assert_array_equal(original, list(reversed(ALL_BYTES)))
    np.testing.assert_array_equal(after_first, expected)


def test_no_points(read):
    las = read([])

    las.classification = []
    las.withheld = True

    assert las.classification.shape == (0,)
    assert las.withheld.dtype == np.bool_
