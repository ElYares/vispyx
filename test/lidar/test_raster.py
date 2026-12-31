"""De puntos a imagen: el mapa de alturas y el relleno de sus huecos."""

import numpy as np
import pytest
from las_builder import build_cloud, build_point

from vispyx import gray_open, gray_tophat, kernel_square, lidar
from vispyx.lidar import _raster

NAN = np.nan


@pytest.fixture
def cloud(tmp_path):
    """Una nube con esas coordenadas (x, y, z), en pasos de 0.5."""
    def _cloud(points, **fields):
        fields = {"scales": (0.5, 0.5, 0.5), "offsets": (1000.0, 2000.0, 0.0), **fields}
        records = [
            build_point(0, X=int((x - 1000) * 2), Y=int((y - 2000) * 2), Z=int(z * 2)) for x, y, z in points
        ]
        path = tmp_path / "cloud.las"
        path.write_bytes(build_cloud(0, records, **fields))
        return lidar.read(path)

    return _cloud


# Un mapa de 2 filas por 3 columnas con celdas de 10. Dos puntos comparten la
# celda noroeste, y dos celdas quedan vacías.
POINTS = [
    (1000, 2015, 5.0), (1009, 2010, 7.5), (1008, 2008, 6.0),  # norte, oeste
    (1025, 2014, 1.0),                                        # norte, este
    (1012, 2000, -3.0),                                       # sur, centro
    (1003, 2004, 4.0),                                        # sur, oeste
]


def test_highest_and_lowest_point_of_each_cell(cloud):
    las = cloud(POINTS)

    np.testing.assert_array_equal(
        lidar.height_map(las, 10), [[7.5, NAN, 1.0], [4.0, -3.0, NAN]],
    )
    np.testing.assert_array_equal(
        lidar.height_map(las, 10, statistic="min"), [[5.0, NAN, 1.0], [4.0, -3.0, NAN]],
    )


def test_point_order_does_not_matter(cloud):
    np.testing.assert_array_equal(
        lidar.height_map(cloud(POINTS[::-1]), 10), lidar.height_map(cloud(POINTS), 10),
    )


def test_a_point_on_the_edge_starts_the_next_cell(cloud):
    image = lidar.height_map(cloud([(1000, 2020, 1), (1010, 2020, 2), (1000, 2010, 3)]), 10)

    np.testing.assert_array_equal(image, [[1, 2], [3, NAN]])


def test_one_point(cloud):
    image = lidar.height_map(cloud([(1000, 2000, 4)]), 0.5)

    assert image.dtype == np.float64
    np.testing.assert_array_equal(image, [[4.0]])


@pytest.mark.parametrize("cell_size", [0, -1, NAN, np.inf, True, "1", None])
def test_invalid_cell_size(cloud, cell_size):
    with pytest.raises(ValueError, match="cell_size must be a positive number, found"):
        lidar.height_map(cloud(POINTS), cell_size)


@pytest.mark.parametrize("cell_size", [np.float32(10), np.int64(10), 10.0])
def test_numpy_cell_size(cloud, cell_size):
    assert lidar.height_map(cloud(POINTS), cell_size).shape == (2, 3)


def test_invalid_statistic(cloud):
    with pytest.raises(ValueError, match="statistic must be 'max' or 'min', found 'mean'"):
        lidar.height_map(cloud(POINTS), 10, statistic="mean")


def test_empty_cloud(cloud):
    with pytest.raises(ValueError, match="cloud must not be empty"):
        lidar.height_map(cloud([]), 10)


def test_coordinates_that_are_not_finite(cloud):
    with pytest.raises(ValueError, match="cloud coordinates must be finite"):
        lidar.height_map(cloud(POINTS, offsets=(1000.0, 2000.0, NAN)), 10)


def test_too_many_cells(cloud, monkeypatch):
    assert _raster.MAX_CELLS == 100_000_000
    # Con el límite real, un fallo de esta comprobación llenaría la memoria.
    monkeypatch.setattr(_raster, "MAX_CELLS", 5)

    with pytest.raises(ValueError, match="would have 2 x 3 cells, more than 5; use a larger cell_size"):
        lidar.height_map(cloud(POINTS), 10)

    monkeypatch.setattr(_raster, "MAX_CELLS", 6)
    assert lidar.height_map(cloud(POINTS), 10).size == 6


def test_fill_uses_the_average_of_the_neighbors():
    image = np.array([[7.5, NAN, 1.0], [4.0, -3.0, NAN]])

    filled = lidar.fill_gaps(image)

    # (7.5 + 1 + 4 - 3) / 4 y (1 - 3) / 2: el hueco vecino no cuenta.
    np.testing.assert_array_equal(filled, [[7.5, 2.375, 1.0], [4.0, -3.0, -1.0]])
    assert np.isnan(image).sum() == 2


def test_fill_advances_one_layer_at_a_time():
    np.testing.assert_array_equal(
        lidar.fill_gaps([[2.0, NAN, NAN, NAN, NAN, 8.0]]), [[2.0, 2.0, 2.0, 8.0, 8.0, 8.0]],
    )
    np.testing.assert_array_equal(
        lidar.fill_gaps([[2.0, NAN, NAN, NAN, 8.0]]), [[2.0, 2.0, 5.0, 8.0, 8.0]],
    )


def test_fill_reaches_diagonals_and_does_not_wrap_around():
    image = np.full((3, 3), NAN)
    image[0, 0], image[2, 2] = 1.0, 3.0

    np.testing.assert_array_equal(lidar.fill_gaps(image), [[1, 1, 2], [1, 2, 3], [2, 3, 3]])


def test_fill_without_gaps_returns_a_copy():
    image = np.array([[1, 2], [3, 4]])

    filled = lidar.fill_gaps(image)

    np.testing.assert_array_equal(filled, image)
    assert filled.dtype == np.float64
    assert not np.shares_memory(filled, image)


@pytest.mark.parametrize("image, message", [
    ([[NAN, NAN]], "image has no values to fill from"),
    ([1.0, NAN], "image must be a 2D array"),
    (np.empty((0, 3)), "image must not be empty"),
])
def test_invalid_images(image, message):
    with pytest.raises(ValueError, match=message):
        lidar.fill_gaps(image)


def test_opening_separates_a_building_from_the_ground(cloud):
    # Terreno plano a 1.5 m, con un edificio de 3 x 3 celdas a 9 m y un hueco.
    ground = np.full((11, 11), 1.5)
    ground[4:7, 4:7] = 9.0
    points = [
        (1000 + col, 2010 - row, ground[row, col])
        for row in range(11) for col in range(11) if (row, col) != (1, 8)
    ]

    heights = lidar.fill_gaps(lidar.height_map(cloud(points), 1))
    above_ground = heights - gray_open(heights, kernel_square(5))

    expected = np.zeros((11, 11))
    expected[4:7, 4:7] = 7.5
    np.testing.assert_array_equal(heights, ground)
    np.testing.assert_array_equal(above_ground, expected)
    np.testing.assert_array_equal(gray_tophat(heights, kernel_square(5)), expected)
