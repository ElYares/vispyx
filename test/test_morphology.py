import numpy as np
import pytest

from vispyx.morphology import (
    gray_blackhat,
    gray_close,
    gray_dilate,
    gray_erode,
    gray_gradient,
    gray_open,
    gray_tophat,
    vpx_blackhat,
    vpx_boundary,
    vpx_close,
    vpx_dilate,
    vpx_erode,
    vpx_gradient,
    vpx_hitmiss,
    vpx_open,
    vpx_reconstruct,
    vpx_skeletonize,
    vpx_thin,
    vpx_tophat,
)
from vispyx.kernels import kernel_square


def _to_uint8(binary_matrix):
    """Convert a binary matrix of 0/1 values to the package convention 0/255."""
    return np.array(binary_matrix, dtype=np.uint8) * 255


def test_gray_erode_returns_local_minimum_under_square_kernel():
    image = np.array(
        [
            [10, 20, 30],
            [40, 50, 60],
            [70, 80, 90],
        ],
        dtype=np.uint8,
    )
    expected = np.array(
        [
            [10, 10, 20],
            [10, 10, 20],
            [40, 40, 50],
        ],
        dtype=np.uint8,
    )

    result = gray_erode(image)

    np.testing.assert_array_equal(result, expected)


def test_gray_dilate_returns_local_maximum_under_square_kernel():
    image = np.array(
        [
            [10, 20, 30],
            [40, 50, 60],
            [70, 80, 90],
        ],
        dtype=np.uint8,
    )
    expected = np.array(
        [
            [50, 60, 60],
            [80, 90, 90],
            [80, 90, 90],
        ],
        dtype=np.uint8,
    )

    result = gray_dilate(image)

    np.testing.assert_array_equal(result, expected)


def test_gray_dilate_supports_custom_cross_kernel():
    image = np.array(
        [
            [10, 20, 30],
            [40, 50, 60],
            [70, 80, 90],
        ],
        dtype=np.uint8,
    )
    kernel = np.array(
        [
            [0, 1, 0],
            [1, 1, 1],
            [0, 1, 0],
        ],
        dtype=np.uint8,
    )
    expected = np.array(
        [
            [40, 50, 60],
            [70, 80, 90],
            [80, 90, 90],
        ],
        dtype=np.uint8,
    )

    result = gray_dilate(image, kernel=kernel)

    np.testing.assert_array_equal(result, expected)


def test_gray_erode_supports_multiple_iterations():
    image = np.array(
        [
            [10, 20, 30, 40, 50],
            [15, 25, 35, 45, 55],
            [20, 30, 40, 50, 60],
            [25, 35, 45, 55, 65],
            [30, 40, 50, 60, 70],
        ],
        dtype=np.uint8,
    )
    expected = np.array(
        [
            [10, 10, 10, 20, 30],
            [10, 10, 10, 20, 30],
            [10, 10, 10, 20, 30],
            [15, 15, 15, 25, 35],
            [20, 20, 20, 30, 40],
        ],
        dtype=np.uint8,
    )

    result = gray_erode(image, iterations=2)

    np.testing.assert_array_equal(result, expected)


def test_gray_erode_rejects_non_numeric_images():
    image = np.array([["a", "b"], ["c", "d"]], dtype=object)

    with pytest.raises(ValueError, match="image must contain numeric values"):
        gray_erode(image)


def test_gray_open_removes_small_bright_peak():
    image = np.array(
        [
            [10, 10, 10, 10, 10],
            [10, 10, 10, 10, 10],
            [10, 10, 80, 10, 10],
            [10, 10, 10, 10, 10],
            [10, 10, 10, 10, 10],
        ],
        dtype=np.uint8,
    )
    expected = np.full((5, 5), 10, dtype=np.uint8)

    result = gray_open(image)

    np.testing.assert_array_equal(result, expected)


def test_gray_close_fills_small_dark_hole():
    image = np.array(
        [
            [80, 80, 80, 80, 80],
            [80, 80, 80, 80, 80],
            [80, 80, 10, 80, 80],
            [80, 80, 80, 80, 80],
            [80, 80, 80, 80, 80],
        ],
        dtype=np.uint8,
    )
    expected = np.full((5, 5), 80, dtype=np.uint8)

    result = gray_close(image)

    np.testing.assert_array_equal(result, expected)


def test_gray_gradient_returns_local_contrast_envelope():
    image = np.array(
        [
            [10, 20, 30],
            [40, 50, 60],
            [70, 80, 90],
        ],
        dtype=np.uint8,
    )
    expected = np.array(
        [
            [40, 50, 40],
            [70, 80, 70],
            [40, 50, 40],
        ],
        dtype=np.uint8,
    )

    result = gray_gradient(image)

    np.testing.assert_array_equal(result, expected)


def test_gray_tophat_extracts_small_bright_peak_removed_by_opening():
    image = np.array(
        [
            [10, 10, 10, 10, 10],
            [10, 10, 10, 10, 10],
            [10, 10, 80, 10, 10],
            [10, 10, 10, 10, 10],
            [10, 10, 10, 10, 10],
        ],
        dtype=np.uint8,
    )
    expected = np.zeros((5, 5), dtype=np.uint8)
    expected[2, 2] = 70

    result = gray_tophat(image)

    np.testing.assert_array_equal(result, expected)


def test_gray_blackhat_extracts_small_dark_hole_filled_by_closing():
    image = np.array(
        [
            [80, 80, 80, 80, 80],
            [80, 80, 80, 80, 80],
            [80, 80, 10, 80, 80],
            [80, 80, 80, 80, 80],
            [80, 80, 80, 80, 80],
        ],
        dtype=np.uint8,
    )
    expected = np.zeros((5, 5), dtype=np.uint8)
    expected[2, 2] = 70

    result = gray_blackhat(image)

    np.testing.assert_array_equal(result, expected)


def test_vpx_erode_reduces_center_block_to_single_pixel():
    image = _to_uint8(
        [
            [0, 0, 0, 0, 0],
            [0, 1, 1, 1, 0],
            [0, 1, 1, 1, 0],
            [0, 1, 1, 1, 0],
            [0, 0, 0, 0, 0],
        ]
    )
    expected = _to_uint8(
        [
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
            [0, 0, 1, 0, 0],
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
        ]
    )

    result = vpx_erode(image)

    np.testing.assert_array_equal(result, expected)


def test_vpx_dilate_expands_single_pixel_to_center_block():
    image = _to_uint8(
        [
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
            [0, 0, 1, 0, 0],
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
        ]
    )
    expected = _to_uint8(
        [
            [0, 0, 0, 0, 0],
            [0, 1, 1, 1, 0],
            [0, 1, 1, 1, 0],
            [0, 1, 1, 1, 0],
            [0, 0, 0, 0, 0],
        ]
    )

    result = vpx_dilate(image)

    np.testing.assert_array_equal(result, expected)


def test_vpx_open_removes_isolated_noise_pixel():
    image = _to_uint8(
        [
            [0, 0, 0, 0, 0],
            [0, 1, 1, 1, 0],
            [0, 1, 1, 1, 0],
            [0, 1, 1, 1, 0],
            [0, 0, 0, 0, 1],
        ]
    )
    expected = _to_uint8(
        [
            [0, 0, 0, 0, 0],
            [0, 1, 1, 1, 0],
            [0, 1, 1, 1, 0],
            [0, 1, 1, 1, 0],
            [0, 0, 0, 0, 0],
        ]
    )

    result = vpx_open(image)

    np.testing.assert_array_equal(result, expected)


def test_vpx_close_fills_single_pixel_hole_inside_region():
    image = _to_uint8(
        [
            [0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0],
            [0, 0, 1, 1, 1, 0, 0],
            [0, 0, 1, 0, 1, 0, 0],
            [0, 0, 1, 1, 1, 0, 0],
            [0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0],
        ]
    )
    expected = _to_uint8(
        [
            [0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0],
            [0, 0, 1, 1, 1, 0, 0],
            [0, 0, 1, 1, 1, 0, 0],
            [0, 0, 1, 1, 1, 0, 0],
            [0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0],
        ]
    )

    result = vpx_close(image)

    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_gray_subtractions_keep_decimals(dtype):
    peak = np.full((5, 5), 1.25, dtype=dtype)
    peak[2, 2] = 3.75
    only_center = np.zeros((5, 5), dtype=dtype)
    only_center[2, 2] = 2.5
    whole_window = np.zeros((5, 5), dtype=dtype)
    whole_window[1:4, 1:4] = 2.5

    for result, expected in [
        (gray_tophat(peak), only_center),
        (gray_blackhat(-peak), only_center),
        (gray_gradient(peak), whole_window),
    ]:
        assert result.dtype == dtype
        np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("dtype", [np.uint32, np.int64, np.uint64])
def test_gray_subtractions_beyond_int32(dtype):
    image = np.full((5, 5), 5, dtype=dtype)
    image[2, 2] = 4000000005
    expected = np.zeros((5, 5), dtype=dtype)
    expected[2, 2] = 4000000000

    result = gray_tophat(image)

    assert result.dtype == dtype
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("dtype", [np.uint8, np.float64])
def test_gray_tophat_is_zero_where_the_opening_exceeds_the_image(dtype):
    # Con un kernel que no contiene su centro, la apertura puede superar a la imagen.
    kernel = np.array([[0, 0, 0], [0, 0, 0], [0, 0, 1]], dtype=np.uint8)
    image = (np.arange(25) * 7 % 25).reshape(5, 5).astype(dtype)
    opened = gray_open(image, kernel)
    assert (opened > image).any() and (opened < image).any()

    result = gray_tophat(image, kernel)

    np.testing.assert_array_equal(result, np.where(opened > image, 0, image - opened))


def test_gray_subtractions_propagate_nan():
    image = np.ones((5, 5))
    image[0, 0] = np.nan

    for operation in (gray_gradient, gray_tophat, gray_blackhat):
        result = operation(image)
        assert np.isnan(result[0, 0])
        assert result[4, 4] == 0


def test_vpx_gradient_returns_boundary_of_solid_region():
    image = _to_uint8(
        [
            [0, 0, 0, 0, 0],
            [0, 1, 1, 1, 0],
            [0, 1, 1, 1, 0],
            [0, 1, 1, 1, 0],
            [0, 0, 0, 0, 0],
        ]
    )
    expected = _to_uint8(
        [
            [1, 1, 1, 1, 1],
            [1, 1, 1, 1, 1],
            [1, 1, 0, 1, 1],
            [1, 1, 1, 1, 1],
            [1, 1, 1, 1, 1],
        ]
    )

    result = vpx_gradient(image)

    np.testing.assert_array_equal(result, expected)


def test_vpx_tophat_extracts_small_bright_noise_removed_by_opening():
    image = _to_uint8(
        [
            [0, 0, 0, 0, 0],
            [0, 1, 1, 1, 0],
            [0, 1, 1, 1, 0],
            [0, 1, 1, 1, 0],
            [0, 0, 0, 0, 1],
        ]
    )
    expected = _to_uint8(
        [
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 1],
        ]
    )

    result = vpx_tophat(image)

    np.testing.assert_array_equal(result, expected)


def test_vpx_blackhat_extracts_small_hole_filled_by_closing():
    image = _to_uint8(
        [
            [0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0],
            [0, 0, 1, 1, 1, 0, 0],
            [0, 0, 1, 0, 1, 0, 0],
            [0, 0, 1, 1, 1, 0, 0],
            [0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0],
        ]
    )
    expected = _to_uint8(
        [
            [0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 1, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0],
        ]
    )

    result = vpx_blackhat(image)

    np.testing.assert_array_equal(result, expected)


def test_vpx_boundary_extracts_internal_contour_of_region():
    image = _to_uint8(
        [
            [0, 0, 0, 0, 0],
            [0, 1, 1, 1, 0],
            [0, 1, 1, 1, 0],
            [0, 1, 1, 1, 0],
            [0, 0, 0, 0, 0],
        ]
    )
    expected = _to_uint8(
        [
            [0, 0, 0, 0, 0],
            [0, 1, 1, 1, 0],
            [0, 1, 0, 1, 0],
            [0, 1, 1, 1, 0],
            [0, 0, 0, 0, 0],
        ]
    )

    result = vpx_boundary(image)

    np.testing.assert_array_equal(result, expected)


def test_vpx_hitmiss_detects_cross_pattern_at_center():
    image = _to_uint8(
        [
            [0, 0, 0, 0, 0],
            [0, 0, 1, 0, 0],
            [0, 1, 1, 1, 0],
            [0, 0, 1, 0, 0],
            [0, 0, 0, 0, 0],
        ]
    )
    kernel_hit = np.array(
        [
            [0, 1, 0],
            [1, 1, 1],
            [0, 1, 0],
        ],
        dtype=np.uint8,
    )
    kernel_miss = np.array(
        [
            [1, 0, 1],
            [0, 0, 0],
            [1, 0, 1],
        ],
        dtype=np.uint8,
    )
    expected = _to_uint8(
        [
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
            [0, 0, 1, 0, 0],
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
        ]
    )

    result = vpx_hitmiss(image, kernel_hit=kernel_hit, kernel_miss=kernel_miss)

    np.testing.assert_array_equal(result, expected)


def test_vpx_hitmiss_rejects_overlapping_kernels():
    image = _to_uint8(
        [
            [0, 0, 0],
            [0, 1, 0],
            [0, 0, 0],
        ]
    )
    kernel_hit = np.array(
        [
            [0, 0, 0],
            [0, 1, 0],
            [0, 0, 0],
        ],
        dtype=np.uint8,
    )
    kernel_miss = np.array(
        [
            [0, 0, 0],
            [0, 1, 0],
            [0, 0, 0],
        ],
        dtype=np.uint8,
    )

    with pytest.raises(ValueError, match="must not overlap"):
        vpx_hitmiss(image, kernel_hit=kernel_hit, kernel_miss=kernel_miss)


def test_vpx_reconstruct_restores_connected_region_under_mask():
    marker = _to_uint8(
        [
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
            [0, 0, 1, 0, 0],
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
        ]
    )
    mask = _to_uint8(
        [
            [0, 0, 0, 0, 0],
            [0, 1, 1, 1, 0],
            [0, 1, 1, 1, 0],
            [0, 1, 1, 1, 0],
            [0, 0, 0, 0, 0],
        ]
    )

    result = vpx_reconstruct(marker, mask)

    np.testing.assert_array_equal(result, mask)


def test_vpx_reconstruct_rejects_marker_outside_mask():
    marker = _to_uint8(
        [
            [0, 0, 0],
            [0, 0, 1],
            [0, 0, 0],
        ]
    )
    mask = _to_uint8(
        [
            [0, 0, 0],
            [0, 1, 0],
            [0, 0, 0],
        ]
    )

    with pytest.raises(ValueError, match="marker must be a subset of mask"):
        vpx_reconstruct(marker, mask)


def test_vpx_skeletonize_reduces_solid_block_to_single_center_pixel():
    image = _to_uint8(
        [
            [0, 0, 0, 0, 0],
            [0, 1, 1, 1, 0],
            [0, 1, 1, 1, 0],
            [0, 1, 1, 1, 0],
            [0, 0, 0, 0, 0],
        ]
    )
    expected = _to_uint8(
        [
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
            [0, 0, 1, 0, 0],
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
        ]
    )

    result = vpx_skeletonize(image)

    np.testing.assert_array_equal(result, expected)


def test_vpx_thin_supports_progressive_binary_thinning():
    image = _to_uint8(
        [
            [0, 0, 0, 0, 0],
            [0, 1, 1, 1, 0],
            [0, 1, 1, 1, 0],
            [0, 1, 1, 1, 0],
            [0, 0, 0, 0, 0],
        ]
    )

    result = vpx_thin(image, iterations=1)

    assert result.dtype == np.uint8
    assert 0 < np.count_nonzero(result) <= np.count_nonzero(image)


def test_vpx_thin_rejects_non_positive_iterations():
    image = _to_uint8([[1, 1], [1, 1]])

    with pytest.raises(ValueError, match="iterations must be a positive integer"):
        vpx_thin(image, iterations=0)


def test_vpx_erode_supports_multiple_iterations():
    image = _to_uint8(
        [
            [0, 0, 0, 0, 0, 0, 0],
            [0, 1, 1, 1, 1, 1, 0],
            [0, 1, 1, 1, 1, 1, 0],
            [0, 1, 1, 1, 1, 1, 0],
            [0, 1, 1, 1, 1, 1, 0],
            [0, 1, 1, 1, 1, 1, 0],
            [0, 0, 0, 0, 0, 0, 0],
        ]
    )
    expected = _to_uint8(
        [
            [0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 1, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0],
        ]
    )

    result = vpx_erode(image, iterations=2)

    np.testing.assert_array_equal(result, expected)


def test_vpx_dilate_supports_custom_cross_kernel():
    image = _to_uint8(
        [
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
            [0, 0, 1, 0, 0],
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
        ]
    )
    kernel = np.array(
        [
            [0, 1, 0],
            [1, 1, 1],
            [0, 1, 0],
        ],
        dtype=np.uint8,
    )
    expected = _to_uint8(
        [
            [0, 0, 0, 0, 0],
            [0, 0, 1, 0, 0],
            [0, 1, 1, 1, 0],
            [0, 0, 1, 0, 0],
            [0, 0, 0, 0, 0],
        ]
    )

    result = vpx_dilate(image, kernel=kernel)

    np.testing.assert_array_equal(result, expected)


def test_vpx_erode_rejects_even_sized_kernel():
    image = _to_uint8([[1, 1], [1, 1]])
    kernel = np.ones((2, 2), dtype=np.uint8)

    with pytest.raises(ValueError, match="kernel dimensions must be odd"):
        vpx_erode(image, kernel=kernel)


def test_kernel_none_defaults_to_a_3x3_of_ones():
    """El default de ``validate_kernel`` no estaba fijado en ningun lado.

    Se comprueba contra las dos vecindades adyacentes: igual al 3x3 explicito y
    distinto al 5x5. Solo la primera mitad dejaria pasar un default mas grande.
    """
    image = _to_uint8(
        [
            [0, 0, 0, 0, 0, 0, 0],
            [0, 1, 1, 1, 1, 1, 0],
            [0, 1, 1, 1, 1, 1, 0],
            [0, 1, 1, 1, 1, 1, 0],
            [0, 1, 1, 1, 1, 1, 0],
            [0, 1, 1, 1, 1, 1, 0],
            [0, 0, 0, 0, 0, 0, 0],
        ]
    )

    por_defecto = vpx_erode(image)

    np.testing.assert_array_equal(por_defecto, vpx_erode(image, kernel=np.ones((3, 3), dtype=np.uint8)))
    assert not np.array_equal(por_defecto, vpx_erode(image, kernel=np.ones((5, 5), dtype=np.uint8)))


def test_vpx_erode_rejects_non_2d_kernels():
    image = _to_uint8([[1, 1], [1, 1]])
    kernel = np.ones((3, 3, 3), dtype=np.uint8)

    with pytest.raises(ValueError, match="kernel must be a 2D array"):
        vpx_erode(image, kernel=kernel)


def test_vpx_erode_rejects_empty_kernels():
    """Va antes que la paridad: un ``(0, 0)`` tambien tiene lados pares."""
    image = _to_uint8([[1, 1], [1, 1]])
    kernel = np.zeros((0, 0), dtype=np.uint8)

    with pytest.raises(ValueError, match="kernel must not be empty"):
        vpx_erode(image, kernel=kernel)


def test_vpx_erode_rejects_kernels_without_active_elements():
    image = _to_uint8([[1, 1], [1, 1]])
    kernel = np.zeros((3, 3), dtype=np.uint8)

    with pytest.raises(ValueError, match="kernel must contain at least one active element"):
        vpx_erode(image, kernel=kernel)


def test_kernel_values_are_normalized_to_zeros_and_ones():
    """``validate_kernel`` normaliza con ``> 0``: el peso no cuenta, la posicion si.

    Las dos afirmaciones hacen falta. La primera sola pasa aunque la
    normalizacion sea ``>= 0``, porque entonces la cruz pesada y la cruz limpia
    degeneran las dos en el mismo cuadrado y siguen coincidiendo. La segunda es
    la que fija que sea ``> 0``: bajo ``>= 0`` la cruz pesada se vuelve un
    cuadrado y deja de diferenciarse de el.

    La imagen tiene una esquina mordida a proposito. Sobre un bloque solido,
    cruz y cuadrado erosionan identico y el test no distinguiria nada — la misma
    trampa que obliga a usar kernels de 7 en ``test_invariants.py``.
    """
    image = _to_uint8(
        [
            [0, 0, 0, 0, 0, 0, 0],
            [0, 1, 1, 1, 1, 0, 0],
            [0, 1, 1, 1, 1, 1, 0],
            [0, 1, 1, 1, 1, 1, 0],
            [0, 1, 1, 1, 1, 1, 0],
            [0, 1, 1, 1, 1, 1, 0],
            [0, 0, 0, 0, 0, 0, 0],
        ]
    )
    cruz_pesada = np.array([[0, 7, 0], [7, 7, 7], [0, 7, 0]], dtype=np.uint8)
    cruz = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.uint8)
    cuadrado = np.ones((3, 3), dtype=np.uint8)

    pesada = vpx_erode(image, kernel=cruz_pesada)

    np.testing.assert_array_equal(pesada, vpx_erode(image, kernel=cruz))
    assert not np.array_equal(pesada, vpx_erode(image, kernel=cuadrado))


def test_vpx_reconstruct_rejects_marker_and_mask_of_different_shapes():
    marker = _to_uint8([[0, 0, 0], [0, 1, 0], [0, 0, 0]])
    mask = _to_uint8([[1, 1, 1, 1], [1, 1, 1, 1], [1, 1, 1, 1]])

    with pytest.raises(ValueError, match="marker and mask must have the same shape"):
        vpx_reconstruct(marker, mask)


def test_vpx_hitmiss_rejects_kernels_of_different_shapes():
    image = _to_uint8([[1, 1, 1], [1, 1, 1], [1, 1, 1]])
    kernel_hit = np.ones((3, 3), dtype=np.uint8)
    # con un kernel_miss todo ceros salta antes "at least one active element"
    kernel_miss = np.eye(5, dtype=np.uint8)

    with pytest.raises(ValueError, match="kernel_hit and kernel_miss must have the same shape"):
        vpx_hitmiss(image, kernel_hit, kernel_miss)


@pytest.mark.parametrize("size", [0, -3, 3.0, "3"])
def test_kernel_generators_reject_sizes_that_are_not_positive_integers(size):
    """La rama no-par de ``_validate_size``, distinta de ``size must be odd``."""
    with pytest.raises(ValueError, match="size must be a positive integer"):
        kernel_square(size)


def test_vpx_erode_rejects_non_positive_iterations():
    image = _to_uint8([[1, 1], [1, 1]])

    with pytest.raises(ValueError, match="iterations must be a positive integer"):
        vpx_erode(image, iterations=0)


def test_vpx_erode_rejects_non_2d_images():
    image = np.zeros((2, 2, 2), dtype=np.uint8)

    with pytest.raises(ValueError, match="image must be a 2D array"):
        vpx_erode(image)


def test_iterations_accepts_numpy_integers():
    """A count derived from an array is still a count."""
    image = _to_uint8([[1, 1, 1], [1, 1, 1], [1, 1, 1]])
    expected = vpx_erode(image, iterations=2)

    for value in (np.int64(2), np.int32(2), np.uint8(2)):
        np.testing.assert_array_equal(vpx_erode(image, iterations=value), expected)


def test_iterations_rejects_booleans():
    """``bool`` is a subclass of ``int``, but ``iterations=True`` is a mistake."""
    image = _to_uint8([[1, 1], [1, 1]])

    with pytest.raises(ValueError, match="iterations must be a positive integer"):
        vpx_erode(image, iterations=True)


def test_iterations_rejects_non_integers():
    image = _to_uint8([[1, 1], [1, 1]])

    for value in (2.0, "2", None):
        with pytest.raises(ValueError, match="iterations must be a positive integer"):
            vpx_erode(image, iterations=value)


def test_max_iterations_accepts_numpy_integers():
    marker = _to_uint8([[1, 0, 0], [0, 0, 0], [0, 0, 0]])
    mask = _to_uint8([[1, 1, 0], [1, 1, 0], [0, 0, 0]])

    np.testing.assert_array_equal(
        vpx_reconstruct(marker, mask, max_iterations=np.int64(1)),
        vpx_reconstruct(marker, mask, max_iterations=1),
    )


def test_grayscale_operations_accept_nested_lists():
    """Nested lists used to raise AttributeError instead of working."""
    image = [[10, 20, 30], [40, 50, 60], [70, 80, 90]]
    expected = gray_erode(np.array(image))

    np.testing.assert_array_equal(gray_erode(image), expected)
    np.testing.assert_array_equal(gray_dilate(image), gray_dilate(np.array(image)))
    np.testing.assert_array_equal(gray_open(image), gray_open(np.array(image)))
    np.testing.assert_array_equal(gray_close(image), gray_close(np.array(image)))


def test_grayscale_operations_preserve_input_dtype():
    image = np.full((3, 3), 5, dtype=np.float32)

    assert gray_erode(image).dtype == np.float32
    assert gray_dilate(image).dtype == np.float32
