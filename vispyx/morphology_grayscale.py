"""Grayscale morphological operations implemented from scratch."""

import numpy as np

from vispyx.morphology_common import apply_grayscale_operation, validate_grayscale_image


def _subtract(upper, lower):
    """
    Subtract two images of the same dtype, leaving 0 where the result is negative.

    The subtraction runs in the dtype of the images, so floats keep their
    decimals. Unsigned integers cannot wrap around, because the pixels where
    `upper < lower` are never subtracted. NaN is not below anything, so it is
    subtracted and stays NaN.
    """
    return np.subtract(upper, lower, out=np.zeros_like(upper), where=~(upper < lower))


def gray_erode(image, kernel=None, iterations=1):
    """Apply grayscale erosion using the minimum value under the active kernel."""
    return apply_grayscale_operation(
        image,
        kernel,
        iterations,
        reducer=lambda region: np.min(region),
        native_op="erode",
    )


def gray_dilate(image, kernel=None, iterations=1):
    """Apply grayscale dilation using the maximum value under the active kernel."""
    return apply_grayscale_operation(
        image,
        kernel,
        iterations,
        reducer=lambda region: np.max(region),
        native_op="dilate",
    )


def gray_open(image, kernel=None, iterations=1):
    """Apply grayscale opening: erosion followed by dilation."""
    eroded = gray_erode(image, kernel, iterations)
    return gray_dilate(eroded, kernel, iterations)


def gray_close(image, kernel=None, iterations=1):
    """Apply grayscale closing: dilation followed by erosion."""
    dilated = gray_dilate(image, kernel, iterations)
    return gray_erode(dilated, kernel, iterations)


def gray_gradient(image, kernel=None, iterations=1):
    """Compute the grayscale morphological gradient (dilation - erosion)."""
    img = validate_grayscale_image(image)
    dilated = gray_dilate(img, kernel, iterations)
    eroded = gray_erode(img, kernel, iterations)
    return _subtract(dilated, eroded)


def gray_tophat(image, kernel=None, iterations=1):
    """Compute the grayscale white top-hat transform (image - opening)."""
    img = validate_grayscale_image(image)
    opened = gray_open(img, kernel, iterations)
    return _subtract(img, opened)


def gray_blackhat(image, kernel=None, iterations=1):
    """Compute the grayscale black-hat transform (closing - image)."""
    img = validate_grayscale_image(image)
    closed = gray_close(img, kernel, iterations)
    return _subtract(closed, img)
