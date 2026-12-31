"""De una nube de puntos a una imagen 2D de alturas."""

import numpy as np

from vispyx.morphology_common import validate_grayscale_image

# Para cada estadístico: cómo combinar dos alturas, y un valor inicial que
# cualquier altura reemplaza.
STATISTICS = {
    "max": (np.maximum, -np.inf),
    "min": (np.minimum, np.inf),
}

# 100 millones de celdas son 800 MB. Un solo punto perdido lejos de la nube, o un
# `cell_size` en la unidad equivocada, bastan para pedir mucho más.
MAX_CELLS = 100_000_000

NEIGHBORS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def height_map(cloud, cell_size, statistic="max"):
    """
    Mira la nube desde arriba y guarda una altura por celda.

    El norte queda arriba: la fila 0 es la de mayor `y`, y la columna 0 la de menor
    `x`. Un punto cae en la fila `(y_max - y) // cell_size` y la columna
    `(x - x_min) // cell_size`.

    :param cloud: `LasData`.
    :param cell_size: Lado de cada celda, en la unidad de las coordenadas.
    :param statistic: `"max"` guarda el punto más alto de cada celda (techos,
        copas); `"min"`, el más bajo (lo más cercano al suelo).
    :raises ValueError: si la nube está vacía, si algún parámetro no es válido o si
        el mapa sería demasiado grande.
    :return: Arreglo 2D `float64`. Las celdas sin puntos valen `NaN`.
    """
    _check_cell_size(cell_size)
    if statistic not in STATISTICS:
        raise ValueError(f"statistic must be 'max' or 'min', found {statistic!r}")
    if len(cloud) == 0:
        raise ValueError("cloud must not be empty")
    x, y, z = cloud.x, cloud.y, cloud.z
    if not all(np.isfinite(axis).all() for axis in (x, y, z)):
        raise ValueError("cloud coordinates must be finite")

    # Las dimensiones se comprueban como float: con celdas diminutas, el número de
    # filas o columnas puede no caber en un entero.
    rows = np.floor((y.max() - y) / cell_size)
    cols = np.floor((x - x.min()) / cell_size)
    height, width = rows.max() + 1, cols.max() + 1
    if height * width > MAX_CELLS:
        raise ValueError(
            f"height map would have {height:.0f} x {width:.0f} cells, more than {MAX_CELLS}; "
            "use a larger cell_size"
        )

    combine, start = STATISTICS[statistic]
    image = np.full((int(height), int(width)), start)
    # `.at` combina todos los puntos que comparten celda; una asignación normal
    # se quedaría solo con el último.
    combine.at(image, (rows.astype(np.intp), cols.astype(np.intp)), z)
    image[image == start] = np.nan
    return image


def fill_gaps(image):
    """
    Rellena las celdas vacías a partir de sus vecinas.

    Avanza por capas: en cada pasada, toda celda vacía que toque alguna con valor
    recibe el promedio de esas vecinas (hasta ocho). Los valores que ya estaban no
    cambian. Lo rellenado es una estimación, no una medida.

    :param image: Arreglo 2D con `NaN` en las celdas vacías.
    :raises ValueError: si no es una imagen 2D numérica, o si está toda vacía.
    :return: Arreglo 2D `float64` nuevo, sin `NaN`.
    """
    image = validate_grayscale_image(image).astype(np.float64)
    if np.isnan(image).all():
        raise ValueError("image has no values to fill from")
    # Un marco de NaN evita tratar aparte los bordes: nunca aporta valores.
    padded = np.pad(image, 1, mode="constant", constant_values=np.nan)
    rows, cols = (index + 1 for index in np.nonzero(np.isnan(image)))
    while rows.size:
        around = np.stack([padded[rows + down, cols + right] for down, right in NEIGHBORS])
        known = ~np.isnan(around)
        count = known.sum(axis=0)
        reached = count > 0
        total = np.where(known, around, 0.0).sum(axis=0)
        padded[rows[reached], cols[reached]] = total[reached] / count[reached]
        rows, cols = rows[~reached], cols[~reached]
    return padded[1:-1, 1:-1].copy()


def _check_cell_size(cell_size):
    is_number = isinstance(cell_size, (int, float, np.integer, np.floating))
    if not is_number or isinstance(cell_size, bool) or not 0 < cell_size < np.inf:
        raise ValueError(f"cell_size must be a positive number, found {cell_size!r}")
