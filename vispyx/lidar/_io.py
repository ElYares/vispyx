"""Lo único de `vispyx.lidar` que toca el disco."""

from vispyx.lidar._header import HEADER_SIZE, check_fixed_header, offset_to_points, parse_header


def read_header(path):
    """
    Lee el header y los VLRs de un archivo LAS 1.2, sin cargar los puntos.

    Como los puntos no se leen, un archivo con los puntos truncados no falla aquí.

    :param path: Ruta del archivo `.las`.
    :raises FileNotFoundError: si no hay ningún archivo en `path`.
    :raises ValueError: si el archivo no es un LAS 1.2 válido con formato de
        punto 0, 1, 2 o 3.
    :return: `LasHeader`.
    """
    with open(path, "rb") as file:
        data = file.read(HEADER_SIZE)
        check_fixed_header(data)
        # Se lee solo hasta donde empiezan los puntos. Si el offset es menor que
        # el propio header, `parse_header` lo rechaza.
        remaining = max(0, offset_to_points(data) - HEADER_SIZE)
        data += file.read(remaining)
    return parse_header(data)
