# LiDAR: archivos LAS

`vispyx.lidar` lee nubes de puntos en formato LAS. Está escrito desde cero: los
bytes se interpretan con `struct`, sin ninguna librería que entienda LAS.

Hoy solo lee **el header y los VLRs** de archivos **LAS 1.2** con formato de punto
0, 1, 2 o 3. Todavía no lee los puntos, no escribe y no abre LAZ.

```python
from vispyx import lidar

header = lidar.read_header("nube.las")
header.point_count     # 1065
header.scales          # (0.01, 0.01, 0.01)
header.mins            # (x, y, z)
```

`import vispyx` no carga este subpaquete: hay que pedirlo.

## `read_header(path)`

Devuelve un `LasHeader` inmutable. No carga los puntos, así que sirve para
inspeccionar archivos enormes, y no falla si los puntos están truncados. Los
valores son los que declara el archivo, sin compararlos con los puntos.

- Las ternas (`scales`, `offsets`, `mins`, `maxs`) van en orden x, y, z
- `vlrs` es una tupla de `Vlr`: `user_id`, `record_id`, `description`, `data`. El
  contenido de `data` se entrega en bytes, sin interpretar
- Los textos terminan en el primer byte nulo. Los bytes originales están en los
  campos `*_raw`
- `extra_header` y `vlr_padding` guardan los bytes que ningún campo describe

## Errores

| Situación | Excepción |
|---|---|
| No existe el archivo | `FileNotFoundError` |
| No empieza con `LASF` | `ValueError`: `not a LAS file: ...` |
| Menos de 227 bytes | `ValueError`: `truncated LAS header: ...` |
| Versión distinta de 1.2 | `ValueError`: `unsupported LAS version ...` |
| Formato de punto distinto de 0-3 | `ValueError`: `unsupported point format ...` |
| Archivo LAZ | `ValueError`: `compressed LAZ files are not supported` |
| `header_size` menor que 227 | `ValueError`: `invalid header size ...` |
| Offset a los puntos dentro del header o fuera del archivo | `ValueError`: `invalid offset to point data ...` |
| Un VLR se pasa del inicio de los puntos | `ValueError`: `VLR n of m runs past ...` |
