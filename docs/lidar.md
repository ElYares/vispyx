# LiDAR: archivos LAS

`vispyx.lidar` lee y escribe nubes de puntos en formato LAS. Está escrito desde cero: los
bytes se interpretan con `struct`, sin ninguna librería que entienda LAS.

Hoy trabaja con archivos **LAS 1.2** con formato de punto 0, 1, 2 o 3. Todavía no
abre LAZ, y una nube siempre parte de un archivo leído: no se crea desde cero.

```python
from vispyx import lidar

nube = lidar.read("nube.las")
len(nube)              # 1065
nube.x, nube.y, nube.z # coordenadas reales, float64
nube.intensity         # uint16
nube.header.scales     # (0.01, 0.01, 0.01)

suelo = nube[nube.classification == 2]
lidar.write("suelo.las", suelo)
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

## `read(path)`

Devuelve un `LasData` con todos los puntos en memoria. `len()` da cuántos son, y
cada campo es un arreglo:

| Campo | dtype | Formatos |
|---|---|---|
| `x`, `y`, `z` | `float64` | todos; `entero * escala + offset` |
| `X`, `Y`, `Z` | `int32` | todos; el entero crudo del archivo |
| `intensity`, `point_source_id` | `uint16` | todos |
| `scan_angle_rank` | `int8` | todos |
| `user_data` | `uint8` | todos |
| `return_number`, `number_of_returns` | `uint8`, 0 a 7 | todos |
| `classification` | `uint8`, 0 a 31 | todos; 2 es suelo |
| `scan_direction_flag`, `edge_of_flight_line` | `bool` | todos |
| `synthetic`, `key_point`, `withheld` | `bool` | todos |
| `return_byte`, `classification_byte` | `uint8` | todos; los bytes originales, sin separar |
| `gps_time` | `float64` | 1 y 3 |
| `red`, `green`, `blue` | `uint16` | 2 y 3 |
| `extra_bytes` | `uint8`, `(puntos, bytes)` | todos; 0 columnas si no hay |

- Los arreglos son **de solo lectura**. `x`, `y` y `z` se calculan cada vez que se
  piden, y escribir sobre ese resultado se perdería sin aviso. Usar `.copy()`
- **`classification_byte` no es la clase**: trae también tres banderas. La clase
  sola es `classification`

### Filtrar y modificar

```python
suelo = nube[nube.classification == 2]   # nube nueva

nube.z = nube.z - 2.5                    # baja todo 2.5 m

clases = nube.classification.copy()
clases[nube.z > 500] = 1
nube.classification = clases
```

Una nube se filtra con un slice, una máscara o un arreglo de posiciones.

Se pueden asignar `x`, `y`, `z` y los ocho campos de bits, desde `return_number`
hasta `withheld`: un valor por punto, o uno solo para todos. Un valor que no cabe
lanza `ValueError` y no cambia nada: no se recorta. Los demás campos del mismo
byte se conservan. Cada asignación copia la nube en memoria.

Las coordenadas se guardan como enteros, así que se redondean al paso de la
escala: con escala 0.01, el error es de medio centésimo como máximo.

`nube.header` no cambia al filtrar ni al asignar: sigue siendo el del archivo leído.

## `write(path, nube)`

Guarda la nube, y reemplaza el archivo si ya existe.

- El número de puntos, los puntos por retorno, los mínimos y los máximos se
  recalculan. Lo demás sale como se leyó: VLRs, bytes extra, relleno, fecha,
  software y los bytes tras el último punto
- Si se guarda sin cambios, el resultado es idéntico byte a byte, siempre que el
  header original coincidiera con sus puntos. Si no coincidía, sale corregido
- `points_by_return` solo cuenta los retornos 1 a 5. Sin puntos, los mínimos y los
  máximos quedan en 0
- Si la escritura falla, el archivo que hubiera en `path` queda intacto

## Errores

Los de `read_header` valen también para `read`. El resto, desde
«Registro más corto», son de `read`, de la nube que devuelve y de `write`.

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
| Registro más corto que su formato | `ValueError`: `invalid point record length ...` |
| Faltan puntos en el archivo | `ValueError`: `truncated point data: ...` |
| Se pide un campo que el formato no tiene | `ValueError`: `point format 0 has no gps_time` |
| Se asigna un valor que no cabe en el campo | `ValueError`: `classification must be between 0 and 31, ...` |
| Se asigna algo que no son enteros | `ValueError`: `classification must be integers, ...` |
| Se asigna otra cantidad de valores | `ValueError`: `classification needs a single value or shape ...` |
| Coordenada `NaN` o infinita | `ValueError`: `x must be finite` |
| Coordenada que no cabe en 32 bits con esa escala | `ValueError`: `x value ... does not fit ...` |
| Se asigna una coordenada con escala 0 | `ValueError`: `x cannot be stored: its scale is 0` |
| Se indexa la nube con otra cosa | `ValueError`: `a cloud is indexed with ...` |
| La máscara mide otra cosa, o la posición no existe | `IndexError` |
| No se puede escribir en la carpeta | `OSError` |
