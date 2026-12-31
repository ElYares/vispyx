# LiDAR: archivos LAS y LAZ

`vispyx.lidar` lee y escribe nubes de puntos en formato LAS, y lee LAZ. Está escrito
desde cero: los bytes se interpretan con `struct`, sin ninguna librería que entienda
LAS ni LAZ.

Hoy trabaja con archivos **LAS 1.2** con formato de punto 0, 1, 2 o 3, y con
**LAZ** de formato 0 o 1. Una nube siempre parte de un archivo leído: no se crea
desde cero.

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

## Archivos LAZ

Un LAZ es un LAS comprimido, y se abre igual. Decide el contenido, no la extensión.

```python
nube = lidar.read("tile.laz")
lidar.write("tile.las", nube)   # siempre guarda sin comprimir
```

- Se lee LAS 1.2 con formato de punto 0 o 1, comprimido por bloques de tamaño
  fijo (POINT10 v2 y GPSTIME11 v2). No se lee color, bytes extra, LAS 1.4 ni
  bloques de tamaño variable, y no se escribe LAZ
- El header devuelto es el que tendría el mismo archivo en LAS: sin la marca de
  compresión ni el VLR de laszip, y con `offset_to_points` corregido. Por eso
  `write` da un LAS normal
- De un LAZ no se conserva lo que siga al último punto: ahí está la tabla de bloques

**Conviene tener `vispyx-native` 0.2.0 o posterior.** Un tile de 13.8 millones de
puntos (48 MB) se lee en 7 s. Solo con Python son unos 1.1 s por cada 50 000
puntos: cerca de cinco minutos para ese mismo tile. El resultado es idéntico.

### Cómo está hecho

| Módulo | Qué hace |
|---|---|
| `_laz.py` | el VLR de laszip, la tabla de bloques y el recorrido de los bloques |
| `_laz_coder.py` | el decodificador aritmético, sus modelos adaptativos y los enteros |
| `_laz_items.py` | un bloque, punto por punto: coordenadas y atributos, y tiempo GPS |
| `native/src/laz.rs` | lo mismo que los dos anteriores, en Rust |

Cada bloque empieza de cero, con su primer punto sin comprimir. El tamaño que dice
la tabla tiene que coincidir con los bytes que consume el decodificador: así se
detecta casi cualquier archivo dañado. LAZ no guarda una suma de verificación, de
modo que un byte alterado que conserve ese total no se puede notar.

### Validarlo con un archivo real

Los archivos que arman los tests comparten nuestra lectura del formato: si fuera
equivocada, fallarían igual los dos lados. Por eso `test/lidar/data/` trae los
primeros 800 puntos de un tile público del USGS, y hay dos tests que leen el tile
entero (48 MB, no se versiona):

```bash
curl -o tile.laz https://rockyweb.usgs.gov/vdelivery/Datasets/Staged/Elevation/LPC/Projects/South_Platte_River_Flood_LiDAR/CO_SoPlatteRiver_Lot5_2013/LAZ/USGS_LPC_South_Platte_River_Flood_LiDAR_13SED502398.laz
VISPYX_LAZ_TILE=$PWD/tile.laz pytest test/lidar/test_laz.py -k real_tile
```

## De puntos a imagen

```python
from vispyx import gray_open, kernel_square, lidar

nube = lidar.read("nube.las")
alturas = lidar.fill_gaps(lidar.height_map(nube, cell_size=1.0))

suelo = gray_open(alturas, kernel_square(21))
sobre_el_suelo = alturas - suelo      # edificios y árboles; igual que gray_tophat
```

El kernel tiene que ser más ancho que el edificio más ancho, medido en celdas. En
terreno inclinado, un kernel grande también recorta el suelo.

Las operaciones `gray_*` conservan los decimales, pero con `float64` corren en
Python y no en Rust, así que un mapa grande tarda.

### `height_map(nube, cell_size, statistic="max")`

Devuelve un arreglo 2D `float64` con una altura por celda; las celdas sin puntos
valen `NaN`. `cell_size` va en la unidad de las coordenadas. `"max"` guarda el
punto más alto de cada celda y `"min"` el más bajo.

El norte queda arriba. Un punto cae en la fila `(y_max - y) // cell_size` y la
columna `(x - x_min) // cell_size`, con los límites de esa misma nube.

### `fill_gaps(imagen)`

Rellena cada `NaN` con el promedio de sus vecinas, por capas desde los bordes del
hueco. Hace falta antes de la morfología, porque un solo `NaN` contagia a todo su
vecindario. Lo rellenado es una estimación: si el mapa tiene muchos huecos,
conviene un `cell_size` mayor.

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
| LAZ con una compresión no soportada | `ValueError`: `unsupported LAZ items ...`, `compressor`, `coder` o `its chunks have a variable size` |
| LAZ sin el VLR de laszip, o con uno que no cuadra | `ValueError`: `invalid LAZ ...` |
| `header_size` menor que 227 | `ValueError`: `invalid header size ...` |
| Offset a los puntos dentro del header o fuera del archivo | `ValueError`: `invalid offset to point data ...` |
| Un VLR se pasa del inicio de los puntos | `ValueError`: `VLR n of m runs past ...` |
| Registro más corto que su formato | `ValueError`: `invalid point record length ...` |
| Faltan puntos en el archivo | `ValueError`: `truncated point data: ...` |
| LAZ truncado o dañado | `ValueError`: `truncated LAZ data: ...`, `corrupt LAZ data: ...` o `truncated or corrupt LAZ data: ...`, con el bloque que falla |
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
| `cell_size` no es un número positivo | `ValueError`: `cell_size must be a positive number, ...` |
| `statistic` distinto de `"max"` y `"min"` | `ValueError`: `statistic must be 'max' or 'min', ...` |
| Nube sin puntos, o con coordenadas no finitas | `ValueError`: `cloud must not be empty` / `cloud coordinates must be finite` |
| El mapa tendría más de 100 millones de celdas | `ValueError`: `height map would have ...` |
| `fill_gaps` recibe una imagen toda vacía | `ValueError`: `image has no values to fill from` |
