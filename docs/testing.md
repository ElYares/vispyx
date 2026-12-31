# Testing

Estado real de la suite, qué contrato fija y dónde están los huecos.

## Correr los tests

```bash
pip install -e .[dev]
pytest -q
```

Estado verificado en 0.7.0: **720 pasan y 66 se saltan, ~18 s** sin el backend
nativo, y **1405 tests, ~27 s** con él instalado (se suman los 622 de paridad,
los de LAZ en Rust y los del CLI que miden `--backend`). Otros dos se saltan siempre
salvo con `VISPYX_LAZ_TILE`: leen el tile real de [lidar.md](./lidar.md). La suite pasa entera en los dos modos:
`VISPYX_BACKEND=python pytest -q` y `VISPYX_BACKEND=rust pytest -q`; ver
[native_backend.md](./native_backend.md). El CI corre las tres combinaciones
en cada push: sin nativo, y con nativo en los dos motores. (Python 3.13.13, numpy
2.5.2, OpenCV 5.0, scikit-image 0.26, matplotlib 3.11, pytest 9.1,
scipy 1.18).

Hay un `conftest.py` vacío en la raíz: existe solo para poner el directorio del
repo en `sys.path`, y así permitir que `test_reference_scipy.py` importe
`morph_scipy`, que vive fuera del paquete instalable.

Si `pytest` falla con `ModuleNotFoundError`, casi siempre es el entorno y no el
código: `test_cli.py` y `test_preprocessing.py` importan `cv2` a nivel de
módulo, y `vispyx/__init__.py` arrastra `skimage` vía `segmentation.py`. Sin
esas dependencias **ningún** archivo de test llega siquiera a colectarse.

## Reparto

| Archivo | Tests | Qué fija |
|---|---|---|
| `test_invariants.py` | 193 | las leyes de la morfología como propiedad general |
| `test_cli_main.py` | 93 | el parser: flags, patrones, guardado y códigos de salida, incluidas `--backend`, `--time` y `--compare`, que un error de dominio salga con código 2 sin traceback, y que el CLI corra sin display |
| `test_edge_cases.py` | 35 | entradas degeneradas y los caminos que nadie recorría |
| `test_segmentation.py` | 8 | `segment_otsu`: el umbral, el puente y su validación |
| `test_morphology.py` | 55 | el núcleo algorítmico, binario y grayscale |
| `test_reference_scipy.py` | 29 | diferencial contra la implementación de referencia en SciPy |
| `test_utils.py` | 10 | el lector de imágenes y `show_image` |
| `test_public_api.py` | 8 | cableado de la superficie pública y versión |
| `test_kernels.py` | 6 | forma exacta de los cuatro generadores |
| `test_cli.py` | 3 | las tres `run_*` que no encajan en el molde, con I/O real |
| `test_preprocessing.py` | 25 | qué hace `apply_clahe`, sus parámetros y su validación, incluida la grilla |
| `lidar/test_header.py` | 31 | el header LAS 1.2 y sus VLRs contra bytes armados por `lidar/las_builder.py`, que no importa nada de `vispyx`; archivos corruptos y truncados; que los puntos no se carguen |
| `lidar/test_points.py` | 28 | los puntos LAS, formatos 0 a 3: valor y dtype de cada campo, coordenadas reales, bytes extra, puntos truncados y arreglos de solo lectura |
| `lidar/test_bits.py` | 60 | los ocho campos de bits, con los 256 valores de cada byte: leerlos, asignarlos sin tocar los vecinos, y rechazar lo que no cabe |
| `lidar/test_write.py` | 43 | guardar nubes LAS: ida y vuelta byte a byte, coordenadas nuevas, filtrado, y que un fallo a la mitad deje intacto el destino |
| `lidar/test_raster.py` | 26 | el mapa de alturas y el relleno de huecos, con valores hechos a mano, y que `gray_open` separe un edificio del suelo |
| `lidar/test_laz.py` | 132 | leer LAZ con los dos motores: igual que su gemelo LAS, 800 puntos reales del USGS, datos dañados con el mismo resultado en Python y Rust, compresiones no soportadas y truncados en cada byte. `lidar/laz_builder.py` comprime los archivos y no importa nada de `vispyx` |
| `test_backend_parity.py` | 622 | paridad exacta entre los dos motores: binario, grayscale, Zhang-Suen y van Herk, los ocho dtypes enteros, y que el GIL se suelte; se salta si el nativo no está instalado, salvo con `VISPYX_BACKEND=rust`, donde falla |

## Qué se verifica de verdad

La estrategia principal es **valor exacto sobre matrices chicas hechas a mano**,
comparadas con `assert_array_equal` contra un resultado escrito a mano. A eso se
suman dos capas que no dependen de casos elegidos: comparación contra una
implementación de referencia, desde `test_reference_scipy.py`, y property-based
testing sobre imágenes aleatorias con semilla fija, desde `test_invariants.py`.

El grueso del conteo vive ahí: 193 de los 330 tests son invariantes, porque cada
propiedad se multiplica por cuatro formas de kernel y cuatro semillas. Son
también el grueso del tiempo — la suite pasó de ~1.4 s a ~2.8 s — y el precio se
paga en imágenes de 20×20, porque los bucles no están vectorizados y el costo
crece con el área: un `vpx_open` con kernel 7×7 tarda 4 ms en 20×20 y 37 ms en
64×64.

Lo que sí queda amarrado:

- **Composición operacional**: que `open = erode → dilate`, `close = dilate →
  erode`, `gradient = dilate − erode`, `tophat = image − opening`,
  `blackhat = closing − image`, `boundary = image − erosion` producen los
  números correctos en casos concretos, en ambos dominios.
- **Efecto del kernel**: dilatar con cruz da un rombo y con cuadrado da un
  cuadrado; confirma que `active_mask` restringe la vecindad de verdad.
- **Iteraciones**: `iterations=2` equivale a aplicar la operación dos veces.
- **Reconstrucción**: un marcador de un píxel recupera la región conexa completa
  bajo la máscara, y un marcador fuera de la máscara es rechazado.
- **Convergencia vs. parcialidad**: `vpx_skeletonize` reduce un bloque 3×3 a un
  píxel; `vpx_thin` se verifica con desigualdades (`0 < n <= n_original`),
  no con igualdad.
- **Los mensajes de error**, con `pytest.raises(ValueError, match="...")` sobre
  el texto literal. Esto convierte los mensajes en contrato público.
- **Los tipos que `iterations` acepta y rechaza**: enteros de NumPy sí,
  `bool` no, `float` y `str` no.

## Convenciones que la suite impone

- Las `vpx_*` viven en **0/255**, nunca 0/1: el helper `_to_uint8` de
  `test_morphology.py` multiplica por 255 antes de cada llamada.
- Las `gray_*` operan sobre los valores nativos (10, 20, …, 90) y no normalizan.
- Toda entrada inválida produce `ValueError`, nunca `TypeError` ni `assert`.
- `vispyx.morphology` debe seguir funcionando como import path: los tests del
  núcleo importan desde la fachada, no desde `morphology_binary`.
- `vispyx.__version__ == "0.7.0"` está clavado en un test: **subir la versión
  rompe la suite si no se actualiza también ahí**.

## Lo que cubre `test_cli_main.py`

`main()` son 222 líneas de parseo y despacho, y hasta la `0.3.0` no tenían un
solo test. Ahora sí: los **21 métodos** corren de punta a punta escribiendo a
disco, más las flags (`--output`, `--kernel`/`--kernel-size`, `--kernel-shape`,
`--iterations`, `--clip`/`--grid`), la creación de directorios, el mensaje
`"Imagen procesada. No se guardó."`, los códigos de salida `2` de `argparse`, y
que los errores de lectura sean los mismos que ve quien usa la API.

**Por qué la parametrización sobre los 21 métodos vale más de lo que parece**:
si alguien agrega un método a la lista `methods` y olvida su rama de despacho,
ese test falla. Es la razón por la que la rama
`else: raise ValueError("Método no reconocido")` **se conserva** pese a ser
inalcanzable desde `argparse`: no es código muerto, es la red para ese error de
programación, y la parametrización la ejercita.

Fuera de alcance a propósito: abrir la ventana de `--show`, que necesita
display. Lo que sí se prueba es que el CLI **sin** `--show` corra en un proceso
sin `DISPLAY` ni `WAYLAND_DISPLAY`, y que `--show` sin display salga con código 2.

**El tamaño del kernel decide qué puede probar un test de forma.** Las cuatro
formas coinciden entre sí para radios chicos: en `3` la cruz, el diamante y el
disco son la misma matriz; en `5` lo son el diamante y el disco; recién en `7`
las cuatro difieren. Un test de `--kernel-shape` escrito con `3` no distingue
nada, y uno escrito con `5` deja pasar que las ramas `diamond` y `disk` estén
cambiadas. Verificado mutando: con la suite entera en `5`, esa permutación pasa
sin una sola falla.

## Huecos de cobertura

Reales, verificados leyendo la suite completa.

### Módulos sin ningún test

Ninguno. `segmentation.py` fue el último en salir de esta lista, y su caso vale
como advertencia sobre el número de cobertura: **marcaba 100% de líneas mientras
`segment_otsu` aceptaba una imagen RGB y devolvía un resultado sin sentido**. Sus
líneas se ejecutaban porque el test de punta a punta del CLI corre `otsu`, pero
nada afirmaba qué producía. La cobertura mide ejecución, no verificación.

### Cobertura de líneas

Medida con `coverage`: **100%**, sin líneas sin ejecutar.

Llegar ahí resolvió una duplicación que la propia medición había delatado:
`cli.py` tenía **su propia copia** de `show_image`, y la cobertura la mostraba
con **cero ejecuciones** mientras la de `utils.py` sí estaba cubierta. Ahora hay
una sola, y `figsize` — lo único que la copia aportaba — es un parámetro.

`--show` sigue sin poder ejercitarse de verdad: necesita display. Lo que sí se fija es que **despache a esa
única implementación**, con un test que reemplaza `show_image` y comprueba los
argumentos, más otro que afirma que `cli.show_image is utils.show_image` para
que la copia no vuelva.

**El número 100% no significa que todo esté verificado.** Este mismo repo lo
demostró: `segmentation.py` marcaba 100% mientras `segment_otsu` aceptaba una
imagen RGB y devolvía un resultado sin sentido. La cobertura dice qué se
ejecuta, no qué se afirma.

Las dos ramas defensivas que `argparse` hace inalcanzables —
`Patron no reconocido` y `Método no reconocido` — sí están cubiertas, llamando a
la API interna directamente. La segunda se alcanza inyectando un método en
`METHODS`, que es exactamente el escenario del que protege.

### `preprocessing.py`

Los dos tests originales miraban shape y tipo sobre ruido **sin semilla fija**.
Está medido lo poco que eso amarraba: con ellos, `apply_clahe` devolviendo la
entrada **sin tocar** pasa, e ignorar `clip_limit` o `tile_grid_size` también.

Ahora se afirma lo que CLAHE existe para hacer — **expandir el contraste
local** — sobre una imagen construida, no sorteada: una mitad con rango completo
y otra casi plana. La mitad plana pasa de un rango de 15 niveles a más de 150.
Sobre un gradiente uniforme el efecto sería chico y el test no distinguiría
gran cosa, que es por qué la imagen tiene dos mitades.

También quedan fijados los dos parámetros y el alias histórico
`title_grid_size` — un typo que `preprocessing.py:14` conserva por
compatibilidad y que nada amarraba: borrarlo no rompía ningún test.

La validación también quedó cubierta, incluido el caso que es fácil pasarse de
largo: **CLAHE acepta `uint16`, no solo `uint8`**. OpenCV implementa `CV_8UC1` y
`CV_16UC1`, y está verificado contra la versión instalada que `int16`, `int32`,
`float32` y `float64` fallan dentro de `clahe.cpp`. Hay un test de `uint16`
precisamente para que restringir la validación a `uint8` falle en vez de pasar.

### Ramas de validación

Todas las de `validate_kernel` están ejercidas, incluidas las dos que no lanzan:
el default `kernel=None` (un 3×3 de unos) y la normalización con `> 0`. También
`marker and mask must have the same shape`, `kernel_hit and kernel_miss must
have the same shape` y la rama no-par de `_validate_size`
(`size must be a positive integer`).

**Dos de esos tests necesitan más de una afirmación para morder**, y la razón es
la misma en los dos casos: la mutación que deberían atrapar hace degenerar el
caso en otro que sigue coincidiendo.

- el default se compara contra el 3×3 explícito **y** contra el 5×5. Solo la
  primera mitad dejaría pasar un default más grande
- la normalización compara la cruz pesada contra la cruz limpia **y** contra el
  cuadrado. Bajo `>= 0` la cruz pesada se vuelve un cuadrado, y las dos cruces
  degeneran en lo mismo: la primera afirmación seguiría pasando

La imagen de ese segundo test tiene una esquina mordida a propósito. **Sobre un
bloque sólido, cruz y cuadrado erosionan idéntico** — la misma trampa que obliga
a usar kernels de 7 en `test_invariants.py`.

### Casos límite

Cubiertos en `test_edge_cases.py`. **Escribirlos encontró el peor bug de la
suite hasta ahora**, y por eso la sección merece detalle.

Una imagen vacía se comportaba de **cuatro maneras distintas**:

| Función | Antes |
|---|---|
| las 17 `vpx_*`/`gray_*` con reflejo | `ValueError`, pero con el mensaje interno de numpy: `can't extend empty axis 0…` |
| `vpx_skeletonize`, `vpx_thin` | **no fallaban**: devolvían `(0,0)`, porque Zhang-Suen usa padding de ceros y numpy sí lo acepta sobre un eje vacío |
| `segment_otsu` | `IndexError` desde skimage |
| `apply_clahe` | **devolvía `None`** con `(0,0)`, y **se colgaba** con `(0,5)` o `(5,0)` |

El cuelgue no es un valor malo, es el proceso trabado. Y el `None` es justo lo
que `0.3.0` erradicó de `read_grayscale`. `validate_kernel` ya rechazaba kernels
vacíos; las imágenes no tenían el chequeo equivalente.

**Si se quita esa validación, los tests de `apply_clahe` con `(0,5)` no fallan:
cuelgan.** Mutar esta línea exige correr la suite con timeout — está avisado en
el docstring de `TestImagenVacia`.

Lo demás de la sección resultó sano y quedó fijado: imágenes de un píxel y de
una sola fila, kernels más grandes que la imagen, kernels no cuadrados,
`max_iterations` explícito e `iterations > 2` con conteos exactos.

**Los kernels no cuadrados necesitan una cruz, no un bloque.** Sobre un bloque
sólido `3×5` y `5×3` lo borran entero y dan lo mismo; sobre una cruz uno deja un
segmento horizontal y el otro uno vertical, transpuestos.

### Propiedades matemáticas

`test_invariants.py` verifica las garantías clásicas como **propiedad general**
sobre imágenes aleatorias con semilla fija, en los dos dominios de valores:

- idempotencia: `open(open(x)) == open(x)`, `close(close(x)) == close(x)`
- dualidad por complemento: `erode(x, k) == ¬dilate(¬x, k)`, y lo mismo un nivel
  más arriba con `open` contra `close`
- orden: `erode(x) ⊆ open(x) ⊆ x ⊆ close(x) ⊆ dilate(x)`
- monotonía: `x ⊆ y` implica `erode(x) ⊆ erode(y)`, e igual para las otras tres

Cada uno corre una vez por forma de kernel. Tres decisiones de diseño valen la
pena:

- **El tamaño de kernel es 7, nunca 3 ni 5.** Las cuatro formas se solapan en
  radios chicos: en 3, cruz, diamante y disco son la misma matriz, y en 5 lo
  siguen siendo diamante y disco. Recién en 7 las cuatro difieren (pesan 49, 13,
  25 y 29 píxeles). `test_the_four_kernel_shapes_are_distinct_at_this_size`
  guarda esa premisa, para que bajar la constante falle en vez de degradar en
  silencio cuatro ramas a dos.
- **Las imágenes no van enmarcadas en fondo**, a diferencia del diferencial.
  Estas propiedades se comparan contra `vispyx` mismo, y el reflejo las preserva
  también en el borde. Afirmar sobre el array completo es más simple y más
  estricto.
- **Alcance medido frente al padding.** Cambiar el reflejo por ceros rompe 96 de
  estos tests: el relleno con ceros no es una extensión de la imagen y las leyes
  dejan de valer en la orilla. Cambiarlo por `edge` no rompe **ninguno**: la
  replicación preserva todas estas propiedades igual que el reflejo. Es decir,
  restringen la *clase* de padding, no la elección dentro de ella. Esa elección
  es la de la Decisión 001 y la sigue cubriendo `test_reference_scipy`.

**Lo que no pueden atrapar, por construcción**: las propiedades valen para
*cualquier* elemento estructurante, así que permutar las ramas `diamond` y
`disk` las pasa enteras. La corrección de cada forma es trabajo de
`test_kernels.py`.

### Lo que el diferencial contra SciPy ya cubre

`test_reference_scipy.py` compara `vpx_erode`, `vpx_dilate`, `vpx_open`,
`vpx_close` y `vpx_gradient` contra `morph_scipy.MorphologicalProcessor`, que
implementa las mismas operaciones sobre `scipy.ndimage` con idéntica semántica
de kernel e iteraciones. Cubre kernels 3×3 y 5×5, de una a tres iteraciones, y
densidades de 0.2 a 0.8.

**Por qué vale**: una mutación que debilita la erosión — cambiar
`np.sum(region) == active_count` por `>= active_count - 1` — deja pasar los 49
tests originales **sin una sola falla** y rompe 11 de los nuevos. Era exactamente
el hueco: los tests de valor exacto verifican casos elegidos a mano, y una
implementación sutilmente incorrecta puede acertar en todos ellos.

Dos cosas que el diferencial no puede hacer directamente, y cómo están
resueltas:

- **El borde diverge a propósito.** `vispyx` rellena por reflejo y
  `scipy.ndimage` trata el exterior como fondo. Las comparaciones corren sobre
  imágenes rodeadas de un marco de fondo de ancho
  `(kernel_size // 2) * iterations * 2`, suficiente para que la operación nunca
  alcance el borde. La divergencia en sí está cubierta aparte, en
  `test_border_handling_differs_on_purpose`.
- **El `gradient` de `morph_scipy.py` re-binariza** los resultados de
  `dilate`/`erode` antes de restar, mientras que `vpx_gradient` resta en `int16`
  sobre 0/255. La comparación se hace sobre máscaras normalizadas a 0/1.

`scipy` está declarado en el extra `dev`, y el archivo empieza con
`pytest.importorskip("scipy")`: sin scipy, esos 29 tests se saltan en vez de
romper la suite.

Sigue sin haber comparación contra `cv2.morphologyEx` ni contra
`skimage.morphology`. Las operaciones sin oráculo son las que `morph_scipy.py`
no implementa: `tophat`, `blackhat`, `boundary`, `hitmiss`, `reconstruct`,
`skeletonize`, `thin` y todo el bloque `gray_*`.

## Prioridad sugerida

Si hay que elegir dónde poner el siguiente test, en este orden:

1. `segment_otsu` y `read_grayscale` con imágenes reales, no solo sintéticas
2. `apply_clahe` con `uint16` de punta a punta desde el CLI: la API lo acepta,
   pero `read_grayscale` siempre devuelve `uint8`, así que ese camino no se
   ejercita fuera de un test directo

Hecho: el diferencial contra `morph_scipy.py`, la cobertura de `utils.py`, la de
`main()`, los invariantes de `test_invariants.py`, el guardado fallido del CLI,
las ramas de validación, `apply_clahe` y su validación de entrada,
`vpx_hitmiss` por `--pattern`, `segment_otsu` con su validación, y los casos
límite.

## Ver también

- [architecture.md](./architecture.md)
- [../CONTRIBUTING.md](../CONTRIBUTING.md)
