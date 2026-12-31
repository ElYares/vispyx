# Backend nativo en Rust

Estado: **spike**. Cubre los dos motores de ventana deslizante, binario y
grayscale, y el adelgazamiento de Zhang-Suen. Distribución aparte, opcional, en
`native/`.

## Qué problema resuelve

Los bucles de Python no se vectorizan a propósito: la legibilidad del algoritmo
vale más que la velocidad, y esa decisión no se toca. Pero el costo crece con el
área y se vuelve prohibitivo antes de lo que uno quisiera.

```text
caso                    tamaño     python       rust   speedup
--------------------------------------------------------------
vpx_erode   3x3  x1   256x256     0.3821s    0.0008s      469x
vpx_open    3x3  x2   256x256     1.2005s    0.0023s      516x
gray_erode  3x3  x1   256x256     0.2008s    0.0008s      242x
gray_erode  7x7  x1   256x256     0.2259s    0.0015s      147x
gray_erode 15x15 x1   256x256     0.2317s    0.0016s      146x
gray_open   3x3  x1   256x256     0.4465s    0.0017s      261x
vpx_skeletonize       256x256    11.2146s    0.0151s      744x
vpx_skeletonize       512x512    87.8276s    0.1135s      774x
```

Reproducible con `python native/bench.py`.

### Kernels grandes: van Herk / Gil-Werman

En Python el costo es **por píxel**: lo que domina es el overhead de numpy por
ventana —`region[active_mask]`, `np.min`—, no las celdas. Medido, un
`gray_erode` sobre 128×128 tarda lo mismo con kernel 3×3 (0.0564 s) que con
15×15 (0.0549 s), aunque el segundo tenga 25 veces más celdas.

El `sweep` de Rust invierte eso: su costo es proporcional a las celdas activas,
y por eso el primer port daba 242x en 3×3 pero solo 8x en 15×15.

Para los kernels **rectangulares sólidos** (todo unos, que es lo que da
`kernel_square` y el default) el nativo usa van Herk / Gil-Werman: la erosión por
un rectángulo es separable, primero el mínimo por filas y después por columnas,
y cada pasada 1D cuesta tres comparaciones por píxel sin importar el ancho.
Medido sobre 256×256: 3×3 tarda 1.1 ms, 15×15 tarda 1.6 ms y 31×31, 2.2 ms. El
15×15 pasó de 29.5 ms a 1.6 ms.

Dos umbrales deciden cuándo se usa, porque para kernels chicos el `sweep` gana:

| Motor | van Herk desde | Por qué |
|---|---|---|
| grises | 25 celdas (5×5) | el `sweep` cuesta por celda; en 5×5 ya pierde, 2.70 ms contra 1.65 ms |
| binario | 49 celdas (7×7) | el `sweep` binario corta en el primer 0 (erosión) o el primer 1 (dilatación). Sobre ruido gana siempre, hasta en 31×31 (1.3 ms contra 2.0 ms). Sobre una máscara realista pierde feo: un disco dilatado con 31×31 tarda **145 ms** por `sweep` y 2.2 ms por van Herk. Desde 7×7 van Herk gana en el disco, y su costo no depende de la imagen |

Un kernel con cualquier cero —cruz, diamante, disco, los kernels con hueco—
sigue por el `sweep`: no es separable en dos pasadas 1D.

**Con un kernel sólido, el reflejo y la repetición de borde dan lo mismo.** Las
filas reflejadas en el borde (1…p) ya están dentro de la ventana, así que como
conjunto muestrean exactamente lo mismo que repetir la fila 0, y el mínimo y el
máximo coinciden. Verificado sobre 3 000 casos aleatorios, incluidos kernels más
grandes que la imagen: cero ventanas distintas. Por eso cambiar el reflejo por
`clamp` dentro de van Herk **no rompe ningún test, ni puede**: es una mutación
equivalente, no un hueco de cobertura.

Un `vpx_open` con dos iteraciones sobre 512×512 pasa de unos 5 segundos a unos
10 milisegundos. Ese es el punto: no es una optimización marginal, es la
diferencia entre poder usar el paquete sobre una imagen real y no poder.

## Qué **no** es

No es un reemplazo del núcleo. Los bucles de Python siguen ahí, sin tocar, y
siguen siendo la implementación de referencia. Rust recorre el mismo algoritmo y
produce el mismo resultado bit a bit; si el nativo no está instalado, todo
funciona igual, solo más lento.

Tampoco contradice la regla de `CONTRIBUTING.md` — *"do not introduce external
packages to perform the morphological operations themselves"*. El algoritmo está
escrito desde cero, igual que antes. Lo único que cambió es el lenguaje en el
que corre la ruta rápida.

## Cómo se instala

```bash
pip install maturin
cd native && maturin develop --release
```

Requiere `cargo` y `rustc`. Vive en una distribución aparte (`vispyx-native`)
por exactamente ese motivo: **`pip install vispyx` nunca debe necesitar un
compilador**. El extra declarado en `pyproject.toml` es `vispyx[fast]`. Funciona
en cuanto `vispyx-native` esté publicado en PyPI; el CI ya construye los wheels,
ver [Releases](#releases).

## CI

`.github/workflows/ci.yml` corre en cada push y cada PR:

| Job | Qué verifica |
|---|---|
| `test-python` | la suite **sin** el nativo, en Python 3.9 y 3.13. Antes comprueba que `vispyx_native` no sea importable, para que el job no pruebe sin querer lo mismo que el siguiente |
| `test-native` | `cargo fmt --check`, `cargo clippy -D warnings`, y la suite dos veces con el nativo instalado: `VISPYX_BACKEND=rust` y `VISPYX_BACKEND=python` |
| `wheels` | wheels de `vispyx-native` para Linux x86_64 (manylinux), macOS universal2 y Windows x86_64, Python 3.9 a 3.13. Cada uno se instala con `--no-index` y se importa desde fuera del repo: si necesitara compilador, fallaría ahí |
| `sdist` | la distribución de fuentes |
| `publish` | solo con un tag `native-v*`, ver abajo |

Con `VISPYX_BACKEND=rust`, `test_backend_parity.py` **no puede saltarse**:
importa `vispyx_native` directo en vez de usar `importorskip`, y si falta la
colección falla. Sin eso, un nativo que no se instaló bien dejaría la suite en
verde sin haber tocado Rust. Verificado con la receta de
[simular la ausencia del nativo](#simular-la-ausencia-del-nativo): en `auto` el
archivo se salta, en `rust` da error.

## Releases

1. Subir `version` en `native/Cargo.toml` y `native/pyproject.toml`.
2. Commit, y un tag con la misma versión: `git tag native-v0.2.0`.
3. `git push origin native-v0.2.0`.

El job `publish` espera a que pasen los otros cuatro, verifica que el tag
coincida con la versión del crate y sube wheels y sdist con **trusted
publishing** (OIDC): no hay tokens en el repo ni en los secrets.

**Requisito de una sola vez**, fuera del repo: en pypi.org, registrar este
workflow como *trusted publisher* del proyecto `vispyx-native` (repositorio
`ElYares/vispyx`, workflow `ci.yml`, environment `pypi`), y crear el
environment `pypi` en GitHub. Hasta entonces el job `publish` falla al
autenticarse, y es lo esperado.

## Cómo se elige

`vispyx` detecta el nativo al importar. `VISPYX_BACKEND` manda sobre eso:

| Valor | Comportamiento |
|---|---|
| `auto` (default) | nativo si está instalado, Python si no |
| `python` | fuerza los bucles de Python |
| `rust` | exige el nativo; `ImportError` al importar `vispyx` si falta |

```bash
VISPYX_BACKEND=python pytest -q
VISPYX_BACKEND=rust   pytest -q
```

Un valor desconocido lanza `ValueError`, igual que cualquier otra validación del
paquete. La resolución es perezosa a propósito: si fuera al importar, un valor
mal escrito rompería `import vispyx`, mucho antes y mucho más lejos del lugar
donde el usuario puede hacer algo al respecto.

### Desde el CLI

`vispyx --version` es lo único que responde "¿qué motor tengo?" sin correr nada:

```bash
$ vispyx --version
vispyx 0.7.0 (backend: rust, vispyx-native 0.2.0)
```

`--backend {auto,python,rust}` elige el motor para esa invocación y tiene
prioridad sobre la variable de entorno. `--time` reporta cuánto tardó y con qué
motor. `--compare` corre los dos, mide y verifica que coincidan:

```bash
$ vispyx vpx_open mask.png --kernel-size 7 --kernel-shape disk --compare -o out.png
backend         tiempo    relativo
python        11.9268s        1.0x
rust           0.0491s      242.7x
resultados identicos: si
```

Vale más que cronometrar dos invocaciones desde la shell: el arranque del
intérprete —cerca de un segundo entre numpy, OpenCV, scikit-image y
matplotlib— queda fuera de la medición. En imágenes chicas ese segundo tapa por
completo la diferencia entre los motores.

Detalle de las tres: `--backend rust` sin el paquete instalado **falla** en vez
de caer a Python en silencio. Pedir un motor y recibir otro invalida cualquier
medición, que es justo para lo que existen estas flags.

Los detalles están en [cli_reference.md](./cli_reference.md).

## Qué cubre hoy

| Operación | Motor |
|---|---|
| `vpx_erode`, `vpx_dilate` | Rust |
| `gray_erode`, `gray_dilate` | Rust, dtypes enteros |
| `vpx_open`, `vpx_close`, `vpx_gradient`, `vpx_tophat`, `vpx_blackhat`, `vpx_boundary`, `vpx_hitmiss`, `vpx_reconstruct` | Rust por composición |
| `gray_open`, `gray_close`, `gray_gradient`, `gray_tophat`, `gray_blackhat` | Rust por composición |
| `gray_*` con dtype flotante | Python, a propósito |
| `vpx_skeletonize`, `vpx_thin` | Rust, motor propio |

Fuera de la morfología, `laz_chunk` descomprime los bloques de los archivos LAZ
(`native/src/laz.rs`, desde la 0.2.0): 0.025 s por bloque de 50 000 puntos contra
1.1 s en Python. Con un nativo anterior, `vispyx.lidar` usa Python. Ver
[lidar.md](./lidar.md).

**Las 19 operaciones**, con cinco funciones nativas. Las trece compuestas
no necesitaron una sola línea: ya estaban escritas como composición explícita de
erosión y dilatación, y heredaron la aceleración completa. Es el dividendo de
que ni `morphology_binary.py` ni `morphology_grayscale.py` repitieran el motor.

### Hilos: el nativo suelta el GIL

Las funciones nativas que calculan sueltan el GIL durante el cálculo (`py.detach`). Solo
lo retienen para copiar la entrada fuera de NumPy y para construir el arreglo de
salida. Varias imágenes procesadas en hilos corren de verdad en paralelo:

```text
hilos (rust)          imagenes      serie      hilos   speedup
--------------------------------------------------------------
vpx_erode 3x3 x10       4x1024    0.1406s    0.0489s      2.9x
```

Sin soltarlo, la misma medición da **1.1x**: los hilos se turnan el GIL y
corren uno detrás de otro. Reproducible con `python native/bench.py`, que
termina con esta tabla.

No hay paralelismo **dentro** de una operación: una sola imagen sigue usando
un solo núcleo. Para un dataset basta un `ThreadPoolExecutor`; no hace falta
multiprocessing ni copiar imágenes entre procesos.

### Por qué los flotantes se quedan en Python

`Ord` en Rust es un orden total, y los flotantes no lo tienen. Reproducir bit a
bit la propagación de `NaN` de `np.min` no vale el riesgo en un spike, así que
el despacho mira `dtype.kind` y manda `float32`/`float64` al bucle de Python sin
avisar: mismo resultado, solo más lento. Los ocho dtypes enteros —`uint8`,
`int8`, `uint16`, `int16`, `uint32`, `int32`, `uint64`, `int64`— sí van al
nativo. `int64` importa más de lo que parece: es el dtype por defecto de
`np.array([[1, 2]])` en Linux.

## Dónde se engancha

Dos lugares simétricos en `morphology_common.py`, `apply_binary_operation` y
`apply_grayscale_operation`. El binario:

```python
if native_op is not None:
    backend = _backend.native()
    if backend is not None:
        return backend.binary_op(img, kernel, int(iterations), native_op) * 255
```

Va **después** de las tres validaciones y antes del bucle. Eso fija la frontera:

- el nativo recibe la imagen ya binarizada a `{0, 1}` y el kernel ya normalizado;
- el nativo **no valida y no lanza `ValueError`**. Todos los mensajes de error
  siguen viniendo de Python, donde son contrato público que los tests casan
  literalmente;
- el `* 255` se hace en Python, así que la convención de dominio de valores vive
  en un solo lado.

El grayscale es igual, más el filtro de dtype:

```python
if native_op is not None and img.dtype.kind in _NATIVE_GRAYSCALE_KINDS:
    backend = _backend.native()
    if backend is not None:
        resultado = backend.grayscale_op(img, kernel, int(iterations), native_op)
        return resultado.astype(source.dtype, copy=False)
```

Las cuatro operaciones elementales pasan `native_op="erode"` / `"dilate"`. Una
operación sin `native_op` cae al bucle de Python sin ninguna rama extra.

### Zhang-Suen, el tercer enganche

`vpx_skeletonize` no pasa por ninguno de los dos motores de ventana: padding de
**ceros**, dos subpasadas y borrado diferido. Tiene su propio despacho en
`morphology_binary.py`, también después de las validaciones:

```python
backend = _backend.native()
if backend is not None and "zhang_suen" in backend.supported_ops():
    limit = None if max_iterations is None else int(max_iterations)
    return backend.zhang_suen(img, limit) * 255
```

Dos diferencias con los otros enganches, las dos a propósito:

- **pregunta antes de llamar.** Un `vispyx-native` compilado antes de este
  cambio no trae `zhang_suen`; en vez de romper, cae al bucle de Python;
- **el bucle de convergencia vive en Rust.** Cruzar la frontera por iteración
  costaría una copia del arreglo cada vez, y Zhang-Suen puede iterar cientos de
  veces sobre objetos gruesos.

En Rust, el buffer lleva un anillo de ceros de un píxel que nunca se escribe:
ese anillo *es* el padding, y los ocho vecinos se leen sin chequear límites.
Una iteración son las dos subpasadas, y el corte por `max_iterations` se evalúa
después del de convergencia, igual que en Python. `vpx_thin` es
`vpx_skeletonize` con `max_iterations`, así que hereda todo.

## Los tres detalles que rompen un port así

1. **Padding por reflejo.** `np.pad(mode="reflect")` espeja *sin repetir el
   borde*: `[1, 2, 3]` con pad 1 es `[2, 1, 2, 3, 2]`. No es `edge` ni
   `symmetric`. En Rust es `index.rem_euclid(2 * (n - 1))` seguido de un pliegue,
   y el `rem_euclid` primero importa: con un kernel 7×7 sobre un eje de 2
   píxeles, el reflejo se pliega varias veces.
2. **El padding se recalcula en cada iteración**, dentro del bucle, igual que en
   Python. Colapsar `iterations` en una ventana más grande da otro resultado en
   los bordes.
3. **Ejes de longitud 1.** `n == 1` no tiene período; se devuelve el índice 0.

## Qué garantiza la paridad

`test/test_backend_parity.py` — 622 tests que corren la misma entrada por los
dos backends y exigen igualdad exacta de valores y de dtype. Más 13 en
`test_cli_main.py` para las tres flags nuevas, incluida la rama de divergencia,
que se alcanza reemplazando el despacho.

El bloque grayscale agrega lo suyo: los ocho dtypes enteros con verificación de
que el dtype se conserva, y dos tests sobre el camino que **no** se toma —
que un flotante nunca llegue al nativo (se comprueba rompiéndolo: si lo tocara,
explotaría) y que `NaN` siga propagándose por el bucle de Python.

van Herk suma 106: cada kernel rectangular está elegido para cruzar el umbral
de su motor, con lados distintos (`9x3` y `3x9`, `1x49` y `49x1`) para que un eje
traspuesto no pase, más kernels más grandes que la imagen, franjas en cada borde
y las compuestas. Como las dos rutas dan el mismo resultado, un test de paridad
no puede saber cuál corrió. Lo que prueba que van Herk se ejercita son las
mutaciones que mueren **dentro** de van Herk:

| Mutación | Fallos (de 106) |
|---|---|
| bloques del prefijo desplazados en uno | 106 |
| el último bloque, incompleto, mal cerrado (dos variantes) | 101 |
| pasada por filas con el alto del kernel en vez del ancho | 61 |
| combinar sufijo con sufijo en vez de sufijo con prefijo | 44 |
| reflejo por `clamp`, en filas o en columnas | 0 — equivalente, ver arriba |

Seis más fijan el GIL: cinco miden cuánto avanza el hilo principal mientras
una llamada nativa corre en otro hilo —una por función, y dos más para la rama
de van Herk—, y uno exige que 8
imágenes en hilos den lo mismo que en serie. El primer intento de los tres
**sobrevivió a quitar `py.detach`**: construía la imagen dentro de la operación,
y el hilo principal avanzaba durante ese trabajo de Python. Arreglado eso,
quedaba una cola de ~80 000 vueltas: al volver del nativo, Python le cede el GIL
al hilo principal un intervalo completo (5 ms) antes de que el trabajador avise
que terminó. Con `sys.setswitchinterval(1e-5)` la cola desaparece: sin soltar el
GIL son menos de 4 000 vueltas, soltándolo más de 900 000, y el umbral está en
100 000.

Zhang-Suen suma 47: ruido en tres densidades, figuras gruesas cortadas en
varios `max_iterations` —para comparar el estado a mitad de camino y no solo el
final—, bandas pegadas a cada borde, imágenes diminutas, una vista no contigua
y un build viejo sin `zhang_suen`, que tiene que caer a Python sin llamarlo.

Es el complemento de `test_reference_scipy.py`, no una copia: aquel rodea cada
imagen con un marco de fondo para que la operación nunca alcance el borde,
porque scipy trata el exterior distinto. Este hace lo contrario a propósito.
El borde es donde el port se rompe, así que hay foreground pegado al margen, un
píxel solo en la esquina, kernels más grandes que la imagen, ejes de longitud 1,
imágenes saturadas y vacías, y una vista no contigua.

Se salta solo (`importorskip`) si el nativo no está instalado, e incluye un test
que verifica que el backend bajo prueba **es** el nativo: una suite verde que
nunca ejercitó Rust no prueba nada.

### Verificado por mutación, no por optimismo

La primera versión de este archivo se creía más fuerte de lo que era. Al
reemplazar a propósito el reflejo por `clamp` (repetición de borde) en el Rust y
recompilar, **ninguno de los 438 tests preexistentes falló**, y de los 131 de
paridad cayeron solo 15 — todos del mismo kernel.

El motivo es geométrico y vale la pena recordarlo: **un kernel sólido no
distingue el reflejo de la repetición de borde**. En la columna 0, el reflejo
muestrea `{img[1], img[0], img[1]}` y la repetición `{img[0], img[0], img[1]}`;
como conjunto son idénticos, y `min`/`max` no ven diferencia. Cruz, diamante y
disco tampoco sirven: son simétricos y contienen el centro.

Lo único que discrimina es un soporte que **excluya el centro** y sea
asimétrico. Por eso la lista de kernels incluye `[[1,0,1]]`, `[[1,0,0]]`,
`[[1],[0],[0]]` y un 3×3 con solo la esquina noroeste activa. Con esos cuatro
agregados, la misma mutación cae en 69 tests en vez de 15.

Es la misma trampa que documenta `CLAUDE.md` para los kernels de radio chico,
en otra forma: un test que parece cubrir el borde puede no estar mirándolo.

El motor grayscale se escribió ya sabiendo esto, y aun así dos de sus tests
sobrevivieron a la misma mutación aplicada solo a `sweep_gray`: uno usaba
`kernel_diamond(7)` suelto y el otro `kernel_cross(7)`, ambos simétricos. Se
parametrizaron sobre la lista completa, y la mutación pasó de 58 a 75 fallos.
La receta para repetirlo está en la sección siguiente.

La suite completa corre limpia con los dos: 556 tests en ambos modos.

Zhang-Suen se verificó igual, con siete mutaciones sobre el Rust. Todas mueren
en los tests de Zhang-Suen:

| Mutación | Fallos (de 47) |
|---|---|
| anillo de padding en unos en vez de ceros | 38 |
| borrar en el acto en vez de diferido | 36 |
| intercambiar las condiciones de las dos subpasadas | 27 |
| contar transiciones sin cerrar el ciclo p9 → p2 | 39 |
| cortar por `max_iterations` una pasada tarde | 10 |
| una sola subpasada por iteración | 27 |
| aceptar 7 vecinos activos en vez de 6 | 17 |

### Cómo repetir la prueba de mutación

```bash
cp native/src/lib.rs /tmp/lib.rs.bak
# editar reflect(): reemplazar el cuerpo por `index.clamp(0, len - 1) as usize`
cd native && maturin develop --release && cd ..
pytest -q          # ~69 fallos, todos en test_backend_parity.py
cp /tmp/lib.rs.bak native/src/lib.rs
cd native && maturin develop --release && cd ..
```

Otras que vale la pena: sacar el `.rem_euclid` (rompe kernels más grandes que la
imagen), quitar el `if len == 1` (rompe ejes de longitud 1), invertir
`Op::Erode`/`Op::Dilate`, arrancar el acumulador de `sweep_gray` desde el centro
en vez del primer offset activo (221 fallos), o mover el padding fuera del bucle
de iteraciones.

Si una mutación **no** hace fallar nada, eso no significa que el Rust esté bien:
significa que ese comportamiento no está cubierto. Vale más una mutación que
sobrevive que diez que mueren.

### Simular la ausencia del nativo

```bash
mkdir -p /tmp/sin-nativo
printf 'raise ModuleNotFoundError("No module named %s", name="vispyx_native")\n' \
  "'vispyx_native'" > /tmp/sin-nativo/vispyx_native.py
PYTHONPATH=/tmp/sin-nativo pytest -q     # 433 pasan, 6 se saltan
```

Tiene que ser `ModuleNotFoundError` y no un `ImportError` genérico: desde pytest
8.2, `importorskip` solo trata el primero como dependencia ausente y deja
propagar el segundo, porque un `ImportError` desde el cuerpo de un módulo indica
un problema real. Con el genérico, la suite falla en la colección y parece un
bug del paquete.

## Siguientes pasos

En orden de rendimiento por esfuerzo:

1. **Publicar el primer release** de `vispyx-native`. El CI ya construye y sabe
   publicar (ver [Releases](#releases)); falta registrar el trusted publisher
   en pypi.org y empujar el primer tag.
2. **Flotantes en el motor grayscale**, si aparece la necesidad. Requiere
   decidir y fijar por test la semántica de `NaN`.

`vpx_reconstruct` **ya no está en la lista**: medido, el bucle geodésico está
dominado por la dilatación, que es nativa. Con el backend puesto tarda 0.0766 s
sobre 256×256 contra 28.16 s en Python puro, un 368x que salió gratis. Portar el
bucle daría casi nada.
