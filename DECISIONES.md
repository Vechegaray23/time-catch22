# DECISIONES DE DISEÑO Y VERIFICACIÓN (`tcatch`)

## 1. Metadatos del proyecto

Datos definitivos entregados por el autor:

- Nombre en PyPI y de importación: `tcatch` (`pyproject.toml`, `src/tcatch/`). Verificado libre el 2026-12-09: `https://pypi.org/pypi/tcatch/json` y `https://test.pypi.org/pypi/tcatch/json` responden 404 (también el índice `simple/` de ambos).
- Autor: Vicente Echegaray <vicente.ignacio.e@icloud.com> (`pyproject.toml`, `LICENSE`, `README.md`).
- Usuario de GitHub: `vechegaray23`.
- Repositorio: `vechegaray23/time-catch22` (`https://github.com/vechegaray23/time-catch22`), rama `main`.
- Publicación: Trusted Publishing con el workflow `publicar.yml` y los environments `pypi` y `testpypi` (`PUBLICAR.md`).

---

## 2. Arquitectura por capas

```text
+-----------------------------------------------------------------------+
|  API pública Python: src/tcatch/__init__.py + src/tcatch/_api.py      |
|  - calcular_features(...) y calcular_features_plano(...)              |
|  - Conversión de tipos (listas, NumPy, bool, float16/32, pandas,      |
|    datetime64/timedelta64/Timestamp/DatetimeIndex -> int64)           |
|  - Módulo solo lectura para FEATURES, FEATURES_GRILLA y constantes    |
|  - Orquestación de threading.Thread + evento de cancelación (Ctrl+C)  |
+-----------------------------------+-----------------------------------+
                                    | PEP 3118 Py_buffer (sin headers NumPy)
                                    v
+-----------------------------------------------------------------------+
|  Puente CPython C-API: src/tcatch/c/_tcatch_modulo.c                  |
|  - Extracción zero-copy de buffers contiguos float64 / int64          |
|  - Estimador de costo O(1) y ordenamiento descendente de series       |
|  - Cola dinámica protegida con PyThread_type_lock (chunks 1 o 64)     |
|  - Liberación completa del GIL (Py_BEGIN_ALLOW_THREADS)               |
+-----------------------------------+-----------------------------------+
                                    | tc_workspace por hilo (sin globales)
                                    v
+-----------------------------------------------------------------------+
|  Núcleo puro C11 portable: src/tcatch/c/                              |
|  - tcatch_constantes.h : única fuente de versión y 14 constantes      |
|  - tcatch_util.c       : suma por pares, introselect 3-way, merge sort|
|                          estable, cuantiles Hazen, Fenwick, QR, IFFT  |
|  - tcatch_preproc.c    : fechas int64, filtrado, fusión, z-score, J/N |
|  - tcatch_sacf.c       : S-ACF en bloques con dos punteros, ventanas  |
|  - tcatch_fluct.c      : DFA y RSrange en O(N) por escala y codo      |
|  - tcatch_lombscargle.c: exacto + rápido Press-Rybicki (Astropy BSD)  |
|  - tcatch_features.c   : los 22 features + despachador unificado      |
+-----------------------------------------------------------------------+
```

---

## 3. Decisiones técnicas clave

### 3.1 Sistema de compilación y puente C (`setuptools` + PEP 3118 vs Meson/Cython)
- **Decisión**: Usar `setuptools` (`pyproject.toml` PEP 621/639 + `setup.py`) y una extensión directa en **CPython C-API** con protocolo de buffers PEP 3118 (`PyObject_GetBuffer`) en lugar de Meson + Cython.
- **Justificación**:
  1. Evita enlazar contra la ABI de C de NumPy (`numpy/arrayobject.h`), garantizando compatibilidad binaria directa entre **NumPy 1.x y NumPy 2.x** sin recompilar.
  2. Reduce las dependencias de compilación a un único paquete (`setuptools>=77.0` y `packaging>=24.2`), permitiendo compilar el `sdist` en cualquier entorno estándar (y sin conexión local cuando `meson-python` no está instalado).
  3. En `setup.py` se añade un respaldo defensivo únicamente si el entorno local carece de `packaging.licenses` (como Python 3.12 local, donde `setuptools 81.0.0` coexistía con `packaging 23.2`), recurriendo a `pip._vendor.packaging` solo en ese caso de fallo de importación; en builds aislados (`pip`/`build`/`cibuildwheel`) se instala `packaging>=24.2` directamente.
  4. **Versión en un único lugar**: `setup.py` extrae `TCATCH_VERSION` directamente desde `src/tcatch/c/tcatch_constantes.h`, que también es la única fuente de todas las constantes en tiempo de compilación (`_tcatch.obtener_constantes()`).

### 3.2 Aritmética IEEE 754 estricta y suma por pares idéntica a NumPy
- **Banderas del compilador**: `-fno-fast-math` y `-ffp-contract=off` en GCC/Clang, y `/fp:precise` en MSVC.
- **MSVC sin contracción a FMA**: `setup.py` pasa `/fp:precise` y nunca `/fp:contract`. Según la documentación de Microsoft (`/fp`), desde Visual Studio 2022 `/fp:precise` no genera contracciones salvo que se agregue `/fp:contract`; en versiones anteriores sí podía generarlas. Por eso `tcatch_interno.h` declara además `#pragma fp_contract(off)` con MSVC (no clang-cl), lo que cubre cualquier versión. Verificable solo en el CI de Windows: este entorno es macOS.
- **Advertencias como errores solo en CI y desarrollo**: la compilación por defecto (la del sdist) usa `-O3 -std=c11 -Wall -Wextra` sin `-Wpedantic` ni `-Werror` (MSVC: `/W4` sin `/WX`), para que un compilador más nuevo con advertencias nuevas no rompa la instalación. `TCATCH_ESTRICTO=1` agrega `-Wpedantic -Werror` (o `/WX`); lo activan los jobs de `ci.yml` (pruebas y sanitizers). Los jobs de `publicar.yml` (sdist y wheels) usan las banderas por defecto, como las usaría quien instala.
- **Headers de CPython como externos en MSVC**: `setup.py` agrega `/external:W0` y marca con `/external:I` los directorios de headers de CPython (los que `build_ext` pasa con `/I`, más `include` y `platinclude` de `sysconfig`). Con `/W4 /WX`, el header `cpython/pytime.h` de Python 3.10 generaba la advertencia C4115 y la compilación estricta fallaba aunque el código propio no tuviera advertencias. El código de `tcatch` sigue con `/W4` (y `/WX` con `TCATCH_ESTRICTO=1`); no se desactivó ninguna advertencia. `/external:W0` funciona sin `/experimental:external` desde Visual Studio 2019 16.10. Verificable solo en el CI de Windows.
- **Por qué `-ffp-contract=off` fue indispensable**: En ARM64, Clang contrae por defecto `first_edge + (double)b * step` en una instrucción `fmadd` (FMA), alterando bordes de `np.histogram` en 0.5 ULP respecto de `np.linspace` y provocando cambios de bin modal en series enteras simétricas.
- **Suma por pares de 8 vías (`tc_suma_pares`)**: La suma secuencial acumulaba errores distintos a NumPy `y.mean()` y `y.std(ddof=1)`, afectando tanto a series casi constantes como a bordes exactos de histogramas con enteros. Replicar la estructura exacta de NumPy (`n <= 128` con 8 acumuladores en bloque `limit = n - (n % 8)`, reducción balanceada `((r0+r1)+(r2+r3))+((r4+r5)+(r6+r7))`, cola secuencial y división recursiva `mid = (n/2) - ((n/2)%8)`) llevó la equivalencia de **21 a los 22 features al 100,000 %**.

### 3.3 Paralelismo, reparto dinámico y estimación de costo
- **Hilos**: Se emplean hilos `threading.Thread` de Python que llaman a `_tcatch.trabajar_lote(capsula)` liberando el GIL (`Py_BEGIN_ALLOW_THREADS`) durante todo el cómputo en C y sincronizándose mediante `PyThread_type_lock` (`pythread.h`, portable en Linux, macOS y Windows). Cuando `n_jobs=1` no se crean hilos adicionales.
- **Estimador de costo `O(1)` (`tc_estimar_costo_serie`)**: Toma a lo sumo 65 muestras equidistantes de `x` para estimar el rango y `dt_med`, estimando `J_est`. Si hay features de grilla y `J_est / N <= 1.2 * JN_MAXIMO`, estima `N * (1 + J_est)`; en caso contrario estima `N * (1 + log2(N + 1))`. Las series se ordenan de mayor a menor costo antes de iniciar la cola.
- **Granularidad adaptativa**: Las series costosas (`costo >= 50.000`) se toman de 1 en 1; las series cortas se toman en bloques de 64 para minimizar contención del cerrojo en lotes de millones de series.
- **Cancelación `Ctrl+C`**: Con múltiples hilos, el hilo principal espera en `evento_fin.wait(0.05)`, captura `KeyboardInterrupt`, activa `ctx->cancelado = 1` y espera con `join()` a que todos los trabajadores salgan de sus bucles internos (la bandera se verifica cada 16 lags en S-ACF, cada escala en fluctuaciones y cada 256 frecuencias en Lomb-Scargle). Con `n_jobs=1`, el bucle C consulta `PyErr_CheckSignals()` periódicamente adquiriendo brevemente el GIL.

### 3.4 Memoria acotada y algoritmos sin matrices `lags x puntos`
- Ningún módulo asigna matrices `lags x puntos` ni `umbrales x puntos`:
  - **S-ACF** (`tcatch_sacf.c`): barrido lineal con puntero creciente (`O(N)` por lag, memoria `O(1)` adicional) evaluado en prefijos crecientes (`64, 128, 256...`).
  - **Ventanas causales** (`tc_residuos_ventana`) y **pares por lag** (`tc_pares_lag`): dos punteros avanzando sobre `x` ordenado en `O(N)`.
  - **`DN_OutlierInclude`**: ordenamiento de índices + barrido descendente con un árbol de Fenwick (`O(N log N)` en tiempo, `O(N)` en memoria).
  - **`PD_PeriodicityWang`**: proyección ortogonal directa por QR de Householder con pivoteo de columnas (`O(N)` en tiempo, `5*N` doubles de espacio) estable incluso cuando la matriz es de rango deficiente (`N <= 5` o nudos colapsados).
  - **`SC_FluctAnal`**: agrupación contigua en `O(N)` por escala recorriendo únicamente ventanas no vacías; ambas ramas de `FLUCT_PERFIL_PONDERADO` implementadas y verificadas por recompilación.
  - **Lomb-Scargle** (`tcatch_lombscargle.c`): adaptación bajo licencia BSD-3-Clause de Astropy 7.2.0 (`_standard_lomb_scargle` para el método exacto cuando `N * nfft <= LS_MAX_EXACTO`, y Press-Rybicki con extirpolación de Lagrange + IFFT radix-2 `tc_ifft_pow2` para el método rápido, reparando Nyquist y cualquier bin no finito o negativo con el exacto).
- **Compactación híbrida (`tc_ws_compactar`)**: Cada hilo reutiliza sus buffers entre series, pero tras procesar una serie con `N > 65.536` o `J > 65.536` libera los buffers que superen `65.536` elementos para evitar retener picos gigantes en lotes dispares.

### 3.5 Compatibilidad free-threaded (`3.13t` / `3.14t` / `3.15t`)
- Aunque Python 3.13 y 3.14 están instalados localmente en Homebrew, ambos tienen `Py_GIL_DISABLED = 0`. Siguiendo estrictamente la regla del encargo (*"Declara el módulo compatible solo si lo verificaste"*), **no** se declara `Py_MOD_GIL_NOT_USED` y `cibuildwheel` omite las variantes free-threaded (`skip = "cp31?t-*"`) hasta poder verificarlo en un intérprete free-threaded real. Desde `cibuildwheel` 3.1 la variante `cp314t` se construye por defecto (en 4.x también `cp315t`), así que esa exclusión es necesaria. Por decisión del autor, `3.14t` sigue excluido en esta ronda.

### 3.6 Versiones de Python y oráculo de pruebas
Decisión del autor (2026-12-09):
- **Python 3.10 se mantiene** (`requires-python = ">=3.10"`, wheels `cp310`). El oráculo (`tests/referencia/tcatch.py`) usa `astropy 7.2.0`, que exige Python >= 3.11, así que el extra `test` lo instala solo con `python_version >= "3.11"`. No se usa `astropy 6.x` en 3.10: el oráculo se valida siempre con la misma versión de `astropy`.
- Las pruebas que comparan contra el oráculo llevan `@requiere_oraculo` (`tests/utilidades_test.py`) y se saltan con un motivo explícito cuando `astropy` no está instalado. Las pruebas que mezclaban verificaciones del núcleo C con comparaciones contra el oráculo se dividieron: la parte que solo usa C (valores esperados fijos, centinelas, motivos, excepciones) corre siempre. Si `astropy` está instalado, un error al importar la referencia no se oculta.
- En consecuencia, **la equivalencia del núcleo C con el oráculo se verifica en Python 3.11 a 3.15; en 3.10 corren las demás pruebas**, también en las pruebas de los wheels `cp310` de `cibuildwheel`.
- **Python 3.15**: NumPy publica wheels `cp315` desde la versión 2.5.2 (agosto de 2026); `numpy 2.2.6` y `numpy 2.3.5` no los tienen. Se agregaron `cp315-*` a `cibuildwheel` (v4.3.5 incluye CPython 3.15.0 final) y Python 3.15 a la matriz de `ci.yml`. El extra `test` usa `numpy 2.5.5` en 3.15. `astropy 7.2.0` publica wheels `abi3` (`cp311-abi3`), que se instalan en 3.15, así que en 3.15 el oráculo sí corre con la misma versión de `astropy`.
- Versiones de `numpy` del extra `test`: `2.2.6` en 3.10 a 3.13, `2.3.5` en 3.14 y `2.5.5` en 3.15.
- **NumPy 1.x y pandas 2.x** (decisión del autor, 2026-12-09): `pyproject.toml` declara `numpy>=1.21`, que incluye NumPy 1.x, y el extra `test` (`pandas>=2.0`) resuelve a pandas 3.x desde Python 3.11. Por eso `ci.yml` tiene dos entradas que instalan versiones fijas en lugar del extra: Python 3.12 con `numpy 1.26.4` y `pandas 2.2.3`, y Python 3.11 con `numpy 2.2.6` y `pandas 2.3.3`, ambas con `astropy 7.2.0`. `astropy 7.2.0` exige `numpy>=1.24` y funciona con `numpy 1.26.4`, así que el oráculo corre en los dos entornos. La extensión C no usa la API C de NumPy (lee los arreglos con el protocolo de buffer, PEP 3118), así que no hay incompatibilidad binaria entre NumPy 1.x y 2.x. **El mínimo declarado no se cambió**: con `numpy 1.26.4` todo pasa. Las versiones 1.21 a 1.25 no se probaron (ver sección 9).
- **`musllinux` `aarch64`**: `astropy 7.2.0` no publica wheel para `musllinux_1_2_aarch64`, a diferencia de `numpy` y `pandas`, que sí lo publican para todas las versiones del extra `test`. Para no compilar `astropy` desde el código fuente al probar esos wheels, un override de `cibuildwheel` (`select = "*-musllinux_aarch64"`) deja `test-extras` vacío e instala con `test-requires` las mismas dependencias del extra, sin `astropy`. Ahí las pruebas contra el oráculo se saltan solas (`@requiere_oraculo`) y el resto corre igual. Con `cibuildwheel 4.3.5` el override se aplica solo a los 6 identificadores `cp310` a `cp315` `musllinux_aarch64`; los otros 18 de Linux siguen con el extra `test`. Hay que mantener la lista de `test-requires` en sincronía con el extra `test`.
- **Windows `ARM64`** (2026-12-09): los wheels `win_arm64` se construyen y se prueban de forma nativa en el runner `windows-11-arm`; `AMD64` sigue en `windows-latest`. Antes se compilaban de forma cruzada en `windows-latest` y no se probaban. En `win_arm64` no hay wheels de `numpy 2.2.6` (los primeros del extra son de `numpy 2.3.5`, para 3.11 a 3.14), ni de `pyerfa`, del que depende `astropy 7.2.0`. Un override de `cibuildwheel` (`select = "*-win_arm64"`) deja `test-extras` vacío e instala `pytest`, `numpy 2.3.5` (3.11 a 3.14) o `2.5.5` (3.15) y `pandas>=2.0`, sin `astropy`: las pruebas contra el oráculo se saltan, como en `musllinux` `aarch64`. Para Python 3.10 no existe ningún wheel `win_arm64` de `numpy` ni de `pandas`, así que `cp310-win_arm64` se construye pero no se prueba (`test-skip`). Si se prefiere no publicar un wheel sin probar, la alternativa es excluirlo con `skip`.

---

## 4. Códigos de error internos (`reporte["errores"]`)

| `tipo` | `mensaje` | Cuándo ocurre |
| --- | --- | --- |
| `ERR_MEMORIA` | `fallo de asignación de memoria en C` | `malloc`/`realloc` devuelve `NULL` o el tamaño requerido desborda `int64_t`. La serie/feature afectado queda en `NaN` sin abortar el lote ni fugar memoria. |
| `ERR_CONVERSION_ENTERO` | `valor no finito o fuera de rango al convertir a entero` | En `CO_Embed2_Dist_tau_d_expfit_meandiff_T` (p.ej. `n_bins = ceil(...)` sobre `NaN`/`inf`), `DN_OutlierInclude` o `SB_TransitionMatrix` cuando un conteo de bins o umbrales es no finito o excede `INT64_MAX`. |
| `ERR_RANGO_INVALIDO` | `rango temporal o grilla numérica inválida tras normalizar` | Grilla inválida dentro de un feature de grilla (p. ej. `J` de la serie de residuos en `FC_LocalSimple_mean1_tauresrat_T`, o `Nf <= 0` en Lomb-Scargle). Ya **no** se emite en el preprocesamiento: una grilla degenerada tras normalizar ahora es el motivo `grilla temporal degenerada tras normalizar` en `reporte["series"]` (sección 7, problema 2). Queda una rama defensiva inalcanzable en la práctica (`J > INT64_MAX` con `J/N <= 1000`, que exigiría más de 9·10^15 observaciones). |
| `ERR_ALGEBRA_LINEAL` | `fallo numérico en ajuste por mínimos cuadrados` | Reservado para fallos numéricos no recuperables en ajustes lineales. |

---

## 5. Cobertura de ramas del corpus (`tests/corpus.py` + `tests/test_ramas_constantes.py`)

El corpus principal determinista (`semilla = 20261209`) contiene **2.031 series** (sin contar las pruebas lentas de 1.000.000 de observaciones y 1.000.000 de series). Las 8 últimas (sección 8 de `corpus.py`, sin usar el generador aleatorio, para no alterar las anteriores) son los casos de la sección 7:

| Rama / Régimen | Series / Casos que la cubren |
| --- | --- |
| Muestreos (`regular`, `jitter`, `huecos`, `rafagas`, `log`, `desordenado`) | Matriz principal (16 × 6 × 10 = 960 series) + largos específicos |
| Valores (`ruido_blanco`, `caminata`, `ar1`, `senos`, `tendencia`, `escalones`, `outliers`, `enteros_empates`, `constante`, `casi_constante`) | Matriz principal + tests unitarios |
| Largos exactos (`0, 1, 2, 3, 5, 6, 10, 13, 50, 100, 1.000, 10.000, 100.000` y `1.000.000` lento) | Sección 2 de `corpus.py` y `generar_corpus_lento()` |
| Duplicados exactos, casi duplicados bajo/sobre `TOL_DUPLICADOS` y cadenas | 240 series en sección 3 (`dup_exacto`, `dup_umbral`, `dup_cadena`, `dup_colapso`) |
| No finitos (`NaN`, `+inf`, `-inf`, `NaT`) | 120 series (`no_finitos`) + fechas con `NaT` |
| Regímenes de `J/N` (`~1`, `10 < J/N <= 1000`, `J/N > 1000`) | 150 series (`jn_uno`, `jn_aviso`, `jn_maximo`) |
| Lomb-Scargle exacto vs rápido (`LS_MAX_EXACTO = 20.000.000`) y reparación de negativos/Nyquist | `ls_exacto_borde` (`2400*8192=19.66M`), `ls_rapido_borde` (`2500*8192=20.48M`), `ls_rapido_huecos` |
| S-ACF sin cruce `< 1/e` ni mínimo interior (`J`), Wang residuos nulos (`N=5`), `FluctAnal` `< 12` escalas / baja cobertura | `sacf_sin_cruce`, `wang_n5`, `fluct_corto`, `fluct_baja_cobertura`, `test_centinelas_y_ramas_criticas` |
| `Embed2` `sd < 0.001 -> 0.0`, `TransitionMatrix` sin pares resueltos -> `NaN`, `OutlierInclude` `max < 0.01 -> 0.0`, `tauresrat` residuos nulos -> `NaN`, `diff_longstretch0` sin rachas -> `0.0`, empate modal exacto | `embed2_sd_cero`, `tm_hueco`, `outlier_max_bajo_001`, `tauresrat_lineal`, `diff_todas_positivas`, `hist_empate_modal` |
| Rama recompilada `FLUCT_PERFIL_PONDERADO = 1`, `FLUCT_VALOR_CORTO = 0.0` | `test_rama_fluct_perfil_ponderado_recompilado` |
| Tipos (`list`, `int32`, `uint64`, `bool`, `float16`, `float32`, `pd.Series`, `datetime64[ns]`, `timedelta64[us]`, `pd.Timestamp`, `DatetimeIndex` con tz) | 135 series en sección 7 de `corpus.py` |
| Casos corregidos por el autor: constante no diádica, media o desviación infinitas, `dt_ref = 0`, `J` infinito, `T / tau > 2^63` en `FluctAnal`, umbral fantasma en `OutlierInclude` | 8 series en sección 8 de `corpus.py` (`autor_*`) + `tests/test_casos_autor.py` (incluye `tol_duplicados=0` y `dt_ref` no finito, que no entran al corpus) |

---

## 6. Resultados de equivalencia numérica y discrepancias

Sobre las **2.031 series** del corpus principal (`test_equivalencia_corpus_completo`, segunda ronda, con la referencia autorizada), junto con el test lento de **1.000.000 de observaciones** (`test_serie_un_millon_equivalencia`):

- **Todos los 22 features alcanzaron el 100,000 % (2.031 / 2.031 series)** dentro de `|c - p| <= 1e-9 + 1e-6 * |p|` (y `NaN` exacto donde la referencia devuelve `NaN`). El peor caso usa 4,4·10^-5 de la tolerancia; 38.007 de los 44.682 valores (85 %) son idénticos bit a bit.
- **0 discrepancias** restantes tras desactivar la contracción FMA (`-ffp-contract=off`) y replicar la suma por pares de 8 vías de NumPy.
- **0 diferencias** en los reportes de preprocesamiento (`n_entrada`, `n_no_finitos`, `n_duplicados_exactos`, `n_casi_duplicados`, `n_final`, `J_N`, `aviso`, `motivo`), 0 errores capturados en ambos lados y textos de `RuntimeWarning` idénticos.
- **Por versión de Python** (sección 3.6), con la suite completa, incluidas las pruebas lentas, y la misma tolerancia. Siempre con `astropy 7.2.0` y `pandas 3.1.2`:
  - Python 3.11.13, 3.12.0 y 3.13.11 con `numpy 2.2.6`, y Python 3.14.10 con `numpy 2.3.5`: 35/35 pruebas pasan en cada versión.
  - Python 3.15 no está instalado en este entorno. La combinación de 3.15 (`numpy 2.5.5` con `astropy 7.2.0`) se probó en Python 3.14.10: 35/35. La verificación en 3.15 mismo queda para el CI.
  - Sin `astropy` (lo que ocurre en 3.10 y en los wheels `musllinux` `aarch64`, simulado en Python 3.11.13 con `numpy 2.2.6`, porque no hay 3.10 local): 21 pruebas pasan y 14 se saltan con el motivo explícito.
  - **NumPy 1.x**: Python 3.12.0 con `numpy 1.26.4`, `astropy 7.2.0` y `pandas 2.2.3`: 35/35, con el oráculo incluido.
  - **pandas 2.x**: Python 3.11.13 con `numpy 2.2.6`, `astropy 7.2.0` y `pandas 2.3.3`: 35/35. La conversión de fechas (listas de `pd.Timestamp` con `NaT`, `DatetimeIndex` con zona horaria UTC y `Series` `datetime64`) da los mismos resultados que el oráculo con pandas 2.2.3, 2.3.3 y 3.1.2. La suite no tiene casos con `TimedeltaIndex` ni `Series` `timedelta64` de pandas.
- Motivos en el corpus (referencia y C): 1.717 series válidas, 134 constantes, 76 con `J/N > 1000`, 60 con menos de 2 instantes distintos, 40 con menos de 2 observaciones finitas, 2 fuera de rango numérico y 2 con grilla degenerada.

*(Nota histórica de diagnóstico)*: Antes de añadir `-ffp-contract=off` y alinear el punto medio de `tc_suma_pares`, se observaron diferencias de 1 ULP en `y_std` y bordes de histograma en series enteras simétricas (`[-3, 3]` en 10 bins donde `0.0` cae exactamente en `edge[5]`), y un caso de borde de bin (`frac = 1.9999999999999996` vs `2.0`) en `CO_Embed2_Dist_tau_d_expfit_meandiff_T`. Todas desaparecieron al igualar la aritmética IEEE 754 de NumPy.

---

## 7. Problemas de la referencia (`tcatch.py`): resueltos por decisión del autor

En la primera ronda estos comportamientos se documentaron sin modificar la referencia ni el C. En la segunda ronda el autor autorizó exactamente cinco cambios en `tests/referencia/tcatch.py`, con su equivalente en C. Se conserva la numeración de la primera ronda (problemas 1 a 5) y se agrega el problema 6; cada uno indica qué cambio autorizado lo resuelve. El problema 5 se mantiene a propósito. La referencia modificada da resultados, reportes, errores y avisos **idénticos bit a bit** a la original en las 2.023 series del corpus anterior. SHA-256 de la referencia autorizada (verificado por `tests/test_casos_autor.py`):

`3a7593d21ba1fef82f92b00588c55adf6f9b081a48551c96a930e42ab98bfa44`

El hash es el del archivo con saltos LF. `.gitattributes` fuerza LF en el checkout (también en Windows con `core.autocrlf=true`, que convertía el archivo a CRLF y daba `c191dcbf…`). Además, la prueba convierte CRLF a LF antes de calcular el hash y falla si queda algún CR suelto: la versión autorizada no tiene ningún byte CR, así que solo se tolera la conversión de saltos de línea.

(original de la primera ronda: `c9a9f6f8d414c5ad210017cee0eeeac565982b538e10db1c6aca5444b9795f47`)

1. **Detección incompleta de series constantes con flotantes no diádicos** — **Resuelto por decisión del autor** (cambio autorizado 1).
   - **Problema**: `_preprocesar` solo detectaba constantes por `y` normalizada no finita. Con una constante no representable en binario, `y.mean()` difiere de `y[0]` en 1 ULP y `y.std(ddof=1)` queda en `~1e-17`.
   - **Corrección del ejemplo de la primera ronda**: el ejemplo documentado (`np.full(50, -0.93474408)`) no reproduce el problema en esta máquina (`numpy 2.2.6`, `arm64`): ya se marcaba como constante. El ejemplo reproducible es `y = np.full(50, 0.1); x = np.arange(50.0)`: `y.std(ddof=1) = 2.8037e-17` y `motivo = None` con la referencia original.
   - **Cambio**: después de fusionar duplicados y antes de normalizar, `y.max() == y.min()` lanza `"serie constante (desviación estándar nula)"`. Se mantiene la verificación de finitud después de normalizar. En C: `tcatch_preproc.c` (paso 3).
   - **Resultado esperado**: `motivo = "serie constante (desviación estándar nula)"` y los 22 features en `NaN` (series `autor_p1_constante_0_1` y `autor_p1_constante_0_1_n3`).

2. **`OverflowError` no capturado si la grilla queda degenerada tras normalizar `x`** — **Resuelto por decisión del autor** (cambio autorizado 3).
   - **Problema**: si la normalización de `x` colapsa los intervalos, `dt_ref = np.median(np.diff(x))` vale `0`, o `1 / dt_ref` desborda, y `int(np.floor(inf))` lanzaba `OverflowError` y abortaba el lote; C devolvía `ERR_RANGO_INVALIDO` en los 22 features.
   - **Cambio**: después de normalizar y antes de calcular `J/N`, si `dt_ref` no es finito o es `<= 0`, o `J` no es finito, la serie es inválida con `"grilla temporal degenerada tras normalizar"` (va a `reporte["series"]`, no a `errores`). En C: estado `TC_SERIE_GRILLA_DEGENERADA`. Además, en C una serie con `J` finito mayor que `INT64_MAX` ya no da `ERR_RANGO_INVALIDO`: como en la referencia (que usa enteros de Python), es válida con `J/N > 1000` y solo se omiten los features de grilla, los únicos que usan `J`.
   - **Ejemplos y resultado esperado** (motivo de grilla degenerada, 22 features en `NaN`, sin errores):
     - Ejemplo del autor: `x = [-1e20, 0, 1 - 2eps, 1 - eps, 1]`, `y = [1, -1, 2, -2, 0.5]`, `tol_duplicados=0.0` (`test_p2_ejemplo_autor_tol_cero`).
     - `dt_ref = 0` con la tolerancia por defecto: `x = [-1e20, 0, 1, 2, 3]` (`autor_p2_dt_ref_cero`).
     - `J` infinito: `x = [0, 1e-320, 2e-320, 3e-320, 1]` (`autor_p2_J_infinito`).
     - `dt_ref` no finito: `x = [-1e308, -1e307, 0, 1e307, 1e308]` (`test_p2_dt_ref_no_finito`). La referencia emite avisos de overflow en `_normalizar`, que está fuera de los cambios autorizados; por eso este caso no entra al corpus, cuya prueba compara los avisos.

3. **Desbordamiento de `astype(np.int64)` en `_fluctuaciones_escala` cuando `T / tau > 2^63`** — **Resuelto por decisión del autor** (cambio autorizado 4).
   - **Cambio**: `n_ventanas` y los índices `j` se mantienen en `float64` (enteros exactos) y `j` se limita a `n_ventanas` con `np.minimum`; no hay conversión a entero. La implementación en C ya trabajaba en `float64`, así que no cambia.
   - **Resultado**: idéntico al anterior en todo caso sin desbordamiento (verificado en el corpus). Con `T / tau > 2^63` la cobertura mínima (`n_val * tau >= 0.5 * T`) nunca se cumple, así que esas escalas siguen siendo `NaN`: el cambio elimina el `RuntimeWarning: invalid value encountered in cast` y el comportamiento dependiente de la plataforma, sin cambiar valores.
   - **Ejemplo**: `x = [0, 1e-25, 2e-25, 3e-25, 4e-25, 5e-25, 1]`, `y = [1, -1, 2, -2, 0.5, 3, -3]` (`autor_p3_fluct_int64`): `motivo = "J/N = 1428571428571428279025664 > 1000: features de grilla en NaN"`, los dos `SC_FluctAnal` en `NaN`, 10 features no de grilla con valor fijo en `ESPERADO_P3_NO_GRILLA`, y ningún aviso de NumPy (antes: 11).

4. **Umbral fantasma en `_outlier_include_mdrmd`** — **Resuelto por decisión del autor** (cambio autorizado 5).
   - **Problema**: por redondeo, `int(maximo / 0.01 + 1)` puede agregar un umbral mayor que el máximo, sin eventos. Ejemplo: `maximo = 2.76` da 277 umbrales y `276 * 0.01 = 2.7600000000000002 > 2.76`.
   - **Cambio**: se descartan los umbrales mayores que el máximo antes de contar eventos (`umbrales[umbrales <= maximo]`), y `n_umbrales` (del que depende `corte_1`) es la cantidad que queda. En C: el mismo recorte en `feat_outlier_include`.
   - **Resultado**: idéntico al anterior. La fila fantasma nunca entraba en las medianas, porque `n_filas = min(corte_1, corte_2) + 1 <= corte_2 + 1` y la fila fantasma no cumple el criterio de `corte_2`.
   - **Ejemplo**: `Y_UMBRAL_FANTASMA` en `tests/corpus.py` (30 valores, máximo normalizado exactamente `2.76`; `autor_p4_umbral_fantasma`): `DN_OutlierInclude_p = 0.31034482758620685` y `DN_OutlierInclude_n = -0.3793103448275862`, iguales antes y después.

5. **Uso de `argmax` sobre filas sin verdaderos en `_outlier_include_mdrmd` y `f_sp_centroid_ls`** — **Sin cambios por decisión del autor** (comportamiento intencional; punto 6 del encargo).
   - Se asume que `np.argmax` devuelve `0` cuando ningún elemento cumple la condición. La implementación en C reproduce exactamente ese `0`.

6. **Media o desviación no finitas** (nuevo en la segunda ronda; detectado al buscar desbordamientos en `y.std`) — **Resuelto por decisión del autor** (cambio autorizado 2).
   - **Problema**: `y.mean()` o `y.std(ddof=1)` se desbordan con valores cercanos a `1e308`. `[1e308, -1e308, 1e308, -1e308, 1e308, -1e308]` tiene media 0 y desviación `inf`, y se convertía en una serie de ceros con 18 features numéricos; `[1e308, 1.5e308, 1.2e308, 1.7e308]` tiene media `inf` y se marcaba como constante.
   - **Cambio**: en el mismo punto, si `y.mean()` o `y.std(ddof=1)` no son finitas, la serie es inválida con `"valores fuera de rango numérico (media o desviación no finita)"`. El cálculo se hace con `np.errstate(over="ignore", invalid="ignore")` para no emitir avisos de NumPy. En C: estado `TC_SERIE_FUERA_RANGO`.
   - **Resultado esperado**: ese motivo y los 22 features en `NaN` (`autor_c2_desviacion_inf`, `autor_c2_media_inf`).

---

## 8. Resultados del benchmark (`benchmarks/benchmark_tcatch.py`)

Medido en macOS `arm64` (Apple Silicon, 10 núcleos) con Python 3.12, `numpy 2.2.6`, `astropy 7.2.0` (primera ronda; no se volvió a medir en la segunda, cuyos cambios solo agregan un recorrido `O(N)` de máximo y mínimo en el preprocesamiento):

### 8.1 `tcatch` (`n_jobs=1`) frente a referencia `tcatch.py` por categoría

| Categoría | Ref (s) | C `n_jobs=1` (s) | Aceleración |
| --- | ---: | ---: | ---: |
| Cortas regulares (`200 x 50`) | 0.5523 | 0.0108 | **51.08x** |
| Medianas jitter (`100 x 500`) | 1.2400 | 0.2836 | **4.37x** |
| Largas regulares (`10 x 10.000`) | 1.7555 | 0.1576 | **11.14x** |
| Huecos grandes (`20 x 1.000`) | 0.7651 | 0.5038 | **1.52x** |
| Ráfagas (`20 x 500`) | 1.7499 | 1.9530 | **0.90x** |
| LS exacto borde (`2 x 2.400`) | 0.2917 | 0.2341 | **1.25x** |
| LS rápido borde (`2 x 2.500`) | 0.0548 | 0.0073 | **7.50x** |
| `J/N > 1000` (`50 x 500`) | 0.1153 | 0.0059 | **19.58x** |

**Explicación de `Ráfagas (20 x 500)` (`0.90x` con `n_jobs=1`)**:
En series agrupadas en ráfagas muy densas con huecos amplios entre ellas, `dt_ref` es muy pequeño respecto al rango total (`J ~ 100.000`, `nfft = 131.072`), por lo que `N * nfft` supera `LS_MAX_EXACTO` y dispara Lomb-Scargle rápido con `Nfft_grid = 5 * Nf` de ~`524.288–1.048.576` puntos, además de reparar numerosos bins negativos/no finitos causados por los huecos mediante el método exacto y evaluar `K = J/3 ~ 33.000` lags de S-ACF en `PD_PeriodicityWang`. En ese régimen puntual, NumPy/PocketFFT en Python usa una FFT split-radix vectorizada con SIMD y llamadas vectorizadas de `sin`/`cos`, ligeramente más rápidas en un solo hilo que nuestra `tc_ifft_pow2` radix-2 escalar y los bucles escalares de S-ACF/Lomb-Scargle exacto. Con paralelismo (`n_jobs=-1`), las 20 series de `Ráfagas` corren en paralelo y superan ampliamente a la referencia secuencial.

### 8.2 Escalamiento con `n_jobs` (`50.000` series x `100` puntos)

| Modo | Tiempo (s) | Aceleración vs `n_jobs=1` |
| --- | ---: | ---: |
| `calcular_features_plano(..., n_jobs=1)` | 8.1164 | 1.00x |
| `calcular_features_plano(..., n_jobs=2)` | 4.2239 | 1.92x |
| `calcular_features_plano(..., n_jobs=4)` | 2.1097 | 3.85x |
| `calcular_features_plano(..., n_jobs=8)` | 1.1858 | 6.84x |
| `calcular_features_plano(..., n_jobs=-1)` | 1.1467 | 7.08x |
| `calcular_features(..., n_jobs=-1)` (listas) | 1.2528 | 6.48x |

---

## 9. Qué quedó pendiente o solo verificable en CI

1. **Compilación y tests en Windows (`MSVC` `AMD64` / `ARM64`) y Linux (`manylinux` / `musllinux` `x86_64` / `aarch64`)**: este entorno es macOS `arm64`; esas plataformas se ejecutan en `.github/workflows/ci.yml` y `.github/workflows/publicar.yml`. En particular, solo el CI de Windows puede confirmar: el `#pragma fp_contract(off)` y `/WX` con MSVC; la medición de memoria pico con `K32GetProcessMemoryInfo` y la interrupción con `CTRL_BREAK_EVENT` en `tests/test_estres_cancelacion.py` (la versión anterior hacía `import resource` y `send_signal(SIGINT)`, que fallan en Windows); `/external:I` y `/external:W0` sobre los headers de CPython (C4115 en Python 3.10); y `test_rama_fluct_perfil_ponderado_recompilado`, que necesita `gcc` en el `PATH` del runner de Windows y carga la DLL recompilada en un subproceso, porque una DLL cargada no se puede borrar y la limpieza de `TemporaryDirectory` fallaba con `PermissionError`. Los wheels `win_arm64` se prueban de forma nativa en `windows-11-arm` (sección 3.6).
2. **Sanitizers sobre el módulo Python (`_tcatch_modulo.c`)**: el núcleo en C (`c_asan_runner.c`) se ejecutó bajo AddressSanitizer y UndefinedBehaviorSanitizer sobre las 2.031 series y los 8 casos manuales de la sección 7, sin errores. En macOS no se puede inyectar ASan en el `Python.framework` firmado (*Hardened Runtime*), y el ASan de Apple no admite `detect_leaks`. El job `sanitizers` de `ci.yml` (`ubuntu-latest`) ejecuta el runner con `detect_leaks=1` y `pytest` sobre la extensión compilada con ASan + UBSan (`detect_leaks=0` dentro del intérprete).
3. **Python free-threaded (`3.13t` / `3.14t` / `3.15t`)**: los binarios locales tienen `Py_GIL_DISABLED=0`, por lo que no se activó `Py_MOD_GIL_NOT_USED`. `3.14t` sigue excluido por decisión del autor.
4. **Python 3.10 y 3.15 solo en CI**: no hay intérpretes 3.10 ni 3.15 en este entorno. Lo verificado localmente está en la sección 6: el comportamiento sin `astropy` (simulado en 3.11) y la combinación `numpy 2.5.5` + `astropy 7.2.0` (en 3.14). Que `pip` resuelva el extra `test` en 3.10 y en 3.15, y que la suite pase ahí, lo confirman `ci.yml` y las pruebas de los wheels `cp310` y `cp315`.
5. **NumPy 1.21 a 1.25**: el mínimo declarado es `numpy>=1.21`, pero la versión 1.x más antigua probada es `numpy 1.26.4`. Ninguna tiene wheels para Python 3.12. NumPy 1.21 y 1.22 solo los tienen hasta Python 3.10, y 1.23 a 1.25 hasta 3.11. Por eso `numpy 1.21` solo se puede probar en 3.10, donde no corre el oráculo; con 1.21 a 1.23 tampoco correría, porque `astropy 7.2.0` exige `numpy>=1.24`. Las opciones son subir el mínimo a `numpy>=1.26` o agregar un entorno de CI con Python 3.10 y `numpy 1.21`. Decisión pendiente del autor.
6. **Publicación real en PyPI y TestPyPI**: requiere los pasos manuales (2FA, publicadores pendientes, environments de GitHub) descritos en `PUBLICAR.md`.
7. **SDK de macOS local**: en esta máquina el SDK `MacOSX27.0` de las Command Line Tools no enlaza (`libSystem.B.tbd: unknown architecture`); las compilaciones locales usaron `SDKROOT=.../MacOSX26.5.sdk`. Es un problema del entorno, no del proyecto.

---

## 10. Versión 0.2.0: corrección de la S-ACF

Cambios autorizados por el autor en la referencia y en C:

1. **S-ACF dividida por el peso medio.** Con pesos que dependen solo de los tiempos y un vecino cercano al lag buscado, `E[rho_j] ≈ (n_j / (N - 1)) * w̄_j * rho(k_j)`. El factor `w̄_j` depende solo de la cadencia; al dividir por él, la esperanza es la del estimador de catch22 con muestreo regular, `(n_j / (N - 1)) * rho(k_j)`. Es la normalización de los estimadores establecidos para muestreo irregular (función de correlación discreta de Edelson y Krolik, 1988; kernel gaussiano de Rehfeld et al., 2011). Se aplica dentro de la S-ACF, así que la usan todos los features. Los que solo usan el primer cero no cambian.
2. **Prominencia mínima** `SACF_PROMINENCIA * I` en FirstMin, fmmi (sobre `|rho|`, lags 1 a `j_max`) y Wang (sobre la subida desde el valle, escalada por `N_ss / N`). La división por `w̄_j` aumenta el ruido de la curva en un factor cercano a `1 / w̄_j`, lo que produce mínimos espurios; el umbral crece con la irregularidad y vale 0 con muestreo regular. La prominencia es la topográfica (la de `scipy.signal.peak_prominences`); se decide sin calcular la curva completa: a ambos lados debe aparecer un valor `>= r_j + umbral` antes de uno `< r_j`. Si el lado derecho llega al final del prefijo calculado sin decidir, se calculan más lags. El resultado es el mismo que con la curva completa.
3. **Centinela `N`** en f1ecac, FirstMin, fmmi y Wang.
4. **Wang devuelve el lag del pico**, como catch22 (antes, el lag menos 1).

`SACF_PROMINENCIA = 0.25` se eligió en una simulación sin datos reales (cinco familias de cadencia irregular y tres procesos de ACF conocida), maximizando la concordancia con catch22 aplicado a la misma señal con muestreo regular; el valor fue el mismo al dejar fuera cada familia de cadencia.

Verificación:
- Equivalencia C-referencia en las 2.031 series del corpus y en `tests/test_sacf_corregida.py` (cadencias en ráfagas, uniformes y de Pareto, con `J` de hasta ~10^5): 100 % dentro de la tolerancia del corpus.
- Con muestreo regular, FirstMin y fmmi son idénticos a la versión 0.1.0, Wang es el de 0.1.0 más 1 (el valor de catch22) y f1ecac difiere en a lo más ~10^-11 (redondeo de `w̄_j = 1`).
- Los resultados en C coinciden con el prototipo en Python con el que se evaluó la corrección.

