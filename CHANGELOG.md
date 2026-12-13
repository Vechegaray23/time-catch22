# Historial de cambios

## [0.2.0] - 2026-12-13

### Cambiado (en la referencia `tests/referencia/tcatch.py` y en C)
- **S-ACF dividida por el peso medio**: cada lag `j` se divide por `w̄_j`, el promedio de los pesos `w = 1 / (1 + d / dt_ref)` de sus pares válidos. Sin la corrección, el valor esperado de la S-ACF es `w̄_j * rho(k_j)`, con un factor que depende solo de la cadencia. Con muestreo regular `w̄_j = 1` y no cambia nada. Dividir por `w̄_j > 0` no cambia el signo, así que el primer cero (`tauresrat`, `Embed2`, `TransitionMatrix`) es el mismo.
- **Prominencia mínima en los extremos de la S-ACF** (`CO_FirstMin_ac_T`, `IN_AutoMutualInfoStats_40_gaussian_fmmi_T` y `PD_PeriodicityWang_th0_01_T`): un mínimo (o el pico de Wang sobre su valle) cuenta solo si su prominencia es al menos `SACF_PROMINENCIA * I`, con `I` la mediana de `1 - w̄_j` en los lags 1 a `SACF_LAGS_IRREGULARIDAD`. En Wang, el umbral sobre la autocovarianza es `max(0.01, SACF_PROMINENCIA * I * N_ss / N)`. Con muestreo regular `I = 0` y la regla es la de catch22.
- **Centinela `N`**: `CO_f1ecac_T`, `CO_FirstMin_ac_T`, `IN_AutoMutualInfoStats_40_gaussian_fmmi_T` y `PD_PeriodicityWang_th0_01_T` se acotan en `N` (antes, el centinela de los dos primeros era `J`, que con cadencias en ráfagas puede ser cientos de veces `N`).
- **`PD_PeriodicityWang_th0_01_T` devuelve el lag del pico**, como catch22. Antes devolvía el lag menos 1 (con un seno de período 20 muestreado de forma regular, catch22 da 20 y `tcatch` 0.1.0 daba 19).

### Agregado
- Constantes exportadas `SACF_PROMINENCIA` (`0.25`) y `SACF_LAGS_IRREGULARIDAD` (`40`).
- `tests/test_sacf_corregida.py`: corrección de la S-ACF, decisión de mínimos por prominencia, acotamiento en `N`, valores de catch22 con un seno regular y equivalencia C-referencia en cadencias muy irregulares.
- SHA-256 de la referencia actualizado en `tests/test_casos_autor.py` (DECISIONES.md, sección 10).

## [0.1.0] - 2026-12-09

### Agregado
- Reimplementación completa en C11 portable (GCC, Clang, MSVC) del preprocesamiento y los 22 features de `tcatch.py` para series temporales con muestreo irregular.
- Adaptación en C del periodograma de Lomb-Scargle exacto y rápido (Press y Rybicki) con reparación automática, basada en `astropy` 7.2.0 (BSD-3-Clause).
- Funciones públicas `calcular_features(...)` y `calcular_features_plano(...)` con soporte para `n_jobs`, liberación del GIL, cola dinámica ordenada por costo estimado e interrupción con `Ctrl+C`.
- Soporte nativo para tiempos como fechas (`numpy.datetime64`, `numpy.timedelta64`, `pandas.Timestamp`, `pandas.DatetimeIndex` y `pandas.Series` temporales, incluyendo `NaT`) con resta entera en `int64` previa a `float64`.
- Constantes y metadatos exportados como atributos de solo lectura desde el encabezado único `tcatch_constantes.h`.
- Suite completa de pruebas (corpus de 2.031 series, prueba lenta de 1.000.000 de observaciones, invariancia bit a bit, ramas/recompilación, estrés de 1.000.000 de series, cancelación y ejecutor C con ASan/UBSan), script de benchmark y workflows de GitHub Actions para CI y publicación en PyPI por OIDC.
- Publicación manual en TestPyPI (`workflow_dispatch`, environment `testpypi`).
- `tests/test_casos_autor.py`: resultados esperados de los casos de la sección 7 de `DECISIONES.md` y verificación del SHA-256 de la referencia.

### Cambiado (por decisión del autor, en la referencia `tests/referencia/tcatch.py` y en C)
- **Series constantes**: se detectan con `y.max() == y.min()` después de fusionar duplicados y antes de normalizar. Antes, una constante no representable en binario (p. ej. `np.full(50, 0.1)`) tenía desviación `~2.8e-17` y se procesaba como serie válida. Se mantiene la verificación de finitud después de normalizar.
- **Media o desviación no finitas**: nuevo motivo `valores fuera de rango numérico (media o desviación no finita)`. Antes, `[1e308, -1e308, ...]` se convertía en una serie de ceros con features numéricos y `[1e308, 1.5e308, ...]` se marcaba como constante.
- **Grilla degenerada**: nuevo motivo `grilla temporal degenerada tras normalizar` cuando `dt_ref` no es finito o es `<= 0`, o `J` no es finito. Reemplaza el `OverflowError` que abortaba el lote en la referencia y el `ERR_RANGO_INVALIDO` de los 22 features en C. En C, una serie con `J` finito mayor que `INT64_MAX` ahora se trata como en la referencia (válida, `J/N > 1000`, features de grilla en `NaN`) en lugar de `ERR_RANGO_INVALIDO`.
- **Índices de ventana en `SC_FluctAnal`**: la referencia calcula los índices en `float64` limitados a `n_ventanas`, sin convertir a `int64` (antes: `RuntimeWarning: invalid value encountered in cast` cuando `T / tau > 2^63`). La implementación en C ya trabajaba en `float64`. Resultados idénticos.
- **Umbral fantasma en `DN_OutlierInclude`**: se descartan los umbrales mayores que el máximo antes de contar eventos. Resultados idénticos (esa fila nunca entraba en las medianas).
- La referencia modificada da resultados, reportes y avisos idénticos bit a bit a la original en las 2.023 series del corpus anterior.

### Compilación
- `-Wpedantic` y `-Werror` (`/WX` en MSVC) ya no están en la compilación por defecto: se activan con `TCATCH_ESTRICTO=1`, que usan el CI y los builds de desarrollo. Instalar desde el sdist con un compilador más nuevo no falla por advertencias nuevas.
- MSVC: `/fp:precise` sin `/fp:contract`, más `#pragma fp_contract(off)` en `tcatch_interno.h` para evitar la contracción a FMA también en versiones anteriores a Visual Studio 2022.

### Wheels y CI
- `cibuildwheel` actualizado de v2.22.0 a v4.3.5, que incluye CPython 3.14 y 3.15: ahora se publican wheels `cp314` y `cp315` en Linux (manylinux y musllinux, `x86_64` y `aarch64`), macOS (`x86_64` y `arm64`) y Windows (`AMD64` y `ARM64`). Se siguen excluyendo las variantes free-threaded (`cp31?t-*`, incluidas `3.14t` y `3.15t`).
- Las pruebas de los wheels usan el extra `test` (`test-extras`). `numpy` del extra: `2.2.6` en Python 3.10 a 3.13, `2.3.5` en 3.14 y `2.5.5` en 3.15 (las versiones anteriores no tienen wheels para esas versiones de Python). `test-command` usa comillas dobles, que funcionan también en `cmd.exe` de Windows.
- `ci.yml` agrega Python 3.14 y 3.15 en Linux, macOS y Windows, e instala las dependencias de prueba desde el extra `test`.
- Python 3.10 se mantiene. `astropy 7.2.0` (oráculo de las pruebas) exige Python >= 3.11: el extra `test` lo instala solo desde 3.11, y en 3.10 las pruebas que comparan contra el oráculo se saltan con un motivo explícito (`@requiere_oraculo`). Las pruebas que mezclaban verificaciones del núcleo C con comparaciones contra el oráculo se dividieron para que la parte de C corra también en 3.10. Antes, el extra `test` no se podía instalar en 3.10.
- `ci.yml` agrega dos entornos con versiones anteriores de las dependencias: Python 3.12 con `numpy 1.26.4` y `pandas 2.2.3` (incluye las pruebas lentas), y Python 3.11 con `numpy 2.2.6` y `pandas 2.3.3`. Ambos pasan la suite completa con el oráculo. El mínimo declarado (`numpy>=1.21`) no cambia.
- Wheels `musllinux` `aarch64`: un override de `cibuildwheel` instala las dependencias de prueba sin `astropy`, que no publica wheel para esa plataforma y antes se compilaba desde el código fuente. Ahí las pruebas contra el oráculo se saltan.
- `tests/corpus.py`: el `NaT` de la serie `datetime64[ns]` se crea con unidad explícita (`numpy 2.5` depreca `NaT` de unidad genérica). No cambia el corpus.
- `test_estres_un_millon_de_series_cortas` mide la memoria pico de dos ejecuciones en igualdad de condiciones, liberando cada resultado antes de la siguiente; el umbral de 150 MB no cambia. Antes, el primer resultado (~176 MB) seguía vivo y la prueba fallaba en Python 3.14 sin que hubiera una fuga.

### Correcciones del primer CI (Windows y workflows)
- `.gitattributes` fuerza LF en el checkout para las fuentes C y Python y para `tests/referencia/tcatch.py`. En Windows, la conversión a CRLF cambiaba el SHA-256 de la referencia y `test_sha256_referencia` fallaba. La prueba ahora convierte CRLF a LF antes de calcular el hash y rechaza cualquier CR suelto.
- MSVC: los headers de CPython se tratan como externos (`/external:I` con `/external:W0`). La advertencia C4115 de `cpython/pytime.h` (Python 3.10) hacía fallar la compilación estricta con `/WX`. El código propio sigue con `/W4` y `/WX`.
- `test_rama_fluct_perfil_ponderado_recompilado` carga la librería recompilada en un subproceso. En Windows la DLL seguía cargada y la limpieza del directorio temporal fallaba con `PermissionError`. La verificación no cambia.
- Wheels Windows `ARM64`: se construyen y se prueban de forma nativa en `windows-11-arm` (antes, compilación cruzada sin pruebas en `windows-latest`). Las pruebas usan `numpy 2.3.5`/`2.5.5` sin `astropy`, que no tiene wheel `win_arm64` (las pruebas contra el oráculo se saltan). `cp310-win_arm64` se construye pero no se prueba: no hay wheels `win_arm64` de `numpy` ni `pandas` para 3.10.
- `ci.yml`: en macOS solo quedan Python 3.11 (la mínima con build `arm64` en `setup-python`) y 3.15. Los wheels de macOS prueban todas las versiones.
- Acciones con Node.js 24: `actions/checkout@v7`, `actions/setup-python@v7`, `actions/upload-artifact@v7`, `actions/download-artifact@v8` y `docker/setup-qemu-action@v4`. `pypa/cibuildwheel@v4.3.5` y `pypa/gh-action-pypi-publish@release/v1` son acciones compuestas y ya usan `setup-python` con Node.js 24.

### Metadatos
- Autor: Vicente Echegaray <vicente.ignacio.e@icloud.com>. Repositorio: `https://github.com/vechegaray23/time-catch22`.
