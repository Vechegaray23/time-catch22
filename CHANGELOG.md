# Historial de cambios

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

### Metadatos
- Autor: Vicente Echegaray <vicente.ignacio.e@icloud.com>. Repositorio: `https://github.com/vechegaray23/time-catch22`.
