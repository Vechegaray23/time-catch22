# tcatch

Cálculo rápido y paralelo en C de **22 features para series temporales con muestreo irregular**.

Cada serie se representa como un par `(y, x)` de valores y tiempos reales. A diferencia de implementaciones pensadas para muestreo uniforme, `tcatch` incorpora los instantes reales mediante la autocorrelación slotted (**S-ACF**) de Kreutzer et al. (2023), el periodograma de **Lomb-Scargle** y el análisis de fluctuaciones con ventanas definidas por tiempo.

## Instalación

```bash
pip install tcatch
```

La única dependencia en tiempo de ejecución es `numpy>=1.21`. No requiere compilador al instalar desde PyPI (se distribuyen *wheels* precompilados), ni depende de `astropy`, `scipy` o `pandas` en tiempo de ejecución.

Para compilar desde el código fuente (`sdist`) solo se necesita Python >= 3.10 y un compilador estándar de C11 (GCC, Clang o MSVC).

## Uso rápido

```python
import numpy as np
import tcatch

rng = np.random.default_rng(42)
ys = [rng.standard_normal(200), np.sin(np.linspace(0, 20, 500))]
xs = [np.sort(rng.uniform(0, 100, 200)), np.cumsum(rng.uniform(0.5, 1.5, 500))]

# Cálculo en paralelo usando todos los núcleos disponibles
resultados = tcatch.calcular_features(ys, xs, n_jobs=-1)
print(resultados["CO_f1ecac_T"])

# Con reporte detallado de preprocesamiento y errores
resultados, reporte = tcatch.calcular_features(ys, xs, con_reporte=True, n_jobs=-1)
```

### Entrada plana para lotes masivos (`calcular_features_plano`)

Para lotes de cientos de miles o millones de series sin costo de Python por serie:

```python
y_plano = np.concatenate(ys)
x_plano = np.concatenate(xs)
largos = np.array([len(y) for y in ys], dtype=np.int64)

resultados = tcatch.calcular_features_plano(
    y_plano, x_plano, largos=largos, n_jobs=-1
)
# También acepta offsets=[0, len(ys[0]), len(ys[0]) + len(ys[1]), ...]
```

## Los 22 features

Los features marcados con **Grilla** dependen de la grilla de *lags* `k_j = j * dt_ref` y quedan en `NaN` cuando `J / N > JN_MAXIMO` (`1000`).

Desde la versión 0.2.0, la S-ACF divide cada lag por el peso medio `w̄_j` de sus pares, para que su valor esperado no dependa de la cadencia de observación (con muestreo regular `w̄_j = 1` y no cambia nada). Los mínimos y picos que buscan los features 10, 11 y 13 deben tener una prominencia de al menos `SACF_PROMINENCIA * I` (`0.25 * I`), donde `I` es la irregularidad de la serie: la mediana de `1 - w̄_j` en los lags 1 a `SACF_LAGS_IRREGULARIDAD` (`40`). Con muestreo regular `I = 0` y la regla es la de catch22. Los features 9, 10, 11 y 13 se acotan en `N`.

| # | Nombre | Grilla | Descripción |
| --- | --- | --- | --- |
| 1 | `SB_BinaryStats_mean_longstretch1_T` | No | Duración máxima en tiempo de una racha sobre la media. |
| 2 | `SB_BinaryStats_diff_longstretch0_T` | No | Duración máxima en tiempo de diferencias sucesivas no positivas. |
| 3 | `FC_LocalSimple_mean3_stderr_T` | No | Desviación estándar de residuos de predictor en ventana causal `3 * dt_ref`. |
| 4 | `MD_hrv_classic_pnn40_T` | No | Proporción de pares consecutivos con tasa de cambio absoluta `> 0.04`. |
| 5 | `DN_HistogramMode_5` | No | Centro del bin modal de un histograma de 5 bins sobre `y` normalizada. |
| 6 | `DN_HistogramMode_10` | No | Centro del bin modal de un histograma de 10 bins sobre `y` normalizada. |
| 7 | `CO_trev_1_num_T` | No | Media cúbica de las tasas locales de cambio entre pares consecutivos. |
| 8 | `SB_MotifThree_quantile_hh_T` | No | Entropía de Shannon ponderada de transiciones entre 3 símbolos por cuantiles. |
| 9 | `CO_f1ecac_T` | Sí | Primer lag (interpolado) donde la S-ACF cae bajo `1/e` (a lo más `N`). |
| 10 | `CO_FirstMin_ac_T` | Sí | Primer mínimo local interior de la S-ACF con prominencia `>= 0.25 * I` (a lo más `N`). |
| 11 | `IN_AutoMutualInfoStats_40_gaussian_fmmi_T` | Sí | Primer mínimo local de la información mutua gaussiana hasta lag 40, con prominencia `>= 0.25 * I` en `|rho|`. |
| 12 | `CO_HistogramAMI_even_2_5_T` | Sí | Información mutua ponderada con retardo `2 * dt_ref` en 5 bins. |
| 13 | `PD_PeriodicityWang_th0_01_T` | Sí | Período dominante (en lags, como catch22) por picos de autocovarianza tras spline cúbico (Wang); el pico supera a su valle en `max(0.01, 0.25 * I * varianza de los residuos)`. |
| 14 | `FC_LocalSimple_mean1_tauresrat_T` | Sí | Cociente del primer cero de la S-ACF de residuos (`W = dt_ref`) vs original. |
| 15 | `CO_Embed2_Dist_tau_d_expfit_meandiff_T` | Sí | Ajuste exponencial del histograma de distancias en embedding 2-D de tasas. |
| 16 | `DN_OutlierInclude_p_001_mdrmd_T` | No | Mediana reescalada de la ubicación temporal de extremos positivos. |
| 17 | `DN_OutlierInclude_n_001_mdrmd_T` | No | Mediana reescalada de la ubicación temporal de extremos negativos. |
| 18 | `SB_TransitionMatrix_3ac_sumdiagcov_T` | Sí | Suma de varianzas por columna de matriz de transición diezmada a `tau`. |
| 19 | `SC_FluctAnal_2_dfa_50_1_2_logi_prop_r1_T` | No | Proporción de escalas antes del codo de la curva DFA en ventanas de tiempo. |
| 20 | `SC_FluctAnal_2_rsrange_50_1_logi_prop_r1_T` | No | Proporción de escalas antes del codo de la curva de rango reescalado en tiempo. |
| 21 | `SP_Summaries_welch_rect_area_5_1_LS` | Sí | Área espectral en bajas frecuencias (`[0, pi/5)`) del espectro Lomb-Scargle. |
| 22 | `SP_Summaries_welch_rect_centroid_LS` | Sí | Centroide espectral en radianes por `dt_ref` del espectro Lomb-Scargle. |

## Formatos de entrada soportados

- **Valores (`y`) y tiempos (`x`)**: listas, tuplas, arreglos NumPy (`float16`, `float32`, `float64`, enteros con y sin signo, `bool`) y `pandas.Series` (si `pandas` está instalado).
- **Tiempos como fechas**: `x` también acepta `numpy.datetime64`, `numpy.timedelta64`, listas de `pandas.Timestamp`, `pandas.DatetimeIndex` y `pandas.Series` temporales (con o sin zona horaria). La resta del mínimo temporal se realiza en aritmética entera de 64 bits (`int64`) antes de pasar a `float64` para no perder resolución de nanosegundos; `NaT` se trata como no finito.
- **Preprocesamiento automático**: los pares `(y, x)` con `NaN`, `inf` o `NaT` se descartan, se ordena por tiempo de forma estable y se fusionan en cadena los duplicados o casi duplicados (`dt <= tol_duplicados * mediana(dt > 0)`).

## Paralelismo (`n_jobs`)

- `n_jobs=1` (por defecto): ejecución secuencial en C sin creación de hilos adicionales.
- `n_jobs=-1`: utiliza todos los núcleos disponibles para el proceso.
- `n_jobs=-k` (`k > 1`): utiliza `max(1, núcleos + 1 - k)` hilos (convención `joblib`).
- `n_jobs=0`: lanza `ValueError`.
- El cálculo libera el GIL en C, reparte dinámicamente las series de mayor a menor costo estimado y garantiza resultados **idénticos bit a bit** para cualquier `n_jobs` y cualquier permutación de entrada.
- Soporta interrupción con `Ctrl+C` (`KeyboardInterrupt`).

## Reporte y errores (`con_reporte=True`)

Al pasar `con_reporte=True`, la función devuelve `(resultados, reporte)`:

- `reporte["series"]`: lista de diccionarios (uno por serie) con claves `serie`, `n_entrada`, `n_no_finitos`, `n_duplicados_exactos`, `n_casi_duplicados`, `n_final`, `J_N`, `aviso` y `motivo`.
- `reporte["errores"]`: lista de diccionarios con `serie`, `feature`, `tipo` y `mensaje` para fallos numéricos o de memoria aislados en una serie sin abortar el lote.

Valores posibles de `motivo` (la serie queda total o parcialmente en `NaN`):

| `motivo` | Cuándo |
| --- | --- |
| `entrada no numérica (...)`, `y y x deben ser 1-D (...)`, `y y x tienen distinto largo (...)` | La serie no puede convertirse a dos vectores `float64` del mismo largo. |
| `menos de 2 observaciones finitas` | Tras descartar pares con `NaN`, `inf` o `NaT`. |
| `menos de 2 instantes distintos` | Tras fusionar duplicados y casi duplicados. |
| `serie constante (desviación estándar nula)` | `max(y) == min(y)` tras fusionar (o `y` normalizada no finita). |
| `valores fuera de rango numérico (media o desviación no finita)` | La media o la desviación de `y` se desbordan (p. ej. valores cercanos a `1e308`). |
| `grilla temporal degenerada tras normalizar` | Tras normalizar `x`, `dt_ref` (mediana de los intervalos) es `0` o no finito, o `J` es infinito (escalas de tiempo extremas). |
| `J/N = ... > 1000: features de grilla en NaN` | Muestreo tan irregular que solo se omiten los features de grilla. |

## Plataformas soportadas

- **Python**: CPython >= 3.10 (wheels para 3.10 a 3.15; las variantes free-threaded `3.14t` y `3.15t` no se declaran compatibles).
- **Sistemas operativos y arquitecturas**:
  - Linux `x86_64` y `aarch64` (`manylinux` y `musllinux`)
  - macOS `x86_64` y `arm64`
  - Windows `AMD64` y `ARM64`

## Compilación desde el código fuente

```bash
git clone https://github.com/vechegaray23/time-catch22.git
cd time-catch22
python -m pip install -e ".[test]"
python -m pytest tests -m "not slow"
```

Las pruebas de equivalencia comparan contra la implementación de referencia (`tests/referencia/tcatch.py`), que usa `astropy 7.2.0` y exige Python >= 3.11. En Python 3.10 el extra `test` no instala `astropy`: esas pruebas se saltan (`pytest -rs` muestra el motivo) y el resto de la suite corre igual.

La compilación por defecto usa `-O3 -std=c11 -Wall -Wextra -fno-fast-math -ffp-contract=off` (GCC/Clang) o `/O2 /W4 /fp:precise /std:c11` (MSVC, sin `/fp:contract`) y no convierte advertencias en errores. Para desarrollo, `TCATCH_ESTRICTO=1` agrega `-Wpedantic -Werror` (o `/WX` en MSVC), igual que el CI:

```bash
TCATCH_ESTRICTO=1 python -m pip install --no-build-isolation -e .
```

## Referencias

- Kreutzer, K., et al. (2023). *Slotted autocorrelation and irregular time-series feature extraction* (S-ACF y adaptación temporal de features de series irregulares).
- Lubba, C. H., Sethi, S. S., Knaute, P., Schultz, S. R., Fulcher, B. D., & Jones, N. S. (2019). *catch22: CAnonical Time-series CHaracteristics*. Data Mining and Knowledge Discovery, 33, 1821–1852.
- Press, W. H., & Rybicki, G. B. (1989). *Fast algorithm for spectral analysis of unevenly sampled data*. ApJ 338, 277.
- Wang, X., Smith, K., & Hyndman, R. (2006/2007). *Characteristic-based clustering for time series data* (detección de periodicidad por spline cúbico y autocovarianza).

## Licencia

Licencia **MIT** (ver [LICENSE](LICENSE) y [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES)).

Autor: Vicente Echegaray (<vicente.ignacio.e@icloud.com>). Repositorio: <https://github.com/vechegaray23/time-catch22>.
