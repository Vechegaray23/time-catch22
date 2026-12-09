"""Generador determinista del corpus de pruebas para tcatch (>= 2.200 series)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _serie_con_esquema(rng, n, muestreo, proceso):
    """Genera un par (y, x) según un esquema de muestreo y proceso de valores."""
    if n == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)

    # --- Esquema temporal x ---
    if muestreo == "regular":
        x = np.arange(n, dtype=np.float64) * rng.uniform(0.1, 3.0) + rng.uniform(-50.0, 50.0)
    elif muestreo == "jitter":
        dt = rng.uniform(0.5, 2.0)
        x = np.arange(n, dtype=np.float64) * dt + rng.normal(0.0, 0.15 * dt, size=n)
    elif muestreo == "huecos":
        x = np.arange(n, dtype=np.float64)
        if n >= 8:
            k1 = rng.integers(1, max(2, n // 3))
            k2 = rng.integers(k1 + 1, max(k1 + 2, (2 * n) // 3))
            x[k1:] += n * rng.uniform(2.0, 8.0)
            x[k2:] += n * rng.uniform(3.0, 10.0)
    elif muestreo == "rafagas":
        n_raf = max(2, min(10, n // 3))
        centros = np.sort(rng.uniform(0.0, max(10.0, float(n) * 2.0), size=n_raf))
        idx_c = rng.integers(0, n_raf, size=n)
        x = centros[idx_c] + rng.normal(0.0, 0.02, size=n)
    elif muestreo == "log":
        x = np.geomspace(1.0, max(2.0, float(n) * 2.0), num=n)
    elif muestreo == "desordenado":
        x = np.sort(rng.uniform(0.0, max(5.0, float(n)), size=n))
        perm = rng.permutation(n)
        x = x[perm]
    else:
        raise ValueError(f"Muestreo desconocido: {muestreo}")

    # --- Proceso de valores y ---
    if proceso == "ruido_blanco":
        y = rng.standard_normal(n)
    elif proceso == "caminata":
        y = np.cumsum(rng.standard_normal(n))
    elif proceso == "ar1":
        phi = rng.uniform(0.4, 0.96)
        y = np.empty(n, dtype=np.float64)
        y[0] = rng.standard_normal()
        for t in range(1, n):
            y[t] = phi * y[t - 1] + rng.standard_normal()
    elif proceso == "senos":
        p1 = rng.uniform(4.0, 25.0)
        p2 = rng.uniform(12.0, 60.0)
        span = max(1.0, float(np.max(x) - np.min(x))) if n > 1 else 1.0
        t_norm = (x - np.min(x)) / span * max(10.0, float(n))
        y = np.sin(2.0 * np.pi * t_norm / p1) + 0.5 * np.cos(2.0 * np.pi * t_norm / p2)
        y = y + 0.25 * rng.standard_normal(n)
    elif proceso == "tendencia":
        t_u = np.linspace(0.0, 1.0, n)
        y = 3.0 * t_u + 0.5 * (t_u ** 2) + 0.3 * rng.standard_normal(n)
    elif proceso == "escalones":
        y = rng.normal(0.0, 0.1, size=n)
        if n >= 4:
            y[n // 3 : (2 * n) // 3] += 4.0
            y[(2 * n) // 3 :] -= 3.0
    elif proceso == "outliers":
        y = rng.standard_normal(n)
        if n >= 5:
            k_out = max(1, n // 25)
            pos = rng.choice(n, size=k_out, replace=False)
            y[pos] += rng.choice([-1.0, 1.0], size=k_out) * rng.uniform(6.0, 15.0, size=k_out)
    elif proceso == "enteros_empates":
        y = rng.integers(-3, 4, size=n).astype(np.float64)
    elif proceso == "constante":
        # Constante diádica exacta en binario para ejercitar el camino determinista de serie constante
        y = np.full(n, float(rng.integers(-20, 21)) * 0.25, dtype=np.float64)
    elif proceso == "casi_constante":
        if n % 2 == 0:
            y = rng.normal(0.0, 1e-12, size=n)
        else:
            y = 1.0 + rng.normal(0.0, 1e-6, size=n)
    else:
        raise ValueError(f"Proceso desconocido: {proceso}")

    return y, x


def generar_corpus_principal(semilla: int = 20261209):
    """
    Genera >= 2.200 series deterministas con etiquetas de categoría.

    Retorna
    -------
    ys : list
        Lista de series y (distintos tipos Python/NumPy/pandas).
    xs : list
        Lista de tiempos x (numéricos o temporales).
    xs_ref : list
        Lista de tiempos convertidos a float64 (solo difiere en fechas, para el oráculo).
    etiquetas : list[str]
        Categoría principal de cada serie.
    """
    rng = np.random.default_rng(semilla)
    ys, xs, xs_ref, etiquetas = [], [], [], []

    def agregar(y, x, tag, x_ref=None):
        ys.append(y)
        xs.append(x)
        xs_ref.append(x if x_ref is None else x_ref)
        etiquetas.append(tag)

    muestreos = ["regular", "jitter", "huecos", "rafagas", "log", "desordenado"]
    procesos = [
        "ruido_blanco",
        "caminata",
        "ar1",
        "senos",
        "tendencia",
        "escalones",
        "outliers",
        "enteros_empates",
        "constante",
        "casi_constante",
    ]

    # 1. Matriz amplia (muestreos x procesos x largos representativos): ~960 -> ~2.000+ series totales
    largos_base = [13, 30, 50, 100, 250, 600]
    for rep in range(16):
        for m in muestreos:
            for p in procesos:
                n = largos_base[(rep + len(m) + len(p)) % len(largos_base)]
                y, x = _serie_con_esquema(rng, n, m, p)
                agregar(y, x, f"{m}:{p}")

    # 2. Largos exactos requeridos por la especificación: 0, 1, 2, 3, 5, 6, 10, 13, 50, 100, 1000, 10000, 100000
    for n in [0, 1, 2, 3, 5, 6, 10, 13, 50, 100, 1000]:
        for m in ["regular", "jitter", "huecos", "desordenado"]:
            for p in ["ruido_blanco", "senos", "caminata", "constante", "enteros_empates"]:
                y, x = _serie_con_esquema(rng, n, m, p)
                agregar(y, x, f"largo_{n}")

    for n in [10_000, 100_000]:
        for m in ["regular", "jitter", "huecos"]:
            y, x = _serie_con_esquema(rng, n, m, "senos" if n == 10_000 else "ar1")
            agregar(y, x, f"largo_{n}")

    # 3. Duplicados exactos, casi duplicados (bajo y sobre 1e-3 * mediana) y cadenas (~240 series)
    for _ in range(60):
        n = int(rng.integers(25, 120))
        x = np.arange(n, dtype=np.float64)
        y = rng.standard_normal(n)
        # Duplicados exactos (algunos desordenados)
        x_dup = np.concatenate([x, x[:5], x[-3:]])
        y_dup = np.concatenate([y, rng.standard_normal(8)])
        perm = rng.permutation(len(x_dup))
        agregar(y_dup[perm], x_dup[perm], "dup_exacto")

        # Casi duplicados justo bajo y justo sobre TOL_DUPLICADOS * med = 1e-3
        x_casi = x.copy()
        x_casi = np.insert(x_casi, 5, x_casi[5] + 0.95e-3)   # fusiona
        x_casi = np.insert(x_casi, 12, x_casi[12] + 1.05e-3) # NO fusiona
        y_casi = rng.standard_normal(len(x_casi))
        agregar(y_casi, x_casi, "dup_umbral")

        # Cadenas de casi duplicados (múltiples saltos de 0.7e-3 -> supera tol en suma)
        cadena = x[5] + np.arange(1, 8) * 0.7e-3
        x_cad = np.sort(np.concatenate([x, cadena]))
        y_cad = rng.standard_normal(len(x_cad))
        agregar(y_cad, x_cad, "dup_cadena")

        # Todo duplicado tras fusionar (< MIN_OBSERVACIONES distintos)
        x_unico = np.full(10, 3.14)
        y_unico = rng.standard_normal(10)
        agregar(y_unico, x_unico, "dup_colapso")

    # 4. No finitos (NaN, +inf, -inf en y y x) (~120 series)
    for _ in range(120):
        n = int(rng.integers(10, 80))
        y = rng.standard_normal(n)
        x = np.sort(rng.uniform(0.0, 50.0, size=n))
        k_nf = int(rng.integers(1, max(2, n // 2)))
        pos_y = rng.choice(n, size=k_nf, replace=False)
        pos_x = rng.choice(n, size=max(1, k_nf // 2), replace=False)
        y[pos_y] = rng.choice([np.nan, np.inf, -np.inf], size=len(pos_y))
        x[pos_x] = rng.choice([np.nan, np.inf, -np.inf], size=len(pos_x))
        agregar(y, x, "no_finitos")

    # 5. Regímenes de J/N (~1, entre 10 y 1000, y > 1000) (~150 series)
    for _ in range(50):
        # J/N entre JN_AVISO (10) y JN_MAXIMO (1000)
        n = 60
        x = np.arange(n, dtype=np.float64) * 0.1
        x[-1] += rng.uniform(150.0, 350.0)  # dt_ref = 0.1 -> J ~ 1500..3500 -> J/N ~ 25..60
        y = np.sin(0.5 * np.arange(n)) + 0.1 * rng.standard_normal(n)
        agregar(y, x, "jn_aviso")

        # J/N justo sobre JN_MAXIMO (1000)
        x_m = np.arange(40, dtype=np.float64) * 0.01
        x_m[-1] += rng.uniform(500.0, 800.0)
        y_m = rng.standard_normal(40)
        agregar(y_m, x_m, "jn_maximo")

        # J/N ~ 1
        x_1 = np.arange(50, dtype=np.float64)
        y_1 = rng.standard_normal(50)
        agregar(y_1, x_1, "jn_uno")

    # 6. Ramas y centinelas específicos de los 22 features (~120 series)
    for k in range(20):
        # 6a. Lomb-Scargle a ambos lados de LS_MAX_EXACTO = 20_000_000
        # N * nfft <= 20M vs > 20M:
        # Ej: N=2500, nfft=8192 -> N*nfft = 20,480,000 (> 20M, método rápido)
        # Ej: N=2400, nfft=8192 -> N*nfft = 19,660,800 (<= 20M, método exacto)
        if k < 3:
            n_ex = 2400
            x_ex = np.arange(n_ex, dtype=np.float64)
            x_ex[-1] += 3000.0  # J ~ 5400 -> nfft = 8192 -> 2400*8192 = 19.66M <= 20M
            y_ex = np.sin(0.2 * np.arange(n_ex)) + 0.2 * rng.standard_normal(n_ex)
            agregar(y_ex, x_ex, "ls_exacto_borde")

            n_rap = 2500
            x_rap = np.arange(n_rap, dtype=np.float64)
            x_rap[-1] += 3000.0  # J ~ 5500 -> nfft = 8192 -> 2500*8192 = 20.48M > 20M
            y_rap = np.sin(0.2 * np.arange(n_rap)) + 0.2 * rng.standard_normal(n_rap)
            agregar(y_rap, x_rap, "ls_rapido_borde")

            # LS rápido con muchos gaps para forzar potencias negativas/no finitas reparadas
            n_gap = 2600
            x_gap = np.concatenate([
                np.arange(1300, dtype=np.float64),
                5000.0 + np.arange(1300, dtype=np.float64),
            ])
            y_gap = np.sin(0.15 * x_gap) + 0.3 * rng.standard_normal(n_gap)
            agregar(y_gap, x_gap, "ls_rapido_huecos")

        # 6b. Sin cruce bajo 1/e en S-ACF ni mínimo local (tendencia monótona / pendiente pura)
        n_m = 40 + k
        x_m = np.arange(n_m, dtype=np.float64)
        y_m = np.linspace(-1.0, 1.0, n_m) + 1e-4 * rng.standard_normal(n_m)
        agregar(y_m, x_m, "sacf_sin_cruce")

        # 6c. Todas las observaciones bajo la media (imposible en z-score salvo N=2 simétrico? No: N=2 tiene uno >0 y uno <0;
        # pero en diff_longstretch0 todas crecientes -> sin rachas de diff <= 0 -> 0.0!)
        y_crec = np.arange(20 + k, dtype=np.float64) ** 2 + 0.5
        agregar(y_crec, np.arange(20 + k, dtype=np.float64), "diff_todas_positivas")

        # 6d. Residuos nulos en Wang (N=5 con distintos valores)
        agregar(rng.standard_normal(5), np.sort(rng.uniform(0, 10, 5)), "wang_n5")

        # 6e. FluctAnal: pocas escalas (< 12) y escalas con baja cobertura
        agregar(rng.standard_normal(20), np.arange(20, dtype=np.float64), "fluct_corto")
        x_cob = np.concatenate([np.arange(12, dtype=np.float64), 100.0 + np.arange(12, dtype=np.float64)])
        agregar(rng.standard_normal(24), x_cob, "fluct_baja_cobertura")

        # 6f. Embed2 con sd < 0.001 (alternancia perfecta -> distancias constantes -> sd = 0 -> 0.0)
        y_alt = np.tile([1.0, -1.0], 20)
        agregar(y_alt, np.arange(40, dtype=np.float64), "embed2_sd_cero")

        # 6g. TransitionMatrix sin pares resueltos (primer cero en J con hueco gigante? No: dt_ref muy chico y tau grande)
        x_tm = np.array([0.0, 1.0, 2.0, 20.0, 21.0, 22.0])
        y_tm = np.array([-3.0, -2.0, -1.0, 1.0, 2.0, 3.0])
        agregar(y_tm, x_tm, "tm_hueco")

        # 6h. OutlierInclude cuando max(y) < 0.01 no aplica en z-score, pero max muy chico con outliers asimétricos:
        # cola negativa enorme -> cola positiva pequeña (< 2% sobre 0)
        y_asym = np.concatenate([np.full(50, 0.2), [-7.0]])
        agregar(y_asym, np.arange(51, dtype=np.float64), "outlier_asimetrico")

        # 6i. mean1_tauresrat con residuos nulos (serie exponencial o lineal con dt constante -> e constante -> NaN)
        agregar(np.arange(30, dtype=np.float64), np.arange(30, dtype=np.float64), "tauresrat_lineal")

    # 6j. Cobertura adicional de ramas puntuales:
    # - DN_OutlierInclude_p con maximo < 0.01 -> 0.0
    agregar(
        np.concatenate([np.full(10500, 1.0), [-10500.0]]),
        np.arange(10501, dtype=np.float64),
        "outlier_max_bajo_001",
    )
    # - CO_HistogramAMI_even_2_5_T con i.size == 0 -> NaN (N=2)
    agregar(np.array([-1.0, 2.0]), np.array([0.0, 5.0]), "ami_sin_pares")
    # - DN_HistogramMode_5 y 10 con empate modal exacto
    agregar(np.array([-2.0, -2.0, -1.0, 1.0, 2.0, 2.0]), np.arange(6, dtype=np.float64), "hist_empate_modal")

    # 7. Diversidad de tipos de entrada (listas, enteros, uint, bool, float16/32, Series, datetime64, Timestamp, timedelta64)
    for k in range(15):
        n = 40 + k * 3
        y_base = rng.standard_normal(n)
        x_base = np.sort(rng.uniform(0.0, 100.0, size=n))

        # Listas Python
        agregar(y_base.tolist(), x_base.tolist(), "tipo_lista")
        # Enteros con signo y sin signo
        agregar(rng.integers(-50, 50, size=n, dtype=np.int32), np.arange(n, dtype=np.uint64) * 2, "tipo_int_uint")
        # Bool
        agregar(rng.integers(0, 2, size=n).astype(bool), np.arange(n, dtype=np.int16), "tipo_bool")
        # float16 y float32
        agregar(y_base.astype(np.float16), x_base.astype(np.float32), "tipo_f16_f32")
        # pandas Series numérica
        agregar(pd.Series(y_base), pd.Series(x_base), "tipo_pd_series")

        # datetime64[ns] con NaT (referencia recibe int64 desplazado en float64)
        base_ns = np.datetime64("2020-01-01T00:00:00", "ns")
        offs_ns = np.sort(rng.integers(0, 10_000_000, size=n, dtype=np.int64))
        x_dt64 = base_ns + offs_ns.astype("timedelta64[ns]")
        x_dt64_ref = (offs_ns - offs_ns[0]).astype(np.float64)
        if k % 3 == 0:
            x_dt64 = x_dt64.copy()
            x_dt64[3] = np.datetime64("NaT", "ns")
            x_dt64_ref = x_dt64_ref.copy()
            x_dt64_ref[3] = np.nan
        agregar(y_base, x_dt64, "tipo_datetime64", x_ref=x_dt64_ref)

        # timedelta64[us]
        offs_us = np.sort(rng.integers(100, 50_000, size=n, dtype=np.int64))
        x_td64 = offs_us.astype("timedelta64[us]")
        x_td64_ref = (offs_us - offs_us[0]).astype(np.float64)
        agregar(y_base, x_td64, "tipo_timedelta64", x_ref=x_td64_ref)

        # Lista de pd.Timestamp (incluyendo NaT) y DatetimeIndex con tz
        ts_list = [pd.Timestamp(int(base_ns.astype(np.int64) + o), unit="ns") for o in offs_ns]
        ts_ref = (offs_ns - offs_ns[0]).astype(np.float64)
        if k % 2 == 0:
            ts_list[5] = pd.NaT
            ts_ref[5] = np.nan
        agregar(y_base, ts_list, "tipo_pd_timestamp", x_ref=ts_ref)

        dti = pd.DatetimeIndex(ts_list, tz="UTC") if k % 2 == 1 else pd.Series(pd.DatetimeIndex(ts_list))
        agregar(y_base, dti, "tipo_pd_datetimeindex", x_ref=ts_ref)

    # 8. Casos de la sección 7 de DECISIONES.md corregidos por decisión del autor.
    #    Van al final y sin usar rng, para no alterar las series anteriores.
    #    Valores esperados en tests/test_casos_autor.py.
    for y_caso, x_caso, tag in casos_autor_corpus():
        agregar(y_caso, x_caso, tag)

    return ys, xs, xs_ref, etiquetas


# Serie cuyo máximo normalizado es exactamente 2.76: int(2.76 / 0.01 + 1) = 277
# y 276 * 0.01 = 2.7600000000000002 > 2.76 (umbral fantasma de DN_OutlierInclude_p).
Y_UMBRAL_FANTASMA = [
    -1.53, -0.478, -0.979, -0.809, 1.061, -0.808, -0.033, 0.884, -0.584, -0.112,
    0.11, 0.064, -1.225, 0.076, 1.359, -1.547, 0.859, 0.119, -0.641, 2.6837110377758684,
    0.762, -1.199, 0.075, 0.577, -0.189, 0.683, -0.067, 0.667, 1.439, -0.676,
]


def casos_autor_corpus():
    """
    Ejemplos reproducibles de los problemas 1 a 4 (y del caso de media o
    desviación no finitas) que se evalúan con tol_duplicados por defecto y sin
    advertencias de NumPy en la referencia, por lo que entran al corpus.
    Devuelve una lista de (y, x, etiqueta).
    """
    return [
        # Problema 1: constante no diádica; y.std(ddof=1) ~ 2.8e-17 en lugar de 0
        (np.full(50, 0.1), np.arange(50, dtype=np.float64), "autor_p1_constante_0_1"),
        (np.full(3, 0.1), np.arange(3, dtype=np.float64), "autor_p1_constante_0_1_n3"),
        # Caso 2: desviación infinita (antes: serie de ceros con features numéricos)
        (np.array([1e308, -1e308, 1e308, -1e308, 1e308, -1e308]),
         np.arange(6, dtype=np.float64), "autor_c2_desviacion_inf"),
        # Caso 2: media infinita (antes: marcada como constante)
        (np.array([1e308, 1.5e308, 1.2e308, 1.7e308]),
         np.arange(4, dtype=np.float64), "autor_c2_media_inf"),
        # Problema 2: dt_ref = 0 tras normalizar (1e20 absorbe 0, 1, 2 y 3)
        (np.array([1.0, -1.0, 2.0, -2.0, 0.5]), np.array([-1e20, 0.0, 1.0, 2.0, 3.0]),
         "autor_p2_dt_ref_cero"),
        # Problema 2: dt_ref subnormal, 1 / dt_ref desborda y J = inf
        (np.array([1.0, -1.0, 2.0, -2.0, 0.5]), np.array([0.0, 1e-320, 2e-320, 3e-320, 1.0]),
         "autor_p2_J_infinito"),
        # Problema 3: T / tau >> 2^63 en FluctAnal (J finito > INT64_MAX: J/N > 1000)
        (np.array([1.0, -1.0, 2.0, -2.0, 0.5, 3.0, -3.0]),
         np.array([0.0, 1e-25, 2e-25, 3e-25, 4e-25, 5e-25, 1.0]), "autor_p3_fluct_int64"),
        # Problema 4: umbral fantasma en DN_OutlierInclude_p
        (np.array(Y_UMBRAL_FANTASMA), np.arange(30, dtype=np.float64), "autor_p4_umbral_fantasma"),
    ]


def generar_corpus_lento(semilla: int = 999):
    """Genera una serie irregular de 1.000.000 de observaciones."""
    rng = np.random.default_rng(semilla)
    n = 1_000_000
    x = np.cumsum(rng.uniform(0.5, 1.5, size=n))
    y = np.sin(2.0 * np.pi * x / 50.0) + 0.4 * rng.standard_normal(n)
    return [y], [x]
