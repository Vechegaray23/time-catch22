"""Benchmark de tcatch (C) frente a la referencia en Python (tcatch.py)."""

import sys
import time
import warnings

import numpy as np

sys.path.insert(0, "src")

import tcatch
from tests.referencia import tcatch as ref


def medir_categorias():
    rng = np.random.default_rng(2026)

    categorias = {}

    # 1. Cortas regulares (200 series x N=50)
    categorias["Cortas regulares (200x50)"] = (
        [rng.standard_normal(50) for _ in range(200)],
        [np.arange(50, dtype=np.float64) for _ in range(200)],
    )

    # 2. Medianas irregulares con jitter (100 series x N=500)
    categorias["Medianas jitter (100x500)"] = (
        [np.sin(0.1 * np.arange(500)) + 0.3 * rng.standard_normal(500) for _ in range(100)],
        [np.cumsum(rng.uniform(0.5, 1.5, size=500)) for _ in range(100)],
    )

    # 3. Largas regulares (10 series x N=10.000)
    categorias["Largas regulares (10x10.000)"] = (
        [np.sin(0.05 * np.arange(10_000)) + 0.5 * rng.standard_normal(10_000) for _ in range(10)],
        [np.arange(10_000, dtype=np.float64) for _ in range(10)],
    )

    # 4. Huecos e irregulares (20 series x N=1.000)
    ys_h, xs_h = [], []
    for _ in range(20):
        x = np.arange(1000, dtype=np.float64)
        x[400:] += 2000.0
        ys_h.append(rng.standard_normal(1000))
        xs_h.append(x)
    categorias["Huecos grandes (20x1.000)"] = (ys_h, xs_h)

    # 5. Ráfagas (20 series x N=500)
    ys_r, xs_r = [], []
    for _ in range(20):
        centros = np.sort(rng.uniform(0, 500, size=8))
        x = centros[rng.integers(0, 8, size=500)] + rng.normal(0, 0.02, size=500)
        ys_r.append(rng.standard_normal(500))
        xs_r.append(x)
    categorias["Ráfagas (20x500)"] = (ys_r, xs_r)

    # 6. Lomb-Scargle exacto (N=2.400, nfft=8.192 -> N*nfft = 19.66M <= 20M)
    x_ex = np.arange(2400, dtype=np.float64)
    x_ex[-1] += 3000.0
    y_ex = np.sin(0.2 * np.arange(2400)) + 0.2 * rng.standard_normal(2400)
    categorias["LS exacto borde (2x2.400)"] = ([y_ex, y_ex], [x_ex, x_ex])

    # 7. Lomb-Scargle rápido (N=2.500, nfft=8.192 -> N*nfft = 20.48M > 20M)
    x_rap = np.arange(2500, dtype=np.float64)
    x_rap[-1] += 3000.0
    y_rap = np.sin(0.2 * np.arange(2500)) + 0.2 * rng.standard_normal(2500)
    categorias["LS rápido borde (2x2.500)"] = ([y_rap, y_rap], [x_rap, x_rap])

    # 8. J/N alto (> 1000, omite features de grilla)
    x_jn = np.arange(500, dtype=np.float64) * 0.001
    x_jn[-1] += 600.0
    categorias["J/N > 1000 (50x500)"] = (
        [rng.standard_normal(500) for _ in range(50)],
        [x_jn for _ in range(50)],
    )

    print("=== Comparación n_jobs=1 vs referencia Python ===")
    print(f"{'Categoría':32s} | {'Ref (s)':>8s} | {'C n=1 (s)':>9s} | {'Aceleración':>11s}")
    print("-" * 70)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for nombre, (ys, xs) in categorias.items():
            t0 = time.perf_counter()
            ref.calcular_features(ys, xs)
            t_ref = time.perf_counter() - t0

            t0 = time.perf_counter()
            tcatch.calcular_features(ys, xs, n_jobs=1)
            t_c = time.perf_counter() - t0

            speedup = t_ref / t_c if t_c > 0 else float("inf")
            print(f"{nombre:32s} | {t_ref:8.4f} | {t_c:9.4f} | {speedup:10.2f}x")


def medir_escalamiento():
    rng = np.random.default_rng(999)
    n_series = 50_000
    largo = 100
    y_plano = rng.standard_normal(n_series * largo)
    x_base = np.arange(largo, dtype=np.float64)
    x_plano = np.broadcast_to(x_base, (n_series, largo)).ravel().copy()
    largos = np.full(n_series, largo, dtype=np.int64)

    ys_lista = [y_plano[i * largo : (i + 1) * largo] for i in range(n_series)]
    xs_lista = [x_base for _ in range(n_series)]

    print("\n=== Escalamiento con n_jobs (50.000 series x 100 puntos) ===")
    print(f"{'Modo':26s} | {'Tiempo (s)':>10s} | {'Speedup vs n=1':>14s}")
    print("-" * 58)

    t0 = time.perf_counter()
    tcatch.calcular_features_plano(y_plano, x_plano, largos=largos, n_jobs=1)
    t1 = time.perf_counter() - t0
    print(f"{'Plano n_jobs=1':26s} | {t1:10.4f} | {'1.00x':>14s}")

    for nj in (2, 4, 8, -1):
        t0 = time.perf_counter()
        tcatch.calcular_features_plano(y_plano, x_plano, largos=largos, n_jobs=nj)
        tn = time.perf_counter() - t0
        print(f"{f'Plano n_jobs={nj}':26s} | {tn:10.4f} | {t1 / tn:13.2f}x")

    t0 = time.perf_counter()
    tcatch.calcular_features(ys_lista, xs_lista, n_jobs=-1)
    tl = time.perf_counter() - t0
    print(f"{'Lista n_jobs=-1':26s} | {tl:10.4f} | {t1 / tl:13.2f}x")


if __name__ == "__main__":
    medir_categorias()
    medir_escalamiento()
