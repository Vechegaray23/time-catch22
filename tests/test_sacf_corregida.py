"""
Corrección de la S-ACF de la versión 0.2.0 (DECISIONES.md, sección 10).

- Cada lag de la S-ACF se divide por el peso medio w̄_j de sus pares.
- FirstMin, fmmi y PeriodicityWang exigen una prominencia mínima de
  SACF_PROMINENCIA * irregularidad, con irregularidad = mediana de 1 - w̄_j en
  los lags 1 .. SACF_LAGS_IRREGULARIDAD. Con muestreo regular vale 0.
- f1ecac, FirstMin, fmmi y PeriodicityWang se acotan en N.
- PeriodicityWang devuelve el lag del pico, como catch22.
"""

import unittest
import warnings

import numpy as np

import tcatch
from tests.utilidades_test import ref, requiere_oraculo

F_SACF = [
    "CO_f1ecac_T",
    "CO_FirstMin_ac_T",
    "IN_AutoMutualInfoStats_40_gaussian_fmmi_T",
    "PD_PeriodicityWang_th0_01_T",
]


def _series_irregulares(semilla, cantidad):
    """Cadencias muy irregulares (ráfagas, uniformes y Pareto) con OU o seno más ruido."""
    rng = np.random.default_rng(semilla)
    ys, xs = [], []
    for i in range(cantidad):
        n = int(rng.integers(30, 200))
        if i % 3 == 0:
            noches = rng.choice(3000, n // 2 + 1, replace=False)
            t = np.concatenate([d + rng.uniform(0, 0.05, int(rng.integers(1, 4))) for d in noches])
            t = np.sort(t)[:n]
        elif i % 3 == 1:
            t = np.sort(rng.uniform(0, 1000, n))
        else:
            t = np.cumsum(rng.pareto(1.3, n) + 0.01)
        periodo = 10 ** rng.uniform(-1, 2.5)
        if i % 2:
            y = np.sin(2 * np.pi * t / periodo) + rng.uniform(0.1, 1) * rng.standard_normal(len(t))
        else:
            y = np.cumsum(rng.standard_normal(len(t)))
        ys.append(y)
        xs.append(t)
    return ys, xs


class TestSacfCorregida(unittest.TestCase):
    def test_constantes_exportadas(self):
        self.assertEqual(tcatch.SACF_PROMINENCIA, 0.25)
        self.assertEqual(tcatch.SACF_LAGS_IRREGULARIDAD, 40)
        for attr in ("SACF_PROMINENCIA", "SACF_LAGS_IRREGULARIDAD"):
            with self.assertRaises(AttributeError):
                setattr(tcatch, attr, 1)

    def test_seno_regular_igual_que_catch22(self):
        # Seno de período 20 muestreado en una rejilla regular: catch22 da
        # FirstMin = 10, fmmi = 5 (primer cero de la ACF) y PeriodicityWang = 20.
        rng = np.random.default_rng(0)
        t = np.arange(300.0)
        y = np.sin(2 * np.pi * t / 20) + 0.05 * rng.standard_normal(300)
        res = tcatch.calcular_features([y], [t], features=F_SACF)
        self.assertEqual(res["CO_FirstMin_ac_T"][0], 10.0)
        self.assertEqual(res["IN_AutoMutualInfoStats_40_gaussian_fmmi_T"][0], 5.0)
        self.assertEqual(res["PD_PeriodicityWang_th0_01_T"][0], 20.0)
        self.assertAlmostEqual(res["CO_f1ecac_T"][0], 3.80, places=2)

    def test_acotados_en_n(self):
        ys, xs = _series_irregulares(7, 60)
        res, rep = tcatch.calcular_features(ys, xs, features=F_SACF, con_reporte=True)
        n = np.array([fila["n_final"] for fila in rep["series"]], dtype=float)
        for nombre in F_SACF:
            v = res[nombre]
            ok = np.isfinite(v)
            self.assertTrue(np.all(v[ok] <= n[ok]), nombre)

    @requiere_oraculo
    def test_sacf_dividida_por_peso_medio(self):
        # Serie irregular: la S-ACF de la referencia es la de Kreutzer et al.
        # (suma ponderada / suma de cuadrados) dividida por w̄_j.
        rng = np.random.default_rng(3)
        x = np.sort(rng.uniform(0, 1, 80))
        x = (x - x[0]) / (x[-1] - x[0])
        y = rng.standard_normal(80)
        y = (y - y.mean()) / y.std(ddof=1)
        dt_ref = np.median(np.diff(x))
        J = ref._n_lags_sacf(x)
        rho, w_bar = ref._sacf_y_peso_hasta(y, x, J)
        for j in (1, 2, 5, J // 2, J - 1):
            buscado = x + j * dt_ref
            dentro = np.flatnonzero(buscado <= x[-1] + 1e-6 * dt_ref)
            sel = ref._vecino_mas_cercano(x, buscado[dentro])
            w = 1 / (1 + np.abs(x[sel] - buscado[dentro]) / dt_ref)
            sin_corregir = np.sum(y[dentro] * y[sel] * w) / np.sum(y * y)
            self.assertAlmostEqual(w_bar[j], w.mean(), places=12)
            self.assertAlmostEqual(rho[j], sin_corregir / w.mean(), places=12)

    @requiere_oraculo
    def test_rejilla_regular_sin_umbral(self):
        # Con muestreo regular w̄_j = 1: la irregularidad es 0 y la S-ACF no cambia.
        rng = np.random.default_rng(4)
        x = np.linspace(0, 1, 120)
        y = rng.standard_normal(120)
        y = (y - y.mean()) / y.std(ddof=1)
        self.assertEqual(ref._irregularidad(y, x), 0.0)
        _, w_bar = ref._sacf_y_peso_hasta(y, x, 60)
        self.assertTrue(np.allclose(w_bar, 1.0, rtol=0, atol=1e-12))

    @requiere_oraculo
    def test_decision_de_minimos_por_prominencia(self):
        # Curva con un mínimo poco profundo en j = 2 y uno profundo en j = 5
        r = np.array([1.0, 0.6, 0.55, 0.62, 0.3, 0.1, 0.4, 0.5])
        self.assertTrue(ref._decidir_minimo(r, 2, 0.0, completo=True))
        self.assertFalse(ref._decidir_minimo(r, 2, 0.1, completo=True))
        self.assertTrue(ref._decidir_minimo(r, 5, 0.2, completo=True))
        self.assertFalse(ref._decidir_minimo(r, 5, 0.45, completo=True))
        # Lado derecho sin decidir al final de un prefijo incompleto
        self.assertIsNone(ref._decidir_minimo(r[:7], 5, 0.35, completo=False))

    @requiere_oraculo
    def test_c_igual_a_referencia_en_cadencias_muy_irregulares(self):
        ys, xs = _series_irregulares(11, 90)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res_c = tcatch.calcular_features(ys, xs, features=F_SACF, n_jobs=2)
            res_p = ref.calcular_features(ys, xs, features=F_SACF)
        for nombre in F_SACF:
            c, p = np.asarray(res_c[nombre]), np.asarray(res_p[nombre])
            iguales = np.isclose(c, p, rtol=1e-6, atol=1e-9) | (np.isnan(c) & np.isnan(p))
            self.assertTrue(iguales.all(), f"{nombre}: series distintas {np.flatnonzero(~iguales)[:5]}")


if __name__ == "__main__":
    unittest.main()
