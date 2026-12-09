"""Pruebas de invariancia, API pública, entrada plana y entradas extremas/fechas."""

import unittest
import warnings

import numpy as np
import pandas as pd

import tcatch
from tests.utilidades_test import ref, requiere_oraculo


class TestInvarianciaYApi(unittest.TestCase):
    def _assert_reportes_iguales(self, rep1, rep2):
        self.assertEqual(rep1["errores"], rep2["errores"])
        self.assertEqual(len(rep1["series"]), len(rep2["series"]))
        for s1, s2 in zip(rep1["series"], rep2["series"]):
            self.assertEqual(s1.keys(), s2.keys())
            for k in s1:
                if k == "J_N" and np.isnan(s1[k]) and np.isnan(s2[k]):
                    continue
                self.assertEqual(s1[k], s2[k], f"campo {k}: {s1} != {s2}")

    def setUp(self):
        rng = np.random.default_rng(12345)
        self.ys = []
        self.xs = []
        for n in [0, 1, 2, 15, 60, 150, 400, 1200]:
            if n == 0:
                self.ys.append(np.empty(0))
                self.xs.append(np.empty(0))
            else:
                x = np.cumsum(rng.uniform(0.2, 2.0, size=n))
                y = np.sin(0.25 * x) + 0.3 * rng.standard_normal(n)
                self.ys.append(y)
                self.xs.append(x)
        # Agregar una constante, una con J/N > 1000 y una con NaN
        self.ys.append(np.ones(20))
        self.xs.append(np.arange(20, dtype=np.float64))
        x_jn = np.arange(30, dtype=np.float64) * 0.01
        x_jn[-1] += 600.0
        self.ys.append(rng.standard_normal(30))
        self.xs.append(x_jn)
        self.ys.append(np.array([1.0, np.nan, 2.0, 3.0, 4.0, 5.0]))
        self.xs.append(np.array([0.0, 1.0, 2.0, 3.0, np.inf, 5.0]))

    def test_invariancia_bit_a_bit_n_jobs(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            base, rep_base = tcatch.calcular_features(
                self.ys, self.xs, con_reporte=True, n_jobs=1
            )
            for nj in (2, 4, -1, -2):
                res, rep = tcatch.calcular_features(
                    self.ys, self.xs, con_reporte=True, n_jobs=nj
                )
                self._assert_reportes_iguales(rep, rep_base)
                for nombre in tcatch.FEATURES:
                    np.testing.assert_array_equal(res[nombre], base[nombre])

    def test_invariancia_permutacion_orden(self):
        rng = np.random.default_rng(99)
        perm = rng.permutation(len(self.ys))
        ys_perm = [self.ys[i] for i in perm]
        xs_perm = [self.xs[i] for i in perm]

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            base = tcatch.calcular_features(self.ys, self.xs, n_jobs=1)
            res_perm = tcatch.calcular_features(ys_perm, xs_perm, n_jobs=4)

        for nombre in tcatch.FEATURES:
            np.testing.assert_array_equal(res_perm[nombre], base[nombre][perm])

    def test_entrada_plana_equivalencia(self):
        y_plano = np.concatenate(self.ys)
        x_plano = np.concatenate(self.xs)
        largos = np.array([len(a) for a in self.ys], dtype=np.int64)
        offsets = np.concatenate(([0], np.cumsum(largos)))

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            ref_lista, rep_lista = tcatch.calcular_features(
                self.ys, self.xs, con_reporte=True, n_jobs=2
            )
            res_largos, rep_largos = tcatch.calcular_features_plano(
                y_plano, x_plano, largos=largos, con_reporte=True, n_jobs=2
            )
            res_offsets, rep_offsets = tcatch.calcular_features_plano(
                y_plano, x_plano, offsets=offsets, con_reporte=True, n_jobs=-1
            )

        self._assert_reportes_iguales(rep_largos, rep_lista)
        self._assert_reportes_iguales(rep_offsets, rep_lista)
        for nombre in tcatch.FEATURES:
            np.testing.assert_array_equal(res_largos[nombre], ref_lista[nombre])
            np.testing.assert_array_equal(res_offsets[nombre], ref_lista[nombre])

    def test_entrada_plana_fechas_datetime64(self):
        rng = np.random.default_rng(77)
        base = np.datetime64("2024-01-01T00:00:00", "ns")
        ys = [rng.standard_normal(30), rng.standard_normal(50)]
        xs = [
            base + np.sort(rng.integers(0, 100000, size=30)).astype("timedelta64[ns]"),
            base + np.sort(rng.integers(0, 500000, size=50)).astype("timedelta64[ns]"),
        ]
        res_lista = tcatch.calcular_features(ys, xs)
        res_plano = tcatch.calcular_features_plano(
            np.concatenate(ys),
            np.concatenate(xs),
            largos=[30, 50],
            n_jobs=2,
        )
        for nombre in tcatch.FEATURES:
            np.testing.assert_array_equal(res_plano[nombre], res_lista[nombre])

    def test_excepciones_y_warnings_api(self):
        with self.assertRaises(ValueError):
            tcatch.calcular_features([[1.0, 2.0]], [[0.0, 1.0], [0.0, 1.0]])
        with self.assertRaises(KeyError):
            tcatch.calcular_features([[1.0, 2.0]], [[0.0, 1.0]], features=["NO_EXISTE"])
        with self.assertRaises(ValueError):
            tcatch.calcular_features([[1.0, 2.0]], [[0.0, 1.0]], n_jobs=0)
        with self.assertRaises(ValueError):
            tcatch.calcular_features_plano([1.0, 2.0], [0.0, 1.0])
        with self.assertRaises(ValueError):
            tcatch.calcular_features_plano(
                [1.0, 2.0], [0.0, 1.0], largos=[2], offsets=[0, 2]
            )

        with warnings.catch_warnings(record=True) as wc:
            warnings.simplefilter("always")
            tcatch.calcular_features([np.ones(10)], [np.arange(10.0)])
        self.assertEqual(len(wc), 1)
        self.assertTrue(issubclass(wc[0].category, RuntimeWarning))

    @requiere_oraculo
    def test_excepciones_y_warnings_iguales_a_referencia(self):
        with self.assertRaises(ValueError) as cm_len:
            tcatch.calcular_features([[1.0, 2.0]], [[0.0, 1.0], [0.0, 1.0]])
        with self.assertRaises(ValueError) as cm_ref:
            ref.calcular_features([[1.0, 2.0]], [[0.0, 1.0], [0.0, 1.0]])
        self.assertEqual(str(cm_len.exception), str(cm_ref.exception))

        with self.assertRaises(KeyError) as cm_k:
            tcatch.calcular_features([[1.0, 2.0]], [[0.0, 1.0]], features=["NO_EXISTE"])
        with self.assertRaises(KeyError) as cm_kref:
            ref.calcular_features([[1.0, 2.0]], [[0.0, 1.0]], features=["NO_EXISTE"])
        self.assertEqual(str(cm_k.exception), str(cm_kref.exception))

        # Texto exacto del RuntimeWarning
        with warnings.catch_warnings(record=True) as wc:
            warnings.simplefilter("always")
            tcatch.calcular_features([np.ones(10)], [np.arange(10.0)])
        with warnings.catch_warnings(record=True) as wp:
            warnings.simplefilter("always")
            ref.calcular_features([np.ones(10)], [np.arange(10.0)])
        self.assertEqual(str(wc[0].message), str(wp[0].message))

    def test_subconjunto_y_orden_features(self):
        pedido = ["SP_Summaries_welch_rect_centroid_LS", "DN_HistogramMode_5"]
        res = tcatch.calcular_features([np.sin(np.arange(40.0))], [np.arange(40.0)], features=pedido)
        self.assertEqual(list(res.keys()), pedido)

    def test_constantes_solo_lectura_y_tipos_exportados(self):
        self.assertIsInstance(tcatch.FEATURES, tuple)
        self.assertEqual(len(tcatch.FEATURES), 22)
        self.assertIsInstance(tcatch.FEATURES_GRILLA, frozenset)
        self.assertEqual(len(tcatch.FEATURES_GRILLA), 10)
        self.assertFalse(hasattr(tcatch, "registrar_feature"))
        self.assertEqual(tcatch.__version__, "0.1.0")

        for attr in ("FEATURES", "FEATURES_GRILLA", "MIN_OBSERVACIONES", "TOL_DUPLICADOS", "LS_MAX_EXACTO"):
            with self.assertRaises(AttributeError):
                setattr(tcatch, attr, 123)
            with self.assertRaises(AttributeError):
                delattr(tcatch, attr)

    def test_entradas_invalidas_y_lote_vacio(self):
        # Lote vacío
        res_vacio, rep_vacio = tcatch.calcular_features([], [], con_reporte=True)
        self.assertEqual(len(res_vacio["DN_HistogramMode_5"]), 0)
        self.assertEqual(res_vacio["DN_HistogramMode_5"].dtype, np.float64)
        self.assertEqual(rep_vacio, {"series": [], "errores": []})

        res_pl_vacio, rep_pl_vacio = tcatch.calcular_features_plano(
            np.empty(0), np.empty(0), largos=np.empty(0, dtype=np.int64), con_reporte=True
        )
        self.assertEqual(len(res_pl_vacio["DN_HistogramMode_5"]), 0)
        self.assertEqual(rep_pl_vacio, {"series": [], "errores": []})

        # Mezcla de entradas inválidas sin lanzar excepción
        ys_inv, xs_inv = self._entradas_invalidas()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            res_c, rep_c = tcatch.calcular_features(ys_inv, xs_inv, con_reporte=True)
        self.assertEqual(len(rep_c["series"]), len(ys_inv))
        for nombre in tcatch.FEATURES:
            self.assertTrue(np.all(np.isnan(res_c[nombre])))

    @staticmethod
    def _entradas_invalidas():
        ys_inv = [
            np.empty(0),
            np.ones((2, 3)),
            [1.0, 2.0, 3.0],
            ["no", "num", "erico"],
            pd.Timestamp("2020-01-01"),
        ]
        xs_inv = [
            np.empty(0),
            np.ones((2, 3)),
            [0.0, 1.0],
            [0.0, 1.0, 2.0],
            pd.Timestamp("2020-01-01"),
        ]
        return ys_inv, xs_inv

    @requiere_oraculo
    def test_entradas_invalidas_igual_que_referencia(self):
        ys_inv, xs_inv = self._entradas_invalidas()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            res_c, rep_c = tcatch.calcular_features(ys_inv, xs_inv, con_reporte=True)
            res_p, rep_p = ref.calcular_features(ys_inv, xs_inv, con_reporte=True)

        self._assert_reportes_iguales(rep_c, rep_p)
        for nombre in tcatch.FEATURES:
            self.assertTrue(np.all(np.isnan(res_c[nombre])))
            self.assertTrue(np.all(np.isnan(res_p[nombre])))


if __name__ == "__main__":
    unittest.main()
