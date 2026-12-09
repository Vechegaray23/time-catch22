"""Pruebas de equivalencia numérica y de reporte frente al oráculo tcatch.py."""

import unittest
import warnings

import numpy as np

import tcatch
from tests.corpus import generar_corpus_lento, generar_corpus_principal
from tests.referencia import tcatch as ref
from tests.utilidades_test import slow_mark


class TestEquivalenciaCorpus(unittest.TestCase):
    """Compara la implementación en C contra la referencia sobre >= 2.000 series."""

    def test_equivalencia_corpus_completo(self):
        ys, xs, xs_ref, tags = generar_corpus_principal()
        self.assertGreaterEqual(len(ys), 2000)

        with warnings.catch_warnings(record=True) as w_c:
            warnings.simplefilter("always")
            res_c, rep_c = tcatch.calcular_features(ys, xs, con_reporte=True, n_jobs=4)

        with warnings.catch_warnings(record=True) as w_p:
            warnings.simplefilter("always")
            res_p, rep_p = ref.calcular_features(ys, xs_ref, con_reporte=True)

        self.assertEqual(list(res_c.keys()), list(tcatch.FEATURES))
        self.assertEqual(list(res_p.keys()), list(tcatch.FEATURES))

        # Advertencias equivalentes
        rw_c = [str(w.message) for w in w_c if issubclass(w.category, RuntimeWarning)]
        rw_p = [str(w.message) for w in w_p if issubclass(w.category, RuntimeWarning)]
        self.assertEqual(rw_c, rw_p)

        # Reportes por serie
        self.assertEqual(len(rep_c["series"]), len(ys))
        self.assertEqual(len(rep_p["series"]), len(ys))
        for i, (sc, sp) in enumerate(zip(rep_c["series"], rep_p["series"])):
            for k in (
                "serie",
                "n_entrada",
                "n_no_finitos",
                "n_duplicados_exactos",
                "n_casi_duplicados",
                "n_final",
                "aviso",
                "motivo",
            ):
                self.assertEqual(sc[k], sp[k], f"serie {i} ({tags[i]}), campo {k}")
            if np.isnan(sp["J_N"]):
                self.assertTrue(np.isnan(sc["J_N"]), f"serie {i} ({tags[i]}) J_N NaN")
            else:
                self.assertLessEqual(
                    abs(sc["J_N"] - sp["J_N"]),
                    1e-9 + 1e-6 * abs(sp["J_N"]),
                    f"serie {i} ({tags[i]}) J_N",
                )

        # Criterio numérico por feature: >= 99.9 % dentro de 1e-9 + 1e-6 * |p|
        for nombre in tcatch.FEATURES:
            c = res_c[nombre]
            p = res_p[nombre]
            both_nan = np.isnan(c) & np.isnan(p)
            finite_both = np.isfinite(c) & np.isfinite(p)
            ok = np.zeros(len(ys), dtype=bool)
            ok[both_nan] = True
            ok[finite_both] = np.abs(c[finite_both] - p[finite_both]) <= (
                1e-9 + 1e-6 * np.abs(p[finite_both])
            )
            frac = float(np.mean(ok))
            self.assertGreaterEqual(
                frac,
                0.999,
                f"{nombre}: {frac * 100:.3f}% (< 99.9%), fallos={np.flatnonzero(~ok)[:5]}",
            )

    @slow_mark
    def test_serie_un_millon_equivalencia(self):
        ys, xs = generar_corpus_lento()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            res_c, rep_c = tcatch.calcular_features(ys, xs, con_reporte=True, n_jobs=1)
            res_p, rep_p = ref.calcular_features(ys, xs, con_reporte=True)

        self.assertEqual(rep_c["series"][0]["n_final"], rep_p["series"][0]["n_final"])
        for nombre in tcatch.FEATURES:
            c = res_c[nombre][0]
            p = res_p[nombre][0]
            if np.isnan(p):
                self.assertTrue(np.isnan(c), nombre)
            else:
                self.assertLessEqual(
                    abs(c - p), 1e-9 + 1e-6 * abs(p), f"1M {nombre}: c={c}, p={p}"
                )


if __name__ == "__main__":
    unittest.main()
