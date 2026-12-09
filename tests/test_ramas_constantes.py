"""Pruebas de ramas, centinelas, captura de errores C y recompilación de constantes."""

import json
import pathlib
import subprocess
import sys
import tempfile
import unittest
import warnings

import numpy as np

import tcatch
from tests.utilidades_test import ref, requiere_oraculo


# Programa del subproceso de test_rama_fluct_perfil_ponderado_recompilado:
# carga la librería recompilada con ctypes, evalúa eval_fluct en cada serie y
# devuelve (código de retorno, DFA, R/S). Solo usa la biblioteca estándar.
_PROGRAMA_EVAL_FLUCT = r"""
import ctypes
import json
import sys

datos = json.load(sys.stdin)
lib = ctypes.CDLL(datos["lib"])
lib.eval_fluct.argtypes = [
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double),
    ctypes.c_int64,
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double),
]
lib.eval_fluct.restype = ctypes.c_int

salida = []
for y_hex, x_hex in zip(datos["ys"], datos["xs"]):
    n = len(y_hex)
    y = (ctypes.c_double * n)(*[float.fromhex(v) for v in y_hex])
    x = (ctypes.c_double * n)(*[float.fromhex(v) for v in x_hex])
    out_d = ctypes.c_double()
    out_r = ctypes.c_double()
    rc = lib.eval_fluct(y, x, n, ctypes.byref(out_d), ctypes.byref(out_r))
    salida.append([rc, out_d.value.hex(), out_r.value.hex()])
json.dump(salida, sys.stdout)
"""


def _eval_fluct_en_subproceso(lib_path, ys, xs):
    """Evalúa eval_fluct de lib_path en otro proceso: [(rc, dfa, rs), ...]."""
    entrada = {
        "lib": str(lib_path),
        "ys": [[float(v).hex() for v in y] for y in ys],
        "xs": [[float(v).hex() for v in x] for x in xs],
    }
    proc = subprocess.run(
        [sys.executable, "-I", "-c", _PROGRAMA_EVAL_FLUCT],
        input=json.dumps(entrada),
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"El subproceso que carga {lib_path} terminó con código {proc.returncode}:\n"
            f"{proc.stderr}"
        )
    return [
        (rc, float.fromhex(dfa), float.fromhex(rs))
        for rc, dfa, rs in json.loads(proc.stdout)
    ]


def _series_centinelas():
    """Series que recorren ramas críticas y valores centinela del núcleo C."""
    rng = np.random.default_rng(2026)
    # 1. LS exacto vs LS rápido (a ambos lados de LS_MAX_EXACTO = 20_000_000)
    x_ex = np.arange(2400, dtype=np.float64)
    x_ex[-1] += 3000.0
    y_ex = np.sin(0.2 * np.arange(2400)) + 0.1 * rng.standard_normal(2400)

    x_rap = np.arange(2500, dtype=np.float64)
    x_rap[-1] += 3000.0
    y_rap = np.sin(0.2 * np.arange(2500)) + 0.1 * rng.standard_normal(2500)

    # 2. Menos de FLUCT_MIN_ESCALAS (N=20 -> M=10 -> <12 escalas -> NaN)
    y_corta = rng.standard_normal(20)
    x_corta = np.arange(20, dtype=np.float64)

    # 3. Desviación no finita: (1e200)^2 desborda. Antes de la decisión del
    #    autor (DECISIONES.md, sección 7) esta serie se convertía en ceros y
    #    su S-ACF NaN llegaba al centinela J; ahora es una serie inválida.
    x_mono = np.arange(5, dtype=np.float64)
    y_mono = np.array([-1e200, 1e200, -1e200, 1e200, -1e200])

    # 4. Wang con N=5 (matriz rango deficiente, residuos nulos -> 0.0)
    y_w5 = np.array([1.0, -2.0, 3.0, -1.0, 0.5])
    x_w5 = np.array([0.0, 0.2, 0.4, 0.7, 1.0])

    # 5. OutlierInclude con max(y_norm) < 0.01 -> 0.0 en rama positiva
    y_out_bajo = np.concatenate([np.full(10500, 1.0), [-10500.0]])
    x_out_bajo = np.arange(10501, dtype=np.float64)

    # 6. TransitionMatrix sin pares resueltos
    x_tm = np.array([0.0, 1.0, 2.0, 20.0, 21.0, 22.0])
    y_tm = np.array([-3.0, -2.0, -1.0, 1.0, 2.0, 3.0])

    # 7. S-ACF sin mínimo local interior (centinela J = 2 en CO_FirstMin_ac_T)
    y_sin_min = np.array([-1.0, 2.0])
    x_sin_min = np.array([0.0, 5.0])

    ys = [y_ex, y_rap, y_corta, y_mono, y_w5, y_out_bajo, y_tm, y_sin_min]
    xs = [x_ex, x_rap, x_corta, x_mono, x_w5, x_out_bajo, x_tm, x_sin_min]
    return ys, xs


class TestRamasYConstantes(unittest.TestCase):
    def test_centinelas_y_ramas_criticas_c(self):
        ys, xs = _series_centinelas()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            rc = tcatch.calcular_features(ys, xs, n_jobs=2)

        # Verificación puntual de valores centinela esperados
        self.assertTrue(np.isnan(rc["SC_FluctAnal_2_dfa_50_1_2_logi_prop_r1_T"][2]))
        for nombre in tcatch.FEATURES:
            self.assertTrue(np.isnan(rc[nombre][3]), f"{nombre} serie 3")
        self.assertEqual(rc["CO_FirstMin_ac_T"][7], 2.0)
        self.assertEqual(rc["PD_PeriodicityWang_th0_01_T"][4], 0.0)
        self.assertEqual(rc["DN_OutlierInclude_p_001_mdrmd_T"][5], 0.0)

    @requiere_oraculo
    def test_centinelas_y_ramas_criticas(self):
        ys, xs = _series_centinelas()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            rc = tcatch.calcular_features(ys, xs, n_jobs=2)
            rp = ref.calcular_features(ys, xs)

        for nombre in tcatch.FEATURES:
            c, p = rc[nombre], rp[nombre]
            for i in range(len(ys)):
                if np.isnan(p[i]):
                    self.assertTrue(np.isnan(c[i]), f"{nombre} serie {i}")
                else:
                    self.assertLessEqual(
                        abs(c[i] - p[i]),
                        1e-9 + 1e-6 * abs(p[i]),
                        f"{nombre} serie {i}: c={c[i]}, p={p[i]}",
                    )
        self.assertEqual(rp["CO_FirstMin_ac_T"][7], 2.0)

    @requiere_oraculo
    def test_captura_error_en_reporte_c(self):
        # Caso en el que la referencia lanza ValueError en Embed2 (dt_norm ~ 1e-308 -> d=inf -> NaN en ceil)
        x_colapso = np.array([0.0, 1e-308, 1.0, 2.0, 3.0, 4.0, 5.0])
        y_colapso = np.array([0.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0])

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            rc, rep_c = tcatch.calcular_features(
                [y_colapso], [x_colapso], tol_duplicados=0.0, con_reporte=True
            )
            rp, rep_p = ref.calcular_features(
                [y_colapso], [x_colapso], tol_duplicados=0.0, con_reporte=True
            )

        self.assertTrue(len(rep_p["errores"]) >= 1)
        self.assertTrue(np.isnan(rc["CO_Embed2_Dist_tau_d_expfit_meandiff_T"][0]))
        self.assertTrue(np.isnan(rp["CO_Embed2_Dist_tau_d_expfit_meandiff_T"][0]))
        for err_p in rep_p["errores"]:
            self.assertTrue(np.isnan(rc[err_p["feature"]][err_p["serie"]]))
            matching = [
                e for e in rep_c["errores"]
                if e["serie"] == err_p["serie"] and e["feature"] == err_p["feature"]
            ]
            self.assertEqual(len(matching), 1)
            self.assertEqual(matching[0]["tipo"], "ERR_CONVERSION_ENTERO")
            self.assertTrue(len(matching[0]["mensaje"]) > 0)

    @requiere_oraculo
    def test_rama_fluct_perfil_ponderado_recompilado(self):
        """Compila la librería C con FLUCT_PERFIL_PONDERADO=1 y FLUCT_VALOR_CORTO=0.0 y compara."""
        raiz = pathlib.Path(__file__).resolve().parent.parent
        c_dir = raiz / "src" / "tcatch" / "c"
        fuentes = [
            str(c_dir / "tcatch_util.c"),
            str(c_dir / "tcatch_preproc.c"),
            str(c_dir / "tcatch_sacf.c"),
            str(c_dir / "tcatch_fluct.c"),
            str(c_dir / "tcatch_lombscargle.c"),
            str(c_dir / "tcatch_features.c"),
        ]

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            wrapper_c = tmp_path / "fluct_test_bridge.c"
            wrapper_c.write_text(
                '#include "tcatch_interno.h"\n'
                "int eval_fluct(const double *y, const double *x, int64_t n, "
                "double *out_dfa, double *out_rs) {\n"
                "    tc_workspace ws;\n"
                "    tc_ws_init(&ws);\n"
                "    tc_serie_entrada ent = {y, x, NULL, n, 0, 0};\n"
                "    tc_reporte_serie rep;\n"
                "    int err = 0;\n"
                "    if (!tc_preprocesar_serie(&ws, &ent, TOL_DUPLICADOS, &rep, &err)) {\n"
                "        tc_ws_liberar(&ws);\n"
                "        return -1;\n"
                "    }\n"
                "    *out_dfa = tc_calcular_feature(&ws, TC_FEAT_SC_FLUCT_DFA, &err);\n"
                "    *out_rs = tc_calcular_feature(&ws, TC_FEAT_SC_FLUCT_RSRANGE, &err);\n"
                "    tc_ws_liberar(&ws);\n"
                "    return err;\n"
                "}\n",
                encoding="utf-8",
            )
            ext = ".dylib" if sys.platform == "darwin" else (".dll" if sys.platform == "win32" else ".so")
            so_path = tmp_path / f"libfluct_pond{ext}"
            cc = "clang" if sys.platform == "darwin" else "gcc"
            cmd = [
                cc,
                "-shared",
                "-fPIC",
                "-O2",
                "-std=c11",
                "-fno-fast-math",
                "-ffp-contract=off",
                "-DFLUCT_PERFIL_PONDERADO=1",
                "-DFLUCT_VALOR_CORTO=0.0",
                f"-I{c_dir}",
                *fuentes,
                str(wrapper_c),
                "-lm",
                "-o",
                str(so_path),
            ]
            env = None
            if sys.platform == "darwin":
                import os

                sdk = pathlib.Path("/Library/Developer/CommandLineTools/SDKs/MacOSX26.5.sdk")
                if sdk.exists():
                    env = dict(os.environ, SDKROOT=str(sdk))
            subprocess.run(cmd, check=True, env=env)

            rng = np.random.default_rng(321)
            ys = [rng.standard_normal(20), np.cumsum(rng.standard_normal(200))]
            xs = [
                np.arange(20, dtype=np.float64),
                np.cumsum(rng.uniform(0.3, 2.5, size=200)),
            ]

            orig_pond = ref.FLUCT_PERFIL_PONDERADO
            orig_corto = ref.FLUCT_VALOR_CORTO
            try:
                ref.FLUCT_PERFIL_PONDERADO = True
                ref.FLUCT_VALOR_CORTO = 0.0
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    rp = ref.calcular_features(
                        ys,
                        xs,
                        features=[
                            "SC_FluctAnal_2_dfa_50_1_2_logi_prop_r1_T",
                            "SC_FluctAnal_2_rsrange_50_1_logi_prop_r1_T",
                        ],
                    )
            finally:
                ref.FLUCT_PERFIL_PONDERADO = orig_pond
                ref.FLUCT_VALOR_CORTO = orig_corto

            # La librería se carga en un subproceso: en Windows una DLL cargada
            # no se puede borrar, y TemporaryDirectory fallaba al limpiar con
            # PermissionError. Al terminar el subproceso la DLL queda
            # descargada. Los valores viajan como float.hex (sin pérdida).
            resultados_c = _eval_fluct_en_subproceso(so_path, ys, xs)
            self.assertEqual(len(resultados_c), len(ys))

            for idx, (rc, c_dfa, c_rs) in enumerate(resultados_c):
                self.assertEqual(rc, 0)
                p_dfa = rp["SC_FluctAnal_2_dfa_50_1_2_logi_prop_r1_T"][idx]
                p_rs = rp["SC_FluctAnal_2_rsrange_50_1_logi_prop_r1_T"][idx]
                self.assertLessEqual(abs(c_dfa - p_dfa), 1e-9 + 1e-6 * abs(p_dfa))
                self.assertLessEqual(abs(c_rs - p_rs), 1e-9 + 1e-6 * abs(p_rs))


if __name__ == "__main__":
    unittest.main()
