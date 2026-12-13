"""
Casos de la sección 7 de DECISIONES.md corregidos por decisión del autor.

Cada caso fija su resultado esperado y comprueba que la implementación en C y
la referencia coincidan. También se verifica el SHA-256 de la referencia, para
detectar cualquier cambio no autorizado en tests/referencia/tcatch.py.

Las pruebas con sufijo _c verifican solo la implementación en C y corren
siempre; las que usan la referencia se saltan si astropy no está disponible
(Python 3.10, ver tests/utilidades_test.py).
"""

import hashlib
import pathlib
import unittest
import warnings

import numpy as np

import tcatch
from tests.corpus import Y_UMBRAL_FANTASMA, casos_autor_corpus
from tests.utilidades_test import ref, requiere_oraculo

RUTA_REFERENCIA = pathlib.Path(__file__).resolve().parent / "referencia" / "tcatch.py"

# SHA-256 de tests/referencia/tcatch.py con los cambios autorizados (versión 0.2.0:
# S-ACF dividida por el peso medio, prominencia mínima en los extremos, centinela
# N y PeriodicityWang en lags; ver DECISIONES.md, sección 10)
SHA256_REFERENCIA = "4c7c6196b28159ab252645ca28934be52079fd81caae7b00ce4298659c3e680a"

MOTIVO_CONSTANTE = "serie constante (desviación estándar nula)"
MOTIVO_FUERA_RANGO = "valores fuera de rango numérico (media o desviación no finita)"
MOTIVO_GRILLA = "grilla temporal degenerada tras normalizar"
MOTIVO_J_N_P3 = "J/N = 1428571428571428279025664 > 1000: features de grilla en NaN"

# Motivo esperado de cada serie de casos_autor_corpus()
MOTIVOS_ESPERADOS = {
    "autor_p1_constante_0_1": MOTIVO_CONSTANTE,
    "autor_p1_constante_0_1_n3": MOTIVO_CONSTANTE,
    "autor_c2_desviacion_inf": MOTIVO_FUERA_RANGO,
    "autor_c2_media_inf": MOTIVO_FUERA_RANGO,
    "autor_p2_dt_ref_cero": MOTIVO_GRILLA,
    "autor_p2_J_infinito": MOTIVO_GRILLA,
    "autor_p3_fluct_int64": MOTIVO_J_N_P3,
    "autor_p4_umbral_fantasma": None,
}

# Valores de la referencia ANTES de los cambios (mismo resultado esperado después)
ESPERADO_P4 = {
    "DN_OutlierInclude_p_001_mdrmd_T": 0.31034482758620685,
    "DN_OutlierInclude_n_001_mdrmd_T": -0.3793103448275862,
}
ESPERADO_P3_NO_GRILLA = {
    "SB_BinaryStats_mean_longstretch1_T": 9.999999999999995e-26,
    "SB_BinaryStats_diff_longstretch0_T": 1.0,
    "FC_LocalSimple_mean3_stderr_T": 1.2837839638439112,
    "MD_hrv_classic_pnn40_T": 0.8333333333333334,
    "DN_HistogramMode_5": -0.0329392009376166,
    "DN_HistogramMode_10": -0.013175680375046715,
    "CO_trev_1_num_T": -0.2247370798148787,
    "SB_MotifThree_quantile_hh_T": 1.3321790402101221,
    "DN_OutlierInclude_p_001_mdrmd_T": -1.0,
    "DN_OutlierInclude_n_001_mdrmd_T": -1.0,
    "SC_FluctAnal_2_dfa_50_1_2_logi_prop_r1_T": np.nan,
    "SC_FluctAnal_2_rsrange_50_1_logi_prop_r1_T": np.nan,
}


def _ejecutar(modulo, ys, xs, **kw):
    """Ejecuta calcular_features y devuelve (resultados, reporte, avisos de NumPy)."""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        res, rep = modulo.calcular_features(ys, xs, con_reporte=True, **kw)
    avisos = [str(a.message) for a in w
              if not str(a.message).startswith("calcular_features:")]
    return res, rep, avisos


class TestCasosAutor(unittest.TestCase):
    def assertMismoValor(self, c, p, msg, exacto=False):
        """NaN en ambos, o igualdad (exacta, o con el criterio del corpus: 1e-9 + 1e-6 |p|)."""
        if np.isnan(p):
            self.assertTrue(np.isnan(c), msg)
        elif exacto:
            self.assertEqual(c, p, msg)
        else:
            self.assertLessEqual(abs(c - p), 1e-9 + 1e-6 * abs(p), msg)

    def test_sha256_referencia(self):
        # Lee el archivo sin importarlo: corre también sin astropy.
        # El hash autorizado es el del archivo con saltos LF. Un checkout con
        # CRLF (git en Windows con core.autocrlf=true, si se ignora
        # .gitattributes) cambia solo los saltos de línea, así que se vuelven a
        # LF antes de calcular el hash. La versión autorizada no contiene ningún
        # byte CR: un CR que quede después de esa conversión es un cambio de
        # contenido y la prueba falla.
        contenido = RUTA_REFERENCIA.read_bytes().replace(b"\r\n", b"\n")
        self.assertNotIn(b"\r", contenido,
                         "tests/referencia/tcatch.py tiene un CR que no es parte de un salto CRLF")
        sha = hashlib.sha256(contenido).hexdigest()
        self.assertEqual(sha, SHA256_REFERENCIA,
                         "tests/referencia/tcatch.py cambió respecto de la versión autorizada")

    # --- Casos del corpus (sección 7) ---

    def _casos_corpus(self):
        casos = casos_autor_corpus()
        self.assertEqual([t for _, _, t in casos], list(MOTIVOS_ESPERADOS))
        return [y for y, _, _ in casos], [x for _, x, _ in casos], [t for _, _, t in casos]

    def _verificar_casos_corpus(self, etiqueta, res, rep, avisos, tags):
        # Ninguno de estos casos emite advertencias de NumPy (antes: overflow, cast)
        self.assertEqual(avisos, [])
        self.assertEqual(rep["errores"], [])
        for i, tag in enumerate(tags):
            esperado = MOTIVOS_ESPERADOS[tag]
            self.assertEqual(rep["series"][i]["motivo"], esperado, f"{etiqueta} {tag}")
            if esperado in (MOTIVO_CONSTANTE, MOTIVO_FUERA_RANGO, MOTIVO_GRILLA):
                for nombre in tcatch.FEATURES:
                    self.assertTrue(np.isnan(res[nombre][i]),
                                    f"{etiqueta} {tag} {nombre} debería ser NaN")

    def test_casos_corpus_motivos_c(self):
        ys, xs, tags = self._casos_corpus()
        res_c, rep_c, avisos_c = _ejecutar(tcatch, ys, xs, n_jobs=2)
        self._verificar_casos_corpus("C", res_c, rep_c, avisos_c, tags)

    @requiere_oraculo
    def test_casos_corpus_motivos_y_equivalencia(self):
        ys, xs, tags = self._casos_corpus()
        res_c, rep_c, avisos_c = _ejecutar(tcatch, ys, xs, n_jobs=2)
        res_p, rep_p, avisos_p = _ejecutar(ref, ys, xs)
        self._verificar_casos_corpus("C", res_c, rep_c, avisos_c, tags)
        self._verificar_casos_corpus("referencia", res_p, rep_p, avisos_p, tags)
        for i, tag in enumerate(tags):
            for nombre in tcatch.FEATURES:
                c, p = res_c[nombre][i], res_p[nombre][i]
                self.assertMismoValor(c, p, f"{tag} {nombre}: c={c}, p={p}")

    # --- P1 y C2: demostraciones con NumPy (no usan la referencia) ---

    def test_p1_constante_detectada_antes_de_normalizar(self):
        y = np.full(50, 0.1)
        # Sin la verificación y.max() == y.min(), la desviación no es nula
        # y la verificación posterior (finitud tras normalizar) no la detecta
        self.assertGreater(y.std(ddof=1), 0.0)
        self.assertTrue(np.all(np.isfinite((y - y.mean()) / y.std(ddof=1))))

    def test_c2_antes_serie_de_ceros(self):
        y = np.array([1e308, -1e308, 1e308, -1e308, 1e308, -1e308])
        with np.errstate(over="ignore", invalid="ignore"):
            # Sin la verificación, y / inf = 0: una serie de ceros finita
            self.assertTrue(np.all((y - y.mean()) / y.std(ddof=1) == 0.0))

    # --- P2: grilla degenerada ---

    def _verificar_p2_tol_cero(self, modulo):
        eps = np.finfo(float).eps
        y = np.array([1.0, -1.0, 2.0, -2.0, 0.5])
        x = np.array([-1e20, 0.0, 1.0 - 2 * eps, 1.0 - eps, 1.0])
        # Antes: OverflowError en la referencia (abortaba el lote) y
        # ERR_RANGO_INVALIDO en C para los 22 features
        res, rep, avisos = _ejecutar(modulo, [y, y], [x, x], tol_duplicados=0.0)
        self.assertEqual(avisos, [])
        self.assertEqual(rep["errores"], [])
        for fila in rep["series"]:
            self.assertEqual(fila["motivo"], MOTIVO_GRILLA)
            self.assertEqual(fila["n_final"], 5)
            self.assertTrue(np.isnan(fila["J_N"]))
        for nombre in tcatch.FEATURES:
            self.assertTrue(np.all(np.isnan(res[nombre])))

    def test_p2_ejemplo_autor_tol_cero_c(self):
        self._verificar_p2_tol_cero(tcatch)

    @requiere_oraculo
    def test_p2_ejemplo_autor_tol_cero_referencia(self):
        self._verificar_p2_tol_cero(ref)

    def _verificar_p2_dt_ref_no_finito(self, modulo, sin_avisos):
        # max(x) - min(x) desborda: x normalizado tiene NaN y dt_ref = NaN.
        # La referencia emite avisos de overflow dentro de _normalizar (fuera
        # de los cambios autorizados), por eso este caso no está en el corpus.
        y = np.array([1.0, -1.0, 2.0, -2.0, 0.5])
        x = np.array([-1e308, -1e307, 0.0, 1e307, 1e308])
        res, rep, avisos = _ejecutar(modulo, [y], [x])
        if sin_avisos:
            self.assertEqual(avisos, [])
        self.assertEqual(rep["errores"], [])
        self.assertEqual(rep["series"][0]["motivo"], MOTIVO_GRILLA)
        for nombre in tcatch.FEATURES:
            self.assertTrue(np.isnan(res[nombre][0]))

    def test_p2_dt_ref_no_finito_c(self):
        self._verificar_p2_dt_ref_no_finito(tcatch, sin_avisos=True)

    @requiere_oraculo
    def test_p2_dt_ref_no_finito_referencia(self):
        self._verificar_p2_dt_ref_no_finito(ref, sin_avisos=False)

    @staticmethod
    def _lote_con_grilla_degenerada():
        rng = np.random.default_rng(5)
        y_ok = rng.standard_normal(40)
        x_ok = np.arange(40, dtype=np.float64)
        y_mal = np.array([1.0, -1.0, 2.0, -2.0, 0.5])
        x_mal = np.array([-1e20, 0.0, 1.0, 2.0, 3.0])
        return [y_ok, y_mal, y_ok], [x_ok, x_mal, x_ok]

    def test_p2_lote_continua_tras_grilla_degenerada_c(self):
        ys, xs = self._lote_con_grilla_degenerada()
        res_c, rep_c, _ = _ejecutar(tcatch, ys, xs)
        self.assertEqual([f["motivo"] for f in rep_c["series"]], [None, MOTIVO_GRILLA, None])
        for nombre in tcatch.FEATURES:
            self.assertTrue(np.isnan(res_c[nombre][1]), nombre)
            # La serie inválida no altera a las demás: las series 0 y 2 son iguales
            self.assertMismoValor(res_c[nombre][2], res_c[nombre][0], nombre, exacto=True)

    @requiere_oraculo
    def test_p2_lote_continua_tras_grilla_degenerada(self):
        ys, xs = self._lote_con_grilla_degenerada()
        res_c, rep_c, _ = _ejecutar(tcatch, ys, xs)
        res_p, rep_p, _ = _ejecutar(ref, ys, xs)
        for rep in (rep_c, rep_p):
            self.assertEqual([f["motivo"] for f in rep["series"]], [None, MOTIVO_GRILLA, None])
        for nombre in tcatch.FEATURES:
            for i in (0, 2):
                self.assertMismoValor(res_c[nombre][i], res_p[nombre][i], nombre)

    # --- P3: índices de ventana fuera de int64 ---

    def _verificar_p3_valores(self, modulo, etiqueta):
        y, x, _ = casos_autor_corpus()[6]
        res, _, avisos = _ejecutar(modulo, [y], [x])
        # Antes: 11 avisos "invalid value encountered in cast" en la referencia
        self.assertEqual(avisos, [])
        for nombre in tcatch.FEATURES:
            esperado = ESPERADO_P3_NO_GRILLA.get(nombre, np.nan)
            self.assertMismoValor(res[nombre][0], esperado, f"{etiqueta} {nombre}", exacto=True)

    def test_p3_valores_esperados_c(self):
        self._verificar_p3_valores(tcatch, "C")

    @requiere_oraculo
    def test_p3_valores_esperados_referencia(self):
        self._verificar_p3_valores(ref, "referencia")

    @requiere_oraculo
    def test_p3_indices_de_ventana_sin_desbordar(self):
        x = np.array([0.0, 1e-25, 2e-25, 3e-25, 4e-25, 5e-25, 1.0])
        tau = 5e-25
        T = x[-1] - x[0] + 1e-25
        self.assertGreater(T / tau, 2.0 ** 63)
        perfil = np.concatenate(([0.0], np.cumsum(np.ones(6))))
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            f_dfa, f_rs = ref._fluctuaciones_escala(perfil, x, tau, T)
        # Una sola ventana válida no cubre la mitad de T: escala inválida
        self.assertTrue(np.isnan(f_dfa) and np.isnan(f_rs))

    # --- P4: umbral fantasma en OutlierInclude ---

    def test_p4_umbral_fantasma_c(self):
        y = np.array(Y_UMBRAL_FANTASMA)
        x = np.arange(30, dtype=np.float64)
        res_c, _, _ = _ejecutar(tcatch, [y], [x])
        for nombre, esperado in ESPERADO_P4.items():
            self.assertEqual(res_c[nombre][0], esperado, f"C {nombre}")

    @requiere_oraculo
    def test_p4_umbral_fantasma_referencia(self):
        y = np.array(Y_UMBRAL_FANTASMA)
        x = np.arange(30, dtype=np.float64)
        info = {}
        y_n, x_n = ref._preprocesar(y, x, ref.TOL_DUPLICADOS, info)
        maximo = y_n.max()
        self.assertEqual(maximo, 2.76)
        # El umbral fantasma aparece: el último umbral supera al máximo
        n_bruto = int(maximo / 0.01 + 1)
        self.assertGreater((n_bruto - 1) * 0.01, maximo)

        res_p, _, _ = _ejecutar(ref, [y], [x])
        for nombre, esperado in ESPERADO_P4.items():
            self.assertEqual(res_p[nombre][0], esperado, f"referencia {nombre}")


if __name__ == "__main__":
    unittest.main()
