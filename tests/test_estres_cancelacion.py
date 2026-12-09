"""Pruebas de estrés (1.000.000 de series, largos dispares) e interrupción Ctrl+C."""

import gc
import os
import signal
import subprocess
import sys
import time
import unittest
import warnings

import numpy as np

import tcatch
from tests.utilidades_test import slow_mark


def _rss_mb():
    """Memoria residente pico del proceso, en MB (resource no existe en Windows)."""
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class _ContadoresMemoria(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        k32.K32GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE, ctypes.POINTER(_ContadoresMemoria), wintypes.DWORD
        ]
        k32.K32GetProcessMemoryInfo.restype = wintypes.BOOL
        contadores = _ContadoresMemoria()
        contadores.cb = ctypes.sizeof(_ContadoresMemoria)
        if not k32.K32GetProcessMemoryInfo(
            k32.GetCurrentProcess(), ctypes.byref(contadores), contadores.cb
        ):
            raise ctypes.WinError(ctypes.get_last_error())
        return contadores.PeakWorkingSetSize / (1024.0 * 1024.0)

    import resource

    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return ru / (1024.0 * 1024.0)
    return ru / 1024.0


class TestEstresYCancelacion(unittest.TestCase):
    def test_largos_muy_dispares_y_compactacion(self):
        rng = np.random.default_rng(55)
        n_cortas = 5000
        largo_c = 20
        largo_g = 300_000

        ys_cortas = rng.standard_normal(n_cortas * largo_c)
        xs_cortas = np.tile(np.arange(largo_c, dtype=np.float64), n_cortas)
        y_grande = np.sin(0.05 * np.arange(largo_g)) + 0.3 * rng.standard_normal(largo_g)
        x_grande = np.arange(largo_g, dtype=np.float64)

        y_plano = np.concatenate([y_grande, ys_cortas])
        x_plano = np.concatenate([x_grande, xs_cortas])
        largos = np.concatenate(([largo_g], np.full(n_cortas, largo_c, dtype=np.int64)))

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            r1 = tcatch.calcular_features_plano(y_plano, x_plano, largos=largos, n_jobs=1)
            r4 = tcatch.calcular_features_plano(y_plano, x_plano, largos=largos, n_jobs=4)

        for nombre in tcatch.FEATURES:
            np.testing.assert_array_equal(r4[nombre], r1[nombre])

    def test_interrupcion_ctrl_c(self):
        # Lanzar proceso hijo con lote grande y enviar SIGINT a los 0.4s
        # En Windows, SIGINT no se puede enviar a otro proceso: se usa
        # CTRL_BREAK_EVENT (exige un grupo de procesos nuevo) y el hijo lo
        # convierte en KeyboardInterrupt, igual que Ctrl+C.
        es_windows = sys.platform == "win32"
        codigo = (
            ("import signal\nsignal.signal(signal.SIGBREAK, signal.default_int_handler)\n"
             if es_windows else "")
            + "import sys, numpy as np, tcatch\n"
            "rng = np.random.default_rng(1)\n"
            "n = 100000\n"
            "x = np.arange(n, dtype=np.float64)\n"
            "ys = [rng.standard_normal(n) for _ in range(16)]\n"
            "xs = [x for _ in range(16)]\n"
            "print('READY', flush=True)\n"
            "tcatch.calcular_features(ys, xs, n_jobs=2)\n"
        )
        # El hijo importa el mismo tcatch que este proceso (src/ en desarrollo,
        # site-packages al probar el sdist o un wheel, donde src/ no tiene el .so)
        env = dict(os.environ)
        env["PYTHONPATH"] = os.path.dirname(os.path.dirname(os.path.abspath(tcatch.__file__)))
        proc = subprocess.Popen(
            [sys.executable, "-c", codigo],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if es_windows else 0,
        )
        try:
            linea = proc.stdout.readline()
            self.assertEqual(linea.strip(), "READY")
            time.sleep(0.35)
            t0 = time.perf_counter()
            proc.send_signal(signal.CTRL_BREAK_EVENT if es_windows else signal.SIGINT)
            _, stderr = proc.communicate(timeout=5.0)
            elapsed = time.perf_counter() - t0
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("KeyboardInterrupt", stderr)
            self.assertLess(elapsed, 3.0)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()

    @slow_mark
    def test_estres_un_millon_de_series_cortas(self):
        rng = np.random.default_rng(101)
        n_series = 1_000_000
        largo = 16
        # Generación compacta en bloques para no inflar RAM en Python
        y_plano = rng.standard_normal(n_series * largo)
        x_base = np.arange(largo, dtype=np.float64)
        x_plano = np.broadcast_to(x_base, (n_series, largo)).ravel().copy()
        largos = np.full(n_series, largo, dtype=np.int64)

        # Las dos ejecuciones se miden en igualdad de condiciones: cada resultado
        # (22 x 1.000.000 doubles, ~176 MB) se libera antes de la siguiente. Si
        # el primero siguiera vivo, el pico de la segunda lo incluiría y la
        # diferencia dependería de cuándo el asignador devuelve memoria al
        # sistema (en Python 3.14 la devuelve antes), no de una fuga.
        rss_antes = _rss_mb()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            res = tcatch.calcular_features_plano(
                y_plano, x_plano, largos=largos, n_jobs=-1
            )
            self.assertEqual(len(res["DN_HistogramMode_5"]), n_series)
            moda_1 = res["DN_HistogramMode_5"].copy()
            del res
            gc.collect()
            rss_mid = _rss_mb()
            res2 = tcatch.calcular_features_plano(
                y_plano, x_plano, largos=largos, n_jobs=-1
            )
            np.testing.assert_array_equal(res2["DN_HistogramMode_5"], moda_1)
            del res2
            gc.collect()
            rss_despues = _rss_mb()

        # No debe crecer indefinidamente entre ejecuciones repetidas
        self.assertLess(rss_despues - rss_mid, 150.0)
        self.assertGreater(rss_mid, rss_antes * 0.5)


if __name__ == "__main__":
    unittest.main()
