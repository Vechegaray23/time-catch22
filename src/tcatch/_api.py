"""Interfaz Python sobre el núcleo en C de tcatch."""

import os
import sys
import threading
import warnings

import numpy as np

from . import _tcatch

_CONSTANTES = _tcatch.obtener_constantes()

__version__ = _CONSTANTES["__version__"]
FEATURES = _CONSTANTES["FEATURES"]
FEATURES_GRILLA = _CONSTANTES["FEATURES_GRILLA"]

MIN_OBSERVACIONES = _CONSTANTES["MIN_OBSERVACIONES"]
TOL_DUPLICADOS = _CONSTANTES["TOL_DUPLICADOS"]
JN_AVISO = _CONSTANTES["JN_AVISO"]
JN_MAXIMO = _CONSTANTES["JN_MAXIMO"]

FLUCT_N_ESCALAS = _CONSTANTES["FLUCT_N_ESCALAS"]
FLUCT_ESCALA_MIN = _CONSTANTES["FLUCT_ESCALA_MIN"]
FLUCT_TOPE_HUECOS = _CONSTANTES["FLUCT_TOPE_HUECOS"]
FLUCT_MIN_PUNTOS_VENTANA = _CONSTANTES["FLUCT_MIN_PUNTOS_VENTANA"]
FLUCT_COBERTURA_MIN = _CONSTANTES["FLUCT_COBERTURA_MIN"]
FLUCT_MIN_PUNTOS_RECTA = _CONSTANTES["FLUCT_MIN_PUNTOS_RECTA"]
FLUCT_MIN_ESCALAS = _CONSTANTES["FLUCT_MIN_ESCALAS"]
FLUCT_VALOR_CORTO = _CONSTANTES["FLUCT_VALOR_CORTO"]
FLUCT_PERFIL_PONDERADO = _CONSTANTES["FLUCT_PERFIL_PONDERADO"]
LS_MAX_EXACTO = _CONSTANTES["LS_MAX_EXACTO"]
SACF_PROMINENCIA = _CONSTANTES["SACF_PROMINENCIA"]
SACF_LAGS_IRREGULARIDAD = _CONSTANTES["SACF_LAGS_IRREGULARIDAD"]

_FEATURE_A_ID = {nombre: idx for idx, nombre in enumerate(FEATURES)}

_ESTADO_OK = 0
_ESTADO_AVISO_JN = 1
_ESTADO_OMITIR_GRILLA = 2
_ESTADO_MENOS_FINITAS = 3
_ESTADO_MENOS_DISTINTOS = 4
_ESTADO_CONSTANTE = 5
_ESTADO_FUERA_RANGO = 6
_ESTADO_GRILLA_DEGENERADA = 7


def _cpus_disponibles():
    """Cantidad de núcleos disponibles para el proceso actual."""
    if hasattr(os, "sched_getaffinity"):
        try:
            n = len(os.sched_getaffinity(0))
            if n >= 1:
                return n
        except OSError:
            pass
    return os.cpu_count() or 1


def _resolver_n_jobs(n_jobs, n_series):
    """Resuelve el número efectivo de hilos según la convención de joblib."""
    if isinstance(n_jobs, bool) or not isinstance(n_jobs, (int, np.integer)):
        raise TypeError("n_jobs debe ser un entero")
    n_jobs = int(n_jobs)
    if n_jobs == 0:
        raise ValueError("n_jobs=0 no es válido; use 1 o un entero distinto de cero")
    if n_jobs < 0:
        n_cpus = _cpus_disponibles()
        efectivo = max(1, n_cpus + 1 + n_jobs)
    else:
        efectivo = n_jobs
    if n_series <= 0:
        return 1
    return min(efectivo, n_series)


def _validar_features(features):
    """Valida y resuelve la lista de nombres de features y sus IDs en C."""
    nombres = list(FEATURES) if features is None else list(features)
    desconocidos = [n for n in nombres if n not in _FEATURE_A_ID]
    if desconocidos:
        raise KeyError(f"features no registrados: {desconocidos}")
    feat_ids = [_FEATURE_A_ID[n] for n in nombres]
    return nombres, feat_ids


def _convertir_x_temporal(x_bruto):
    """
    Convierte entradas temporales (datetime64, timedelta64, Timestamp,
    DatetimeIndex, TimedeltaIndex o Series de pandas) a (arr_int64, True) o
    devuelve None si no corresponde a un tipo temporal.
    """
    # DatetimeIndex / TimedeltaIndex de pandas
    if hasattr(x_bruto, "asi8"):
        arr_i8 = np.ascontiguousarray(x_bruto.asi8, dtype=np.int64)
        return arr_i8, True

    # Series de pandas con dtype datetime64 / timedelta64 (incluye con zona horaria)
    if hasattr(x_bruto, "array") and hasattr(x_bruto.array, "asi8"):
        arr_i8 = np.ascontiguousarray(x_bruto.array.asi8, dtype=np.int64)
        return arr_i8, True

    arr = np.asarray(x_bruto)
    if arr.dtype.kind in ("M", "m"):
        if arr.ndim != 1:
            return arr, False  # Se rechaza luego con el mensaje estándar de 1-D
        arr_i8 = np.ascontiguousarray(arr.view(np.int64), dtype=np.int64)
        return arr_i8, True

    return None


def _convertir_x(x_bruto):
    """Convierte x a float64 o int64 (para fechas), replicando errores de referencia."""
    conv = _convertir_x_temporal(x_bruto)
    if conv is not None:
        return conv

    try:
        return np.ascontiguousarray(x_bruto, dtype=np.float64), False
    except (TypeError, ValueError) as err_orig:
        pd_mod = sys.modules.get("pandas")
        if pd_mod is not None:
            raw = np.asarray(x_bruto)
            if raw.dtype.kind == "O" and raw.ndim == 1 and raw.size > 0:
                flat = raw.ravel()
                nat_t = type(pd_mod.NaT)
                ts_types = (pd_mod.Timestamp, np.datetime64, nat_t)
                td_types = (pd_mod.Timedelta, np.timedelta64, nat_t)
                if all(isinstance(v, ts_types) for v in flat) or all(
                    isinstance(v, td_types) for v in flat
                ):
                    idx = pd_mod.Index(flat)
                    if hasattr(idx, "asi8"):
                        return np.ascontiguousarray(idx.asi8, dtype=np.int64), True
        raise err_orig


def _preparar_par(y_bruto, x_bruto):
    """Convierte y valida un par (y, x), devolviendo (y_arr, x_arr, motivo_invalido)."""
    try:
        y = np.asarray(y_bruto, dtype=np.float64)
        x, es_i64 = _convertir_x(x_bruto)
    except (TypeError, ValueError) as e:
        return None, None, f"entrada no numérica ({e})"

    if y.ndim != 1 or x.ndim != 1:
        return None, None, f"y y x deben ser 1-D (y: {y.shape}, x: {x.shape})"
    if len(y) != len(x):
        return None, None, f"y y x tienen distinto largo ({len(y)} y {len(x)})"

    y = np.ascontiguousarray(y, dtype=np.float64)
    if not es_i64:
        x = np.ascontiguousarray(x, dtype=np.float64)
    return y, x, None


def _ejecutar_capsula(capsula, n_hilos):
    """Ejecuta el lote en 1 hilo o en un pool de hilos con soporte de Ctrl+C."""
    if n_hilos <= 1:
        _tcatch.trabajar_lote(capsula, True)
        return

    evento_fin = threading.Event()
    lock_py = threading.Lock()
    restantes = [n_hilos]
    excepciones = []

    def _trabajador():
        try:
            _tcatch.trabajar_lote(capsula, False)
        except BaseException as exc:  # pragma: no cover - defensa ante fallos inesperados
            with lock_py:
                excepciones.append(exc)
        finally:
            with lock_py:
                restantes[0] -= 1
                if restantes[0] == 0:
                    evento_fin.set()

    hilos = [threading.Thread(target=_trabajador, daemon=True) for _ in range(n_hilos)]
    for h in hilos:
        h.start()

    try:
        while not evento_fin.wait(timeout=0.05):
            pass
    except BaseException:
        _tcatch.cancelar_lote(capsula)
        for h in hilos:
            h.join()
        raise

    for h in hilos:
        h.join()

    if excepciones:
        raise excepciones[0]


def _formatear_reporte(capsula, pre_motivos):
    """Construye la estructura exacta de reporte compatible con la referencia."""
    series_c, errores = _tcatch.obtener_reporte(capsula)
    filas_series = []
    n_aviso = 0
    n_motivo = 0

    for i, tup in enumerate(series_c):
        pre_mot = pre_motivos[i] if pre_motivos is not None else None
        if pre_mot is not None:
            info = {
                "serie": i,
                "n_entrada": None,
                "n_no_finitos": 0,
                "n_duplicados_exactos": 0,
                "n_casi_duplicados": 0,
                "n_final": 0,
                "J_N": np.nan,
                "aviso": None,
                "motivo": pre_mot,
            }
            n_motivo += 1
            filas_series.append(info)
            continue

        n_ent, n_nofin, n_exact, n_casi, n_fin, j_n, estado = tup
        aviso = None
        motivo = None

        if estado == _ESTADO_MENOS_FINITAS:
            motivo = f"menos de {MIN_OBSERVACIONES} observaciones finitas"
        elif estado == _ESTADO_MENOS_DISTINTOS:
            motivo = f"menos de {MIN_OBSERVACIONES} instantes distintos"
        elif estado == _ESTADO_CONSTANTE:
            motivo = "serie constante (desviación estándar nula)"
        elif estado == _ESTADO_FUERA_RANGO:
            motivo = "valores fuera de rango numérico (media o desviación no finita)"
        elif estado == _ESTADO_GRILLA_DEGENERADA:
            motivo = "grilla temporal degenerada tras normalizar"
        elif estado == _ESTADO_OMITIR_GRILLA:
            motivo = f"J/N = {j_n:.0f} > {JN_MAXIMO}: features de grilla en NaN"
        elif estado == _ESTADO_AVISO_JN:
            aviso = f"J/N = {j_n:.1f} > {JN_AVISO}: muestreo muy irregular, cálculo costoso"

        if aviso is not None:
            n_aviso += 1
        if motivo is not None:
            n_motivo += 1

        filas_series.append(
            {
                "serie": i,
                "n_entrada": n_ent,
                "n_no_finitos": n_nofin,
                "n_duplicados_exactos": n_exact,
                "n_casi_duplicados": n_casi,
                "n_final": n_fin,
                "J_N": j_n,
                "aviso": aviso,
                "motivo": motivo,
            }
        )

    return {"series": filas_series, "errores": errores}, n_aviso, n_motivo, len(errores)


def _emitir_aviso_si_corresponde(n_motivo, n_aviso, n_errores):
    if n_aviso or n_motivo or n_errores:
        warnings.warn(
            f"calcular_features: {n_motivo} series omitidas total o parcialmente, "
            f"{n_aviso} con J/N > {JN_AVISO} y {n_errores} errores capturados. "
            f"Detalle con con_reporte=True.",
            RuntimeWarning,
            stacklevel=3,
        )


def calcular_features(
    ys,
    xs,
    features=None,
    tol_duplicados=TOL_DUPLICADOS,
    con_reporte=False,
    n_jobs=1,
):
    """
    Calcula features sobre una lista de series de largo variable en C.

    Parámetros
    ----------
    ys : sequence[array-like]
        Valores y de cada serie.
    xs : sequence[array-like]
        Tiempos de cada serie (numéricos o fechas datetime64/Timestamp/DatetimeIndex).
    features : sequence[str] o None
        Nombres de features a calcular. Si es None, se calculan los 22 features.
    tol_duplicados : float
        Instantes a menos de tol_duplicados * mediana(dt) se fusionan.
    con_reporte : bool
        Si es True, devuelve también el reporte de preprocesamiento y errores.
    n_jobs : int
        Cantidad de hilos paralelos (1 por defecto, -1 todos los núcleos, 0 inválido).

    Retorna
    -------
    dict[str, np.ndarray]
        Un array float64 por feature, en el orden pedido o en el orden oficial.
    dict (solo si con_reporte=True)
        Diccionario con claves ``"series"`` y ``"errores"``.
    """
    if len(ys) != len(xs):
        raise ValueError(
            f"ys y xs tienen distinta cantidad de series ({len(ys)} y {len(xs)})"
        )

    nombres, feat_ids = _validar_features(features)
    n_series = len(ys)
    n_hilos = _resolver_n_jobs(n_jobs, n_series)
    tol_duplicados = float(tol_duplicados)

    resultados = {nombre: np.full(n_series, np.nan, dtype=np.float64) for nombre in nombres}
    out_arrays = [resultados[nombre] for nombre in nombres]

    y_arrs = [None] * n_series
    x_arrs = [None] * n_series
    pre_invalidas = [False] * n_series
    pre_motivos = [None] * n_series if con_reporte else None
    n_pre_motivo = 0

    for i in range(n_series):
        yi, xi, motivo = _preparar_par(ys[i], xs[i])
        if motivo is not None:
            pre_invalidas[i] = True
            n_pre_motivo += 1
            if pre_motivos is not None:
                pre_motivos[i] = motivo
        else:
            y_arrs[i] = yi
            x_arrs[i] = xi

    capsula = _tcatch.crear_lote_lista(
        y_arrs,
        x_arrs,
        pre_invalidas,
        feat_ids,
        out_arrays,
        tol_duplicados,
        bool(con_reporte),
        n_hilos,
    )
    _ejecutar_capsula(capsula, n_hilos)

    if con_reporte:
        reporte, n_aviso, n_motivo, n_err = _formatear_reporte(capsula, pre_motivos)
        _emitir_aviso_si_corresponde(n_motivo, n_aviso, n_err)
        return resultados, reporte

    n_aviso, n_motivo_c, n_err = _tcatch.obtener_resumen(capsula)
    _emitir_aviso_si_corresponde(n_motivo_c + n_pre_motivo, n_aviso, n_err)
    return resultados


def calcular_features_plano(
    y_plano,
    x_plano,
    largos=None,
    *,
    offsets=None,
    features=None,
    tol_duplicados=TOL_DUPLICADOS,
    con_reporte=False,
    n_jobs=1,
):
    """
    Calcula features sobre muchas series concatenadas sin trabajo Python por serie.

    Parámetros
    ----------
    y_plano : array-like 1-D
        Todos los valores ``y`` concatenados en un único arreglo.
    x_plano : array-like 1-D
        Todos los tiempos ``x`` concatenados (numéricos o fechas).
    largos : array-like 1-D de enteros, opcional
        Largo de cada serie. Mutuamente excluyente con ``offsets``.
    offsets : array-like 1-D de enteros, opcional
        Desplazamientos acumulados de longitud ``n_series + 1`` (empezando en 0).
    features, tol_duplicados, con_reporte, n_jobs
        Misma semántica que en ``calcular_features``.
    """
    if (largos is None) == (offsets is None):
        raise ValueError("Debe especificarse exactamente uno de 'largos' u 'offsets'")

    nombres, feat_ids = _validar_features(features)

    y_arr = np.ascontiguousarray(y_plano, dtype=np.float64)
    x_arr, x_es_i64 = _convertir_x(x_plano)
    if y_arr.ndim != 1 or x_arr.ndim != 1:
        raise ValueError(
            f"y_plano y x_plano deben ser 1-D (y: {y_arr.shape}, x: {x_arr.shape})"
        )

    if offsets is not None:
        off_arr = np.asarray(offsets, dtype=np.int64)
        if off_arr.ndim != 1 or off_arr.size == 0 or off_arr[0] != 0:
            raise ValueError("offsets debe ser 1-D no vacío y comenzar en 0")
        largos_arr = np.ascontiguousarray(np.diff(off_arr), dtype=np.int64)
    else:
        largos_arr = np.ascontiguousarray(largos, dtype=np.int64)
        if largos_arr.ndim != 1:
            raise ValueError("largos debe ser un arreglo 1-D de enteros")

    n_series = int(largos_arr.size)
    n_hilos = _resolver_n_jobs(n_jobs, n_series)
    tol_duplicados = float(tol_duplicados)

    resultados = {nombre: np.full(n_series, np.nan, dtype=np.float64) for nombre in nombres}
    out_arrays = [resultados[nombre] for nombre in nombres]

    capsula = _tcatch.crear_lote_plano(
        y_arr,
        x_arr,
        largos_arr,
        bool(x_es_i64),
        feat_ids,
        out_arrays,
        tol_duplicados,
        bool(con_reporte),
        n_hilos,
    )
    _ejecutar_capsula(capsula, n_hilos)

    if con_reporte:
        reporte, n_aviso, n_motivo, n_err = _formatear_reporte(capsula, None)
        _emitir_aviso_si_corresponde(n_motivo, n_aviso, n_err)
        return resultados, reporte

    n_aviso, n_motivo_c, n_err = _tcatch.obtener_resumen(capsula)
    _emitir_aviso_si_corresponde(n_motivo_c, n_aviso, n_err)
    return resultados
