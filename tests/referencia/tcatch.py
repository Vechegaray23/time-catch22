import warnings

import numpy as np
from astropy.timeseries import LombScargle

# ============================================================
# Registro de features
# ------------------------------------------------------------
# Cada feature es una función que recibe UNA serie ya normalizada:
#     f(y, x) -> float
# Los features marcados con usa_grilla=True dependen de la grilla de lags
# k_j = j * dt_ref (S-ACF, espectro, diezmado), cuyo tamaño es J.
# ============================================================

FEATURES = {}
FEATURES_GRILLA = set()


def registrar_feature(nombre, usa_grilla=False):
    """Decorador para agregar un feature al registro desde cualquier celda."""
    def decorador(func):
        FEATURES[nombre] = func
        if usa_grilla:
            FEATURES_GRILLA.add(nombre)
        else:
            FEATURES_GRILLA.discard(nombre)
        return func
    return decorador


# ============================================================
# Parámetros del preprocesamiento
# ============================================================

# Mínimo de observaciones válidas (finitas y en instantes distintos)
MIN_OBSERVACIONES = 2

# Instantes separados por menos de TOL_DUPLICADOS * mediana(dt) se consideran
# el mismo instante y se fusionan (promedio de sus valores y de sus tiempos)
TOL_DUPLICADOS = 1e-3

# J / N: tamaño de la grilla de lags respecto del número de observaciones
JN_AVISO = 10      # sobre este valor se advierte
JN_MAXIMO = 1000   # sobre este valor los features de grilla devuelven NaN

# Extremos de la S-ACF (CO_FirstMin_ac_T, IN_AutoMutualInfoStats_40_gaussian_fmmi_T
# y PD_PeriodicityWang_th0_01_T): un mínimo o un pico cuenta solo si su
# prominencia es al menos SACF_PROMINENCIA * I, con I la irregularidad de la
# serie: la mediana de 1 - w̄_j en los lags 1 .. SACF_LAGS_IRREGULARIDAD.
# Con muestreo regular I = 0 y la regla es la de catch22.
SACF_PROMINENCIA = 0.25
SACF_LAGS_IRREGULARIDAD = 40


class _SerieInvalida(Exception):
    """La serie no puede procesarse; el mensaje es el motivo."""


# ============================================================
# Timestamps duplicados y casi duplicados
# ============================================================

def _fusionar_duplicados(y, x, tol_rel):
    """
    Ordena por tiempo y fusiona las observaciones cuyos instantes están a
    menos de tol = tol_rel * mediana(dt > 0). Cada grupo se reemplaza por el
    promedio de sus valores y de sus tiempos.

    Los grupos se forman en cadena: una observación se une al grupo anterior
    si dista menos de tol de la observación previa.

    Devuelve (y, x, n_exactos, n_casi): cuántas observaciones se eliminaron
    por tener el mismo tiempo exacto y cuántas por estar a menos de tol.
    """
    orden = np.argsort(x, kind="stable")
    x, y = x[orden], y[orden]
    dt = np.diff(x)

    positivos = dt[dt > 0]
    tol = tol_rel * np.median(positivos) if positivos.size else 0.0

    nuevo_grupo = np.concatenate(([True], dt > tol))
    grupo = np.cumsum(nuevo_grupo) - 1
    inicios = np.flatnonzero(nuevo_grupo)
    n_por_grupo = np.bincount(grupo)

    # Tiempo del grupo: primer tiempo + desplazamiento medio. Así, los
    # duplicados exactos conservan su tiempo sin errores de redondeo.
    desplazamiento = x - x[inicios][grupo]
    x_f = x[inicios] + np.bincount(grupo, weights=desplazamiento) / n_por_grupo
    y_f = np.bincount(grupo, weights=y) / n_por_grupo

    n_exactos = int(np.sum(dt == 0))
    n_casi = len(x) - len(x_f) - n_exactos
    return y_f, x_f, n_exactos, n_casi


# ============================================================
# Normalización de una serie (z-score en y, min-max en x)
# ============================================================

def _normalizar(y, x):
    with np.errstate(invalid="ignore", divide="ignore"):
        # Desviación muestral (ddof=1), igual que catch22
        y_norm = (y - y.mean()) / y.std(ddof=1)       # serie constante -> NaN
        x_norm = (x - x.min()) / (x.max() - x.min())  # un solo punto -> NaN
    return y_norm, x_norm


# ============================================================
# Preprocesamiento de una serie
# ============================================================

def _preprocesar(y_bruto, x_bruto, tol_duplicados, info):
    """
    Valida, filtra no finitos, fusiona duplicados, normaliza y calcula J/N.
    Rellena info con lo hecho. Lanza _SerieInvalida si la serie no sirve.
    """
    try:
        y = np.asarray(y_bruto, dtype=np.float64)
        x = np.asarray(x_bruto, dtype=np.float64)
    except (TypeError, ValueError) as e:
        raise _SerieInvalida(f"entrada no numérica ({e})")

    if y.ndim != 1 or x.ndim != 1:
        raise _SerieInvalida(f"y y x deben ser 1-D (y: {y.shape}, x: {x.shape})")
    if len(y) != len(x):
        raise _SerieInvalida(f"y y x tienen distinto largo ({len(y)} y {len(x)})")
    info["n_entrada"] = len(y)

    # Pares con y o x no finitos (NaN, inf) se descartan
    finito = np.isfinite(y) & np.isfinite(x)
    info["n_no_finitos"] = int(np.sum(~finito))
    y, x = y[finito], x[finito]
    if len(y) < MIN_OBSERVACIONES:
        raise _SerieInvalida(f"menos de {MIN_OBSERVACIONES} observaciones finitas")

    y, x, n_exactos, n_casi = _fusionar_duplicados(y, x, tol_duplicados)
    info["n_duplicados_exactos"] = n_exactos
    info["n_casi_duplicados"] = n_casi
    info["n_final"] = len(y)
    if len(y) < MIN_OBSERVACIONES:
        raise _SerieInvalida(f"menos de {MIN_OBSERVACIONES} instantes distintos")

    # Serie constante: se detecta antes de normalizar. Con valores no
    # representables en binario (p. ej. 0.1), y.mean() puede diferir de y[0] en
    # 1 ULP y y.std(ddof=1) quedar en ~1e-17 en lugar de 0.
    if y.max() == y.min():
        raise _SerieInvalida("serie constante (desviación estándar nula)")

    # Valores tan grandes que la media o la desviación se desbordan
    with np.errstate(over="ignore", invalid="ignore"):
        media, desviacion = y.mean(), y.std(ddof=1)
    if not (np.isfinite(media) and np.isfinite(desviacion)):
        raise _SerieInvalida("valores fuera de rango numérico "
                             "(media o desviación no finita)")

    y, x = _normalizar(y, x)
    if not np.all(np.isfinite(y)):
        raise _SerieInvalida("serie constante (desviación estándar nula)")

    # Grilla de lags: si la normalización de x colapsa los intervalos (escalas
    # de tiempo extremas), dt_ref puede quedar en 0 o no finito, y J en infinito
    dt_ref = np.median(np.diff(x))
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        J = np.floor((x[-1] - x[0]) / dt_ref + 1e-6)
    if not np.isfinite(dt_ref) or dt_ref <= 0 or not np.isfinite(J):
        raise _SerieInvalida("grilla temporal degenerada tras normalizar")

    info["J_N"] = _n_lags_sacf(x, dt_ref) / len(x)
    return y, x


# ============================================================
# Función principal
# ============================================================

def calcular_features(ys, xs, features=None, tol_duplicados=TOL_DUPLICADOS,
                      con_reporte=False):
    """
    Calcula features sobre una lista de series de largo variable.

    Parámetros
    ----------
    ys : list[array-like]
        Valores y de cada serie.
    xs : list[array-like]
        Tiempos de cada serie (mismo largo que su y).
    features : list[str] o None
        Nombres de features a calcular. Si es None, se calculan todos
        los registrados en FEATURES.
    tol_duplicados : float
        Instantes a menos de tol_duplicados * mediana(dt) se fusionan.
    con_reporte : bool
        Si es True, devuelve también el reporte de preprocesamiento y errores.

    Retorna
    -------
    dict[str, np.ndarray]
        Un array por feature, con un valor por serie, en el orden de ys.
        Los features que no se pudieron calcular quedan en NaN.
    dict (solo si con_reporte=True)
        "series":  una fila por serie (observaciones de entrada, no finitas,
                   duplicadas exactas, casi duplicadas, finales, J/N, aviso, motivo).
        "errores": una fila por excepción capturada (serie, feature, tipo, mensaje).
        Ambos son listas de dicts: pd.DataFrame(reporte["errores"]) da la tabla.
    """
    if len(ys) != len(xs):
        raise ValueError(f"ys y xs tienen distinta cantidad de series "
                         f"({len(ys)} y {len(xs)})")

    nombres = list(FEATURES) if features is None else list(features)
    desconocidos = [n for n in nombres if n not in FEATURES]
    if desconocidos:
        raise KeyError(f"features no registrados: {desconocidos}")

    resultados = {nombre: np.full(len(ys), np.nan) for nombre in nombres}
    filas_series, errores = [], []

    try:
        for i in range(len(ys)):
            info = {"serie": i, "n_entrada": None, "n_no_finitos": 0,
                    "n_duplicados_exactos": 0, "n_casi_duplicados": 0,
                    "n_final": 0, "J_N": np.nan, "aviso": None, "motivo": None}
            filas_series.append(info)

            # Las cachés (S-ACF, espectro y fluctuaciones) solo valen dentro
            # de una misma serie
            _cache_sacf.clear()
            _cache_espectro.clear()
            _cache_fluct.clear()

            try:
                y, x = _preprocesar(ys[i], xs[i], tol_duplicados, info)
            except _SerieInvalida as e:
                info["motivo"] = str(e)
                continue

            omitir_grilla = info["J_N"] > JN_MAXIMO
            if omitir_grilla:
                info["motivo"] = (f"J/N = {info['J_N']:.0f} > {JN_MAXIMO}: "
                                  f"features de grilla en NaN")
            elif info["J_N"] > JN_AVISO:
                info["aviso"] = (f"J/N = {info['J_N']:.1f} > {JN_AVISO}: "
                                 f"muestreo muy irregular, cálculo costoso")

            for nombre in nombres:
                if omitir_grilla and nombre in FEATURES_GRILLA:
                    continue
                try:
                    resultados[nombre][i] = FEATURES[nombre](y, x)
                except Exception as e:  # el error de un feature no aborta el lote
                    errores.append({"serie": i, "feature": nombre,
                                    "tipo": type(e).__name__, "mensaje": str(e)})
    finally:
        # Libera la memoria de la última serie
        _cache_sacf.clear()
        _cache_espectro.clear()
        _cache_fluct.clear()

    # Resumen para no pasar por alto problemas cuando con_reporte=False
    n_aviso = sum(f["aviso"] is not None for f in filas_series)
    n_motivo = sum(f["motivo"] is not None for f in filas_series)
    if n_aviso or n_motivo or errores:
        warnings.warn(
            f"calcular_features: {n_motivo} series omitidas total o parcialmente, "
            f"{n_aviso} con J/N > {JN_AVISO} y {len(errores)} errores capturados. "
            f"Detalle con con_reporte=True.", RuntimeWarning, stacklevel=2)

    if con_reporte:
        return resultados, {"series": filas_series, "errores": errores}
    return resultados


# ============================================================
# Utilidades compartidas por los features
# ============================================================

def _rachas_de_unos(s):
    """
    Índices de inicio y fin (inclusive) de cada racha de unos en s.
    Se rodea s con ceros para que toda racha tenga un borde +1 y uno -1.
    """
    bordes = np.diff(np.concatenate(([0], s, [0])))
    i_ini = np.flatnonzero(bordes == 1)
    i_fin = np.flatnonzero(bordes == -1) - 1
    return i_ini, i_fin


def _histogram_mode(y, k):
    """
    Centro del bin más frecuente de un histograma de k bins sobre y.
    Si hay empate, devuelve la media de los centros empatados.
    """
    conteos, bordes = np.histogram(y, bins=k)
    centros = (bordes[:-1] + bordes[1:]) / 2
    return centros[conteos == conteos.max()].mean()


def _tasas_de_cambio(y, x):
    """
    Tasa de cambio de cada par consecutivo, en unidades de amplitud por
    intervalo típico de muestreo: r_i = (y_{i+1} - y_i) / (dt_i / tau),
    con tau = mediana de los dt.
    """
    dt = np.diff(x)
    dt_norm = dt / np.median(dt)
    return np.diff(y) / dt_norm


def _residuos_ventana(y, x, n_espaciados):
    """
    Residuos de un predictor que estima cada observación como la media de las
    observaciones en la ventana causal [t_i - W, t_i), con
    W = n_espaciados * mediana de los espaciados.

    Solo se usan los objetivos admisibles: ventana dentro del rango observado
    y con al menos una observación. Devuelve (residuos, tiempos de los residuos).
    """
    W = n_espaciados * np.median(np.diff(x))

    # Tolerancia para errores de redondeo en el borde t_i - W. Sin ella, en una
    # malla uniforme t_i - W puede quedar 1e-16 por encima de la observación
    # que debería estar en el borde y la ventana la perdería.
    tol = 1e-9 * W

    # Ventana de cada t_i: índices j con t_i - W <= t_j < t_i, es decir [lo, hi)
    lo = np.searchsorted(x, x - W - tol, side="left")
    hi = np.searchsorted(x, x, side="left")
    n_ventana = hi - lo

    # Suma de y en cada ventana usando suma acumulada
    acum = np.concatenate(([0.0], np.cumsum(y)))
    suma_ventana = acum[hi] - acum[lo]

    # Objetivos admisibles: ventana dentro del rango observado y no vacía
    admisible = (x - W >= x[0] - tol) & (n_ventana > 0)

    # Residuos: r_i = y_i - media de la ventana
    r = y[admisible] - suma_ventana[admisible] / n_ventana[admisible]
    return r, x[admisible]


def _vecino_mas_cercano(x, buscado):
    """
    Función de selección: índice de la observación más cercana a cada instante
    buscado (x ordenado). En caso de empate se elige la de la derecha.
    buscado puede tener cualquier forma; el resultado tiene la misma.
    """
    n = len(x)
    # searchsorted da el vecino de la derecha; se cambia al de la izquierda
    # solo si está estrictamente más cerca.
    der = np.minimum(np.searchsorted(x, buscado, side="left"), n - 1)
    izq = np.maximum(der - 1, 0)
    usar_izq = np.abs(buscado - x[izq]) < np.abs(buscado - x[der])
    return np.where(usar_izq, izq, der)


def _simbolos_cuantiles(v):
    """
    Simbolización en 3 categorías equiprobables (0, 1, 2) por cuantiles.
    method="hazen" reproduce el cálculo de cuantiles de catch22.
    """
    umbrales = np.quantile(v, [1 / 3, 2 / 3], method="hazen")
    return np.searchsorted(umbrales, v, side="left")


def _primer_cero_sacf(rho):
    """Para _buscar_en_sacf: primer lag j >= 1 con rho_j <= 0, o None."""
    ceros = np.flatnonzero(rho[1:] <= 0)
    return None if ceros.size == 0 else float(ceros[0] + 1)


def _sacf_lags(y, x, j_ini, j_fin, dt_ref=None):
    """
    S-ACF de Kreutzer et al. (2023) para los lags j_ini, ..., j_fin - 1 de la
    grilla k_j = j * dt_ref. Por defecto dt_ref = mediana de los espaciados de
    x; se puede pasar otro (por ejemplo, el de la serie original).

    y debe tener media 0 (las series z-scoreadas ya la tienen).

    Se calcula para todos esos lags a la vez con una matriz (lags x puntos):
    la fila j contiene los instantes buscados t_i + k_j de todas las
    observaciones i, sin bucles de Python.

    Selección: observación más cercana a t_i + k_j (empate -> la de la derecha).
    Peso:      W(dt) = 1 / (1 + dt / dt_ref).

    Corrección por el peso medio (versión 0.2.0): cada lag se divide por
    w̄_j = (suma de los pesos) / (cantidad de pares válidos). Sin ella, el valor
    esperado de rho_j es w̄_j * rho(k_j): queda multiplicado por un factor que
    depende solo de la cadencia. Con muestreo regular w̄_j = 1 y no cambia nada.
    Dividir por w̄_j > 0 no cambia el signo, así que el primer cero (Embed2,
    tauresrat) es el mismo.

    Devuelve (rho corregida, w̄) para esos lags.
    """
    if dt_ref is None:
        dt_ref = np.median(np.diff(x))
    tol = 1e-6 * dt_ref  # tolerancia de redondeo (ver _n_lags_sacf)

    # Instantes buscados: matriz (lags x puntos)
    k = np.arange(j_ini, j_fin)[:, None] * dt_ref
    buscado = x[None, :] + k

    # Solo cuentan los instantes que caen dentro del registro: t_i + k <= t_N
    dentro = buscado <= x[-1] + tol

    # Selección: observación más cercana a cada instante buscado
    sel = _vecino_mas_cercano(x, buscado)

    # Peso según la distancia entre el instante buscado y el seleccionado
    w = 1 / (1 + np.abs(x[sel] - buscado) / dt_ref)

    # y tiene media 0, así que y_i - media = y_i
    productos = y[None, :] * y[sel] * w * dentro
    rho = productos.sum(axis=1) / np.sum(y * y)

    # Peso medio de los pares válidos de cada lag (todo lag j < J tiene al menos uno)
    w_bar = (w * dentro).sum(axis=1) / dentro.sum(axis=1)
    return rho / w_bar, w_bar


def _n_lags_sacf(x, dt_ref=None):
    """Cantidad total de lags de la grilla: J = floor(T / dt_ref) + 1."""
    if dt_ref is None:
        dt_ref = np.median(np.diff(x))
    # 1e-6: tolerancia de redondeo. Sin ella, en una malla uniforme
    # T / dt_ref puede dar 148.9999... y se perdería el último lag.
    return int(np.floor((x[-1] - x[0]) / dt_ref + 1e-6)) + 1


def _pares_lag(x, k, dt_ref):
    """
    Pares de la S-ACF para un solo lag k (Ec. 10 del documento):
      i:  índices con t_i + k <= t_N (t_N = último tiempo de x),
      nu: observación seleccionada, la más cercana a t_i + k (empate -> la de
          la derecha),
      w:  peso de selección, w_i = 1 / (1 + |t_nu_i - (t_i + k)| / dt_ref).

    Misma selección, peso y tolerancia que _sacf_lags. Si x es una serie
    derivada (por ejemplo, tasas en t_1 .. t_{N-1}), t_N es el último tiempo
    de esa serie.
    """
    tol = 1e-6 * dt_ref  # tolerancia de redondeo (ver _n_lags_sacf)
    buscado = x + k
    i = np.flatnonzero(buscado <= x[-1] + tol)
    nu = _vecino_mas_cercano(x, buscado[i])
    w = 1 / (1 + np.abs(x[nu] - buscado[i]) / dt_ref)
    return i, nu, w


# ------------------------------------------------------------
# Cálculo por demanda y compartido entre features
# ------------------------------------------------------------
# Los features de la ACF solo necesitan los primeros lags (hasta un cruce o un
# mínimo). Por eso la S-ACF se calcula por bloques: primero 64 lags, y si el
# feature no encuentra lo que busca, el bloque siguiente es el doble de grande.
#
# Lo ya calculado se guarda en _cache_sacf, así que si dos features piden la
# S-ACF de la misma serie, el segundo reutiliza (y solo extiende si hace falta)
# lo que calculó el primero. Un feature puede pedir también la S-ACF de otra
# serie derivada (por ejemplo, residuos), que se guarda en su propia entrada.
# Cada entrada guarda los arreglos mismos, así que su id no puede reutilizarse
# mientras la entrada exista. calcular_features vacía la caché en cada serie.

_cache_sacf = {}

# Máximo de elementos de una matriz intermedia por bloque, para acotar memoria
_MAX_ELEMENTOS_BLOQUE = 2_000_000


def _sacf_hasta(y, x, j_fin, dt_ref=None):
    """Devuelve rho[0 : j_fin], calculando solo los lags que falten."""
    return _sacf_y_peso_hasta(y, x, j_fin, dt_ref)[0]


def _sacf_y_peso_hasta(y, x, j_fin, dt_ref=None):
    """Devuelve (rho[0 : j_fin], w̄[0 : j_fin]), calculando solo los lags que falten."""
    clave = (id(y), id(x), dt_ref)
    if clave not in _cache_sacf:
        _cache_sacf[clave] = {"y": y, "x": x, "rho": np.empty(0), "w_bar": np.empty(0),
                              "J": _n_lags_sacf(x, dt_ref)}
    entrada = _cache_sacf[clave]

    j_fin = min(j_fin, entrada["J"])
    rho = entrada["rho"]

    # Calcula los lags faltantes en trozos que no excedan el límite de memoria
    paso = max(1, _MAX_ELEMENTOS_BLOQUE // len(x))
    nuevos, nuevos_w = [rho], [entrada["w_bar"]]
    for j in range(len(rho), j_fin, paso):
        r, w_bar = _sacf_lags(y, x, j, min(j + paso, j_fin), dt_ref)
        nuevos.append(r)
        nuevos_w.append(w_bar)
    entrada["rho"] = np.concatenate(nuevos)
    entrada["w_bar"] = np.concatenate(nuevos_w)

    return entrada["rho"][:j_fin], entrada["w_bar"][:j_fin]


def _irregularidad(y, x):
    """
    Irregularidad de la serie: mediana de 1 - w̄_j en los lags
    1 .. SACF_LAGS_IRREGULARIDAD (los que existan). Es 0 con muestreo regular
    (los valores menores que 1e-9 son redondeo y se llevan a 0).
    """
    w_bar = _sacf_y_peso_hasta(y, x, SACF_LAGS_IRREGULARIDAD + 1)[1][1:]
    if w_bar.size == 0:
        return 0.0
    irregularidad = float(np.median(1 - w_bar))
    return 0.0 if irregularidad < 1e-9 else irregularidad


def _decidir_minimo(r, j, umbral, completo, inicio=0):
    """
    ¿El mínimo local r[j] tiene prominencia >= umbral?

    Prominencia topográfica (la de scipy.signal.peak_prominences sobre -r): a
    cada lado de j se avanza mientras los valores no bajen de r[j], y se toma el
    máximo alcanzado; la prominencia es el menor de los dos máximos menos r[j].
    Equivale a pedir que a ambos lados aparezca un valor >= r[j] + umbral antes
    de un valor < r[j]. Con umbral = 0, todo mínimo local estricto la cumple.

    El lado izquierdo recorre r[inicio .. j - 1]. Si el lado derecho llega al
    final de r sin decidir, devuelve False cuando r es la curva completa
    (completo=True) y None si todavía faltan lags.
    """
    v = r[j]
    alto = v + umbral
    izquierda = False
    for i in range(j - 1, inicio - 1, -1):
        if r[i] >= alto:
            izquierda = True
            break
        if r[i] < v:
            break
    if not izquierda:
        return False
    for i in range(j + 1, len(r)):
        if r[i] >= alto:
            return True
        if r[i] < v:
            return False
    return False if completo else None


def _acotar_en_n(valor, n):
    """Centinela N: los features de la S-ACF no pasan de N (NaN queda NaN)."""
    return float(n) if valor > n else valor


def _buscar_en_sacf(y, x, buscar, limite=None, centinela=None, dt_ref=None):
    """
    Aplica buscar(rho) sobre prefijos crecientes de la S-ACF (64, 128, 256...
    lags) hasta que devuelva un resultado. buscar debe devolver None si en ese
    prefijo todavía no encuentra lo que busca.

    limite:    cantidad máxima de lags a revisar (por defecto, los J de la grilla).
    centinela: valor a devolver si se llega al límite sin encontrar nada
               (por defecto, J).
    dt_ref:    paso de la grilla de lags (por defecto, el de x).
    """
    J = _n_lags_sacf(x, dt_ref)
    limite = J if limite is None else min(limite, J)
    centinela = float(J) if centinela is None else centinela

    largo = 64
    while True:
        rho = _sacf_hasta(y, x, min(largo, limite), dt_ref)
        resultado = buscar(rho)
        if resultado is not None:
            return resultado
        if len(rho) >= limite:
            return centinela
        largo *= 2


def _outlier_include_mdrmd(y, x, signo):
    """
    Ubicación temporal, en [-1, 1], de los extremos de la serie (signo = +1
    para la cola superior, -1 para la inferior), según DN_OutlierInclude.

    Para cada umbral theta = 0, 0.01, 0.02, ... se toman los eventos
    signo * y_i >= theta y se calcula g(theta) = (mediana de sus tiempos - t_c) / (T/2).
    El feature es la mediana de g sobre los umbrales que sobreviven al recorte.

    Memoria: los conteos de eventos se obtienen de la serie ordenada, sin
    matriz; la matriz (umbrales x observaciones) para las medianas se arma
    solo con los umbrales que sobreviven al recorte y por bloques acotados.
    """
    delta = 0.01
    y_signo = signo * y
    n = len(y_signo)

    # Si el extremo no alcanza el primer escalón, no hay umbrales (igual que catch22)
    maximo = y_signo.max()
    if maximo < delta:
        return 0.0

    # Umbrales 0, delta, 2*delta, ... hasta el máximo. Por redondeo,
    # maximo / delta + 1 puede agregar un umbral mayor que el máximo (sin
    # eventos): se descarta antes de contar.
    umbrales = np.arange(int(maximo / delta + 1)) * delta
    umbrales = umbrales[umbrales <= maximo]
    n_umbrales = len(umbrales)

    # Eventos por umbral: #{y_signo >= theta} = n - #{y_signo < theta}
    n_eventos = n - np.searchsorted(np.sort(y_signo), umbrales, side="left")

    # --- Recorte de umbrales
    # (1) primer umbral con menos de 2 eventos
    pocos = np.flatnonzero(n_eventos < 2)
    corte_1 = pocos[0] if pocos.size else n_umbrales - 1
    # (2) último umbral con 100 * (eventos - 1) / (observaciones >= 0) > 2
    n_sobre_media = n_eventos[0]  # umbral 0: observaciones >= 0
    suficientes = np.flatnonzero(100 * (n_eventos - 1) / n_sobre_media > 2)
    corte_2 = suficientes[-1] if suficientes.size else 0
    n_filas = min(corte_1, corte_2) + 1

    # --- Mediana de los tiempos de los eventos en cada umbral, por bloques
    # x está ordenado, así que la mediana de un subconjunto es el elemento (o el
    # promedio de los dos elementos) del medio entre los marcados en cada fila.
    # cumsum cuenta cuántos eventos van hasta cada posición; argmax encuentra la
    # primera posición donde esa cuenta alcanza el rango buscado.
    mediana_t = np.empty(n_filas)
    paso = max(1, _MAX_ELEMENTOS_BLOQUE // n)
    for a in range(0, n_filas, paso):
        b = min(a + paso, n_filas)
        eventos = y_signo[None, :] >= umbrales[a:b, None]
        acumulado = np.cumsum(eventos, axis=1, dtype=np.int32)
        rango_bajo = (n_eventos[a:b] - 1) // 2 + 1
        rango_alto = n_eventos[a:b] // 2 + 1
        i_bajo = np.argmax(acumulado >= rango_bajo[:, None], axis=1)
        i_alto = np.argmax(acumulado >= rango_alto[:, None], axis=1)
        mediana_t[a:b] = (x[i_bajo] + x[i_alto]) / 2

    # --- Ubicación reescalada: t_1 -> -1, centro -> 0, t_N -> +1
    t_c = (x[0] + x[-1]) / 2
    T = x[-1] - x[0]
    g = (mediana_t - t_c) / (T / 2)

    return np.median(g)


# ------------------------------------------------------------
# Análisis de fluctuaciones en tiempo (reemplazo de SC_FluctAnal de catch22)
# ------------------------------------------------------------
# Versión de SC_FluctAnal_2_{dfa,rsrange}_50_1_..._logi_prop_r1 para muestreo
# irregular: escalas múltiplos enteros del espaciado mediano, perfil por
# integral con tope a los huecos, ventanas definidas por tiempo y exigencia de
# cobertura. El codo se busca como en catch22.
#
# Las dos features (dfa y rsrange) comparten escalas, perfil, ventanas y
# residuos, así que ambas curvas F(tau) se calculan una vez por serie y se
# guardan en _cache_fluct (calcular_features vacía la caché en cada serie).

FLUCT_N_ESCALAS = 50              # escalas log-espaciadas (igual que catch22)
FLUCT_ESCALA_MIN = 5              # escala mínima, en unidades de dt_ref
FLUCT_TOPE_HUECOS = 3             # tope a los huecos del perfil, en unidades de dt_ref
FLUCT_MIN_PUNTOS_VENTANA = 5      # puntos mínimos por ventana
FLUCT_COBERTURA_MIN = 0.5         # fracción de T que deben cubrir las ventanas válidas
FLUCT_MIN_PUNTOS_RECTA = 6        # puntos mínimos por recta al buscar el codo
FLUCT_MIN_ESCALAS = 12            # escalas mínimas (igual que catch22)
FLUCT_VALOR_CORTO = np.nan        # valor si hay pocas escalas (0 imita catch22)

_cache_fluct = {}


def _escalas_fluct(x):
    """
    Escalas tau = dt_ref * round(exp(...)), log-espaciadas entre
    FLUCT_ESCALA_MIN y M = floor(T / (2 dt_ref)) en unidades de dt_ref,
    sin repetidos. T = t_N - t_1 + dt_ref. Devuelve (dt_ref, T, taus).
    """
    dt_ref = np.median(np.diff(x))
    T = x[-1] - x[0] + dt_ref
    # 1e-6: tolerancia de redondeo (en malla uniforme T / (2 dt_ref) puede dar k - 1e-15)
    M = np.floor(T / (2 * dt_ref) + 1e-6)

    # Con M < escala mínima quedan a lo sumo 5 escalas distintas: no alcanza
    if M < FLUCT_ESCALA_MIN:
        return dt_ref, T, np.empty(0)

    exponentes = np.linspace(np.log(FLUCT_ESCALA_MIN), np.log(M), FLUCT_N_ESCALAS)
    # floor(v + 0.5): redondeo hacia arriba en los empates, como round() de C
    multiplos = np.unique(np.floor(np.exp(exponentes) + 0.5))
    return dt_ref, T, multiplos * dt_ref


FLUCT_PERFIL_PONDERADO = False   # False: suma acumulada simple, sin peso por tiempo

def _perfil_con_tope(y, x, dt_ref):
    """
    Perfil: p_0 = 0, p_k = p_{k-1} + y_k * w_k, con
    w_k = min(t_k - t_{k-1}, c * dt_ref) si FLUCT_PERFIL_PONDERADO, o w_k = 1 si no.
    """
    if not FLUCT_PERFIL_PONDERADO:
        return np.concatenate(([0.0], np.cumsum(y[1:])))
    paso = np.minimum(np.diff(x), FLUCT_TOPE_HUECOS * dt_ref)
    return np.concatenate(([0.0], np.cumsum(y[1:] * paso)))


def _fluctuaciones_escala(perfil, x, tau, T):
    """
    (F_dfa, F_rsrange) para la escala tau, con ventanas de tiempo
    [t_1 + j*tau, t_1 + (j+1)*tau), j = 0 .. floor(T / tau) - 1.

    En cada ventana con al menos FLUCT_MIN_PUNTOS_VENTANA puntos se ajusta una
    recta del perfil contra el tiempo y se toman los residuos r:
        dfa:     F = sqrt(media sobre ventanas de media(r^2))
        rsrange: F = sqrt(media sobre ventanas de (máx(r) - mín(r))^2)
    La escala es inválida (NaN, NaN) si no hay ventanas válidas o si cubren
    menos de FLUCT_COBERTURA_MIN * T.

    Solo se recorren las ventanas con puntos (no las vacías de los huecos), así
    que el costo es O(N) por escala aunque el muestreo sea muy irregular.
    """
    # n_ventanas y j se mantienen en float64 (enteros exactos): si T / tau
    # supera 2^63, convertirlos a int64 desbordaría.
    n_ventanas = np.floor(T / tau + 1e-6)

    # Ventana de cada punto. x está ordenado, así que j no decrece y los puntos
    # de una ventana son contiguos. 1e-6: un punto que por redondeo queda justo
    # antes de un borde se asigna a la ventana que empieza en ese borde. Los
    # índices se limitan a n_ventanas (los que llegan ahí quedan fuera).
    j = np.minimum(np.floor((x - x[0]) / tau + 1e-6), n_ventanas)
    n_dentro = np.searchsorted(j, n_ventanas, side="left")
    j = j[:n_dentro]

    # Ventanas con puntos: inicio y cantidad de puntos de cada una
    inicios = np.flatnonzero(np.concatenate(([True], j[1:] != j[:-1])))
    n = np.diff(np.append(inicios, n_dentro))

    validas = n >= FLUCT_MIN_PUNTOS_VENTANA
    n_val = int(validas.sum())
    if n_val == 0 or n_val * tau < FLUCT_COBERTURA_MIN * T:
        return np.nan, np.nan

    # Puntos de las ventanas válidas y ventana de cada uno
    nv = n[validas]
    punto_valido = np.repeat(validas, n)
    ventana = np.repeat(np.arange(n_val), nv)
    s, p = x[:n_dentro][punto_valido], perfil[:n_dentro][punto_valido]

    # Recta por mínimos cuadrados en cada ventana. Centrar en la media de la
    # ventana equivale a usar tiempos relativos al inicio (los residuos son los
    # mismos) y es más estable: r = (p - p_medio) - m * (s - s_medio)
    s_c = s - (np.bincount(ventana, weights=s) / nv)[ventana]
    p_c = p - (np.bincount(ventana, weights=p) / nv)[ventana]
    m = (np.bincount(ventana, weights=s_c * p_c)
         / np.bincount(ventana, weights=s_c * s_c))
    r = p_c - m[ventana] * s_c

    # dfa: media de r^2 en cada ventana, y luego media entre ventanas
    f_dfa = np.sqrt(np.mean(np.bincount(ventana, weights=r * r) / nv))

    # rsrange: rango de los residuos en cada ventana
    inicios_v = np.cumsum(nv) - nv
    rango = np.maximum.reduceat(r, inicios_v) - np.minimum.reduceat(r, inicios_v)
    f_rs = np.sqrt(np.mean(rango ** 2))

    return f_dfa, f_rs


def _curvas_fluct(y, x):
    """
    Escalas y curvas F_dfa(tau), F_rsrange(tau) de la serie, calculadas una
    sola vez por serie. Devuelve None si hay menos de FLUCT_MIN_ESCALAS escalas.
    """
    # Si ya se calculó para esta misma serie, se reutiliza
    if _cache_fluct.get("y") is y and _cache_fluct.get("x") is x:
        return _cache_fluct["curvas"]

    dt_ref, T, taus = _escalas_fluct(x)
    if taus.size < FLUCT_MIN_ESCALAS:
        curvas = None
    else:
        perfil = _perfil_con_tope(y, x, dt_ref)
        F = np.array([_fluctuaciones_escala(perfil, x, tau, T) for tau in taus])
        curvas = {"taus": taus, "dfa": F[:, 0], "rsrange": F[:, 1]}

    _cache_fluct.update(y=y, x=x, curvas=curvas)
    return curvas


def _codo_fluct(u, v):
    """
    Codo de v contra u: para cada i = k .. n - k (k = FLUCT_MIN_PUNTOS_RECTA)
    se ajusta una recta a los puntos 0..i-1 y otra a los puntos i-1..n-1
    (comparten el punto i-1). El error es la suma de las normas euclidianas de
    los residuos de ambas rectas. Devuelve i_mejor / n, con i_mejor el primer
    i de error mínimo (fracción de escalas antes del codo, incluido).
    """
    n = len(u)
    k = FLUCT_MIN_PUNTOS_RECTA
    errores = np.empty(n - 2 * k + 1)
    for i in range(k, n - k + 1):
        a = np.polyfit(u[:i], v[:i], 1)
        b = np.polyfit(u[i - 1:], v[i - 1:], 1)
        errores[i - k] = (np.linalg.norm(np.polyval(a, u[:i]) - v[:i])
                          + np.linalg.norm(np.polyval(b, u[i - 1:]) - v[i - 1:]))
    i_mejor = np.argmin(errores) + k  # argmin devuelve el primero
    return i_mejor / n


def _fluct_anal_T(y, x, metodo):
    """Fracción de escalas antes del codo de log F(tau) contra log tau."""
    curvas = _curvas_fluct(y, x)
    if curvas is None:
        return FLUCT_VALOR_CORTO

    # Se quitan las escalas inválidas y las de F = 0 (cuyo log es -inf)
    taus, F = curvas["taus"], curvas[metodo]
    usar = np.isfinite(F) & (F > 0)
    if usar.sum() < FLUCT_MIN_ESCALAS:
        return FLUCT_VALOR_CORTO

    return _codo_fluct(np.log(taus[usar]), np.log(F[usar]))


# ------------------------------------------------------------
# Espectro Lomb-Scargle (reemplazo de los SP_Summaries de catch22)
# ------------------------------------------------------------
# Los dos features SP usan el mismo espectro, así que se calcula una vez por
# serie y se guarda aquí (calcular_features vacía la caché en cada serie).
_cache_espectro = {}

# Bajo este costo (N * nfft) se usa el método exacto (cython: O(N * nfft) en
# tiempo, O(N + nfft) en memoria). Sobre él, el método rápido de Press y
# Rybicki, reparando con el exacto las frecuencias en que falla.
LS_MAX_EXACTO = 20_000_000


def _espectro_ls(y, x):
    """
    Etapa 1: espectro Lomb-Scargle en la misma grilla y con la misma escala
    que catch22. y: serie z-scoreada. x: tiempos.
    Las frecuencias quedan en radianes por dt_ref (intervalo mediano), de 0 a pi.

    Método exacto si N * nfft <= LS_MAX_EXACTO. Si no, método rápido, con la
    frecuencia de Nyquist y toda frecuencia no finita o negativa recalculadas
    con el exacto (el rápido puede dar potencias negativas y errores grandes
    por bin cuando hay gaps). En todos los casos se exige psd >= 0.
    """
    # Si ya se calculó para esta misma serie, se reutiliza
    if _cache_espectro.get("y") is y and _cache_espectro.get("x") is x:
        return _cache_espectro["w"], _cache_espectro["Sw"]

    dt_ref = np.median(np.diff(x))
    J = _n_lags_sacf(x, dt_ref)              # equivalente a N
    nfft = int(2 ** np.ceil(np.log2(J)))     # igual que catch22

    m = np.arange(1, nfft // 2 + 1)
    f = m / (nfft * dt_ref)  # ciclos por unidad de tiempo
    ls = LombScargle(x, y, fit_mean=False, center_data=False)

    if len(x) * nfft <= LS_MAX_EXACTO:
        psd = ls.power(f, method="cython", normalization="psd")
    else:
        with np.errstate(divide="ignore", invalid="ignore"):
            psd = ls.power(f, method="fast", normalization="psd",
                           assume_regular_frequency=True)
        malas = ~np.isfinite(psd) | (psd < 0)
        malas[-1] = True  # Nyquist siempre con el método exacto
        psd[malas] = ls.power(f[malas], method="cython", normalization="psd")

    # El exacto es >= 0 en teoría; esto solo elimina errores de redondeo
    psd = np.maximum(psd, 0.0)

    # Escala de catch22: |FFT|^2 / N, duplicando todo salvo los extremos.
    # La frecuencia 0 vale 0 porque y tiene media 0.
    S = np.concatenate([[0.0], 2 * psd])
    S[-1] /= 2

    w = 2 * np.pi * np.arange(len(S)) / nfft
    Sw = S / (2 * np.pi)

    _cache_espectro.update(y=y, x=x, w=w, Sw=Sw)
    return w, Sw


# ============================================================
# Features
# ============================================================

@registrar_feature("SB_BinaryStats_mean_longstretch1_T")
def f_mean_longstretch1_T(y, x):
    """
    Duración de la racha más larga de observaciones sobre la media.
    y ya está z-scoreado, por lo que la media es 0.
    """
    # Serie constante: el z-score dejó y en NaN
    if np.isnan(y[0]):
        return np.nan

    # Binarización: s_i = 1 si y_i > media
    s = (y > 0).astype(np.int8)

    i_ini, i_fin = _rachas_de_unos(s)
    if i_ini.size == 0:
        return 0.0

    # Cada s_i corresponde a la observación i: D_k = t_fin - t_ini
    D = x[i_fin] - x[i_ini]
    return D.max()


@registrar_feature("SB_BinaryStats_diff_longstretch0_T")
def f_diff_longstretch0_T(y, x):
    """
    Duración de la racha más larga de diferencias sucesivas no positivas.
    """
    # Serie constante: el z-score dejó y en NaN
    if np.isnan(y[0]):
        return np.nan

    # Binarización: s_i = 1 si y_{i+1} - y_i > 0
    s = (np.diff(y) > 0).astype(np.int8)

    # Rachas de ceros en s = rachas de unos en (1 - s)
    i_ini, i_fin = _rachas_de_unos(1 - s)
    if i_ini.size == 0:
        return 0.0

    # Cada s_i corresponde al par (y_i, y_{i+1}): D_k = t_{fin+1} - t_ini
    D = x[i_fin + 1] - x[i_ini]
    return D.max()


@registrar_feature("FC_LocalSimple_mean3_stderr_T")
def f_fc_mean3_stderr_T(y, x):
    """
    Desviación estándar de los residuos de un predictor que estima cada
    observación como la media de las observaciones en una ventana causal
    de duración W = 3 * mediana(espaciado).
    """
    # Serie constante: el z-score dejó y en NaN
    if np.isnan(y[0]):
        return np.nan

    # Residuos con ventana W = 3 * mediana de los espaciados
    r, _ = _residuos_ventana(y, x, 3)
    if r.size < 2:
        return np.nan

    return r.std(ddof=1)


@registrar_feature("MD_hrv_classic_pnn40_T")
def f_pnn40_T(y, x):
    """
    Proporción de pares consecutivos cuya tasa de cambio, en unidades de
    sigma por intervalo típico de muestreo, supera 0.04.
    """
    # Serie constante: el z-score dejó y en NaN
    if np.isnan(y[0]):
        return np.nan

    # Tasa local de cambio en valor absoluto: |r_i|
    r = np.abs(_tasas_de_cambio(y, x))

    # Proporción de pares con r_i > 0.04, sobre los N - 1 pares
    return np.mean(r > 0.04)


@registrar_feature("DN_HistogramMode_5")
def f_histogram_mode_5(y, x):
    """Centro del bin modal de un histograma de 5 bins (no usa x)."""
    # Serie constante: el z-score dejó y en NaN
    if np.isnan(y[0]):
        return np.nan
    return _histogram_mode(y, 5)


@registrar_feature("DN_HistogramMode_10")
def f_histogram_mode_10(y, x):
    """Centro del bin modal de un histograma de 10 bins (no usa x)."""
    # Serie constante: el z-score dejó y en NaN
    if np.isnan(y[0]):
        return np.nan
    return _histogram_mode(y, 10)


@registrar_feature("CO_trev_1_num_T")
def f_trev_1_num_T(y, x):
    """
    Media de las tasas de cambio al cubo, en unidades de sigma por
    intervalo típico de muestreo.
    """
    # Serie constante: el z-score dejó y en NaN
    if np.isnan(y[0]):
        return np.nan

    # Tasa local de cambio con signo: r_i
    r = _tasas_de_cambio(y, x)

    # Tercer momento: media de r_i^3 sobre los N - 1 pares
    return np.mean(r**3)


@registrar_feature("SB_MotifThree_quantile_hh_T")
def f_motifthree_hh_T(y, x):
    """
    Entropía de Shannon de los pares consecutivos de símbolos (3 categorías
    por cuantiles), con cada par ponderado por el inverso de su intervalo.
    """
    # Serie constante: el z-score dejó y en NaN
    if np.isnan(y[0]):
        return np.nan

    # Simbolización en 3 categorías equiprobables (0, 1, 2) por cuantiles
    s = _simbolos_cuantiles(y)

    # Pesos de cada par: w_k = 1 / max(dt_k, tau), normalizados a suma 1
    dt = np.diff(x)
    tau = np.median(dt)
    w = 1 / np.maximum(dt, tau)
    w = w / w.sum()

    # Probabilidad ponderada de cada par (i, j), codificado como 3*i + j
    pares = 3 * s[:-1] + s[1:]
    p = np.bincount(pares, weights=w, minlength=9)

    # Entropía de Shannon (log natural), ignorando pares con probabilidad 0
    p = p[p > 0]
    return -np.sum(p * np.log(p))


@registrar_feature("CO_f1ecac_T", usa_grilla=True)
def f_f1ecac_T(y, x):
    """
    Primer lag (en unidades de dt_ref) en que la S-ACF cae bajo 1/e,
    interpolado linealmente. Si nunca cae, devuelve J. El resultado se acota
    en N.
    """
    # Serie constante: el z-score dejó y en NaN
    if np.isnan(y[0]):
        return np.nan

    theta = 1 / np.e

    def buscar(rho):
        # k*: primer j con rho[j + 1] < theta
        cruces = np.flatnonzero(rho[1:] < theta)
        if cruces.size == 0:
            return None
        k = cruces[0]
        # Interpolación lineal entre rho[k] y rho[k + 1]
        return k + (theta - rho[k]) / (rho[k + 1] - rho[k])

    return _acotar_en_n(_buscar_en_sacf(y, x, buscar), len(y))


@registrar_feature("CO_FirstMin_ac_T", usa_grilla=True)
def f_firstmin_ac_T(y, x):
    """
    Primer mínimo local de la S-ACF (en unidades de dt_ref) con prominencia
    >= SACF_PROMINENCIA * irregularidad. Si no hay, devuelve J. El resultado
    se acota en N.
    """
    # Serie constante: el z-score dejó y en NaN
    if np.isnan(y[0]):
        return np.nan

    J = _n_lags_sacf(x)
    umbral = SACF_PROMINENCIA * _irregularidad(y, x)

    def buscar(rho):
        # j es mínimo local si rho[j] < rho[j - 1] y rho[j] < rho[j + 1]
        es_minimo = (rho[1:-1] < rho[:-2]) & (rho[1:-1] < rho[2:])
        for j in np.flatnonzero(es_minimo) + 1:
            decision = _decidir_minimo(rho, j, umbral, completo=len(rho) >= J)
            if decision is None:
                return None  # hacen falta más lags para decidir este mínimo
            if decision:
                return float(j)
        return None

    return _acotar_en_n(_buscar_en_sacf(y, x, buscar), len(y))


@registrar_feature("IN_AutoMutualInfoStats_40_gaussian_fmmi_T", usa_grilla=True)
def f_fmmi_T(y, x):
    """
    Primer mínimo local (en unidades de dt_ref) de la información mutua
    gaussiana I_j = -1/2 log(1 - rho_j^2), con rho_j la S-ACF, en los lags
    j = 2 .. j_max - 1, con j_max = min(40, ceil(J / 2)), cuya prominencia en
    |rho| (lags 1 .. j_max) sea >= SACF_PROMINENCIA * irregularidad. Si no hay,
    devuelve j_max. El resultado se acota en N.
    """
    # Serie constante: el z-score dejó y en NaN
    if np.isnan(y[0]):
        return np.nan

    J = _n_lags_sacf(x)
    j_max = min(40, int(np.ceil(J / 2)))
    umbral = SACF_PROMINENCIA * _irregularidad(y, x)

    # S-ACF en los lags 0 .. j_max (comparte la caché con los demás features)
    rho = _sacf_hasta(y, x, j_max + 1)

    # I_j es estrictamente creciente en rho_j^2, así que sus mínimos locales son
    # los de rho_j^2. Comparar rho_j^2 evita el log, que no está definido si
    # |rho_j| >= 1 (puede pasar en la S-ACF, porque una misma observación puede
    # seleccionarse varias veces). r2[m] corresponde al lag j = m + 1.
    r2 = rho[1:] ** 2

    # j es mínimo local si I_j < I_{j-1} y I_j < I_{j+1}, con j = 2 .. j_max - 1
    es_minimo = (r2[1:-1] < r2[:-2]) & (r2[1:-1] < r2[2:])
    # Los mínimos de rho_j^2 son los de |rho_j|; la prominencia se mide en |rho|
    abs_rho = np.abs(rho)
    for q in np.flatnonzero(es_minimo):
        j = q + 2  # es_minimo[q] corresponde al lag j = q + 2
        if _decidir_minimo(abs_rho, j, umbral, completo=True, inicio=1):
            return _acotar_en_n(float(j), len(y))
    return _acotar_en_n(float(j_max), len(y))


@registrar_feature("CO_HistogramAMI_even_2_5_T", usa_grilla=True)
def f_histogram_ami_even_2_5_T(y, x):
    """
    Información mutua entre cada valor y el seleccionado 2 * dt_ref después,
    con un histograma de 5 bins y cada par ponderado por su peso de selección.
    """
    # Serie constante: el z-score dejó y en NaN
    if np.isnan(y[0]):
        return np.nan

    n_bins = 5

    # --- 1) Pares (y_i, y_nu_i) del lag 2 * dt_ref y sus pesos (Ec. 10)
    dt_ref = np.median(np.diff(x))
    i, nu, w = _pares_lag(x, 2 * dt_ref, dt_ref)
    if i.size == 0:
        return np.nan

    # --- 2) Bins: rango ampliado en 0.1 por lado, 5 bins de igual ancho (Ec. 21)
    ancho = (y.max() - y.min() + 0.2) / n_bins
    bordes = y.min() - 0.1 + ancho * np.arange(n_bins + 1)
    # Bin (base cero) tal que E_b <= y < E_{b+1}, igual que histbinassign
    beta = np.clip(np.searchsorted(bordes, y, side="right") - 1, 0, n_bins - 1)

    # --- 3) Histograma conjunto ponderado; marginales calculadas a partir de él
    pares = n_bins * beta[i] + beta[nu]  # par (a, b) codificado como 5*a + b
    p = np.bincount(pares, weights=w, minlength=n_bins**2).reshape(n_bins, n_bins)
    p /= p.sum()
    p_a = p.sum(axis=1)  # marginal de y_i
    p_b = p.sum(axis=0)  # marginal de y_nu_i

    # --- 4) Información mutua (log natural), ignorando las celdas con p = 0
    a, b = np.nonzero(p)
    q = p[a, b]
    return float(np.sum(q * np.log(q / (p_a[a] * p_b[b]))))


@registrar_feature("PD_PeriodicityWang_th0_01_T", usa_grilla=True)
def f_periodicity_wang_T(y, x):
    """
    Período dominante (en unidades de dt_ref) como el primer pico de la
    autocovarianza de los residuos de un spline cúbico, según Wang et al. (2007).
    El pico debe superar a su valle anterior en max(0.01, umbral * N_ss / N),
    con umbral = SACF_PROMINENCIA * irregularidad. Devuelve el lag del pico,
    como catch22, acotado en N. Si ningún pico cumple las condiciones,
    devuelve 0.
    """
    # Serie constante: el z-score dejó y en NaN
    if np.isnan(y[0]):
        return np.nan

    umbral = SACF_PROMINENCIA * _irregularidad(y, x)

    # --- 1) Spline cúbico con un nudo interior en el tiempo de la muestra central
    # Base: 1, t, t^2, t^3, (t - t_kappa)_+^3, con kappa = floor(N/2) (1-based)
    t_kappa = x[len(x) // 2 - 1]
    base = np.column_stack([
        np.ones_like(x), x, x**2, x**3,
        np.maximum(x - t_kappa, 0) ** 3,
    ])
    coef = np.linalg.lstsq(base, y, rcond=None)[0]
    u = y - base @ coef

    # Residuos nulos (por ejemplo, N <= 5 puntos): no hay estructura que buscar
    suma_cuadrados = np.sum(u * u)
    if suma_cuadrados <= 1e-12 * len(u):
        return 0.0

    # --- 2) Autocovarianza r(j) = N_ss / n_j * rho_j, para j = 1, ..., K
    J = _n_lags_sacf(x)
    K = int(np.ceil(J / 3))
    dt_ref = np.median(np.diff(x))
    tol = 1e-6 * dt_ref
    subida_minima = max(0.01, umbral * suma_cuadrados / len(u))

    def buscar(rho):
        # acf[i] corresponde al lag j = i + 1 (igual que en catch22)
        j = np.arange(1, len(rho))
        # n_j: cantidad de i con t_i + k_j <= t_N
        n_j = np.searchsorted(x, x[-1] - j * dt_ref + tol, side="right")
        acf = suma_cuadrados / n_j * rho[1:]

        # --- 3) Picos y valles: máximos y mínimos locales de acf
        pendiente = np.diff(acf)
        entra, sale = pendiente[:-1], pendiente[1:]
        valles = np.flatnonzero((entra < 0) & (sale > 0)) + 1
        picos = np.flatnonzero((entra > 0) & (sale < 0)) + 1

        # --- 4) Primer pico con un valle antes, que lo supere en >= subida_minima y sea >= 0
        for p in picos:
            antes = valles[valles < p]
            if antes.size == 0:
                continue
            q = antes[-1]  # valle más cercano antes del pico
            if acf[p] - acf[q] >= subida_minima and acf[p] >= 0:
                return float(p + 1)  # acf[p] es el lag p + 1: se devuelve el lag, como catch22
        return None

    # Se revisan los lags 0..K (rho incluye el lag 0, que buscar descarta)
    return _acotar_en_n(_buscar_en_sacf(u, x, buscar, limite=K + 1, centinela=0.0), len(y))


@registrar_feature("FC_LocalSimple_mean1_tauresrat_T", usa_grilla=True)
def f_fc_mean1_tauresrat_T(y, x):
    """
    Cociente entre el primer cruce por cero de la S-ACF de los residuos de un
    predictor con ventana W = mediana(espaciado) y el de la serie original.
    """
    # Serie constante: el z-score dejó y en NaN
    if np.isnan(y[0]):
        return np.nan

    # La grilla de lags de ambas S-ACF usa el dt_ref de la serie original
    dt_ref = np.median(np.diff(x))

    # tau(serie) = primer lag j >= 1 con rho_j <= 0 (si no hay, J de esa serie)
    # Residuos del predictor con ventana de un espaciado típico, centrados
    # (la S-ACF resta la media de la serie)
    e, x_e = _residuos_ventana(y, x, 1)
    e = e - e.mean() if e.size else e

    # Con menos de 2 residuos, o residuos sin variación, la S-ACF no está definida
    if e.size < 2 or np.sum(e * e) <= 1e-12 * e.size:
        return np.nan

    tau_e = _buscar_en_sacf(e, x_e, _primer_cero_sacf, dt_ref=dt_ref)
    tau_y = _buscar_en_sacf(y, x, _primer_cero_sacf)
    return tau_e / tau_y


@registrar_feature("CO_Embed2_Dist_tau_d_expfit_meandiff_T", usa_grilla=True)
def f_embed2_dist_expfit_meandiff_T(y, x):
    """
    Diferencia absoluta media entre el histograma de las distancias de un
    embedding 2-D de las tasas de cambio, con retardo en el tiempo, y la
    densidad exponencial de igual media. Cada distancia se pondera por el peso
    de selección de su par.
    """
    # Serie constante: el z-score dejó y en NaN
    if np.isnan(y[0]):
        return np.nan

    # --- 1) Retardo: primer cero de la S-ACF (J si no hay), reemplazado por
    # floor(J / 10) si lo supera
    dt_ref = np.median(np.diff(x))
    J = _n_lags_sacf(x)
    tau = int(_buscar_en_sacf(y, x, _primer_cero_sacf))
    if tau > J / 10:
        tau = J // 10

    # --- 2) Tasas de cambio, cada una en el inicio de su intervalo (t_1 .. t_{N-1})
    r = _tasas_de_cambio(y, x)
    x_r = x[:-1]

    # --- 3) Pares de la Ec. (10) sobre la serie de tasas, con lag tau * dt_ref.
    # El peso usa el dt_ref de la serie original, igual que el lag.
    i, nu, w = _pares_lag(x_r, tau * dt_ref, dt_ref)

    # Con menos de 2 distancias la desviación estándar (y la regla de Scott)
    # no está definida
    if i.size < 2:
        return np.nan

    # Distancia entre puntos consecutivos del embedding (Ec. 51)
    d = np.sqrt(r[i] ** 2 + r[nu] ** 2)

    # --- 4) Número de bins por la regla de Scott, con la desviación sin ponderar
    M = d.size
    sd = d.std(ddof=1)
    if sd < 0.001:
        return 0.0
    d_min, d_max = d.min(), d.max()
    n_bins = int(np.ceil((d_max - d_min) / (3.5 * sd * M ** (-1 / 3))))

    # --- 5) Fracción ponderada de las distancias en cada bin. Asignación como en
    # catch22: bin = floor((d - min) / ancho), con el máximo en el último bin
    ancho = (d_max - d_min) / n_bins
    bin_d = np.clip(((d - d_min) / ancho).astype(np.int64), 0, n_bins - 1)
    p = np.bincount(bin_d, weights=w, minlength=n_bins) / w.sum()

    # --- 6) Densidad exponencial con la media ponderada, en los centros de los bins
    media = np.sum(w * d) / w.sum()
    bordes = d_min + ancho * np.arange(n_bins + 1)
    centros = (bordes[:-1] + bordes[1:]) / 2
    exponencial = np.exp(-centros / media) / media
    return float(np.mean(np.abs(p - exponencial)))


@registrar_feature("DN_OutlierInclude_p_001_mdrmd_T")
def f_outlier_include_p_T(y, x):
    """Ubicación temporal de los extremos positivos, en [-1, 1]."""
    # Serie constante: el z-score dejó y en NaN
    if np.isnan(y[0]):
        return np.nan
    return _outlier_include_mdrmd(y, x, +1)


@registrar_feature("DN_OutlierInclude_n_001_mdrmd_T")
def f_outlier_include_n_T(y, x):
    """Ubicación temporal de los extremos negativos, en [-1, 1]."""
    # Serie constante: el z-score dejó y en NaN
    if np.isnan(y[0]):
        return np.nan
    return _outlier_include_mdrmd(y, x, -1)


@registrar_feature("SB_TransitionMatrix_3ac_sumdiagcov_T", usa_grilla=True)
def f_transition_matrix_sumdiagcov_T(y, x):
    """
    Suma de las varianzas de las columnas de la matriz de transición entre
    3 símbolos, tras diezmar la serie en el tiempo a la escala del primer
    cero de la S-ACF.
    """
    # Serie constante: el z-score dejó y en NaN
    if np.isnan(y[0]):
        return np.nan

    # --- 1) Escala: primer cero de la S-ACF, en unidades de dt_ref (J si no hay)
    dt_ref = np.median(np.diff(x))
    tau = _buscar_en_sacf(y, x, _primer_cero_sacf)
    paso = tau * dt_ref

    # --- 2) Diezmado en el tiempo: instantes u_m = t_1 + m * paso
    # (1e-6: misma tolerancia de redondeo que en la grilla de la S-ACF)
    M = int(np.floor((x[-1] - x[0]) / paso + 1e-6)) + 1
    u = x[0] + np.arange(M) * paso

    # Cada instante toma el valor de la observación más cercana
    sel = _vecino_mas_cercano(x, u)
    y_diezmada = y[sel]

    # Instante resuelto: la observación está a no más de gamma * paso (gamma = 1/2)
    resuelto = np.abs(x[sel] - u) <= 0.5 * paso

    # --- 3) Simbolización de los valores diezmados en 3 categorías
    s = _simbolos_cuantiles(y_diezmada)

    # --- 4) Matriz de transición con los pares consecutivos ambos resueltos
    par_valido = resuelto[:-1] & resuelto[1:]
    if not par_valido.any():
        return np.nan
    pares = 3 * s[:-1] + s[1:]  # par (a, b) codificado como 3*a + b
    T = np.bincount(pares[par_valido], minlength=9).reshape(3, 3) / par_valido.sum()

    # --- 5) Suma de las varianzas de las columnas (varianza muestral, ddof=1)
    return np.var(T, axis=0, ddof=1).sum()


@registrar_feature("SC_FluctAnal_2_dfa_50_1_2_logi_prop_r1_T")
def f_fluctanal_dfa_T(y, x):
    """Proporción de escalas antes del quiebre de la curva DFA (en tiempo)."""
    # Serie constante: el z-score dejó y en NaN
    if np.isnan(y[0]):
        return np.nan
    return _fluct_anal_T(y, x, "dfa")


@registrar_feature("SC_FluctAnal_2_rsrange_50_1_logi_prop_r1_T")
def f_fluctanal_rsrange_T(y, x):
    """Proporción de escalas antes del quiebre de la curva de rango reescalado (en tiempo)."""
    # Serie constante: el z-score dejó y en NaN
    if np.isnan(y[0]):
        return np.nan
    return _fluct_anal_T(y, x, "rsrange")


# Etapa 2: idéntica a SP_Summaries_welch_rect de catch22

@registrar_feature("SP_Summaries_welch_rect_area_5_1_LS", usa_grilla=True)
def f_sp_area_5_1_ls(y, x):
    """Redefinición de SP_Summaries_welch_rect_area_5_1 con Lomb-Scargle."""
    # Serie constante: el z-score dejó y en NaN
    if np.isnan(y[0]):
        return np.nan
    w, Sw = _espectro_ls(y, x)
    if np.any(np.isinf(Sw)):
        return 0.0
    dw = w[1] - w[0]
    return float(np.sum(Sw[: len(Sw) // 5]) * dw)


@registrar_feature("SP_Summaries_welch_rect_centroid_LS", usa_grilla=True)
def f_sp_centroid_ls(y, x):
    """Redefinición de SP_Summaries_welch_rect_centroid (radianes por dt_ref)."""
    # Serie constante: el z-score dejó y en NaN
    if np.isnan(y[0]):
        return np.nan
    w, Sw = _espectro_ls(y, x)
    if np.any(np.isinf(Sw)):
        return 0.0
    acumulado = np.cumsum(Sw)
    return float(w[np.argmax(acumulado > acumulado[-1] * 0.5)])
