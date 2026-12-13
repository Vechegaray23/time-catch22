"""Cálculo en C de 22 features para series temporales con muestreo irregular."""

import sys
import types

from ._api import (
    FEATURES,
    FEATURES_GRILLA,
    FLUCT_COBERTURA_MIN,
    FLUCT_ESCALA_MIN,
    FLUCT_MIN_ESCALAS,
    FLUCT_MIN_PUNTOS_RECTA,
    FLUCT_MIN_PUNTOS_VENTANA,
    FLUCT_N_ESCALAS,
    FLUCT_PERFIL_PONDERADO,
    FLUCT_TOPE_HUECOS,
    FLUCT_VALOR_CORTO,
    JN_AVISO,
    JN_MAXIMO,
    LS_MAX_EXACTO,
    MIN_OBSERVACIONES,
    SACF_LAGS_IRREGULARIDAD,
    SACF_PROMINENCIA,
    TOL_DUPLICADOS,
    __version__,
    calcular_features,
    calcular_features_plano,
)

__all__ = [
    "__version__",
    "FEATURES",
    "FEATURES_GRILLA",
    "MIN_OBSERVACIONES",
    "TOL_DUPLICADOS",
    "JN_AVISO",
    "JN_MAXIMO",
    "FLUCT_N_ESCALAS",
    "FLUCT_ESCALA_MIN",
    "FLUCT_TOPE_HUECOS",
    "FLUCT_MIN_PUNTOS_VENTANA",
    "FLUCT_COBERTURA_MIN",
    "FLUCT_MIN_PUNTOS_RECTA",
    "FLUCT_MIN_ESCALAS",
    "FLUCT_VALOR_CORTO",
    "FLUCT_PERFIL_PONDERADO",
    "LS_MAX_EXACTO",
    "SACF_PROMINENCIA",
    "SACF_LAGS_IRREGULARIDAD",
    "calcular_features",
    "calcular_features_plano",
]

_SOLO_LECTURA = frozenset(
    {
        "__version__",
        "FEATURES",
        "FEATURES_GRILLA",
        "MIN_OBSERVACIONES",
        "TOL_DUPLICADOS",
        "JN_AVISO",
        "JN_MAXIMO",
        "FLUCT_N_ESCALAS",
        "FLUCT_ESCALA_MIN",
        "FLUCT_TOPE_HUECOS",
        "FLUCT_MIN_PUNTOS_VENTANA",
        "FLUCT_COBERTURA_MIN",
        "FLUCT_MIN_PUNTOS_RECTA",
        "FLUCT_MIN_ESCALAS",
        "FLUCT_VALOR_CORTO",
        "FLUCT_PERFIL_PONDERADO",
        "LS_MAX_EXACTO",
        "SACF_PROMINENCIA",
        "SACF_LAGS_IRREGULARIDAD",
    }
)


class _ModuloSoloLectura(types.ModuleType):
    """Impide modificar o eliminar las constantes exportadas del paquete."""

    def __setattr__(self, name, value):
        if name in _SOLO_LECTURA:
            raise AttributeError(f"la constante '{name}' es de solo lectura")
        super().__setattr__(name, value)

    def __delattr__(self, name):
        if name in _SOLO_LECTURA:
            raise AttributeError(f"la constante '{name}' es de solo lectura")
        super().__delattr__(name)


sys.modules[__name__].__class__ = _ModuloSoloLectura
