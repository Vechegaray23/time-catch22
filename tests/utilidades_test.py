"""Utilidades compartidas para ejecutar tests con unittest o pytest."""

import importlib.util
import unittest

try:
    import pytest  # type: ignore

    slow_mark = pytest.mark.slow
except ImportError:

    def slow_mark(obj):
        return obj


# El oráculo (tests/referencia/tcatch.py) usa astropy 7.2.0, que exige
# Python >= 3.11: el extra "test" no lo instala en Python 3.10. Sin astropy, las
# pruebas que comparan contra el oráculo se saltan de forma explícita y el resto
# de la suite corre igual (DECISIONES.md, sección 9). Si astropy está instalado,
# un error al importar la referencia no se oculta.
if importlib.util.find_spec("astropy") is None:
    ref = None
else:
    from tests.referencia import tcatch as ref

MOTIVO_SIN_ORACULO = (
    "astropy no está disponible: se omite la comparación con el oráculo "
    "tests/referencia/tcatch.py (requiere astropy 7.2.0, Python >= 3.11)"
)

requiere_oraculo = unittest.skipIf(ref is None, MOTIVO_SIN_ORACULO)
