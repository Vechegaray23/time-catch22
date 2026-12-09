"""Utilidades compartidas para ejecutar tests con unittest o pytest."""

try:
    import pytest  # type: ignore

    slow_mark = pytest.mark.slow
except ImportError:

    def slow_mark(obj):
        return obj
