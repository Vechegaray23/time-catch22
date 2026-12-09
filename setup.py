"""Script de compilación para la extensión en C de tcatch."""

import os
import pathlib
import re
import shlex
import sys
import sysconfig

try:
    import packaging.licenses  # noqa: F401
except ImportError:
    try:
        from pip._vendor import packaging as _vp

        sys.modules["packaging"] = _vp
        for _sub in (
            "licenses",
            "markers",
            "requirements",
            "specifiers",
            "tags",
            "utils",
            "version",
        ):
            _mod = getattr(_vp, _sub, None)
            if _mod is not None:
                sys.modules[f"packaging.{_sub}"] = _mod
    except Exception:
        pass

from setuptools import Extension, find_packages, setup
from setuptools.command.build_ext import build_ext


RAIZ = pathlib.Path(__file__).resolve().parent
HEADER_CONSTANTES = RAIZ / "src" / "tcatch" / "c" / "tcatch_constantes.h"


def leer_version():
    """Lee la versión desde TCATCH_VERSION en tcatch_constantes.h (fuente única)."""
    contenido = HEADER_CONSTANTES.read_text(encoding="utf-8")
    coincidencia = re.search(
        r'^\s*#\s*define\s+TCATCH_VERSION\s+"([^"]+)"',
        contenido,
        re.MULTILINE,
    )
    if not coincidencia:
        raise RuntimeError(f"No se encontró TCATCH_VERSION en {HEADER_CONSTANTES}")
    return coincidencia.group(1)


def _activado(nombre):
    """True si la variable de entorno está definida con un valor verdadero."""
    return os.environ.get(nombre, "").strip().lower() in {"1", "true", "yes", "si", "sí", "on"}


class BuildExtEstricta(build_ext):
    """Configura banderas C11 sin alterar la semántica IEEE 754.

    La compilación por defecto (la que usa quien instala desde el sdist) no
    convierte advertencias en errores: un compilador más nuevo puede agregar
    advertencias y la instalación no debe fallar por eso. TCATCH_ESTRICTO=1
    (CI y builds de desarrollo) agrega -Wpedantic -Werror en GCC/Clang y /WX
    en MSVC.

    Aritmética: GCC/Clang usan -fno-fast-math -ffp-contract=off. MSVC usa
    /fp:precise sin /fp:contract, que no contrae a FMA desde Visual Studio
    2022; tcatch_interno.h agrega además #pragma fp_contract(off).

    MSVC: los headers de CPython se marcan como externos (/external:I) con
    nivel /external:W0. Algunos headers de CPython generan advertencias con
    /W4 (por ejemplo C4115 en cpython/pytime.h de Python 3.10), que /WX
    convertiría en errores aunque no sean del código propio. El código de
    tcatch sigue compilándose con /W4 (y /WX en modo estricto).
    """

    def _includes_python(self):
        """Directorios de headers de CPython (los que build_ext agrega con /I)."""
        propios = {
            os.path.normcase(os.path.abspath(d))
            for ext in self.extensions
            for d in ext.include_dirs
        }
        candidatos = list(self.include_dirs or [])
        for clave in ("include", "platinclude"):
            ruta = sysconfig.get_path(clave)
            if ruta:
                candidatos.append(ruta)
        resultado, vistos = [], set()
        for d in candidatos:
            clave = os.path.normcase(os.path.abspath(d))
            if clave in propios or clave in vistos:
                continue
            vistos.add(clave)
            resultado.append(d)
        return resultado

    def build_extensions(self):
        tipo = self.compiler.compiler_type
        estricto = _activado("TCATCH_ESTRICTO")
        extra_env = shlex.split(os.environ.get("TCATCH_EXTRA_CFLAGS", ""))
        extra_link = shlex.split(os.environ.get("TCATCH_EXTRA_LDFLAGS", ""))

        for ext in self.extensions:
            if tipo == "msvc":
                banderas = ["/O2", "/W4", "/fp:precise", "/std:c11"]
                if estricto:
                    banderas.append("/WX")
                # Headers de CPython como externos, sin advertencias: ver docstring
                banderas.append("/external:W0")
                for d in self._includes_python():
                    banderas += ["/external:I", d]
                ext.extra_compile_args = banderas + extra_env
                ext.libraries = []
            else:
                banderas = [
                    "-O3",
                    "-std=c11",
                    "-Wall",
                    "-Wextra",
                    "-fno-fast-math",
                    "-ffp-contract=off",
                ]
                if estricto:
                    banderas += ["-Wpedantic", "-Werror"]
                ext.extra_compile_args = banderas + extra_env
                ext.libraries = ["m"]
            if extra_link:
                ext.extra_link_args = list(ext.extra_link_args) + extra_link

        super().build_extensions()


fuentes_c = [
    "src/tcatch/c/tcatch_util.c",
    "src/tcatch/c/tcatch_preproc.c",
    "src/tcatch/c/tcatch_sacf.c",
    "src/tcatch/c/tcatch_fluct.c",
    "src/tcatch/c/tcatch_lombscargle.c",
    "src/tcatch/c/tcatch_features.c",
    "src/tcatch/c/_tcatch_modulo.c",
]

extension = Extension(
    "tcatch._tcatch",
    sources=fuentes_c,
    include_dirs=["src/tcatch/c"],
)

setup(
    version=leer_version(),
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    ext_modules=[extension],
    cmdclass={"build_ext": BuildExtEstricta},
)
