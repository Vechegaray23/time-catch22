# Guía manual para publicar `tcatch` en PyPI

El proyecto publica mediante **Trusted Publishing (OIDC)**, sin tokens ni contraseñas guardados en GitHub, con el workflow `.github/workflows/publicar.yml`:

| Destino | Cuándo se publica | Environment de GitHub |
| --- | --- | --- |
| TestPyPI (`https://test.pypi.org/p/tcatch`) | Ejecución manual del workflow (**Run workflow**, `workflow_dispatch`) | `testpypi` |
| PyPI (`https://pypi.org/p/tcatch`) | Al publicar un *release* en GitHub | `pypi` |

Datos del proyecto:

- Repositorio: `https://github.com/vechegaray23/time-catch22` (owner `vechegaray23`, repositorio `time-catch22`)
- Nombre en PyPI y TestPyPI: `tcatch` (libre en ambos al 2026-12-09: `https://pypi.org/pypi/tcatch/json` y `https://test.pypi.org/pypi/tcatch/json` respondieron 404)
- Archivo de workflow: `publicar.yml`

## 1. Requisitos previos de seguridad

1. Activa la verificación en dos pasos (2FA) en tu cuenta de GitHub.
2. Crea tu cuenta en PyPI (`https://pypi.org`) y, por separado, en TestPyPI (`https://test.pypi.org`): son servicios independientes, con usuarios distintos. Activa 2FA en ambas.

## 2. Registrar el publicador pendiente en PyPI

1. Inicia sesión en `https://pypi.org/manage/account/publishing/`.
2. En **Add a new pending publisher**, pestaña **GitHub**, completa exactamente:
   - **PyPI Project Name**: `tcatch`
   - **Owner**: `vechegaray23`
   - **Repository name**: `time-catch22`
   - **Workflow name**: `publicar.yml`
   - **Environment name**: `pypi`
3. Haz clic en **Add**.

## 3. Registrar el publicador pendiente en TestPyPI

1. Inicia sesión en `https://test.pypi.org/manage/account/publishing/` (con tu cuenta de TestPyPI).
2. En **Add a new pending publisher**, pestaña **GitHub**, completa exactamente:
   - **PyPI Project Name**: `tcatch`
   - **Owner**: `vechegaray23`
   - **Repository name**: `time-catch22`
   - **Workflow name**: `publicar.yml`
   - **Environment name**: `testpypi`
3. Haz clic en **Add**.

Un publicador pendiente no reserva el nombre: si otra persona publica `tcatch` antes de tu primera subida, el registro deja de servir. Conviene hacer la primera publicación (al menos en TestPyPI) poco después de registrarlo.

## 4. Crear el repositorio y los environments en GitHub

1. Crea el repositorio vacío `vechegaray23/time-catch22` y sube el código (comandos en el informe de entrega o en la sección 7).
2. En **Settings** -> **Environments** -> **New environment**, crea:
   - `pypi`: activa **Required reviewers** (tú mismo) y, en **Deployment branches and tags**, limita a tags `v*`.
   - `testpypi`: opcionalmente limita **Deployment branches and tags** a la rama `main`.

Los nombres deben coincidir exactamente con los registrados en PyPI y TestPyPI.

## 5. Verificar el CI

Cada `git push` ejecuta:

- `CI` (`.github/workflows/ci.yml`): compila con `TCATCH_ESTRICTO=1` (`-Wpedantic -Werror` en GCC/Clang, `/WX` en MSVC) y corre las pruebas en Linux (GCC y Clang), macOS (Clang) y Windows (MSVC), más el job de sanitizers (ASan + UBSan).
- `Construir wheels y publicar en PyPI` (`.github/workflows/publicar.yml`): construye el `sdist` con las banderas por defecto (sin `-Werror`), lo instala y prueba, y construye y prueba los wheels con `cibuildwheel` (Windows `AMD64` en `windows-latest` y `ARM64` de forma nativa en `windows-11-arm`).

Confirma que todo esté en verde en la pestaña **Actions** antes de publicar.

## 6. Publicar

### 6.1 Ensayo en TestPyPI

1. En GitHub: **Actions** -> **Construir wheels y publicar en PyPI** -> **Run workflow** (rama `main`) -> **Run workflow**.
2. El job `Publicar en TestPyPI (manual)` sube el `sdist` y los wheels. TestPyPI no admite volver a subir una versión; el workflow usa `skip-existing`, así que una segunda ejecución con la misma versión no falla pero tampoco reemplaza archivos.
3. Prueba la instalación en un entorno limpio (las dependencias se toman de PyPI):
   ```bash
   python -m pip install --index-url https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple/ tcatch
   ```

### 6.2 Publicación en PyPI

1. Crea y sube el tag:
   ```bash
   git tag v0.1.0
   git push origin v0.1.0
   ```
2. En GitHub, **Releases** -> **Draft a new release**: tag `v0.1.0`, título `v0.1.0`, notas desde `CHANGELOG.md` -> **Publish release**.
3. El job `publicar-pypi` espera la aprobación del environment `pypi` (si activaste **Required reviewers**) y sube los artefactos por OIDC.
4. Verifica desde un entorno limpio:
   ```bash
   python -m pip install tcatch
   ```

## 7. Subir el repositorio por primera vez

Con la CLI de GitHub (`gh`), desde la carpeta del proyecto:

```bash
gh repo create vechegaray23/time-catch22 --public --description "Cálculo en C de 22 features para series temporales con muestreo irregular"
git push -u origin main
```

Sin `gh`: crea el repositorio vacío en `https://github.com/new` (owner `vechegaray23`, nombre `time-catch22`, sin README, `.gitignore` ni licencia) y luego ejecuta `git push -u origin main`.
