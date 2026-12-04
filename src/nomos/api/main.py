"""API de la plataforma (FastAPI).

Ejecutar con: uvicorn nomos.api.main:app --reload
"""

import mimetypes
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from nomos import __version__
from nomos.api.sessions import evaluator, get_runtime, router
from nomos.config import Settings

# Frontend estático del candidato (HTML + JS, sin paso de build).
WEB_DIR = Path(__file__).resolve().parents[3] / "web"

# C0 (§2.11): todo sale del propio servidor. `connect-src 'self'` es un control obligatorio: el
# bundle de MediaPipe 1.2.3 intenta enviar métricas a odml.pa.googleapis.com y la CSP lo bloquea
# (BQ-1). `'wasm-unsafe-eval'` solo habilita compilar el .wasm del detector, no `eval`.
CSP = ("default-src 'self'; script-src 'self' 'wasm-unsafe-eval'; connect-src 'self'; "
       "img-src 'self' data: blob:; media-src 'self' blob: mediastream:; style-src 'self'; "
       "worker-src 'self' blob:; object-src 'none'; base-uri 'none'; form-action 'self'; "
       "frame-ancestors 'none'")
PERMISSIONS = "camera=(self), microphone=(), geolocation=()"
# Windows puede no conocer estos tipos: sin `application/wasm`, el navegador no compila en streaming.
mimetypes.add_type("application/wasm", ".wasm")
mimetypes.add_type("text/javascript", ".mjs")


def _validar_runtime() -> None:
    """Arma el runtime (o el de los tests); lanza si la configuración es inválida."""
    app.dependency_overrides.get(get_runtime, get_runtime)()


@asynccontextmanager
async def _lifespan(_: FastAPI):
    # F3-API-13: una configuración inválida impide arrancar, no espera a la primera petición.
    try:
        _validar_runtime()
    except HTTPException as exc:
        raise RuntimeError(f"Configuración inválida: {exc.detail}") from exc
    yield


app = FastAPI(title="Nomos", version=__version__, lifespan=_lifespan)
app.include_router(router)
app.include_router(evaluator)


@app.exception_handler(RequestValidationError)
async def error_validacion(request: Request, exc: RequestValidationError):
    # No reflejar input ni contextos con valores no finitos en ninguna ruta.
    return JSONResponse(status_code=422, content={"detail": [
        {k: e[k] for k in ("loc", "msg", "type")} for e in exc.errors()
    ]})

@app.middleware("http")
async def cabeceras_de_seguridad(request: Request, call_next):
    respuesta = await call_next(request)
    respuesta.headers["Content-Security-Policy"] = CSP
    respuesta.headers["Permissions-Policy"] = PERMISSIONS
    return respuesta


_origins = [o.strip() for o in Settings().cors_origins.split(",") if o.strip()]
if _origins:
    app.add_middleware(
        CORSMiddleware, allow_origins=_origins, allow_methods=["*"], allow_headers=["*"]
    )

if WEB_DIR.is_dir():
    app.mount("/app", StaticFiles(directory=WEB_DIR, html=True), name="app")


@app.get("/", include_in_schema=False)
def raiz() -> RedirectResponse:
    return RedirectResponse("/app/")


def _neo4j_status(settings: Settings) -> str:
    if not settings.neo4j_password:
        return "unconfigured"
    from neo4j import GraphDatabase

    try:
        with GraphDatabase.driver(
            settings.neo4j_uri, auth=(settings.neo4j_user, settings.neo4j_password)
        ) as driver:
            driver.verify_connectivity()
        return "up"
    except Exception:  # noqa: BLE001 — cualquier fallo de conexión se reporta como "down"
        return "down"


@app.get("/health")
def health() -> dict[str, str]:
    """Primer punto de diagnóstico: un curl dice si la API y Neo4j responden."""
    from nomos.debias.detect import ner_available

    settings = Settings()
    try:
        ner = "desactivado_demo" if settings.nomos_demo else (
            "disponible" if ner_available() else "no_disponible")
    except Exception:  # noqa: BLE001 — health informa cualquier fallo de carga del NER
        ner = "no_disponible"
    try:
        _validar_runtime()
        runtime = "ok"
    except Exception:  # noqa: BLE001 — sin detalle: el motivo sale en el log al arrancar
        runtime = "mal_configurado"
    return {"status": "degradado" if ner == "no_disponible" or runtime != "ok" else "ok",
            "version": __version__, "neo4j": _neo4j_status(settings), "ner": ner,
            "runtime": runtime}
