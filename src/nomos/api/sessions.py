"""Endpoints de una sesión de evaluación: los del candidato y los del evaluador.

El candidato envía su CV una sola vez y desde ahí solo ve el enunciado, las respuestas del
asistente, el resultado de sus tests públicos y las preguntas de la entrevista. Nunca recibe
su CV de vuelta, su perfil, el plan, su puntaje ni la bóveda. El puntaje y el registro solo
salen por `/evaluador`, protegidos con `X-Evaluador-Clave`.

Al crear la sesión el candidato recibe un token (`X-Sesion-Token`), que exigen todas sus rutas:
conocer el `session_id` no basta para leer o tocar una sesión ajena. Con el token puede
recargar la página y retomar (`GET /sesiones/{id}/estado`). Solo se guarda el hash del token.

El LLM, los modelos, el reloj y el almacén de sesiones se inyectan con dependencias de FastAPI
(`get_runtime`, `get_store`), así los tests corren con un LLM falso, sin Docker y sin esperar.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
import secrets
import threading
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from functools import cache
from pathlib import Path
from typing import Annotated, Literal, Protocol

from fastapi import APIRouter, Depends, Header, HTTPException
from openai import OpenAIError
from pydantic import BaseModel, ConfigDict, Field, model_validator

from nomos.agents.common import ChatLLM, RespuestaLLMInvalida
from nomos.api.cv_archivo import MAX_BYTES as MAX_BYTES_CV
from nomos.api.cv_archivo import CVIlegible, TipoNoAdmitido, texto_de_archivo
from nomos.config import EXERCISES_DIR, VACANCIES_PATH, Settings
from nomos.debias.rewrite import ReescrituraInvalida
from nomos.exercises.live_api import metadata
from nomos.explicacion import explicar
from nomos.graph.loader import GRAPH_DIR
from nomos.integridad import (
    CONSENTIMIENTO_CAMARA_VERSION,
    MAX_EVENTOS_LOTE,
    MAX_TEXTO_PEGADO,
    TIPOS_CAMARA,
)
from nomos.llm.client import ModeloNoCoincide
from nomos.orchestrator.live import LiveSession, PerfilVacio, SessionError, _utc_now
from nomos.orchestrator.state import Demographics, TipoIntegridad, Vacancy
from nomos.sandbox.runner import InfrastructureError
from nomos.secreto import SecretoFaltante, cargar_secreto

ROLES_LLM = ("anonymizer", "assistant", "judge")
# Modelo de A1 en modo de datos reales: el paso 4 determinista, no un LLM.
A1_LOCAL = "local:determinista"
CONSENTIMIENTO_VERSION = "2026-10-31.1"


@cache
def cargar_vacantes(ruta: Path = VACANCIES_PATH) -> dict[str, Vacancy]:
    datos = json.loads(ruta.read_text(encoding="utf-8"))
    return {v["id"]: Vacancy.model_validate(v) for v in datos}


@dataclass
class Runtime:
    """Todo lo que una sesión necesita del entorno; los tests lo reemplazan."""

    llm: ChatLLM
    models: dict[str, str]
    evaluator_key: str
    use_docker: bool = True
    use_ner: bool = True
    exercises_dir: Path = EXERCISES_DIR
    graph_dir: Path = GRAPH_DIR
    runs_dir: Path | None = field(default_factory=lambda: Path("runs"))
    time_limit: timedelta | None = None  # None = sin límite de tiempo
    clock: Callable[[], datetime] = _utc_now
    # Citas del juez (K3). None = lo decide `JUEZ_EVIDENCIA`; `get_runtime` lo fija.
    juez_evidencia: bool | None = None
    # Datos reales: A1 sin LLM y el secreto que cifra la bóveda y firma los hashes.
    a1_local: bool = False
    secreto: bytes | None = None
    # INTEGRIDAD_CAMARA=1: se ofrece la cámara opcional (§2.11). Solo en la demo, nunca en modo real.
    camara: bool = False

    def session_kwargs(self) -> dict:
        """Argumentos para crear o reconstruir una `LiveSession` con este entorno."""
        return {
            "llm": self.llm, "models": self.models, "use_docker": self.use_docker,
            "use_ner": self.use_ner, "exercises_dir": self.exercises_dir,
            "graph_dir": self.graph_dir, "runs_dir": self.runs_dir,
            "time_limit": self.time_limit, "clock": self.clock,
            "juez_evidencia": self.juez_evidencia,
            "a1_local": self.a1_local, "secreto": self.secreto,
        }


class SessionStore(Protocol):
    """Dónde viven las sesiones: en memoria o en disco (`api.store.SqliteStore`)."""

    def get(self, session_id: str) -> LiveSession | None: ...

    def put(self, session: LiveSession) -> None: ...

    def ids(self) -> list[str]: ...


class InMemoryStore:
    def __init__(self) -> None:
        self._sessions: dict[str, LiveSession] = {}

    def get(self, session_id: str) -> LiveSession | None:
        return self._sessions.get(session_id)

    def put(self, session: LiveSession) -> None:
        self._sessions[session.state.session_id] = session

    def ids(self) -> list[str]:
        return list(self._sessions)


_STORE = InMemoryStore()


@cache
def _sqlite_store() -> SessionStore:
    from nomos.api.store import SqliteStore

    runs = Path("runs")
    return SqliteStore(
        runs / "sesiones.sqlite", runs / "boveda.sqlite", lambda: get_runtime().session_kwargs(),
        secreto=get_runtime().secreto,
    )


def get_store() -> SessionStore:
    return _sqlite_store() if Settings().session_store == "sqlite" else _STORE


@cache  # un solo cliente LLM (con su registro y caché) para todo el proceso
def get_runtime() -> Runtime:
    from nomos.llm import LLMClient
    from nomos.llm.policy import ModeloNoPermitido, verificar_modelos

    settings = Settings()
    try:
        secreto = cargar_secreto(settings)
    except SecretoFaltante as exc:
        raise HTTPException(503, str(exc)) from exc
    real = settings.modo_datos_reales
    if real:
        _exigir_modo_real(settings, secreto)
    limit = timedelta(minutes=settings.session_minutes) if settings.session_minutes > 0 else None
    if settings.nomos_demo:
        from nomos.orchestrator.demo import DemoLLM

        # Solo local: LLM falso y tests del candidato fuera del sandbox Docker.
        return Runtime(
            llm=DemoLLM(), models=dict.fromkeys(ROLES_LLM, "simulado"),
            evaluator_key=settings.evaluator_api_key or "demo", use_docker=False, use_ner=False,
            time_limit=limit, juez_evidencia=bool(settings.juez_evidencia), secreto=secreto,
            camara=settings.integridad_camara,
        )
    models = {role: getattr(settings, f"model_{role}") for role in ROLES_LLM}
    if real:  # A1 no usa LLM: ni el CV crudo ni el redactado salen de la máquina
        models["anonymizer"] = A1_LOCAL
    missing = [role for role, model in models.items() if not model]
    if missing:
        raise HTTPException(503, "Faltan modelos configurados: " + ", ".join(missing))
    # Falla al arrancar (modo bloquear) si un rol con datos personales apunta a un modelo no
    # permitido; en modo advertir solo avisa. El LLM falso de la demo no se verifica.
    try:
        verificar_modelos({r: m for r, m in models.items() if m != A1_LOCAL}, settings)
    except ModeloNoPermitido as exc:
        raise HTTPException(503, str(exc)) from exc
    from nomos.debias.detect import ner_available

    try:
        ready = ner_available()
    except Exception as exc:
        raise HTTPException(503, "NER requerido no disponible") from exc
    if not ready:
        raise HTTPException(503, "NER requerido no disponible")
    return Runtime(
        llm=LLMClient(settings),
        models=models,
        evaluator_key=settings.evaluator_api_key,
        time_limit=limit,
        # Candidatos reales: el juez cita por defecto (decisión del 18/11); JUEZ_EVIDENCIA=0 lo apaga.
        juez_evidencia=settings.juez_evidencia is not False,
        a1_local=real,
        secreto=secreto,
        camara=settings.integridad_camara,
    )


def _exigir_modo_real(settings: Settings, secreto: bytes | None) -> None:
    """El modo de datos reales no arranca si algo del protocolo (T1, T2) no se cumple."""
    problemas = []
    if settings.llm_permitidos_pii.strip():
        problemas.append("LLM_PERMITIDOS_PII debe estar vacío")
    if settings.llm_politica_modo != "bloquear":
        problemas.append("LLM_POLITICA_MODO debe ser bloquear")
    if settings.nomos_demo:
        problemas.append("NOMOS_DEMO no se admite (corre el código sin sandbox)")
    if secreto is None:
        problemas.append("falta NOMOS_SECRETO o NOMOS_SECRETO_ARCHIVO")
    if settings.session_store != "sqlite":  # en memoria, un reinicio borra las sesiones abiertas
        problemas.append("SESSION_STORE debe ser sqlite")
    # BQ-2: en la simulación los autores corren los 20 CV; la cámara los filmaría dentro de las
    # sesiones de los participantes. Se levanta cuando C6 tenga respuestas y Mauricio lo decida.
    if settings.integridad_camara:
        problemas.append("INTEGRIDAD_CAMARA no se admite hasta cerrar C6 (solo demo)")
    if problemas:
        raise HTTPException(503, "Modo de datos reales: " + "; ".join(problemas))


RuntimeDep = Annotated[Runtime, Depends(get_runtime)]
StoreDep = Annotated[SessionStore, Depends(get_store)]
TokenDep = Annotated[str, Header(alias="X-Sesion-Token")]


def _hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _session(session_id: str, store: SessionStore) -> LiveSession:
    session = store.get(session_id)
    if session is None:
        raise HTTPException(404, "Sesión no encontrada")
    return session


def _candidate(session_id: str, store: SessionStore, token: str) -> LiveSession:
    session = _session(session_id, store)
    if session.token_hash is None or not secrets.compare_digest(_hash(token), session.token_hash):
        raise HTTPException(403, "Token de sesión inválido")
    return session


# Un candado por sesión: cada petición lee, modifica y guarda la sesión entera, y sin él dos
# peticiones a la vez (p. ej. el autoguardado mientras A3 responde) se pisarían en el almacén y
# se perderían eventos del log. Vale para un solo proceso: el piloto corre con un worker.
_LOCKS: dict[str, threading.Lock] = {}
_LOCKS_GUARD = threading.Lock()


def _lock(session_id: str) -> threading.Lock:
    with _LOCKS_GUARD:
        return _LOCKS.setdefault(session_id, threading.Lock())


@contextmanager
def _saving(
    session_id: str, store: SessionStore, load: Callable[[str, SessionStore], LiveSession]
) -> Iterator[LiveSession]:
    """Carga la sesión con su candado y la guarda al terminar, también si falló: vencer el
    tiempo cambia su estado."""
    with _lock(session_id):
        session = load(session_id, store)
        try:
            yield session
        except SessionError as exc:
            raise HTTPException(409, str(exc)) from exc
        except InfrastructureError as exc:
            raise HTTPException(503, str(exc)) from exc
        except (RespuestaLLMInvalida, ReescrituraInvalida, OpenAIError, ModeloNoCoincide) as exc:
            raise HTTPException(502, "El servicio LLM no devolvió una respuesta válida; reintente") from exc
        finally:
            store.put(session)


def _as_candidate(session_id: str, store: SessionStore, token: str):
    return _saving(session_id, store, lambda sid, st: _candidate(sid, st, token))


def _as_evaluator(session_id: str, store: SessionStore):
    return _saving(session_id, store, _session)


def _evaluator(runtime: RuntimeDep, clave: Annotated[str, Header(alias="X-Evaluador-Clave")] = "") -> None:
    if not runtime.evaluator_key or not secrets.compare_digest(clave, runtime.evaluator_key):
        raise HTTPException(403, "Solo el evaluador")


# --- Cuerpos y respuestas -------------------------------------------------------------------


class NuevaSesion(BaseModel):
    # El CV llega pegado (`cv`) o como archivo PDF/DOCX/texto en base64 (`cv_archivo`), uno solo.
    cv: str | None = Field(None, max_length=50_000)
    cv_archivo: str | None = Field(None, max_length=-(-MAX_BYTES_CV // 3) * 4)
    consentimiento: Literal[True]
    # Demografía que la persona declara en el consentimiento: va a la bóveda, nunca a un agente.
    demografia: Demographics | None = None
    vacante_id: str | None = None

    @model_validator(mode="after")
    def _un_solo_cv(self) -> NuevaSesion:
        if (self.cv is None) == (self.cv_archivo is None):
            raise ValueError("Envía el CV pegado (cv) o como archivo (cv_archivo), uno de los dos")
        return self


class VacantePublica(BaseModel):
    id: str
    titulo: str


class SesionCreada(BaseModel):
    session_id: str
    token: str  # para retomar la sesión; se muestra una sola vez
    enunciado: str
    codigo_inicial: str
    # None = sin límite de tiempo, o la cámara se ofreció y el reloj empieza al decidir.
    segundos_restantes: int | None
    camara_ofrecida: bool = False  # INTEGRIDAD_CAMARA=1: el frontend muestra pantalla-camara


class CamaraConsentimiento(BaseModel):
    model_config = ConfigDict(extra="forbid")
    aceptado: bool
    version: Literal[CONSENTIMIENTO_CAMARA_VERSION]
    # `orientacion` suma cabeza_girada y mirada_fuera (ADR-P21v2); sin el campo, solo rostros.
    nivel: Literal["rostros", "orientacion"] = "rostros"


class Mensaje(BaseModel):
    texto: str = Field(max_length=10_000)


class Codigo(BaseModel):
    codigo: str = Field(max_length=50_000)
    origen: Literal["escrito", "ia"] = "escrito"


class EventoCliente(BaseModel):
    # Cerrado (ADR-P21, Decisión 3): un campo de más, como una imagen o una caja, da 422.
    model_config = ConfigDict(extra="forbid")
    tipo: TipoIntegridad
    t: int = Field(ge=0, le=2**53)
    zona: Literal["editor", "chat", "enunciado", "respuesta"] | None = None
    texto: str | None = Field(None, max_length=MAX_TEXTO_PEGADO)
    chars: int | None = Field(None, ge=0, le=1_000_000)
    max_cps: float | None = Field(None, ge=0, le=1000, allow_inf_nan=False)
    causa: Literal["oculta", "desenfoque"] | None = None
    duracion_ms: int | None = Field(None, ge=0, le=86_400_000)
    estado: Literal["activada", "salida", "rechazada", "no_disponible", "apagada", "denegada"] | None = None

    @model_validator(mode="after")
    def campos_del_tipo(self):
        campos = {"pegado": ("zona", "texto"), "copia": ("zona", "chars"),
                  "tecleo": ("chars", "max_cps"), "salida": ("causa", "duracion_ms"),
                  "pantalla_completa": ("estado",), "rostro_ausente": ("duracion_ms",),
                  "mas_de_un_rostro": ("duracion_ms",), "camara": ("estado",),
                  "cabeza_girada": ("duracion_ms",), "mirada_fuera": ("duracion_ms",)}
        if any(getattr(self, campo) is None for campo in campos[self.tipo]):
            raise ValueError(f"Faltan campos de {self.tipo}: {campos[self.tipo]}")
        estados = {"pantalla_completa": {"activada", "salida", "rechazada", "no_disponible"},
                   "camara": {"activada", "apagada", "denegada", "no_disponible"}}
        if self.tipo in estados and self.estado not in estados[self.tipo]:
            raise ValueError(f"Estado no válido para {self.tipo}")
        if self.tipo == "pegado" and self.zona == "enunciado":
            raise ValueError("El enunciado solo admite eventos de copia")
        return self


class LoteIntegridad(BaseModel):
    model_config = ConfigDict(extra="forbid")
    eventos: list[EventoCliente] = Field(max_length=MAX_EVENTOS_LOTE)


class ResultadoTests(BaseModel):
    pasados: int
    total: int
    fallidos: list[str]
    invalid_reason: str | None = None
    primer_fallo: str | None = None  # mensaje del primer test público que falla


class Ejercicio(BaseModel):
    # "api_viva": el candidato puede explorar la API de pruebas; "clasico": solo la documentación.
    modo: Literal["api_viva", "clasico"]
    exploracion: str | None = None  # ruta sugerida para el panel, p. ej. "/orders?limit=100"


class Exploracion(BaseModel):
    ruta: str  # p. ej. "/orders"
    params: dict[str, str | int] = {}


class RespuestaExploracion(BaseModel):
    status: int
    headers: dict[str, str]
    cuerpo: object


class Pregunta(BaseModel):
    pregunta: str | None  # None: terminó la entrevista


class Tiempo(BaseModel):
    segundos_restantes: int | None  # None = sin límite; 0 = vencido o ya entregado


class MensajeChat(BaseModel):
    autor: Literal["yo", "ia"]
    texto: str
    # Solo en los mensajes "ia": la sugerencia ya se insertó o descartó (sus botones van
    # deshabilitados al retomar). None en los mensajes del candidato.
    decidida: bool | None = None


class Estado(BaseModel):
    """Lo necesario para retomar tras recargar: nada que el candidato no haya visto ya."""

    fase: Literal["inicio", "ejercicio", "entrevista", "terminada"]
    segundos_restantes: int | None
    enunciado: str | None = None
    codigo: str | None = None
    modo: Literal["api_viva", "clasico"] | None = None
    chat: list[MensajeChat] = []
    pregunta: str | None = None
    # La cámara se ofreció y el candidato aún no decidió: el reloj no corre todavía.
    camara_pendiente: bool = False


class Resultado(BaseModel):
    s1: float
    s2: float | None  # None: no aplica, el candidato no usó la IA (P1.15)
    s3: float
    uso_ia: bool
    puntaje: float  # P común (S1 y S3), §2.6; S2 va aparte (P1.26)
    metricas_interaccion: dict


class ResumenSesion(BaseModel):
    session_id: str
    fase: str
    ejercicio: str | None
    iniciada: str | None
    vence: str | None
    cerrada: bool
    revision_humana: bool
    # Por qué va a revisión humana, en texto legible (E1/E2). R7 no está: es contexto, no alerta.
    motivos_revision: list[str] = []
    revisada: bool = False  # el evaluador ya descartó o confirmó las alertas (C3)


class RevisionIntegridad(BaseModel):
    model_config = ConfigDict(extra="forbid")
    decision: Literal["descartada", "confirmada"]
    nota: str = Field("", max_length=1000)


# --- Candidato ------------------------------------------------------------------------------

router = APIRouter()


@router.get("/vacantes")
def vacantes() -> list[VacantePublica]:
    """Solo id y título: lo que el candidato necesita para elegir el puesto."""
    return [VacantePublica(id=v.id, titulo=v.title) for v in cargar_vacantes().values()]


@router.post("/sesiones", status_code=201)
def crear_sesion(body: NuevaSesion, runtime: RuntimeDep, store: StoreDep) -> SesionCreada:
    vacante = None
    if body.vacante_id is not None:
        vacante = cargar_vacantes().get(body.vacante_id)
        if vacante is None:
            raise HTTPException(422, f"Vacante desconocida: {body.vacante_id}")
    cv = body.cv
    if cv is None:  # los bytes del archivo no se guardan: solo su texto sigue el camino del CV
        try:
            cv = texto_de_archivo(base64.b64decode(body.cv_archivo or "", validate=True))
        except binascii.Error as exc:
            raise HTTPException(422, "cv_archivo no es base64 válido") from exc
        except TipoNoAdmitido as exc:
            raise HTTPException(415, str(exc)) from exc
        except CVIlegible as exc:
            raise HTTPException(422, str(exc)) from exc
        body.cv_archivo = None
    session = LiveSession(uuid.uuid4().hex, **runtime.session_kwargs())
    session.state.consentimiento = {
        "version": CONSENTIMIENTO_VERSION, "fecha": runtime.clock().isoformat(), "aceptado": True,
    }
    token = secrets.token_urlsafe(32)
    session.token_hash = _hash(token)
    try:
        enunciado, inicial = session.start(cv, declared=body.demografia, vacancy=vacante,
                                           esperar_camara=runtime.camara)
    except PerfilVacio as exc:  # modo de datos reales: nada se guarda
        raise HTTPException(422, str(exc)) from exc
    except (RespuestaLLMInvalida, ReescrituraInvalida, OpenAIError, ModeloNoCoincide) as exc:
        raise HTTPException(502, "El servicio LLM no devolvió una respuesta válida; reintente") from exc
    store.put(session)
    return SesionCreada(
        session_id=session.state.session_id, token=token, enunciado=enunciado,
        codigo_inicial=inicial, segundos_restantes=session.remaining_seconds(),
        camara_ofrecida=runtime.camara,
    )


@router.get("/sesiones/{session_id}/estado")
def estado(session_id: str, store: StoreDep, token: TokenDep = "") -> Estado:
    """Retomar tras recargar la página. Si el tiempo venció, la sesión ya está en la entrevista."""
    with _as_candidate(session_id, store, token) as session:
        return Estado(**session.candidate_status())


@router.get("/sesiones/{session_id}/tiempo")
def tiempo(session_id: str, store: StoreDep, token: TokenDep = "") -> Tiempo:
    with _as_candidate(session_id, store, token) as session:
        return Tiempo(segundos_restantes=session.remaining_seconds())


@router.post("/sesiones/{session_id}/asistente")
def hablar_con_asistente(session_id: str, body: Mensaje, store: StoreDep, token: TokenDep = "") -> Mensaje:
    with _as_candidate(session_id, store, token) as session:
        return Mensaje(texto=session.ask_assistant(body.texto))


@router.put("/sesiones/{session_id}/codigo", status_code=204)
def guardar_codigo(session_id: str, body: Codigo, store: StoreDep, token: TokenDep = "") -> None:
    with _as_candidate(session_id, store, token) as session:
        session.save_code(body.codigo, source=body.origen)


@router.post("/sesiones/{session_id}/integridad", status_code=204)
def registrar_integridad(
    session_id: str, body: LoteIntegridad, store: StoreDep, token: TokenDep = "",
) -> None:
    with _as_candidate(session_id, store, token) as session:
        # Un episodio no puede durar más que la sesión abierta (con 1 min de holgura de relojes).
        if session.started_at is not None:
            abierta_ms = (session.clock() - session.started_at).total_seconds() * 1000 + 60_000
            if any(e.tipo in TIPOS_CAMARA and (e.duracion_ms or 0) > abierta_ms for e in body.eventos):
                raise HTTPException(422, "Duración de episodio fuera de rango")
        session.registrar_integridad([e.model_dump() for e in body.eventos])


@router.post("/sesiones/{session_id}/camara", status_code=204)
def consentir_camara(
    session_id: str, body: CamaraConsentimiento, runtime: RuntimeDep, store: StoreDep,
    token: TokenDep = "",
) -> None:
    """Consentimiento propio de la cámara (C1): el navegador pide la cámara solo tras este 204."""
    if not runtime.camara:
        raise HTTPException(409, "La cámara no se ofrece en esta plataforma")
    with _as_candidate(session_id, store, token) as session:
        session.consentir_camara(body.aceptado, body.version, body.nivel)


@router.post("/sesiones/{session_id}/sugerencia/rechazar", status_code=204)
def rechazar_sugerencia(session_id: str, store: StoreDep, token: TokenDep = "") -> None:
    with _as_candidate(session_id, store, token) as session:
        session.reject_suggestion()


@router.post("/sesiones/{session_id}/tests")
def correr_tests_publicos(session_id: str, store: StoreDep, token: TokenDep = "") -> ResultadoTests:
    with _as_candidate(session_id, store, token) as session:
        report = session.run_public_tests()
    # M4: al candidato solo vuelven nombres de la suite pública (ya los ve); de otra, solo conteos.
    return ResultadoTests(pasados=report.passed, total=report.total,
                          fallidos=[t for t in report.failed_tests if t.startswith("public::")],
                          invalid_reason=report.invalid_reason,
                          primer_fallo=report.primer_fallo if (report.primer_fallo or "").startswith(
                              "public::") else None)


@router.get("/sesiones/{session_id}/ejercicio")
def ejercicio(session_id: str, store: StoreDep, token: TokenDep = "") -> Ejercicio:
    session = _candidate(session_id, store, token)
    if not session.is_live_api():
        return Ejercicio(modo="clasico")
    rutas = metadata(session.exercises_dir / session.state.exercise_id).get("exploracion") or [None]
    return Ejercicio(modo="api_viva", exploracion=rutas[0])


@router.post("/sesiones/{session_id}/explorar")
def explorar_api(
    session_id: str, body: Exploracion, store: StoreDep, token: TokenDep = ""
) -> RespuestaExploracion:
    """GET a la API de pruebas del ejercicio (modo "API viva"); queda en el log como `explore`."""
    with _as_candidate(session_id, store, token) as session:
        status, headers, cuerpo = session.explore(body.ruta, body.params)
    return RespuestaExploracion(status=status, headers={k: str(v) for k, v in headers.items()}, cuerpo=cuerpo)


@router.post("/sesiones/{session_id}/entregar")
def entregar(session_id: str, store: StoreDep, token: TokenDep = "") -> Pregunta:
    with _as_candidate(session_id, store, token) as session:
        return Pregunta(pregunta=session.submit())


@router.post("/sesiones/{session_id}/respuestas")
def responder(session_id: str, body: Mensaje, store: StoreDep, token: TokenDep = "") -> Pregunta:
    with _as_candidate(session_id, store, token) as session:
        return Pregunta(pregunta=session.answer(body.texto))


# --- Evaluador ------------------------------------------------------------------------------
# La bóveda no sale por ninguna ruta: el monitor de sesgo la lee fuera de línea
# (runs/vault/ y runs/boveda.sqlite), nunca desde la API que atiende a candidatos.

evaluator = APIRouter(prefix="/evaluador", dependencies=[Depends(_evaluator)])


# Señales del juez que también piden revisión humana, con su texto para el evaluador.
_SENALES_REVISION = (
    ("s1_desglose", "ejecucion_invalida", "Ejecución inválida: S1 = 0"),
    ("verificacion_evidencia", "revision_humana", "El juez citó algo que no está en la sesión"),
    ("intento_manipulacion", "revision_humana", "El candidato intentó dar órdenes al evaluador"),
)


def _motivos_revision(session: LiveSession) -> list[str]:
    """Integridad (R1-R6 y R8; R7, R9 y R10 son solo contexto y no figuran), citas del juez que no están en su
    entrada (alucinación), texto del candidato con forma de orden al evaluador (A1) o ejecución
    inválida con S1 = 0 (timeout, pruebas saltadas…: F3-AGE-22). Solo el motivo y la regla: nada
    de la cámara que no esté ya en la alerta, para no delatar quién la activó (A-17)."""
    motivos = [f"{a['motivo']} ({a['regla'].split('_', 1)[0]})"
               for a in session.informe_integridad()["alertas"]]
    senales = session.state.signals
    if senales:
        motivos += [texto for campo, clave, texto in _SENALES_REVISION
                    if (getattr(senales, campo) or {}).get(clave)]
    return motivos


@evaluator.get("/sesiones")
def listar_sesiones(store: StoreDep) -> list[ResumenSesion]:
    out = []
    for sid in store.ids():
        with _as_evaluator(sid, store) as session:
            session.check_deadline()
            motivos = _motivos_revision(session)
            out.append(ResumenSesion(
                session_id=sid, fase=session.stage(), ejercicio=session.state.exercise_id,
                iniciada=session.started_at.isoformat() if session.started_at else None,
                vence=session.deadline.isoformat() if session.deadline else None,
                cerrada=session.state.final_score is not None,
                revisada=session.state.integridad.revision is not None,
                revision_humana=bool(motivos), motivos_revision=motivos,
            ))
    return out


@evaluator.get("/sesiones/{session_id}")
def revisar_sesion(session_id: str, store: StoreDep) -> dict:
    """Registro de la sesión para revisión (sin CV, demografía ni bóveda)."""
    with _as_evaluator(session_id, store) as session:
        session.check_deadline()
        return session.audit_summary()


@evaluator.get("/sesiones/{session_id}/explicacion")
def explicacion(session_id: str, store: StoreDep) -> dict:
    """¿Por qué esta nota? Markdown con el aporte de S1–S3, el nivel de cada criterio y pregunta,
    y la huella de cada llamada del juez. Solo con la sesión cerrada."""
    with _as_evaluator(session_id, store) as session:
        if session.state.final_score is None:
            raise HTTPException(409, "La sesión todavía no tiene nota: ciérrala primero")
        return {"markdown": explicar(session.audit_summary())}


@evaluator.post("/sesiones/{session_id}/integridad/revision", status_code=204)
def revisar_integridad(session_id: str, body: RevisionIntegridad, store: StoreDep) -> None:
    """El evaluador descarta o confirma las alertas (C3). No toca S1, S2, S3 ni el puntaje."""
    with _as_evaluator(session_id, store) as session:
        session.revisar_integridad(body.decision, body.nota)


@evaluator.post("/sesiones/{session_id}/cerrar")
def cerrar(session_id: str, store: StoreDep) -> Resultado:
    with _as_evaluator(session_id, store) as session:
        state = session.close()
        return Resultado(
            s1=state.signals.s1, s2=state.signals.s2, s3=state.signals.s3, uso_ia=state.signals.uso_ia,
            puntaje=state.final_score, metricas_interaccion=session.metrics(),
        )
