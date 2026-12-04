"""Sesión en vivo: el mismo recorrido que `session.run_session`, pero paso a paso.

`run_session` recibe el código, el log y las respuestas ya hechos (sirve para simular sesiones,
B2). Aquí el candidato los produce en vivo a través de la API: habla con A3, edita y prueba su
código, entrega, responde a A4 y, al cerrar, A5 califica y se fusiona. Las barreras son las
mismas: cada agente recibe solo su `view_for`, y el candidato nunca recibe su puntaje.
"""

from __future__ import annotations

import difflib
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

from nomos import integridad
from nomos.agents import anonymizer, assistant, interviewer, judge, planner
from nomos.agents.common import ChatLLM
from nomos.config import EXERCISES_DIR
from nomos.debias.code import codigo_para_juez, limpiar_eventos
from nomos.debias.detect import tapar_conocidos, terminos_de_boveda
from nomos.debias.pipeline import Eliminado, RegistroDesesgador
from nomos.exercises.live_api import cliente as live_api_client
from nomos.exercises.live_api import hidden_api_file
from nomos.graph.loader import GRAPH_DIR
from nomos.orchestrator.phases import Phase, advance
from nomos.orchestrator.session import (
    _write_records,
    limpiar_para_evaluador,
    tapar_en_vista_juez,
    terminos_para_evaluador,
)
from nomos.orchestrator.state import (
    Agent,
    CodeArtifact,
    Demographics,
    InteractionEvent,
    SessionState,
    Turn,
    Vacancy,
    view_for,
)
from nomos.sandbox.runner import TestReport, run_tests
from nomos.scoring.fusion import fuse
from nomos.scoring.interaction_metrics import interaction_metrics
from nomos.scoring.weights import HierarchicalWeights


class SessionError(Exception):
    """Operación que no corresponde a la fase actual de la sesión (p. ej. editar tras entregar)."""


class TimeExpired(SessionError):
    """Se acabó el tiempo del ejercicio: el código se entregó solo, con lo último guardado."""


class PerfilVacio(SessionError):
    """A1 sin LLM no sacó habilidades, tecnologías ni proyectos: no se evalúa a ciegas."""


# Lo más que la pantalla de la cámara puede postergar el reloj: el enunciado ya llegó al navegador.
# ponytail: tope fijo; si alguien lee el enunciado del JSON gana hasta 5 min, no más.
ESPERA_CAMARA_MAX = timedelta(minutes=5)


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _diff_sizes(old: str, new: str) -> tuple[int, int]:
    """Caracteres insertados y borrados de `old` a `new` (determinista, sin heurísticas)."""
    if max(len(old), len(new)) > 5000:
        # Alinear líneas evita contar todo el interior entre dos cambios alejados.
        old, new = old.splitlines(keepends=True), new.splitlines(keepends=True)
    inserted = deleted = 0
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(a=old, b=new, autojunk=False).get_opcodes():
        if op in {"insert", "replace"}:
            inserted += sum(map(len, new[j1:j2]))
        if op in {"delete", "replace"}:
            deleted += sum(map(len, old[i1:i2]))
    return inserted, deleted


class LiveSession:
    def __init__(
        self,
        session_id: str,
        *,
        llm: ChatLLM,
        models: Mapping[str, str],
        use_docker: bool = True,
        use_ner: bool = True,
        exercises_dir: Path = EXERCISES_DIR,
        graph_dir: Path = GRAPH_DIR,
        runs_dir: Path | None = Path("runs"),
        time_limit: timedelta | None = None,
        clock: Callable[[], datetime] = _utc_now,
        weights: HierarchicalWeights | None = None,
        juez_evidencia: bool | None = None,
        a1_local: bool = False,
        secreto: bytes | None = None,
    ) -> None:
        self.state = SessionState(session_id=session_id)
        # Datos reales: A1 sin LLM y el secreto que cifra la bóveda y firma los hashes.
        self.a1_local = a1_local
        self.secreto = secreto
        # None = lo decide `JUEZ_EVIDENCIA` al cerrar (como `judge()`); la API del piloto lo fija.
        self.juez_evidencia = juez_evidencia
        self.phase = Phase.INTAKE
        self.llm = llm
        self.models = dict(models)
        self.weights = weights or HierarchicalWeights()
        self.use_docker = use_docker
        self.use_ner = use_ner
        self.exercises_dir = exercises_dir
        self.graph_dir = graph_dir
        self.runs_dir = runs_dir
        self.submitted = False
        # Instante de la entrega manual. No va al log de eventos (el juez de S2 lo lee entero):
        # solo alimenta las métricas descriptivas de tiempo.
        self.submitted_at: datetime | None = None
        self.seen: dict[str, list[str]] = {}
        self._anon: anonymizer.Anonymized | None = None
        self._live_api = None  # sesión con la API de pruebas, solo en modo "API viva"
        # Límite de tiempo del ejercicio (piloto): corre desde que se muestra el enunciado.
        self.time_limit = time_limit
        self.clock = clock
        self.started_at: datetime | None = None
        self.deadline: datetime | None = None
        # Hash del token con que el candidato retoma la sesión; el token en claro no se guarda.
        self.token_hash: str | None = None
        # Cámara ofrecida: el límite de tiempo empieza cuando el candidato decide (C2: el mismo
        # tiempo con o sin cámara), y a más tardar ESPERA_CAMARA_MAX después de mostrar el enunciado.
        self.camara_pendiente = False

    def _view(self, agent: Agent) -> dict:
        v = view_for(agent, self.state)
        self.seen[agent.value] = sorted(v)
        return v

    def _log(self, kind: str, **payload) -> None:
        self.state.artifact.events.append(
            InteractionEvent(ts=self.clock(), kind=kind, payload=payload)
        )

    def _require_coding(self) -> None:
        if self.check_deadline():
            raise TimeExpired("Se acabó el tiempo: tu código se entregó con lo último guardado")
        if self.phase != Phase.CODING or self.submitted:
            raise SessionError("La sesión no está en la fase de ejercicio")

    # --- Límite de tiempo -----------------------------------------------------------------------

    def check_deadline(self) -> bool:
        """Si el tiempo venció con el ejercicio abierto, lo entrega solo. ¿Venció recién ahora?

        La entrega automática usa el último código guardado y abre la entrevista, que no tiene
        límite de tiempo. Queda en el log como `time_expired` (evidencia para S2).
        """
        if self.camara_pendiente and self.clock() >= self.started_at + ESPERA_CAMARA_MAX:
            self._arrancar_reloj()
        if self.deadline is None or self.submitted or self.phase != Phase.CODING:
            return False
        if self.clock() < self.deadline:
            return False
        self._log("time_expired", deadline=self.deadline.isoformat())
        self.submitted = True
        self._next_question()
        return True

    def _arrancar_reloj(self) -> None:
        """Empieza el límite del ejercicio y registra `time_start`.

        Con la cámara ofrecida, empieza al decidir sobre ella, pero nunca más de ESPERA_CAMARA_MAX
        después de crear la sesión: el enunciado ya viaja en la respuesta de POST /sesiones.
        """
        ahora = self.clock()
        if self.camara_pendiente:
            self.started_at = min(ahora, self.started_at + ESPERA_CAMARA_MAX)
            self.camara_pendiente = False
        else:
            self.started_at = ahora
        if self.time_limit is not None:
            self.deadline = self.started_at + self.time_limit
        # Con el tope, `started_at` puede ser anterior a ahora: time_start lleva ese instante, o las
        # métricas de tiempo (tiempo_usado_s, fraccion_tiempo_usado) saldrían cortas.
        self.state.artifact.events.append(InteractionEvent(
            ts=self.started_at, kind="time_start",
            payload={"limit_s": int(self.time_limit.total_seconds()) if self.time_limit is not None else None},
        ))

    def remaining_seconds(self) -> int | None:
        """Segundos que quedan del ejercicio (None: sin límite; 0: vencido o ya entregado)."""
        self.check_deadline()
        if self.deadline is None:
            return None
        if self.submitted:
            return 0
        return max(1, math.ceil((self.deadline - self.clock()).total_seconds()))

    # --- Fases 1–3: CV → perfil neutro → plan → ejercicio -------------------------------------

    def start(
        self, raw_cv: str, *, declared: Demographics | None = None, vacancy: Vacancy | None = None,
        esperar_camara: bool = False,
    ) -> tuple[str, str]:
        """Corre A1 y A2 y abre el ejercicio. Devuelve (enunciado, código inicial)."""
        if self.phase != Phase.INTAKE:
            raise SessionError("La sesión ya empezó")
        self.state.raw_cv = raw_cv
        self.state.vacancy = vacancy
        self._anon = anonymizer.anonymize(
            self._view(Agent.ANONYMIZER), llm=self.llm, model=self.models["anonymizer"],
            use_ner=self.use_ner, local=self.a1_local, secreto=self.secreto,
        )
        if self.a1_local and self._anon.record.perfil_vacio:
            self.state.raw_cv = None
            raise PerfilVacio(
                "No se pudo leer el perfil del CV: no tiene información técnica reconocible "
                "(tecnologías, habilidades o proyectos). Revise el CV y reintente."
            )
        self.state.profile = self._anon.profile
        self.state.demographics = (declared or Demographics()).model_copy(
            update={"university": self._anon.from_cv.university or (declared.university if declared else None)}
        )
        self.state.raw_cv = None  # el CV crudo no sigue en el estado
        self.phase = advance(self.phase, Phase.ANONYMIZED)

        self.state.plan = planner.plan(
            self._view(Agent.PLANNER), graph_dir=self.graph_dir, exercises_dir=self.exercises_dir
        )
        self.state.exercise_id = self.state.plan.exercise_id
        self.phase = advance(self.phase, Phase.PLANNED)

        enunciado, inicial = assistant.exercise_statement(self.state.exercise_id, self.exercises_dir)
        self.state.artifact = CodeArtifact(final_code=inicial)
        self.phase = advance(self.phase, Phase.CODING)
        if esperar_camara:  # el reloj arranca en consentir_camara (o al vencer la espera)
            self.started_at = self.clock()
            self.camara_pendiente = True
        else:
            self._arrancar_reloj()
        return enunciado, inicial

    def ask_assistant(self, prompt: str) -> str:
        self._require_coding()
        events = assistant.respond(
            self._view(Agent.ASSISTANT), prompt, llm=self.llm, model=self.models["assistant"],
            exercises_dir=self.exercises_dir, now=self.clock(),
            conocidos=terminos_de_boveda(self._anon.vault) if self._anon else [],
            use_ner=self.use_ner,
        )
        self.state.artifact.events.extend(events)
        return events[-1].payload["text"]

    def save_code(self, code: str, *, source: Literal["escrito", "ia"] = "escrito") -> None:
        """Guarda el código. `source="ia"` marca que el cambio se pegó desde una sugerencia."""
        self._require_coding()
        inserted, deleted = _diff_sizes(self.state.artifact.final_code, code)
        if source == "ia":
            self._log("accept", chars=inserted, deleted=deleted)
        else:
            self._log("edit", inserted=inserted, deleted=deleted)
        self.state.artifact.final_code = code

    def _suggestions_decided(self) -> list[bool]:
        """Por cada `suggestion` del log, en orden: ¿hay después un `accept` o un `reject`?

        Se deriva del log y no de un campo aparte, así sobrevive a `snapshot`/`restore` y a
        sesiones guardadas antes de esta regla.
        """
        decided: list[bool] = []
        for e in self.state.artifact.events:
            if e.kind == "suggestion":
                decided.append(False)
            elif e.kind in {"accept", "reject"}:
                decided = [True] * len(decided)
        return decided

    def has_pending_suggestion(self) -> bool:
        """¿La última sugerencia de A3 sigue sin insertar ni descartar?"""
        decided = self._suggestions_decided()
        return bool(decided) and not decided[-1]

    def reject_suggestion(self) -> None:
        """Descarta la sugerencia pendiente. Sin una pendiente es un error (409 en la API): un
        `reject` repetido (p. ej. al retomar la sesión) inflaría la tasa de rechazo de S2.

        `save_code(source="ia")` no se bloquea igual (se pueden insertar varios bloques de una
        misma respuesta); solo cuenta como decisión para esta regla.
        """
        self._require_coding()
        if not self.has_pending_suggestion():
            raise SessionError("No hay una sugerencia pendiente para descartar")
        self._log("reject")

    def run_public_tests(self) -> TestReport:
        """Tests públicos en el sandbox; los ocultos solo los corre A5."""
        self._require_coding()
        report = run_tests(
            self.state.artifact.final_code, self.exercises_dir / self.state.exercise_id,
            suites=("public",), use_docker=self.use_docker,
        )
        self._log("run_tests", passed=report.passed, total=report.total)
        return report

    def is_live_api(self) -> bool:
        """¿El ejercicio de la sesión es de modo "API viva" (se explora ejecutando)?"""
        return bool(self.state.exercise_id) and hidden_api_file(
            self.exercises_dir / self.state.exercise_id
        ) is not None

    def explore(self, path: str, params: Mapping[str, object] | None = None) -> tuple[int, dict, object]:
        """Una petición GET a la API de pruebas del ejercicio. Devuelve (status, headers, cuerpo).

        La API de pruebas guarda estado durante toda la sesión (p. ej. un 429 y luego un 200 al
        repetir la petición), igual que el cliente real. Cada petición queda en el log como
        `explore`: investigar la API es evidencia para S2, igual que correr los tests.
        """
        self._require_coding()
        if not self.is_live_api():
            raise SessionError("Este ejercicio no tiene API de pruebas para explorar")
        if self._live_api is None:
            self._live_api = live_api_client(self.state.exercise_id, self.exercises_dir)
        params = dict(params or {})
        resp = self._live_api.get(path, params=params)
        self._log("explore", path=path, params=params, status=resp.status_code)
        return resp.status_code, dict(resp.headers), resp.json()

    # --- Fase 4: entrevista con A4 ------------------------------------------------------------

    def _next_question(self) -> str | None:
        turn = interviewer.next_turn(self._view(Agent.INTERVIEWER), graph_dir=self.graph_dir,
                                     exercises_dir=self.exercises_dir)
        if turn is None:
            self.phase = advance(self.phase, Phase.INTERVIEW)
            return None
        self.state.transcript.append(turn)
        return turn.text

    def submit(self) -> str | None:
        """Entrega el código (queda congelado) y devuelve la primera pregunta de A4."""
        if self.camara_pendiente:  # entregó sin decidir sobre la cámara: el reloj arranca antes
            self._arrancar_reloj()
        self._require_coding()
        self.submitted = True
        self.submitted_at = self.clock()
        return self._next_question()

    def answer(self, text: str) -> str | None:
        """Registra la respuesta a la pregunta pendiente y devuelve la siguiente (o None)."""
        if self.phase != Phase.CODING or not self.submitted:
            raise SessionError("No hay una pregunta pendiente")
        self.state.transcript.append(Turn(speaker="candidate", text=text))
        return self._next_question()

    # --- Fases 5–6: juez ciego y fusión (solo el evaluador) -----------------------------------

    def close(self) -> SessionState:
        if self.phase != Phase.INTERVIEW:
            raise SessionError("La entrevista no terminó")
        # Al juez, lo mismo que al evaluador: nombre, universidad, contacto y distrito.
        conocidos = terminos_para_evaluador(self._anon.vault) if self._anon else []
        self.state.signals = judge.judge(
            tapar_en_vista_juez(self._view(Agent.JUDGE), conocidos), llm=self.llm, model=self.models["judge"],
            exercises_dir=self.exercises_dir, graph_dir=self.graph_dir,
            use_docker=self.use_docker, use_ner=self.use_ner,
            weights=self.weights, conocidos=conocidos, evidencia=self.juez_evidencia,
        )
        self.phase = advance(self.phase, Phase.JUDGED)
        self.state.final_score = fuse(self.state.signals, self.weights)
        self._view(Agent.FUSION)
        self.phase = advance(self.phase, Phase.FUSED)
        if self.runs_dir is not None:
            _write_records(
                self.state, self.seen, self.weights, self.runs_dir, self._anon,
                use_ner=self.use_ner, extra={"metricas_interaccion": self.metrics(),
                                            "integridad": self.informe_integridad()},
                secreto=self.secreto,
            )
        return self.state

    def metrics(self) -> dict:
        return interaction_metrics(
            self.state.artifact.events, submitted_at=self.submitted_at
        ).to_dict()

    def registrar_integridad(self, eventos: Sequence[Mapping[str, Any]]) -> None:
        self.check_deadline()
        if self.stage() not in {"ejercicio", "entrevista"}:
            raise SessionError("La sesión no admite telemetría en esta fase")
        registro = self.state.integridad
        # El artefacto no cambia dentro del lote; una sola vista evita copiar miles
        # de eventos acumulados por cada elemento al acercarse al tope de sesión.
        vista = self._view(Agent.INTEGRITY)
        for evento in eventos:
            # Sin consentimiento vigente, el evento de cámara se descarta y se cuenta; el resto
            # del lote se guarda (un 409 haría que el cliente tirara también la telemetría).
            if evento["tipo"] in integridad.TIPOS_CAMARA and not self.camara_consentida(evento["tipo"]):
                registro.camara_descartados += 1
                continue
            if len(registro.eventos) >= integridad.MAX_EVENTOS_SESION:
                registro.truncado = True
                break
            registro.eventos.append(integridad.registrar(
                vista, evento, ts=self.clock(), exercises_dir=self.exercises_dir,
            ))

    def camara_consentida(self, tipo: str | None = None) -> bool:
        """Consentimiento vigente: aceptado, de la versión actual y, para la orientación, de ese nivel."""
        camara = (self.state.consentimiento or {}).get("camara") or {}
        if not camara.get("aceptado") or camara.get("version") != integridad.CONSENTIMIENTO_CAMARA_VERSION:
            return False
        # Sin `nivel` (sesiones anteriores a la v2) vale `rostros`.
        return tipo not in integridad.TIPOS_ORIENTACION or camara.get("nivel") == "orientacion"

    def consentir_camara(self, aceptado: bool, version: str, nivel: str = "rostros") -> None:
        """Guarda (o revoca) el consentimiento de la cámara: {version, fecha, aceptado, nivel}."""
        self.check_deadline()
        if self.stage() not in {"ejercicio", "entrevista"}:
            raise SessionError("La sesión no admite la cámara en esta fase")
        self.state.consentimiento = {**(self.state.consentimiento or {}), "camara": {
            "version": version, "fecha": self.clock().isoformat(), "aceptado": aceptado, "nivel": nivel}}
        if self.camara_pendiente:  # la primera decisión, acepte o no, arranca el tiempo
            self._arrancar_reloj()

    def revisar_integridad(self, decision: str, nota: str) -> None:
        """Revisión humana de las alertas (C3); queda en el estado y entra en la purga.

        Una revisión nueva no borra las anteriores: va al historial y pasa a ser la vigente."""
        revision = {"decision": decision, "nota": nota, "fecha": self.clock().isoformat()}
        self.state.integridad.revisiones.append(revision)
        self.state.integridad.revision = revision

    def informe_integridad(self) -> dict:
        return integridad.informe(self._view(Agent.INTEGRITY), exercises_dir=self.exercises_dir)

    # --- Retomar, revisar y persistir ----------------------------------------------------------

    def stage(self) -> Literal["inicio", "ejercicio", "entrevista", "terminada"]:
        if self.phase in (Phase.INTAKE, Phase.ANONYMIZED, Phase.PLANNED):
            return "inicio"
        if self.phase == Phase.CODING:
            return "entrevista" if self.submitted else "ejercicio"
        return "terminada"

    def pending_question(self) -> str | None:
        """La pregunta de A4 que espera respuesta, si la hay."""
        t = self.state.transcript
        if self.stage() == "entrevista" and t and t[-1].speaker == "interviewer":
            return t[-1].text
        return None

    def _chat(self) -> list[dict]:
        """El chat con A3; cada mensaje "ia" dice si ya se insertó o descartó (`decidida`)."""
        decided = iter(self._suggestions_decided())
        chat: list[dict] = []
        for e in self.state.artifact.events:
            if e.kind == "prompt":
                chat.append({"autor": "yo", "texto": e.payload.get("text", "")})
            elif e.kind == "suggestion":
                chat.append({"autor": "ia", "texto": e.payload.get("text", ""), "decidida": next(decided)})
        return chat

    def candidate_status(self) -> dict:
        """Lo que el candidato necesita para retomar tras recargar la página.

        Solo lo que ya había visto: enunciado, su código, su chat con A3 y la pregunta
        pendiente. Nunca su CV, perfil, plan, puntaje ni la bóveda.
        """
        status: dict = {"segundos_restantes": self.remaining_seconds()}
        status["fase"] = self.stage()
        if self.state.exercise_id:
            enunciado, _ = assistant.exercise_statement(self.state.exercise_id, self.exercises_dir)
            status |= {
                "enunciado": enunciado,
                "codigo": self.state.artifact.final_code,
                "modo": "api_viva" if self.is_live_api() else "clasico",
                "chat": self._chat(),
            }
        status["pregunta"] = self.pending_question()
        status["camara_pendiente"] = self.camara_pendiente
        return status

    def audit_summary(self) -> dict:
        """Registro para la revisión del evaluador: sin CV, demografía ni bóveda.

        Las respuestas del candidato van sanitizadas, igual que en el registro auditable.
        """
        state = self.state
        conocidos = terminos_de_boveda(self._anon.vault) if self._anon else []
        transcript = [
            t.model_dump(mode="json")
            | {"text": judge.sanitize(tapar_conocidos(t.text, conocidos), self.use_ner)
               if t.speaker == "candidate" else tapar_conocidos(t.text, conocidos),
               "question_node_id": tapar_conocidos(t.question_node_id, conocidos)
               if t.question_node_id is not None else None}
            for t in state.transcript
        ]
        return limpiar_para_evaluador({
            "session_id": state.session_id,
            "fase": self.stage(),
            "ejercicio": state.exercise_id,
            "iniciada": self.started_at.isoformat() if self.started_at else None,
            "vence": self.deadline.isoformat() if self.deadline else None,
            "vistas": self.seen,
            "perfil": state.profile.model_dump(mode="json") if state.profile else None,
            "plan": state.plan.model_dump(mode="json") if state.plan else None,
            "desesgador": asdict(self._anon.record) if self._anon else None,
            # Sin el de la cámara: el evaluador no ve si hubo cámara, solo sus alertas (§2.11).
            "consentimiento": {k: v for k, v in state.consentimiento.items() if k != "camara"}
            if state.consentimiento else None,
            "codigo": codigo_para_juez(state.artifact.final_code, conocidos) if state.artifact else None,
            "eventos": judge._sanitize_value(limpiar_eventos(
                [e.model_dump(mode="json") for e in state.artifact.events], conocidos
            ), self.use_ner) if state.artifact else [],
            "transcripcion": transcript,
            "metricas_interaccion": self.metrics() if state.artifact else None,
            "senales": state.signals.model_dump(mode="json") if state.signals else None,
            "pesos": list(self.weights.signals),
            "pesos_jerarquicos": self.weights.model_dump(mode="json"),
            "puntaje_final": state.final_score,
            "integridad": self.informe_integridad(),
        }, self._anon.vault if self._anon else [])

    def snapshot(self) -> tuple[dict, dict]:
        """(sesión, bóveda), serializables por separado.

        La bóveda (demografía declarada, universidad del CV y lo que el Desesgador borró, en
        claro) nunca va junto a la sesión: el almacén la guarda en otro archivo.
        """
        state = self.state
        sesion = {
            "session_id": state.session_id,
            "phase": self.phase.value,
            "pesos_jerarquicos": self.weights.model_dump(mode="json"),
            "submitted": self.submitted,
            "submitted_at": self.submitted_at.isoformat() if self.submitted_at else None,
            "seen": self.seen,
            "token_hash": self.token_hash,
            "camara_pendiente": self.camara_pendiente,
            "time_limit_s": self.time_limit.total_seconds() if self.time_limit else None,
            "started_at": self.started_at.isoformat() if self.started_at else None,
            "deadline": self.deadline.isoformat() if self.deadline else None,
            "state": state.model_dump(mode="json", exclude={"raw_cv", "demographics"}),
            "desesgador": asdict(self._anon.record) if self._anon else None,
        }
        boveda = {
            "session_id": state.session_id,
            "demografia": state.demographics.model_dump(mode="json") if state.demographics else None,
            "from_cv": self._anon.from_cv.model_dump(mode="json") if self._anon else None,
            "borrado_del_cv": [list(par) for par in self._anon.vault] if self._anon else [],
        }
        return sesion, boveda

    @classmethod
    def restore(cls, sesion: dict, boveda: dict | None, **kwargs) -> LiveSession:
        """Reconstruye una sesión desde `snapshot()`; `kwargs` trae el LLM, los modelos, el reloj…

        La API de pruebas (modo "API viva") guarda estado: se reconstruye repitiendo en orden las
        exploraciones del log, sin volver a registrarlas.
        Los pesos vienen del snapshot o de `weights`, nunca de ambos a la vez.
        """
        if sesion.get("pesos_jerarquicos") is not None:
            if kwargs.get("weights") is not None:
                raise ValueError("Hay pesos en el snapshot y en weights; usa un solo origen")
            kwargs["weights"] = HierarchicalWeights.model_validate(sesion["pesos_jerarquicos"])
        s = cls(sesion["session_id"], **kwargs)
        s.state = SessionState.model_validate(sesion["state"])
        if s.state.signals is not None:  # P1.26: una sesión guardada antes trae el P de tres señales
            s.state.final_score = fuse(s.state.signals, s.weights)
        boveda = boveda or {}
        if boveda.get("demografia") is not None:
            s.state.demographics = Demographics.model_validate(boveda["demografia"])
        s.phase = Phase(sesion["phase"])
        s.submitted = sesion["submitted"]
        # .get: las sesiones guardadas antes de este campo no lo traen.
        submitted_at = sesion.get("submitted_at")
        s.submitted_at = datetime.fromisoformat(submitted_at) if submitted_at else None
        s.seen = sesion["seen"]
        s.token_hash = sesion["token_hash"]
        s.camara_pendiente = sesion.get("camara_pendiente", False)  # sesiones anteriores no lo traen
        if sesion["time_limit_s"] is not None:
            s.time_limit = timedelta(seconds=sesion["time_limit_s"])
        s.started_at = datetime.fromisoformat(sesion["started_at"]) if sesion["started_at"] else None
        s.deadline = datetime.fromisoformat(sesion["deadline"]) if sesion["deadline"] else None
        if sesion["desesgador"] and s.state.profile is not None:
            rec = dict(sesion["desesgador"])
            rec["eliminados"] = [Eliminado(**e) for e in rec["eliminados"]]
            s._anon = anonymizer.Anonymized(
                profile=s.state.profile,
                from_cv=Demographics.model_validate(boveda.get("from_cv") or {}),
                vault=[tuple(par) for par in boveda.get("borrado_del_cv", [])],
                record=RegistroDesesgador(**rec),
            )
        explores = [e for e in s.state.artifact.events if e.kind == "explore"] if s.state.artifact else []
        if explores and s.is_live_api():
            s._live_api = live_api_client(s.state.exercise_id, s.exercises_dir)
            for e in explores:
                s._live_api.get(e.payload["path"], params=dict(e.payload.get("params") or {}))
        return s
