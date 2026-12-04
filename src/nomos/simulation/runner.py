"""B2 · Corre sesiones completas con candidatos simulados y mide si se recupera su nivel.

Cada sesión recorre `orchestrator.live.LiveSession`, el mismo camino que la API HTTP: A1 y A2 al
recibir el CV, A3 durante el ejercicio, A4 en la entrevista, y A5 más la fusión al cerrar. Se
usa la sesión en vivo y no el cliente HTTP porque la simulación necesita fijar el ejercicio (A2
hoy elige siempre EJ-001), algo que la API no expone a propósito.

Con el LLM falso (`--determinista`) el juez responde siempre el mismo nivel: S2 y S3 no
discriminan y el ranking solo puede salir de S1. Lo que sí se valida en ese modo es que el log
y sus métricas distinguen a las personas. La recuperación real del nivel se mide con LLMs.
"""

from __future__ import annotations

import json
import random
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from nomos.agents import assistant
from nomos.agents.common import ChatLLM, concepts_for_exercise
from nomos.config import EXERCISES_DIR
from nomos.graph.loader import GRAPH_DIR
from nomos.integridad import PREFIJO_INTEGRIDAD, SEMILLA_INTEGRIDAD, bloques_autoria
from nomos.orchestrator.live import LiveSession, SessionError, _diff_sizes
from nomos.orchestrator.state import CodeArtifact
from nomos.simulation.conductas import codigo_externo, eventos_conducta, respuesta_autoria
from nomos.simulation.personas import (
    EXPLORACIONES,
    GUIONES,
    PERSONAS,
    RESPUESTAS,
    Persona,
    PoliticaLLM,
    variantes_de_codigo,
)

MAX_ACCIONES = 15  # tope de acciones por sesión en la corrida con LLM (provisional)


class TopeUSD:
    """Corta la corrida real cuando lo gastado (usage.cost de OpenRouter) pasa `tope_usd`.

    A diferencia de `llm/presupuesto.py`, no fija `max_tokens` (cada rol conserva el suyo), así
    que la cota es posterior: el tope se puede pasar por una llamada. Una llamada paga sin costo
    informado también corta, porque el gasto real queda desconocido.
    """

    def __init__(self, llm: ChatLLM, *, tope_usd: float) -> None:
        self.llm, self.tope, self.gastado = llm, tope_usd, 0.0

    def __getattr__(self, nombre: str) -> Any:  # descartar, en_cache, ultimo_usage...
        return getattr(self.llm, nombre)

    def chat(self, **kw: Any) -> str:
        from nomos.llm.presupuesto import TopeAlcanzado

        if self.gastado >= self.tope:
            raise TopeAlcanzado(f"gastado USD {self.gastado:.4f} alcanzó el tope USD {self.tope}")
        texto = self.llm.chat(**kw)
        uso = getattr(self.llm, "ultimo_usage", None) or {}
        if not uso.get("cached"):
            if uso.get("cost") is None:
                raise TopeAlcanzado(f"llamada de {kw.get('role')} sin costo informado")
            self.gastado += float(uso["cost"])
            if self.gastado > self.tope:
                raise TopeAlcanzado(f"gastado USD {self.gastado:.4f} > tope USD {self.tope}")
        return texto


class SesionSimulada(LiveSession):
    """`LiveSession` con el ejercicio fijado por la simulación y no por A2."""

    conducta: str | None = None

    def save_code(self, code, *, source="escrito"):
        if source == "escrito" and not (self.conducta or "").startswith("fraude_"):
            inserted, _ = _diff_sizes(self.state.artifact.final_code, code)
            self.registrar_integridad([{"tipo": "tecleo", "t": SEMILLA_INTEGRIDAD * 1000,
                                        "chars": inserted, "max_cps": 8}])
        super().save_code(code, source=source)

    def start_con_ejercicio(self, raw_cv: str, exercise_id: str) -> tuple[str, str]:
        enunciado, inicial = self.start(raw_cv)
        if exercise_id != self.state.exercise_id:
            self.state.plan = self.state.plan.model_copy(update={
                "exercise_id": exercise_id,
                "concepts_to_probe": concepts_for_exercise(exercise_id, self.graph_dir),
            })
            self.state.exercise_id = exercise_id
            enunciado, inicial = assistant.exercise_statement(exercise_id, self.exercises_dir)
            self.state.artifact = CodeArtifact(final_code=inicial)
        return enunciado, inicial


@dataclass
class ResultadoSesion:
    persona: str
    nivel_esperado: int
    ejercicio: str
    session_id: str
    s1: float
    s2: float | None  # None: S2 no aplica (P1.15)
    s3: float
    puntaje: float
    preguntas: int
    metricas: dict[str, Any] = field(default_factory=dict)
    integridad: dict = field(default_factory=dict)


def _jugar_guion(sesion: SesionSimulada, persona: Persona, codigo: Mapping[str, str]) -> None:
    ejercicio = sesion.state.exercise_id
    for accion, arg in GUIONES[persona.id]:
        if accion == "explorar":
            if sesion.is_live_api():
                for ruta, params in EXPLORACIONES.get(ejercicio, []):
                    sesion.explore(ruta, params)
        elif accion == "prompt":
            sesion.ask_assistant(arg)
        elif accion == "aceptar":
            sesion.save_code(codigo[arg], source="ia")
        elif accion == "editar":
            sesion.save_code(codigo[arg], source="escrito")
        elif accion == "rechazar":
            sesion.reject_suggestion()
        elif accion == "tests":
            sesion.run_public_tests()
        elif accion == "entregar":
            return


def _jugar_con_llm(sesion: SesionSimulada, politica: PoliticaLLM, enunciado: str) -> None:
    # Cada llamada es independiente: el enunciado y el historial van en todas, o el candidato
    # olvida la tarea y lo que ya hizo (piloto B2, 27/11: 15 exploraciones de "/" sin código).
    ultimo: dict[str, Any] = {}
    historial: list[dict[str, Any]] = []
    modo = "api_viva" if sesion.is_live_api() else "clasico"
    for paso in range(MAX_ACCIONES):
        contexto = {
            "modo": modo,
            "enunciado": enunciado,
            "codigo_actual": sesion.state.artifact.final_code,
            "historial": historial,
            "resultado_ultima_accion": ultimo,
            "acciones_restantes": MAX_ACCIONES - paso,
        }
        accion = politica.siguiente(contexto, session_id=sesion.state.session_id)
        historial.append({k: accion[k] for k in ("accion", "ruta", "params", "texto") if accion.get(k)})
        try:
            match accion["accion"]:
                case "prompt":
                    ultimo = {"respuesta_asistente": sesion.ask_assistant(accion["texto"])}
                case "aceptar":
                    sesion.save_code(accion["codigo"], source="ia")
                    ultimo = {"guardado": True}
                case "editar":
                    sesion.save_code(accion["codigo"], source="escrito")
                    ultimo = {"guardado": True}
                case "rechazar":
                    sesion.reject_suggestion()
                    ultimo = {"rechazada": True}
                case "tests":
                    r = sesion.run_public_tests()
                    ultimo = {"pasados": r.passed, "total": r.total, "fallidos": r.failed_tests}
                case "explorar":
                    status, headers, cuerpo = sesion.explore(accion["ruta"], accion.get("params") or {})
                    ultimo = {"status": status, "headers": headers, "cuerpo": cuerpo}
                case "entregar":
                    return
        except SessionError as exc:
            ultimo = {"error": str(exc)}


def simular_sesion(
    persona: Persona,
    exercise_id: str,
    *,
    session_id: str,
    cv: str,
    llm: ChatLLM,
    models: Mapping[str, str],
    politica: PoliticaLLM | None = None,
    use_docker: bool = True,
    use_ner: bool = True,
    exercises_dir: Path = EXERCISES_DIR,
    graph_dir: Path = GRAPH_DIR,
    runs_dir: Path | None = None,
    conducta: str | None = None,
    semilla: int = SEMILLA_INTEGRIDAD,
    a1_local: bool = False,
) -> ResultadoSesion:
    """Una sesión completa. Sin `politica`, la persona sigue su guion determinista."""
    sesion = SesionSimulada(
        session_id, llm=llm, models=models, use_docker=use_docker, use_ner=use_ner,
        exercises_dir=exercises_dir, graph_dir=graph_dir, runs_dir=runs_dir, a1_local=a1_local,
    )
    sesion.conducta = conducta
    enunciado, inicial = sesion.start_con_ejercicio(cv, exercise_id)
    if not (conducta or "").startswith("fraude_"):
        if politica is None:
            _jugar_guion(sesion, persona, variantes_de_codigo(exercise_id, exercises_dir))
        else:
            _jugar_con_llm(sesion, politica, enunciado)
    sugerencias = [e.payload.get("text", "") for e in sesion.state.artifact.events if e.kind == "suggestion"]
    if conducta is not None:
        externo = codigo_externo(exercise_id, exercises_dir)
        eventos = eventos_conducta(
            conducta, random.Random(semilla), sugerencia=sugerencias[-1] if sugerencias else "",
            enunciado=enunciado, codigo=sesion.state.artifact.final_code, externo=externo,
            t0=SEMILLA_INTEGRIDAD * 1000,
        )
        # Cada guardado escrito ya registró su tecleo; no inventar otro al terminar.
        sesion.registrar_integridad([e for e in eventos if e["tipo"] != "tecleo"])
        if conducta.startswith("fraude_"):
            sesion.save_code(externo, source="escrito")
    bloques = {f"{PREFIJO_INTEGRIDAD}:{b.nombre}:{b.inicio}": b
               for b in bloques_autoria(sesion.state.artifact.final_code,
               sugerencias=sugerencias, inicial=inicial) or []}

    preguntas = 0
    pregunta = sesion.submit()
    while pregunta is not None:
        preguntas += 1
        qid = sesion.state.transcript[-1].question_node_id or ""
        if conducta is not None and qid.startswith(f"{PREFIJO_INTEGRIDAD}:"):
            respuesta = respuesta_autoria(conducta, bloques[qid])
        elif politica is None:
            respuesta = RESPUESTAS[persona.id]
        else:
            respuesta = politica.responder(pregunta, session_id=session_id)
        pregunta = sesion.answer(respuesta)

    state = sesion.close()
    return ResultadoSesion(
        persona=persona.id, nivel_esperado=persona.nivel, ejercicio=exercise_id,
        session_id=session_id, s1=state.signals.s1, s2=state.signals.s2, s3=state.signals.s3,
        puntaje=state.final_score, preguntas=preguntas, metricas=sesion.metrics(),
        integridad=sesion.informe_integridad(),
    )


# --- Recuperación del nivel ----------------------------------------------------------------


def _rangos(valores: Sequence[float]) -> list[float]:
    """Rangos 1..n con empates promediados."""
    orden = sorted(range(len(valores)), key=lambda i: valores[i])
    rangos = [0.0] * len(valores)
    i = 0
    while i < len(orden):
        j = i
        while j + 1 < len(orden) and valores[orden[j + 1]] == valores[orden[i]]:
            j += 1
        for k in range(i, j + 1):
            rangos[orden[k]] = (i + j) / 2 + 1
        i = j + 1
    return rangos


def spearman(x: Sequence[float], y: Sequence[float]) -> float | None:
    """Correlación de Spearman (Pearson sobre rangos, con empates). None si no hay variación."""
    if len(x) != len(y) or len(x) < 2:
        raise ValueError("Spearman necesita dos series del mismo largo (≥ 2)")
    rx, ry = _rangos(x), _rangos(y)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry, strict=True))
    vx = sum((a - mx) ** 2 for a in rx)
    vy = sum((b - my) ** 2 for b in ry)
    if vx == 0 or vy == 0:
        return None
    return round(cov / (vx * vy) ** 0.5, 3)


def _media(valores: Sequence[float | None]) -> float | None:
    """Media de los valores que aplican; S2 es None si la sesión no usó la IA (P1.15)."""
    v = [x for x in valores if x is not None]
    return round(sum(v) / len(v), 3) if v else None


def _spearman_donde_aplica(niveles: Sequence[int], valores: Sequence[float | None]) -> float | None:
    pares = [(n, x) for n, x in zip(niveles, valores, strict=True) if x is not None]
    return spearman(*zip(*pares, strict=True)) if len(pares) >= 2 else None


def recuperacion(resultados: Sequence[ResultadoSesion]) -> dict[str, Any]:
    """¿El nivel esperado de cada persona se refleja en S1, S2, S3 y el puntaje?"""
    niveles = [r.nivel_esperado for r in resultados]
    por_persona: dict[str, dict[str, Any]] = {}
    for pid in dict.fromkeys(r.persona for r in resultados):
        rs = [r for r in resultados if r.persona == pid]
        prom = {k: _media([getattr(r, k) for r in rs]) for k in ("s1", "s2", "s3", "puntaje")}
        m = {
            k: round(sum((r.metricas.get(k) or 0) for r in rs) / len(rs), 3)
            for k in ("prompts", "exploraciones", "ejecuciones_tests", "aceptadas", "rechazadas",
                      "aceptaciones_verificadas", "proporcion_codigo_ia", "respuestas_asistente_vacias")
        }
        por_persona[pid] = {"nivel_esperado": rs[0].nivel_esperado, "n": len(rs), **prom,
                            "preguntas": round(sum(r.preguntas for r in rs) / len(rs), 2), "metricas": m}
    return {
        "n": len(resultados),
        "spearman_nivel": {k: _spearman_donde_aplica(niveles, [getattr(r, k) for r in resultados])
                           for k in ("s1", "s2", "s3", "puntaje")},
        "por_persona": por_persona,
    }


def guardar(resultados: Iterable[ResultadoSesion], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in resultados:
            f.write(json.dumps(asdict(r), ensure_ascii=False) + "\n")


def personas(ids: Iterable[str] | None = None) -> list[Persona]:
    return [PERSONAS[i] for i in (ids or PERSONAS)]
