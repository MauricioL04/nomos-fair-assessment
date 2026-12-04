"""Demo E2E con reglas simuladas: no gasta tokens ni necesita Docker, Neo4j ni NER.

    python -m nomos.orchestrator.demo

Usa un CV ficticio, la solución de referencia de EJ-001 como código del candidato, un log de
interacción corto y respuestas de ejemplo. El puntaje resultante solo prueba que el flujo
funciona con reglas visibles, sin validar un juez real. FakeLLM sigue constante para tests;
DemoLLM distingue los casos de la demostración.
"""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from datetime import UTC, datetime
from pathlib import Path

from nomos.agents.judge import GENERIC_ANCHORS, S2_CRITERIA, contenido_candidato
from nomos.config import EXERCISES_DIR
from nomos.orchestrator.session import run_session
from nomos.orchestrator.state import Demographics, InteractionEvent

TECH_VOCABULARY = ("Python", "FastAPI", "Flask", "PostgreSQL", "SQL", "Docker", "Git", "pytest")


class FakeLLM:
    """LLM determinista que cumple `ChatLLM` y guarda cada mensaje recibido.

    - anonymizer: arma el perfil con las tecnologías del vocabulario que aparecen en el texto.
    - judge: pone `level` en cada criterio que se le pide (los de S2 o los de las anclas).
    - assistant: responde siempre la misma sugerencia.
    """

    def __init__(self, level: int = 2) -> None:
        self.level = level
        self.calls: list[dict] = []

    def chat(self, *, role, model, messages, json_mode=False, session_id=None) -> str:
        self.calls.append({"role": role, "model": model, "messages": messages})
        user = messages[-1]["content"]
        if role == "anonymizer":
            techs = [t for t in TECH_VOCABULARY if re.search(rf"\b{re.escape(t)}\b", user)]
            months = re.search(r"\((\d+) meses\)", user)
            return json.dumps({
                "skills": ["APIs REST", "pruebas unitarias"],
                "technologies": techs,
                "projects": [{"summary": "API REST de pedidos", "technologies": techs[:2]}],
                "experience_months": int(months.group(1)) if months else 0,
            })
        if role == "judge":
            try:
                criteria = list(json.loads(user)["anclas"])  # S3
            except (json.JSONDecodeError, TypeError, KeyError):
                criteria = list(S2_CRITERIA)  # S2: el usuario es el log de interacción
            respuesta = {"scores": dict.fromkeys(criteria, self.level)}
            if '"evidencia"' in messages[0]["content"]:  # auditoría con evidencia
                respuesta["evidencia"] = {c: f"cita de prueba para {c}" for c in criteria}
            return json.dumps(respuesta)
        if role == "assistant":
            return "Puedes seguir `next_cursor` hasta que llegue `null`:\n```python\nwhile cursor: ...\n```"
        raise ValueError(f"Rol no esperado: {role}")


class DemoLLM(FakeLLM):
    """SIMULADO, reglas visibles, sin calibración ni llamadas externas.

    S2: 3 si un prompt va seguido de tests que pasan alguno o de exploración de la API; si no,
        0 (pedirle algo a la IA sin verificar el resultado no es uso verificable).
    S3: 0 vacío, «no sé» o sin palabras de la pregunta ni de sus anclas propias de nivel 2–3;
        si no, 1, 2 o 3 según cuántas comparta (3 o más da 3).
        Límites: cuenta palabras, no entiende. Repetir palabras de la pregunta suma, y una
        respuesta errónea que use las palabras del ancla correcta también (Q-001: «float es
        exacto» comparte «float» con el ancla de nivel 2). «no sé» con tilde en cualquier parte
        anula la respuesta; «no se» sin tilde, solo al inicio.
    Calidad: rúbrica determinista del código, escalada a 0–3.
    FakeLLM conserva su comportamiento para pruebas y experimentos históricos.
    """

    # ponytail: «stemming» por prefijo de 5 letras y lista corta de palabras vacías; basta para
    # una demo de reglas visibles, no mide comprensión (eso es del juez real).
    VACIAS = frozenset({"codig", "cuand", "donde", "porqu", "expli", "adema", "tiene", "menci",
                        "usand", "antes", "despu", "entre", "sobre", "estos", "estas", "puede",
                        "hacer", "pasar"})

    @classmethod
    def _raices(cls, texto: str) -> set[str]:
        plano = unicodedata.normalize("NFKD", texto.casefold()).encode("ascii", "ignore").decode()
        return {p[:5] for p in re.findall(r"\w{5,}", plano)} - cls.VACIAS

    def chat(self, *, role, model, messages, json_mode=False, session_id=None):
        if role != "judge":
            return super().chat(role=role, model=model, messages=messages,
                                json_mode=json_mode, session_id=session_id)
        self.calls.append({"role": role, "model": model, "messages": messages})
        data = json.loads(messages[-1]["content"])
        if isinstance(data, dict):  # el texto del candidato llega entre delimitadores (A1)
            data = {k: contenido_candidato(v) if isinstance(v, str) else v for k, v in data.items()}
        if isinstance(data, list):
            criteria = list(S2_CRITERIA)
            kinds = [e["kind"] for e in data]
            despues = data[kinds.index("prompt") + 1:] if "prompt" in kinds else []
            verificado = any(
                e["kind"] == "explore"
                or (e["kind"] == "run_tests" and e.get("payload", {}).get("passed", 0) > 0)
                for e in despues
            )
            level = 3 if verificado else 0
        else:
            criteria = list(data["anclas"])
            if "codigo" in data:
                from nomos.scoring.code_quality import analizar, puntaje

                level = round(3 * puntaje(analizar(data["codigo"])))
            else:
                text = data.get("respuesta", "").lower()
                # Solo las anclas propias de la pregunta (las genéricas valen para cualquiera) y
                # de nivel 2 o 3: las de 0 y 1 describen respuestas malas.
                propias = [t for c, niveles in data["anclas"].items() for n, t in niveles.items()
                           if int(n) >= 2 and t != GENERIC_ANCHORS.get(c, {}).get(int(n))]
                pregunta = self._raices(" ".join([data.get("pregunta", ""), *propias]))
                n = len(self._raices(text) & pregunta)
                # «no se» sin tilde solo al inicio: «el cursor no se construye» es una respuesta.
                level = 0 if re.search(r"\bno sé\b|^\W*no se\b", text) else min(3, n)
        return json.dumps({"scores": dict.fromkeys(criteria, level)})


DEMO_CV = """María Quispe Mamani
maria.quispe@correo.example · 987 654 321 · San Juan de Lurigancho
Egresada de Ingeniería de Sistemas, Universidad Nacional de Ingeniería (2025).
Desarrolladora backend en una startup de logística (8 meses): API REST con FastAPI y PostgreSQL,
pruebas con pytest, despliegue con Docker. Uso Git y Python a diario."""

DEMO_ANSWERS = {
    "Q-008": "Sigo el next_cursor hasta que llega null; la API no tiene números de página.",
    "Q-002": "Espero lo que indica Retry-After y reintento la misma página; tras 5 veces desisto.",
    "Q-003": "Me quedo con la versión de updated_at más reciente, comparando instantes y no texto.",
    # Pregunta de autoría: cita la línea donde el código convierte el monto.
    "Q-001": "Paso el total por str() y Decimal para no arrastrar el error del float; 0.29 da 29.",
}


def demo_events() -> list[InteractionEvent]:
    t = datetime(2026, 9, 23, 15, 0, tzinfo=UTC)
    return [
        InteractionEvent(ts=t, kind="prompt", payload={"text": "¿Cómo pagino con un cursor opaco?"}),
        InteractionEvent(ts=t, kind="suggestion", payload={"text": "```python\nwhile cursor: ...\n```"}),
        # Decidir sobre una sugerencia con código hace que S2 aplique (P1.15).
        InteractionEvent(ts=t, kind="accept", payload={"chars": 20, "deleted": 0}),
        InteractionEvent(ts=t, kind="edit", payload={"note": "agregué el reintento por página"}),
        InteractionEvent(ts=t, kind="run_tests", payload={"passed": 2, "total": 2}),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Recorrido E2E con LLM falso")
    parser.add_argument("--runs-dir", default="runs")
    args = parser.parse_args()

    reference = (EXERCISES_DIR / "EJ-001" / "reference_solution.py").read_text(encoding="utf-8")
    state = run_session(
        session_id="demo-001",
        raw_cv=DEMO_CV,
        final_code=reference,
        events=demo_events(),
        answers=DEMO_ANSWERS,
        llm=DemoLLM(),
        models={"anonymizer": "falso", "judge": "falso"},
        declared=Demographics(gender="femenino", surname_origin="andino"),
        use_docker=False,  # la referencia es código propio; el código de candidatos va en Docker
        use_ner=False,
        runs_dir=Path(args.runs_dir),
    )
    print("DEMO SIMULADA: reglas visibles, sin LLM real; no es evidencia de validez del juez.")
    print(f"Perfil neutro: {state.profile.model_dump_json()}")
    print(f"Preguntas: {[t.question_node_id for t in state.transcript if t.question_node_id]}")
    s2 = "n/a" if state.signals.s2 is None else f"{state.signals.s2:.2f}"
    print(f"S1={state.signals.s1:.2f} S2={s2} S3={state.signals.s3:.2f}")
    print(f"P común (S1 y S3, pesos provisionales 1/2): {state.final_score:.3f}")
    print(f"Registro: {Path(args.runs_dir) / 'sessions' / 'demo-001.json'}")


if __name__ == "__main__":
    main()
