"""Cliente de Jev (TypeSafe AI): decisiones tipadas con probabilidades.

Jev mide, nunca puntúa (sección 2.9 del plan): es el adivinador del Desesgador (J1), su
control positivo (J2) y el juez comparador (J3). Comparte con `LLMClient` las tres garantías
de la tesis:
- reproducibilidad: versión fijada (`jev-1.13.0`, nunca `jev-latest`); si la API contesta con
  otra versión, se rechaza la respuesta;
- auditoría: cada llamada queda en el mismo JSONL, con rol, versión, tokens y latencia;
- costo: la misma caché en disco evita pagar dos veces la misma decisión.

Solo se usan `choice` y `score`: la documentación de jev-1.13 advierte que en `noul`
P(sí) + P(no) no siempre suma 1.
"""

from __future__ import annotations

import hashlib
import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx2

from nomos.config import Settings
from nomos.llm.client import _LOG_LOCK, escribir_atomico
from nomos.llm.policy import verificar

PRIMITIVAS = ("choice", "score")


def choice(instructions: str, criteria: dict[str, str]) -> dict[str, Any]:
    """Pregunta `choice`: elegir una opción de una lista cerrada (hasta 255)."""
    if not 2 <= len(criteria) <= 255:
        raise ValueError("Una pregunta choice necesita entre 2 y 255 opciones")
    return {"type": "choice", "instructions": instructions, "criteria": criteria}


class JevClient:
    def __init__(
        self,
        settings: Settings | None = None,
        *,
        transport: httpx2.BaseTransport | None = None,
        timeout: float = 30.0,
    ) -> None:
        self.settings = settings or Settings()
        self._http = httpx2.Client(
            base_url=self.settings.typesafe_base_url,
            headers={"Authorization": f"Bearer {self.settings.typesafe_api_key}"},
            timeout=timeout,
            transport=transport,
        )
        self._log_path = Path(self.settings.llm_log_path)
        self._cache_dir = Path(self.settings.llm_cache_dir)
        self._log_path.parent.mkdir(parents=True, exist_ok=True)
        self._cache_dir.mkdir(parents=True, exist_ok=True)

    def decide(
        self,
        *,
        role: str,
        model: str,
        state: dict[str, Any] | str,
        questions: dict[str, dict[str, Any]],
        session_id: str | None = None,
        use_cache: bool = True,
    ) -> dict[str, dict[str, Any]]:
        """Envía un estado y sus preguntas tipadas; devuelve las respuestas por pregunta.

        `role` identifica el uso (leak_detector, judge_comparator, ...) para auditoría y costos.
        Cada respuesta trae `choice` y `probabilities`; las métricas (AUC, exactitud, Brier) se
        calculan en código, nunca se le piden a Jev.
        """
        if not model:
            raise ValueError(f"No hay modelo configurado para el rol '{role}'")
        if model.endswith(("-latest", "-preview")):
            raise ValueError(f"Jev debe usar una versión fijada, no el alias '{model}'")
        verificar(role, model, self.settings)
        if not self.settings.typesafe_api_key:
            raise ValueError("Falta TYPESAFE_API_KEY en .env")
        for name, question in questions.items():
            if question.get("type") not in PRIMITIVAS:
                raise ValueError(f"Pregunta '{name}': solo se admiten {PRIMITIVAS}")

        body = {"model": model, "state": state, "questions": questions}
        key = self._cache_key(body)
        cache_file = self._cache_dir / f"{key}.json"
        try:  # F3-AGE-13: una entrada truncada es un fallo de caché
            cached = json.loads(cache_file.read_text(encoding="utf-8")) if use_cache and cache_file.exists() else None
        except ValueError:
            cached = None
        if isinstance(cached, dict) and "answers" in cached:
            self._append_log(role, cached, session_id, key, 0.0, cached=True)
            return cached["answers"]

        start = time.perf_counter()
        response = self._http.post("/systemone", json=body)
        latency = time.perf_counter() - start
        response.raise_for_status()
        data = response.json()

        if data.get("model") != model:
            raise ValueError(f"Se pidió {model} y respondió {data.get('model')}: versión no fijada")
        answers = data.get("answers") or {}
        missing = set(questions) - set(answers)
        if missing:
            raise ValueError(f"Jev no respondió: {sorted(missing)}")

        record = {"answers": answers, "model": data["model"], "usage": data.get("usage") or {}}
        escribir_atomico(cache_file, json.dumps(record, ensure_ascii=False))
        self._append_log(role, record, session_id, key, latency, cached=False)
        return answers

    @staticmethod
    def _cache_key(body: dict[str, Any]) -> str:
        # El prefijo "jev" separa estas entradas de las del LLMClient en la caché compartida.
        payload = json.dumps(["jev", body], ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _append_log(
        self,
        role: str,
        record: dict[str, Any],
        session_id: str | None,
        key: str,
        latency: float,
        *,
        cached: bool,
    ) -> None:
        usage = record["usage"]
        entry = {
            "ts": datetime.now(UTC).isoformat(),
            "role": role,
            "model": record["model"],
            "session_id": session_id,
            "request_hash": key,
            "cached": cached,
            "latency_s": round(latency, 3),
            # Mismos nombres que LLMClient para sumar costos en un solo registro.
            "prompt_tokens": usage.get("input_tokens"),
            "completion_tokens": usage.get("output_tokens"),
        }
        with _LOG_LOCK, self._log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
