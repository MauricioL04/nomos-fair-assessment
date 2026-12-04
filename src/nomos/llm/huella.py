"""Huella de una llamada a un LLM: identifica la consulta exacta (modelo, mensajes y parámetros).

Es la misma clave que usa `LLMClient` para la caché y el `request_hash` del registro JSONL, así
que desde el registro auditable de una sesión se puede encontrar y repetir cada llamada del juez.
"""

from __future__ import annotations

import hashlib
import json


def huella_llamada(
    model: str, messages: list[dict[str, str]], json_mode: bool = False,
    temperature: float = 0.0, sample: int = 0,
) -> str:
    payload = json.dumps(
        [model, messages, json_mode, temperature, sample], ensure_ascii=False, sort_keys=True
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
