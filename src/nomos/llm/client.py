"""Cliente LLM único: toda llamada a un modelo del sistema pasa por aquí.

Garantiza tres cosas que la tesis necesita:
- reproducibilidad: temperatura 0 y modelo fijado por rol;
- auditoría: cada llamada queda en un JSONL con rol, modelo, tokens y latencia;
- costo: la caché en disco evita pagar dos veces la misma llamada.
"""

from __future__ import annotations

import json
import os
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from openai import OpenAI

from nomos.config import Settings
from nomos.llm.huella import huella_llamada
from nomos.llm.policy import verificar

_LOG_LOCK = threading.Lock()


# F3-AGE-12: el juez y A3 atienden al candidato o al evaluador en vivo: tope de espera (s) y de
# largo. Sin esto, openai espera hasta 600 s por intento.
POR_ROL: dict[str, dict[str, Any]] = {"judge": {"timeout": 60, "max_tokens": 800},
                                      # Haiku 5.5 cuenta su razonamiento en `max_tokens`: con 1 500
                                      # lo agotaba pensando y respondía vacío (piloto B2, 27/11).
                                      "assistant": {"timeout": 60, "max_tokens": 8000},
                                      # B2: acota el costo por acción del candidato simulado.
                                      "simulated_candidate": {"max_tokens": 8000}}


def mismo_modelo(pedido: str, efectivo: str | None, snapshot: str) -> bool:
    """El modelo efectivo es el pedido o su id con la fecha del snapshot fijado (OpenRouter lista
    los endpoints de `deepseek/deepseek-v4-flash` como `deepseek/deepseek-v4-flash-20260423`)."""
    return efectivo in (pedido, f"{pedido}-{snapshot}")


class ModeloNoCoincide(RuntimeError):
    """El proveedor respondió con otro modelo que el fijado para el rol (F3-AGE-10)."""


def escribir_atomico(path: Path, texto: str) -> None:
    """F3-AGE-13: un proceso que muere a mitad de escritura no deja un JSON truncado en caché."""
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(texto, encoding="utf-8")
    os.replace(tmp, path)


def _leer_cache(path: Path) -> dict | None:
    """Una entrada ilegible (truncada o ajena) es un fallo de caché, no un error."""
    try:
        cached = json.loads(path.read_text(encoding="utf-8"))
        return cached if isinstance(cached, dict) and isinstance(cached.get("text"), str) else None
    except (OSError, ValueError):
        return None


def _cacheable(text: str, json_mode: bool) -> bool:
    if not text.strip():
        return False
    if json_mode:
        try:
            return isinstance(json.loads(text), dict)
        except ValueError:
            return False
    return True


class LLMClient:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings()
        # Sin reintentos del SDK: cada intento puede cobrarse y el libro de gasto debe verlo.
        self._client = OpenAI(base_url=self.settings.llm_base_url, api_key=self.settings.llm_api_key,
                              max_retries=0)
        self._log_path = Path(self.settings.llm_log_path)
        self._cache_dir = Path(self.settings.llm_cache_dir)
        self._log_path.parent.mkdir(parents=True, exist_ok=True)
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        # Uso de la última llamada, para el libro de gasto (`llm/presupuesto.py`).
        self.ultimo_usage: dict[str, Any] | None = None

    def chat(
        self,
        *,
        role: str,
        model: str,
        messages: list[dict[str, str]],
        json_mode: bool = False,
        session_id: str | None = None,
        use_cache: bool = True,
        temperature: float = 0.0,
        sample: int = 0,
        max_tokens: int | None = None,
        max_price: tuple[float, float] | None = None,
    ) -> str:
        """Envía una conversación y devuelve el texto de la respuesta.

        `role` identifica al agente (anonymizer, judge, ...) para auditoría y costos.
        Los agentes usan temperatura 0. `temperature` > 0 con distintos `sample` sirve para
        muestrear varias respuestas independientes de la misma consulta (p. ej. validar ejercicios);
        cada muestra se guarda en caché por separado. `max_tokens` se envía si se pide y no entra
        en la clave de la caché (las respuestas ya guardadas siguen sirviendo). `max_price`
        (USD por millón, [entrada, salida]) pide a OpenRouter no enrutar a un proveedor más caro.
        """
        self.ultimo_usage = None
        if not model:
            raise ValueError(f"No hay modelo configurado para el rol '{role}'")
        # Antes de la caché: una respuesta cacheada también salió alguna vez hacia ese modelo.
        verificar(role, model, self.settings)

        provider = self._proveedor(role, model)
        key = self._cache_key(model, messages, json_mode, temperature, sample)
        cache_file = self._cache_dir / f"{key}.json"
        cached = self._cache_valida(cache_file, json_mode, provider, model) if use_cache else None
        if cached:
            usage_cache = cached.get("usage") or {}
            self._append_log(role, model, session_id, key, usage_cache, 0.0, cached=True,
                             response_model=cached.get("response_model"),
                             response_provider=cached.get("response_provider"))
            self.ultimo_usage = {**usage_cache, "cached": True}
            return cached["text"]

        kwargs: dict[str, Any] = {"model": model, "messages": messages, "temperature": temperature}
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        # F3-AGE-12: tope de espera y de largo por rol; un `max_tokens` explícito manda.
        kwargs.update(POR_ROL.get(role, {}))
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens
        # Un solo objeto `provider` de OpenRouter (docs: guides/routing/provider-selection):
        # proveedor fijo sin respaldo (F3-AGE-10) y precio máximo del tope de gasto (P2.5).
        enrutar: dict[str, Any] = {}
        if provider:
            enrutar |= {"order": [provider], "allow_fallbacks": False}
        if max_price is not None:
            enrutar["max_price"] = {"prompt": max_price[0], "completion": max_price[1]}
        if enrutar:
            kwargs["extra_body"] = {"provider": enrutar}

        start = time.perf_counter()
        response = self._client.chat.completions.create(**kwargs)
        latency = time.perf_counter() - start

        text = response.choices[0].message.content or ""
        usage = {
            "prompt_tokens": getattr(response.usage, "prompt_tokens", None),
            "completion_tokens": getattr(response.usage, "completion_tokens", None),
            "cost": getattr(response.usage, "cost", None),  # USD cobrados, si OpenRouter lo informa
        }
        self.ultimo_usage = {**usage, "cached": False}
        effective = {"response_model": getattr(response, "model", None),
                     "response_provider": getattr(response, "provider", None)}
        self._append_log(role, model, session_id, key, usage, latency, cached=False, **effective)
        if provider and not mismo_modelo(model, effective["response_model"], self.settings.judge_snapshot):
            raise ModeloNoCoincide(
                f"Rol '{role}': se pidió {model} vía {provider} y respondió {effective['response_model']}"
            )
        if _cacheable(text, json_mode):
            extra = {"provider_pedido": provider} if provider else {}
            escribir_atomico(cache_file, json.dumps({"text": text, "usage": usage, **effective, **extra}))
        return text

    def en_cache(self, *, model: str, messages: list[dict[str, str]], json_mode: bool = False,
                 temperature: float = 0.0, sample: int = 0, use_cache: bool = True, role: str = "",
                 **_: Any) -> bool:
        """¿`chat` con estos argumentos saldría de la caché, sin llamar ni pagar? Misma regla que
        `chat`: entrada legible y, si el rol tiene proveedor fijo, del mismo proveedor y modelo."""
        cache_file = self._cache_dir / f"{self._cache_key(model, messages, json_mode, temperature, sample)}.json"
        return use_cache and self._cache_valida(cache_file, json_mode, self._proveedor(role, model), model) is not None

    def _proveedor(self, role: str, model: str) -> str:
        """F3-AGE-10: solo el juez fijado va con su endpoint fijo."""
        return self.settings.provider_judge if role == "judge" and model == self.settings.model_judge else ""

    def _cache_valida(self, cache_file: Path, json_mode: bool, provider: str, model: str) -> dict | None:
        """La entrada de caché reutilizable, o None: ilegible (F3-AGE-13), no cacheable, o de otro
        proveedor o modelo efectivo que el fijado (F3-AGE-10)."""
        cached = _leer_cache(cache_file) if cache_file.exists() else None
        if not cached or not _cacheable(cached["text"], json_mode):
            return None
        if provider and (cached.get("provider_pedido") != provider
                         or not mismo_modelo(model, cached.get("response_model"), self.settings.judge_snapshot)):
            return None
        return cached

    @staticmethod
    def _cache_key(
        model: str, messages: list[dict[str, str]], json_mode: bool, temperature: float, sample: int
    ) -> str:
        # La misma huella que guarda el registro auditable del juez (llm/huella.py).
        return huella_llamada(model, messages, json_mode, temperature, sample)

    def descartar(
        self, *, model: str, messages: list[dict[str, str]], json_mode: bool = False,
        temperature: float = 0.0, sample: int = 0,
    ) -> None:
        """Invalida solo la respuesta cuya validación de esquema falló aguas abajo."""
        key = self._cache_key(model, messages, json_mode, temperature, sample)
        (self._cache_dir / f"{key}.json").unlink(missing_ok=True)

    def _append_log(
        self,
        role: str,
        model: str,
        session_id: str | None,
        key: str,
        usage: dict[str, Any],
        latency: float,
        *,
        cached: bool,
        response_model: str | None = None,
        response_provider: str | None = None,
    ) -> None:
        record = {
            "ts": datetime.now(UTC).isoformat(),
            "role": role,
            "model": model,
            "session_id": session_id,
            "request_hash": key,
            "cached": cached,
            "latency_s": round(latency, 3),
            **usage,
            **({"response_model": response_model} if response_model is not None else {}),
            **({"response_provider": response_provider} if response_provider is not None else {}),
        }
        # Candado: con llamadas en paralelo (p. ej. J1 con --paralelo) las líneas no se mezclan.
        with _LOG_LOCK, self._log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
