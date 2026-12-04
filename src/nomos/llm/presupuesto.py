"""Tope de gasto compartido de P2.5 (historia E0): corta ANTES de una llamada que pueda pasarlo.

Envuelve a `LLMClient` con la misma firma `chat(**kw)`. Antes de cada llamada calcula una cota
de su costo con lo que se sabe sin llamar: tokens de entrada ≤ bytes del cuerpo (cada token de
un BPE de bytes cubre al menos un byte) y tokens de salida ≤ `max_tokens`, que siempre se envía.
Si `gastado + cota > tope`, no llama. Un modelo sin precio en `data/precios_llm.json` no se
llama. Lo que viene de la caché (`runs/llm_cache`) no cuenta y se consulta antes de la cota.

Los precios de `data/precios_llm.json` son el MÁXIMO entre los proveedores de OpenRouter, y cada
llamada lleva `provider.max_price` con ese precio: la cota no la rompe un proveedor más caro.
Si la respuesta trae `usage.cost`, se anota ese costo real. Una llamada que falla (timeout, 5xx)
pudo cobrarse: se anota su cota y se marca `sin_usage`, que corta las siguientes (un error
local, como la política de modelos, no sale a la red y no se anota).

El libro (`runs/gasto/p25.json`) se relee antes de cada llamada y se reescribe de forma
atómica, así lo comparten `variantes generar` y `one_shot` entre procesos sucesivos.
"""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from openai import OpenAIError

from nomos.llm.client import ModeloNoCoincide

PRECIOS = Path("data/precios_llm.json")
LIBRO = Path("runs/gasto/p25.json")


class TopeAlcanzado(RuntimeError):
    """La siguiente llamada podría pasar el tope (o su costo no se puede acotar)."""


class Presupuesto:
    # ponytail: sin candado entre procesos; las corridas de P2.5 van de a una.

    def __init__(self, llm: Any, *, tope_usd: float, max_tokens: int,
                 precios: Path | None = None, libro: Path | None = None) -> None:
        self.llm, self.tope, self.max_tokens = llm, tope_usd, max_tokens
        self.libro = libro or LIBRO
        self.precios = json.loads((precios or PRECIOS).read_text(encoding="utf-8"))["modelos"]

    def estado(self) -> dict:
        if self.libro.exists():
            return json.loads(self.libro.read_text(encoding="utf-8"))
        return {"tope_usd": self.tope, "gastado_usd": 0.0, "sin_usage": False, "llamadas": []}

    def resumen(self) -> str:
        libro = self.estado()
        return (f"Libro de gasto {self.libro}: USD {libro['gastado_usd']:.4f} de {self.tope} "
                f"en {len(libro['llamadas'])} llamadas pagas")

    def chat(self, **kw: Any) -> str:
        kw.setdefault("max_tokens", self.max_tokens)
        if getattr(self.llm, "en_cache", None) and self.llm.en_cache(**kw):
            return self.llm.chat(**kw)
        modelo = kw["model"]
        precio = self.precios.get(modelo)
        if not precio:
            raise TopeAlcanzado(f"sin precio: {modelo} (agrégalo con su fecha a precios_llm.json)")
        pe, ps = precio
        libro = self.estado()
        if libro["sin_usage"]:
            raise TopeAlcanzado("una llamada falló o llegó sin usage: el gasto real es desconocido")
        entrada = len(json.dumps(kw["messages"], ensure_ascii=False).encode("utf-8"))
        cota = (entrada * pe + kw["max_tokens"] * ps) / 1e6
        if libro["gastado_usd"] + cota > self.tope:
            raise TopeAlcanzado(
                f"la siguiente llamada (hasta USD {cota:.4f}) pasaría el tope de USD {self.tope}; "
                f"gastado USD {libro['gastado_usd']:.4f}")
        try:
            texto = self.llm.chat(**kw, max_price=(pe, ps))
        except OpenAIError:  # timeout, red o 5xx: pudo cobrarse sin respuesta
            self._anotar(libro, modelo, kw, cota, sin_usage=True)
            raise
        except ModeloNoCoincide:  # P1.22: respondió otro modelo, pero la llamada ya se pagó
            costo = (self.llm.ultimo_usage or {}).get("cost")
            if costo is None:
                self._anotar(libro, modelo, kw, cota, sin_usage=True)
            else:
                self._anotar(libro, modelo, kw, float(costo))
            raise
        uso = self.llm.ultimo_usage or {}
        if uso.get("cached"):
            return texto
        pt, ct = uso.get("prompt_tokens"), uso.get("completion_tokens")
        if uso.get("cost") is not None:
            self._anotar(libro, modelo, kw, float(uso["cost"]))
        elif pt is None or ct is None:  # se pagó, pero no se sabe cuánto: se anota la cota y se corta
            self._anotar(libro, modelo, kw, cota, sin_usage=True)
        else:
            self._anotar(libro, modelo, kw, (pt * pe + ct * ps) / 1e6)
        return texto

    def _anotar(self, libro: dict, modelo: str, kw: dict, usd: float, *, sin_usage: bool = False) -> None:
        libro["sin_usage"] = libro["sin_usage"] or sin_usage
        libro["tope_usd"] = self.tope
        libro["gastado_usd"] += usd
        libro["llamadas"].append({"fecha": datetime.now(UTC).isoformat(), "modelo": modelo,
                                  "rol": kw.get("role"), "usd": usd})
        self.libro.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.libro.with_suffix(".tmp")
        tmp.write_text(json.dumps(libro, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, self.libro)
