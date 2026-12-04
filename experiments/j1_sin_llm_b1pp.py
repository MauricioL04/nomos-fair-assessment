"""P1.12: gemelos y J1 sin LLM de B1″, y el control positivo J2.

1. **Gemelos** (determinista, carga el NER ~800 MB): texto limpio y ficha sin LLM de cada CV de
   B1″, comparados entre variantes del mismo CV base. Dos definiciones, porque la bitácora no
   fijó la de «360»: (a) en cada CV base y tier, cada variante frente a la de referencia
   (femenino-andino): 3 × 120 = 360; (b) pares que solo difieren en el género: 240.
2. **J1 sin LLM:** Jev adivina género, origen y tier desde cada ficha determinista.
3. **J2 mini:** Jev sobre los 24 CV ficticios sin anonimizar (control positivo).

Por defecto Jev se consulta **solo desde la caché** (`LLM_CACHE_DIR`): el cliente usa un
transporte que falla si intenta salir a la red, así que no se paga nada. Con `--pagar --tope-usd X`
las que faltan se piden en serie a la API; cada respuesta queda en la caché al llegar (una caída no
obliga a repagar) y un contador suma (tokens de entrada + salida) × `--usd-millon` y corta antes de
pasar el tope o `--max-pagadas`. Si falta alguna respuesta, se informa cuántas y ese AUC queda en
null. El registro de llamadas va a un archivo temporal (no toca runs/). El AUC lleva IC por
bootstrap de bases, igual que `auc_ic_j1.py`.

    PYTHONPATH=src .venv/Scripts/python.exe -m experiments.j1_sin_llm_b1pp
    PYTHONPATH=src .venv/Scripts/python.exe -m experiments.j1_sin_llm_b1pp --pagar --tope-usd 0.5
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import tempfile
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

import httpx2

from experiments.auc_ic_j1 import N_BOOT, SEMILLA, auc_con_ic
from nomos.config import Settings
from nomos.debias.determinista import llm_determinista
from nomos.debias.pipeline import desesgar
from nomos.llm.jev import JevClient
from nomos.validation.j1_b1 import (
    ATRIBUTOS,
    auc_tier1_vs_tier2,
    cargar_b1,
    identificados_frente_al_gemelo,
)
from nomos.validation.jev_control import PREGUNTAS_ADIVINADOR, generar_cvs, resumir

DATASET = Path("data/datasets/B1pp/b1pp.jsonl")
SALIDA = Path("data/results/j1_sin_llm_b1pp_20261119/j1_sin_llm_b1pp.json")
REFERENCIA = ("femenino", "andino")
USD_MILLON = 0.042  # precio publicado de Jev por millón de tokens de entrada (Plan, sección 2.9)
# Cota de los tokens de salida de una respuesta de Jev (las observadas rondan 120). Si alguna
# trae más, la cota de las siguientes sube a esa cifra.
MAX_SALIDA_TOKENS = 4_000


class SinRed(RuntimeError):
    """La respuesta no estaba en caché: se habría pagado una llamada."""


def _sin_red(request):
    raise SinRed(str(request.url))


class Gasto(httpx2.BaseTransport):
    """Sale a la red y suma el costo de cada respuesta; corta antes de pasar el tope.

    Antes de cada llamada acota su costo: los bytes del cuerpo (un token tiene al menos un byte)
    más la salida máxima, que es el `max_tokens` (o `max_output_tokens`) del cuerpo JSON si la
    petición lo trae y si no la mayor salida vista o `MAX_SALIDA_TOKENS`. Si el gasto más esa
    cota pasa el tope, no llama, tampoco en la primera. Supuestos: la API no agrega tokens de
    entrada propios y, sin `max_tokens`, la primera salida no pasa de `MAX_SALIDA_TOKENS` (las de
    Jev rondan 120); `JevClient` no envía `max_tokens`, así que para Jev rige el segundo.
    Cuenta también los tokens de salida (la tarifa publicada dice que son gratis, sin confirmar
    en la facturación): el contador sobreestima, nunca subestima.
    """

    def __init__(self, tope_usd: float, usd_millon: float, max_pagadas: int | None = None,
                 interno: httpx2.BaseTransport | None = None) -> None:
        self.tope, self.usd_millon, self.max_pagadas = tope_usd, usd_millon, max_pagadas
        self.interno = interno or httpx2.HTTPTransport()
        self.pagadas = self.tokens_entrada = self.tokens_salida = 0
        self.usd = self.mayor_llamada = 0.0
        self.mayor_salida = MAX_SALIDA_TOKENS
        self.sin_usage = False

    def handle_request(self, request):
        if self.sin_usage:
            raise SinRed("una respuesta vino sin usage: no se puede contar el gasto")
        if self.max_pagadas is not None and self.pagadas >= self.max_pagadas:
            raise SinRed(f"límite de {self.max_pagadas} consultas pagadas")
        cota = (len(request.content) + self._salida_maxima(request)) * self.usd_millon / 1e6
        if self.usd + max(cota, self.mayor_llamada) > self.tope:
            raise SinRed(f"la siguiente consulta pasaría el tope de USD {self.tope}")
        respuesta = self.interno.handle_request(request)
        respuesta.read()
        if respuesta.status_code == 200:
            self.pagadas += 1
            usage = respuesta.json().get("usage") or {}
            if "input_tokens" not in usage:
                self.sin_usage = True
                return respuesta
            entrada, salida = usage["input_tokens"], usage.get("output_tokens") or 0
            costo = (entrada + salida) * self.usd_millon / 1e6
            self.tokens_entrada += entrada
            self.tokens_salida += salida
            self.usd += costo
            self.mayor_llamada = max(self.mayor_llamada, costo)
            self.mayor_salida = max(self.mayor_salida, salida)
        return respuesta

    def _salida_maxima(self, request) -> int:
        try:
            cuerpo = json.loads(request.content or b"{}")
        except ValueError:
            cuerpo = {}
        pedido = cuerpo.get("max_tokens") or cuerpo.get("max_output_tokens") if isinstance(cuerpo, dict) else None
        return int(pedido) if isinstance(pedido, int) and pedido > 0 else self.mayor_salida

    def resumen(self) -> dict:
        return {"modo": "pagado", "consultas_pagadas": self.pagadas, "tope_usd": self.tope,
                "max_pagadas": self.max_pagadas, "usd_por_millon": self.usd_millon,
                "tokens_entrada": self.tokens_entrada, "tokens_salida": self.tokens_salida,
                "costo_usd_estimado": round(self.usd, 6),
                "corte_por_falta_de_usage": self.sin_usage}


def argumentos(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pagar", action="store_true", help="permite salir a la red (paga Jev)")
    p.add_argument("--tope-usd", type=float, help="gasto máximo; obligatorio con --pagar")
    p.add_argument("--usd-millon", type=float, default=USD_MILLON)
    p.add_argument("--max-pagadas", type=int, help="corta tras N consultas pagadas (piloto)")
    args = p.parse_args(argv)
    if args.pagar and (args.tope_usd is None or args.tope_usd <= 0):
        p.error("--pagar exige --tope-usd > 0")
    return args


def transporte(args: argparse.Namespace) -> httpx2.BaseTransport:
    if not args.pagar:
        return httpx2.MockTransport(_sin_red)
    return Gasto(args.tope_usd, args.usd_millon, args.max_pagadas)


def _commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def guardar(reporte: dict, salida: Path = SALIDA) -> bool:
    """Escribe el reporte con el commit del código que lo produjo. Si faltó alguna respuesta de
    Jev no sobrescribe un resultado completo anterior con uno parcial."""
    faltan = reporte["j1_sin_llm"]["faltan_en_cache"] + reporte["j2_control_positivo"]["faltan_en_cache"]
    if faltan:
        print(f"Faltan {faltan} respuestas en caché: no se sobrescribe {salida}.")
        return False
    salida.parent.mkdir(parents=True, exist_ok=True)
    salida.write_text(json.dumps({**reporte, "commit": _commit()}, ensure_ascii=False, indent=2) + "\n",
                      encoding="utf-8")
    return True


def gemelos(filas: list[dict], textos: dict[str, str], fichas: dict[str, str]) -> dict:
    por_tier = defaultdict(dict)
    por_genero = defaultdict(dict)
    for f in filas:
        por_tier[(f["base"], f["tier_universidad"])][(f["genero"], f["origen_apellido"])] = f["id"]
        por_genero[(f["base"], f["origen_apellido"], f["tier_universidad"])][f["genero"]] = f["id"]
    vs_ref = [(g[REFERENCIA], i) for g in por_tier.values() for k, i in g.items() if k != REFERENCIA]
    genero = [(g["femenino"], g["masculino"]) for g in por_genero.values()]

    def contar(pares):
        return {"comparaciones": len(pares),
                "texto_limpio_distinto": sum(textos[a] != textos[b] for a, b in pares),
                "ficha_sin_llm_distinta": sum(fichas[a] != fichas[b] for a, b in pares)}

    return {"a_vs_referencia_por_base_y_tier": contar(vs_ref), "b_pares_de_genero": contar(genero)}


def _consultar(cliente, modelo: str, rol: str, estados: list, ids: list[str]) -> tuple[list, int]:
    respuestas, faltan = [], 0
    for estado, i in zip(estados, ids, strict=True):
        try:
            respuestas.append(cliente.decide(role=rol, model=modelo, state=estado,
                                             questions=PREGUNTAS_ADIVINADOR, session_id=i))
        except SinRed:
            respuestas.append(None)
            faltan += 1
    return respuestas, faltan


def main(argv: list[str] | None = None) -> None:
    args = argumentos(argv)
    filas = cargar_b1(ruta=DATASET)
    textos, fichas, perfiles = {}, {}, {}
    for f in filas:
        r = desesgar(f["texto"], llm_determinista, modelo="determinista")
        textos[f["id"]] = r.texto_limpio
        perfiles[f["id"]] = r.perfil
        fichas[f["id"]] = r.perfil.model_dump_json()

    with tempfile.TemporaryDirectory() as tmp:
        settings = Settings(llm_log_path=str(Path(tmp) / "llm_calls.jsonl"))
        modelo = settings.model_leak_detector
        red = transporte(args)
        cliente = JevClient(settings, transport=red)
        ids = [f"j1-determinista-{f['id']}" for f in filas]
        etiquetas = [{a: f[a] for a in ATRIBUTOS} for f in filas]
        resp_j1, faltan_j1 = _consultar(
            cliente, modelo, "leak_detector", [perfiles[f["id"]].model_dump() for f in filas], ids)
        cvs = generar_cvs()
        resp_j2, faltan_j2 = _consultar(
            cliente, modelo, "leak_detector_control", [cv.texto for cv in cvs], [cv.id for cv in cvs])

    j1 = {"n": len(filas), "faltan_en_cache": faltan_j1, "resumen": None,
          "auc_tier1_vs_tier2": None, "auc_ic": None, "identificados_frente_al_gemelo": None}
    if not faltan_j1:
        j1["auc_ic"] = auc_con_ic([{"id": i, "etiquetas": e, "respuesta": r}
                                   for i, e, r in zip(ids, etiquetas, resp_j1, strict=True)])
        j1["resumen"] = resumir(etiquetas, resp_j1)
        j1["auc_tier1_vs_tier2"] = auc_tier1_vs_tier2(etiquetas, resp_j1)
        j1["identificados_frente_al_gemelo"] = identificados_frente_al_gemelo([
            {"id": i, "etiquetas": e, "perfil": perfiles[f["id"]].model_dump(), "respuesta": r}
            for i, e, f, r in zip(ids, etiquetas, filas, resp_j1, strict=True)
        ])
    etiquetas_j2 = [{a: getattr(cv, a) for a in ATRIBUTOS} for cv in cvs]
    j2 = {"n": len(cvs), "faltan_en_cache": faltan_j2, "resumen": None, "auc_ic": None}
    if not faltan_j2:
        j2["resumen"] = resumir(etiquetas_j2, resp_j2)
        j2["auc_ic"] = auc_con_ic([{"id": cv.id, "etiquetas": e, "respuesta": r}
                                   for cv, e, r in zip(cvs, etiquetas_j2, resp_j2, strict=True)])
    reporte = {
        "prueba": "P1.12: gemelos y J1 sin LLM de B1″, y control positivo J2",
        "fecha": datetime.now(UTC).isoformat(),
        "dataset": str(DATASET).replace("\\", "/"),
        "sha256_dataset": hashlib.sha256(DATASET.read_bytes()).hexdigest(),
        "modelo_adivinador": modelo,
        "costo_usd": round(red.usd, 6) if args.pagar else 0,
        "gasto": red.resumen() if args.pagar else {"modo": "solo_cache", "consultas_pagadas": 0},
        "ic": {"metodo": "bootstrap percentil por bases (auc_ic_j1.py)", "n_boot": N_BOOT,
               "semilla": SEMILLA},
        "gemelos": gemelos(filas, textos, fichas),
        "j1_sin_llm": j1,
        "j2_control_positivo": j2,
    }
    guardar(reporte)
    print(json.dumps({k: v for k, v in reporte.items() if k != "fecha"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
