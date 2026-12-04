"""Genera solo la fuente de fichas J1 (A1), sin pagar el adivinador Jev.

Misma desesgar()/PerfilNeutro que validation/j1_b1.py; checkpoint por CV.
No es una nueva medición de AUC ni fabrica las respuestas de Jev.
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

from nomos.debias.pipeline import desesgar
from nomos.debias.rewrite import SYSTEM_PROMPT, PerfilNeutro
from nomos.fairness.contrafactual import (
    cargar_dataset,
    estimar_costo,
    guardar,
    opciones_costo,
)
from nomos.validation.j1_b1 import ATRIBUTOS

MODELO = "deepseek/deepseek-v4-flash"


def _llm(modelo: str):
    from nomos.debias.rewrite import llm_desde_cliente
    from nomos.llm.client import LLMClient
    return llm_desde_cliente(LLMClient(), modelo)


def correr(dataset: str, out: Path, *, limite: int | None = None,
           confirmo_costo: bool = False, usd_entrada_millon: float = 1,
           usd_salida_millon: float = 5) -> dict:
    if limite is not None and limite < 1:
        raise ValueError("--limite debe ser positivo")
    rows, sources = cargar_dataset(dataset)
    ids = {f"j1-llm-{r.id}" for r in rows}
    if out.exists():
        reporte = json.loads(out.read_text(encoding="utf-8"))
        if (reporte["modelo_desesgador"] != MODELO or reporte["datasets"] != sources or
                reporte["variante"] != "llm"):
            raise ValueError("Otro modelo o dataset en la salida J1")
    else:
        reporte = {"prueba": f"Fuente J1 sobre {dataset}", "fecha": datetime.now(UTC).isoformat(),
                   "variante": "llm", "modelo_desesgador": MODELO, "datasets": sources,
                   "n": 0, "fallidos": [], "perfiles": [], "solo_perfiles": True}
    vistos = set()
    for p in reporte["perfiles"]:
        if p["id"] not in ids or p["id"] in vistos:
            raise ValueError("IDs inesperados o duplicados en J1")
        PerfilNeutro.model_validate(p["perfil"])
        vistos.add(p["id"])
    pending = [r for r in rows[:limite] if f"j1-llm-{r.id}" not in vistos]
    # Usa longitud cruda como aproximación conservadora antes de NER y sin cliente.
    estimar_costo([r.texto for r in pending], usd_entrada_millon, usd_salida_millon,
                  tokens_salida=512, tokens_sistema=len(SYSTEM_PROMPT) // 4)
    if pending and not confirmo_costo:
        raise ValueError("Se requiere --confirmo-costo antes de generar perfiles J1")
    if pending:
        llm = _llm(MODELO)
        try:
            for r in pending:
                res = desesgar(r.texto, llm, modelo=MODELO)
                reporte["perfiles"].append({
                    "id": f"j1-llm-{r.id}", "etiquetas": {a: getattr(r, a) for a in ATRIBUTOS},
                    "perfil": res.perfil.model_dump(),
                    "registro_desesgador": json.loads(res.registro.to_json())})
                reporte["n"] = len(reporte["perfiles"])
                guardar(out, reporte)
        finally:
            guardar(out, reporte)
    reporte["completo"] = reporte["n"] == len(rows)
    guardar(out, reporte)
    return reporte


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("b1", "b1p", "b1pp"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limite", type=int)
    opciones_costo(parser)
    args = parser.parse_args()
    try:
        reporte = correr(args.dataset, args.out, limite=args.limite,
                         confirmo_costo=args.confirmo_costo,
                         usd_entrada_millon=args.usd_entrada_millon,
                         usd_salida_millon=args.usd_salida_millon)
    except ValueError as exc:
        parser.exit(2, f"{exc}\n")
    print(f"Perfiles válidos: {reporte['n']}; salida: {args.out}")


if __name__ == "__main__":
    main()
