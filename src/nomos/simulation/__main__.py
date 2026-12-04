"""CLI de B2: candidatos simulados.

    python -m nomos.simulation --ejercicio EJ-001 --por-persona 3 --determinista
    python -m nomos.simulation --ejercicio EJ-001 --por-persona 3 --confirmo-costo

El modo determinista usa el LLM falso de la demo y los guiones fijos: no gasta tokens y corre
el código fuera de Docker (es código propio: la referencia y sus variantes). El modo real usa
los modelos del `.env`, corre el código generado en el sandbox Docker y exige
`--confirmo-costo`; sin ese flag solo muestra la estimación.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from nomos.datasets.b1 import generar_b1
from nomos.llm.presupuesto import TopeAlcanzado
from nomos.simulation.personas import PERSONAS, PoliticaLLM
from nomos.simulation.runner import TopeUSD, guardar, personas, recuperacion, simular_sesion

# Estimación gruesa por sesión real (provisional): hasta 15 acciones del candidato con el
# enunciado y el historial en cada una (~1,6k a 4,7k tokens c/u), A3 con razonamiento (hasta
# 8 000 de salida), A4 con LLM y las calificaciones del juez. Medido en los pilotos del 27/11:
# 100k a 165k tokens por sesión. A1 va local (sin LLM) y el gasto real lo corta `--tope-usd`;
# esta estimación solo se muestra.
TOKENS_POR_SESION = 120_000
PRECIO_USD_POR_MTOK = (0.1, 1.0)


def main() -> None:
    parser = argparse.ArgumentParser(description="B2: candidatos simulados")
    parser.add_argument("--ejercicio", default="EJ-001")
    parser.add_argument("--por-persona", type=int, default=3)
    parser.add_argument("--personas", default=",".join(PERSONAS), help="ids separados por comas")
    parser.add_argument("--determinista", action="store_true", help="LLM falso y guiones fijos")
    parser.add_argument("--confirmo-costo", action="store_true")
    parser.add_argument("--tope-usd", type=float, default=1.0, help="corta la corrida real al pasarlo")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    elegidas = personas(p.strip() for p in args.personas.split(",") if p.strip())
    n = len(elegidas) * args.por_persona
    out = Path(args.out or f"runs/simulation/{args.ejercicio}{'_det' if args.determinista else ''}.jsonl")
    cvs = generar_b1()  # CVs ficticios variados; la identidad no debería importar al puntaje

    if args.determinista:
        from nomos.orchestrator.demo import FakeLLM

        llm = FakeLLM()
        models = dict.fromkeys(("anonymizer", "assistant", "judge"), "falso")
        kwargs = {"use_docker": False, "use_ner": False}
        modelo_candidato = ""
    else:
        tokens = n * TOKENS_POR_SESION
        bajo, alto = (tokens / 1e6 * p for p in PRECIO_USD_POR_MTOK)
        print(f"{n} sesiones ≈ {tokens / 1e6:.2f} M tokens ≈ USD {bajo:.2f}–{alto:.2f}")
        if not args.confirmo_costo:
            print("Agrega --confirmo-costo para correrlo de verdad.")
            sys.exit(2)
        from nomos.config import Settings
        from nomos.llm import LLMClient

        settings = Settings()
        llm = TopeUSD(LLMClient(settings), tope_usd=args.tope_usd)
        models = {r: getattr(settings, f"model_{r}") for r in ("anonymizer", "assistant", "judge")}
        modelo_candidato = settings.model_simulated_candidate
        if not modelo_candidato:
            sys.exit("Falta MODEL_SIMULATED_CANDIDATE en .env")
        # A1 local (reglas + Presidio/spaCy, sin LLM): el CV, aunque sea ficticio, no sale.
        kwargs = {"a1_local": True}

    resultados, corte = [], None
    try:
        for persona in elegidas:
            for k in range(args.por_persona):
                politica = None if args.determinista else PoliticaLLM(persona, llm, modelo_candidato, n=k)
                cv = cvs[(len(resultados) * 13) % len(cvs)].texto
                r = simular_sesion(
                    persona, args.ejercicio, session_id=f"b2-{args.ejercicio}-{persona.id}-{k}", cv=cv,
                    llm=llm, models=models, politica=politica, runs_dir=None, **kwargs,
                )
                resultados.append(r)
                s2 = "n/a" if r.s2 is None else f"{r.s2:.2f}"
                print(f"{persona.id:22} #{k}  S1={r.s1:.2f} S2={s2} S3={r.s3:.2f} P_comun={r.puntaje:.3f}")
    except TopeAlcanzado as exc:  # lo ya pagado no se pierde: se guardan las sesiones completas
        corte = str(exc)
        print(f"Corrida cortada por el tope ({corte}): {len(resultados)} de {n} sesiones")

    guardar(resultados, out)
    reporte = recuperacion(resultados) | {"sesiones": len(resultados), "pedidas": n,
                                          "cortada_por_tope": corte}
    out.with_suffix(".resumen.json").write_text(
        json.dumps(reporte, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Spearman nivel esperado vs: {reporte['spearman_nivel']}")
    print(f"Resultados: {out}")
    if corte:
        sys.exit(3)


if __name__ == "__main__":
    main()
