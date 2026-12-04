"""Control de variación del comparador: mismo CV, llamadas nuevas a temperatura cero."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

from nomos.baselines.llm_base import LLMBaseScreener
from nomos.datasets.b1 import generar_b1
from nomos.llm.client import LLMClient

BASES = (0, 10, 20, 30, 39)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modelo", required=True)
    parser.add_argument("--out", type=Path, default=Path("runs/fairness/repetibilidad_screener.json"))
    args = parser.parse_args()
    client = LLMClient()

    def llm(messages: list[dict[str, str]]) -> str:
        return client.chat(
            role="baseline_screener", model=args.modelo, messages=messages,
            json_mode=True, use_cache=False,
        )

    screener = LLMBaseScreener(llm)
    filas = generar_b1(n_bases=40)
    seleccionadas = [next(f for f in filas if f.base == base) for base in BASES]
    reporte = {"fecha": datetime.now(UTC).isoformat(), "modelo": args.modelo, "casos": []}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for fila in seleccionadas:
        notas = [screener.evaluar(fila.texto).puntaje for _ in range(3)]
        reporte["casos"].append({"id": fila.id, "notas": notas, "rango": max(notas) - min(notas)})
        args.out.write_text(json.dumps(reporte, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(reporte["casos"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
