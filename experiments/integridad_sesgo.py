"""H3 sin red: conductas simuladas con política v1 y vigilancia ingenua."""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import Counter
from dataclasses import asdict, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

from nomos.agents.assistant import exercise_statement
from nomos.fairness.contrafactual import COMPARACIONES
from nomos.fairness.metrics import tasa_alertas
from nomos.integridad import (
    POLITICA,
    SEMILLA_INTEGRIDAD,
    VERSION_POLITICA,
    bloques_autoria,
    informe,
    pregunta_autoria,
    registrar,
)
from nomos.simulation.conductas import (
    LEGITIMAS,
    codigo_externo,
    eventos_conducta,
    respuesta_autoria,
)

SALIDA = Path("data/results/integridad_20261031/integridad_sesgo.json")
AHORA = datetime(2026, 10, 27, tzinfo=UTC)


def _vista(conducta, rng, codigo, enunciado, inicial, *, ruido=None):
    sugerencias = [codigo] if conducta == "legitimo_pega_asistente" else []
    vista = {"session_id": "simulada", "exercise_id": "EJ-001",
             "artifact": {"final_code": inicial if conducta == "fraude_pega_externo" else codigo,
                          "events": [{"kind": "suggestion", "payload": {"text": s}} for s in sugerencias]},
             "transcript": [], "integridad": {"eventos": [], "truncado": False}}
    eventos = eventos_conducta(conducta, rng, sugerencia=codigo, enunciado=enunciado,
                              codigo=codigo, externo=codigo, t0=SEMILLA_INTEGRIDAD * 1000)
    vista["integridad"]["eventos"] = [registrar(vista, e, ts=AHORA).model_dump() for e in eventos]
    # Igual que el frontend: registrar telemetría antes del guardado completo.
    vista["artifact"]["events"].append({
        "kind": "accept" if sugerencias else "edit", "ts": AHORA,
        "payload": {"chars": len(codigo)} if sugerencias else {"inserted": len(codigo)},
    })
    vista["artifact"]["final_code"] = codigo
    if ruido is not None and not conducta.startswith("fraude_") and ruido.random() < 0.10:
        # Supuesto de sensibilidad v1: deshacer/reemplazar sin beforeinput insertText.
        vista["artifact"]["events"].append({
            "kind": "edit", "ts": AHORA + timedelta(seconds=5),
            "payload": {"inserted": ruido.randint(200, 1000)},
        })
    for b in bloques_autoria(codigo, sugerencias=sugerencias, inicial=inicial) or []:
        vista["transcript"] += [
            {"speaker": "interviewer", "text": pregunta_autoria(b), "question_node_id": f"integridad:{b.nombre}:{b.inicio}"},
            {"speaker": "candidate", "text": respuesta_autoria(conducta, b)},
        ]
    return vista


def _json_finito(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: _json_finito(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_json_finito(v) for v in value]
    return value


def main(salida: Path = SALIDA, n: int = 400, *, sensibilidad_v1: bool = False) -> dict:
    if n < 20 or n % 20:
        raise ValueError("n debe ser múltiplo de 20 para mantener 10 % de fraude en ambos grupos")
    rng = random.Random(SEMILLA_INTEGRIDAD)
    ruido = random.Random(7) if sensibilidad_v1 else None
    enunciado, inicial = exercise_statement("EJ-001")
    codigo = codigo_externo("EJ-001")
    resultado = {"politica": VERSION_POLITICA, "n": n,
                 "limite_simulacion": "Telemetría exacta en legítimos y 10 % de fraude por grupo: "
                 "H3 se cumple por construcción; no es una tasa humana de falsos positivos."}
    if sensibilidad_v1:
        resultado["limite_simulacion"] = (
            "Supuesto v1: probabilidad 10 % de deshacer/reemplazar sin telemetría en legítimos, "
            "independiente del grupo; no es una tasa humana ni una estimación empírica."
        )
        resultado["sensibilidad_v1"] = {"probabilidad_deshacer_legitimo": 0.10, "semilla_ruido": 7,
                                       "insercion_sin_tecleo": [200, 1000]}
    for atributo, priv, unpriv in COMPARACIONES:
        escenarios = {}
        for escenario in ("balanceado", "estres"):
            sesiones = []
            for grupo in (priv, unpriv):
                pesos = [2 if escenario == "estres" and grupo == unpriv and c in {
                    "legitimo_cambia_pestana", "legitimo_lento", "legitimo_se_expresa_corto",
                } else 1 for c in LEGITIMAS]
                conductas = ["fraude_pega_externo" if i % 2 == 0 else "fraude_edicion_masiva"
                             for i in range(n // 20)]
                conductas += rng.choices(LEGITIMAS, weights=pesos, k=n // 2 - len(conductas))
                rng.shuffle(conductas)
                sesiones.extend((grupo, c, _vista(c, rng, codigo, enunciado, inicial, ruido=ruido))
                                for c in conductas)
            celdas = {}
            # Mismas sesiones bajo las dos políticas: solo cambia la regla R6.
            for nombre, politica in (("v1", POLITICA), ("ingenua", replace(POLITICA, r6_salida_s=10))):
                informes = [informe(v, politica=politica) for _, _, v in sesiones]
                alertadas = [i["revision_humana"] for i in informes]
                fraude = [c.startswith("fraude_") for _, c, _ in sesiones]
                celda = tasa_alertas(alertadas, [g for g, _, _ in sesiones], privileged=priv,
                                     unprivileged=unpriv, seed=SEMILLA_INTEGRIDAD)
                celda.update({
                    "sensibilidad_fraude": sum(a and f for a, f in zip(alertadas, fraude, strict=True)) / sum(fraude),
                    "falsos_positivos_legitimos": sum(a and not f for a, f in zip(alertadas, fraude, strict=True))
                    / sum(not f for f in fraude),
                    "por_regla": dict(Counter(a["regla"] for i in informes for a in i["alertas"])),
                    "politica": asdict(politica),
                })
                celdas[nombre] = celda
            escenarios[escenario] = celdas
        resultado[f"{atributo}:{priv}-{unpriv}"] = escenarios
    resultado = _json_finito(resultado)
    salida.parent.mkdir(parents=True, exist_ok=True)
    salida.write_text(json.dumps(resultado, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return resultado


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--salida", type=Path, default=SALIDA)
    parser.add_argument("--n", type=int, default=400)
    parser.add_argument("--sensibilidad-v1", action="store_true",
                        help="Supuesto de 10 %% de legítimos con deshacer sin tecleo registrado")
    args = parser.parse_args()
    inicio = time.perf_counter()
    main(args.salida, args.n, sensibilidad_v1=args.sensibilidad_v1)
    print(f"{args.salida}; {time.perf_counter() - inicio:.2f} s")
