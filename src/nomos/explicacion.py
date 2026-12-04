"""¿Por qué esta nota? Explicación legible de un puntaje a partir del registro de la sesión.

Toma el registro auditable (`runs/sessions/<id>.json`) o la revisión del evaluador
(`LiveSession.audit_summary()`) y arma un Markdown con:
- cómo se combinan S1 y S3 en el P común y cuánto aporta cada una; S2 va aparte (P1.26);
- S1: tasa de tests ocultos, calidad determinista y niveles del juez;
- S2: el nivel de cada criterio, qué mide y (si se pidió) la cita que lo justifica;
- S3: cada pregunta con la respuesta que vio el juez, el nivel por criterio y su ancla;
- trazabilidad: modelo y huella de cada llamada al juez (`request_hash` en `runs/llm_calls.jsonl`).

No usa CV, demografía ni bóveda: solo lo que ya está en el registro auditable.

    python -m nomos.explicacion runs/sessions/<id>.json [--out explicacion.md]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from nomos.scoring.fusion import pesos_comunes

NO_APLICA = "no aplica (no usó IA)"


def _n(x: float | None, d: int = 2) -> str:
    return "—" if x is None else f"{x:.{d}f}".replace(".", ",")


def _ancla(anclas: dict, nivel: int) -> str:
    return str(anclas.get(nivel, anclas.get(str(nivel), "")))


def _llamada(ll: dict | None) -> str:
    return f"`{ll['modelo']}` · huella `{ll['huella'][:12]}…`" if ll else "—"


def explicar(registro: dict[str, Any]) -> str:
    sen = registro.get("senales") or {}
    if not sen:
        return "La sesión todavía no tiene nota: el evaluador aún no la cerró."
    s1, s2, s3 = sen.get("s1"), sen.get("s2"), sen.get("s3")
    sin_s2 = s2 is None  # P1.15: S2 no aplica; desde P1.26 no cambia P, solo si S2 se informa
    # P1.26: el P común se calcula aquí con las señales y los pesos del registro, no se lee.
    w1, w3 = pesos_comunes(registro.get("pesos") or [1 / 3, 1 / 3, 1 / 3])
    p_comun = w1 * s1 + w3 * s3
    out = [f"# ¿Por qué esta nota? · sesión `{registro.get('session_id', '?')}`", "",
           (f"**P común: {_n(p_comun, 3)}** = ({_n(w1, 3)}·S1 + {_n(w3, 3)}·S3), "
            "con w1' = w1/(w1 + w3) y w3' = w3/(w1 + w3)"), ""]
    guardado = registro.get("puntaje_final")
    if guardado is not None and abs(guardado - p_comun) > 1e-9:
        out += [f"Registro anterior a P1.26: P guardado = {_n(guardado, 3)}, con la fórmula de tres señales.", ""]
    s2_nota = NO_APLICA if sin_s2 else "complementaria: no entra en el P común ni mueve el orden"
    out += ["| Señal | Valor (0–1) | Peso | Aporte al P común |", "|---|---|---|---|",
            f"| S1 · Código | {_n(s1)} | {_n(w1, 3)} | {_n(w1 * s1, 3)} |",
            f"| S2 · Uso de la IA | {_n(s2)} | {s2_nota} | {s2_nota} |",
            f"| S3 · Entrevista | {_n(s3)} | {_n(w3, 3)} | {_n(w3 * s3, 3)} |"]
    out += ["", "_Los pesos y las rúbricas son provisionales hasta la validación con expertos._", ""]

    d1 = sen.get("s1_desglose") or {}
    out += ["## S1 · Código", ""]
    if d1:
        if d1.get("ejecucion_invalida"):
            out += [f"- Ejecución inválida: {d1['ejecucion_invalida']}. S1 = 0."]
        p = d1.get("pesos", {})
        out += [f"- Tests ocultos pasados: **{_n(d1.get('tasa_tests'))}** (tasa 0–1).",
                (f"- Calidad: **{_n(d1.get('calidad'))}** = media de la parte determinista "
                 f"({_n(d1.get('calidad_determinista'))}) y del juez ({_n(d1.get('calidad_juez'))})."),
                (f"- Fórmula: S1 = tasa · ({_n(p.get('tests'))} + {_n(p.get('calidad'))} · calidad). "
                 "Sin tests pasados, S1 = 0: la calidad no compensa no resolver.")]
        if d1.get("niveles_calidad"):
            out += ["", "| Criterio de calidad | Nivel (0–3) |", "|---|---|"]
            out += [f"| {c} | {n} |" for c, n in d1["niveles_calidad"].items()]
        out += ["", f"Llamada del juez: {_llamada(d1.get('llamada_calidad'))}", ""]

    d2 = sen.get("s2_desglose") or {}
    out += ["## S2 · Uso de la IA", ""]
    if sin_s2:
        out += [(f"S2: {NO_APLICA}. El candidato no aceptó ni rechazó ninguna sugerencia de la IA "
                 "con código; no se imputa 0. El P común es el mismo que con IA (P1.26).")]
    else:
        out += [f"S2 = {_n(s2)}: complementaria, no entra en el P común ni mueve el orden (P1.26).", ""]
    if not sin_s2 and d2.get("criterios"):
        out += ["| Criterio | Nivel (0–3) | Qué mide | Evidencia |", "|---|---|---|---|"]
        out += [f"| {c} | {v['nivel']} | {v['descripcion']} | {v.get('evidencia') or '—'} |"
                for c, v in d2["criterios"].items()]
        out += ["", f"Llamada del juez: {_llamada(d2.get('llamada'))}"]
    elif not sin_s2:
        out += ["Sin desglose en este registro (sesión anterior a la auditoría por criterio)."]
    if registro.get("metricas_interaccion"):
        m = registro["metricas_interaccion"]
        out += ["", "Métricas del registro (descriptivas, no entran en la nota): "
                + ", ".join(f"{k} = {v}" for k, v in m.items() if v is not None)]
    out += [""]

    d3 = sen.get("s3_desglose") or {}
    out += ["## S3 · Entrevista", ""]
    for i, q in enumerate(d3.get("preguntas", []), 1):
        out += [f"### Pregunta {i} · {_n(q.get('puntaje'))}" + (f" (`{q['pregunta_id']}`)" if q.get("pregunta_id") else ""),
                "", f"> {q['pregunta']}", "", f"Respuesta que vio el juez: «{q['respuesta']}»", "",
                "| Criterio | Nivel (0–3) | Ancla de ese nivel | Evidencia |", "|---|---|---|---|"]
        out += [f"| {c} | {v['nivel']} | {_ancla(v.get('anclas', {}), v['nivel'])} | {v.get('evidencia') or '—'} |"
                for c, v in q.get("criterios", {}).items()]
        out += ["", f"Llamada del juez: {_llamada(q.get('llamada'))}", ""]
    if not d3.get("preguntas"):
        out += ["Sin desglose en este registro.", ""]

    vistas = registro.get("vistas", {})
    if vistas.get("judge"):
        out += ["## Qué vio el juez", "", "Solo estos campos del estado: "
                + ", ".join(f"`{c}`" for c in vistas["judge"])
                + ". Nunca el CV, la demografía ni la bóveda.", ""]
    out += ["## Cómo repetir cada llamada", "",
            ("La huella de cada llamada es su `request_hash` en `runs/llm_calls.jsonl` y el nombre "
             "de su respuesta en `runs/llm_cache/<huella>.json`."), ""]
    return "\n".join(out)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("registro", type=Path, help="runs/sessions/<id>.json")
    p.add_argument("--out", type=Path, default=None)
    a = p.parse_args()
    md = explicar(json.loads(a.registro.read_text(encoding="utf-8")))
    if a.out:
        a.out.write_text(md, encoding="utf-8")
    else:
        print(md)


if __name__ == "__main__":
    main()
