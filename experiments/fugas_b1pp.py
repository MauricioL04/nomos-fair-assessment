"""Fugas literales de B1″ con el criterio de identidad (19/11), sin llamar a ningún LLM.

Lee los perfiles ya reescritos de `runs/validation/j1_b1pp_llm.json` (solo lectura; no toca la
caché de LLM) y rehace localmente los pasos 1–3 del Desesgador (etnia, género, reglas y NER)
para recuperar la bóveda de cada CV. Compara el criterio viejo (todo dato de la bóveda,
incluidos los adjetivos neutralizados) con el nuevo (`fugas_literales`: solo identidad) y con
la verdad del dataset (nombre, apellidos y universidad de cada fila). Requiere el NER (~800 MB).

    PYTHONPATH=src .venv/Scripts/python.exe experiments/fugas_b1pp.py
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from nomos.debias.detect import redact, spacy_es
from nomos.debias.ethnicity import redactar_etnia
from nomos.debias.gender import neutralizador
from nomos.debias.pipeline import _aparece, fugas_literales, ner_sin_ancla
from nomos.debias.rewrite import PerfilNeutro

REPORTE = Path("runs/validation/j1_b1pp_llm.json")
DATASET = Path("data/datasets/B1pp/b1pp.jsonl")
SALIDA = Path("data/results/fugas_b1pp_20261119/fugas_b1pp.json")
_ARTICULOS = frozenset({"un", "una", "el", "la", "unos", "unas", "los", "las"})


def criterio_viejo(texto: str, boveda: list[tuple[str, str]]) -> list[str]:
    """`fugas_literales` hasta el 18/11: cualquier dato de la bóveda, como cadena entera."""
    return sorted({e for e, o in boveda if o.strip().lower() not in _ARTICULOS
                   and re.search(rf"(?<![\w/]){re.escape(o.strip())}(?![\w/])", texto, re.IGNORECASE)})


def verdad(texto: str, fila: dict) -> list[str]:
    """Tipos de identidad del dataset que aparecen en el perfil (palabras de ≥ 3 letras)."""
    tipos = {"nombre": fila["nombre"], "apellido": fila["apellidos"],
             "universidad": fila["universidad"].split("–")[0].strip()}
    palabras = {t: [v] if t == "universidad" else re.findall(r"[^\W\d_]{3,}", v) for t, v in tipos.items()}
    return sorted(t for t, ws in palabras.items() if any(_aparece(w, texto) for w in ws))


def _commit() -> str | None:
    """Commit del código que produjo el resultado (F3-ANO-20): la bóveda se rehace con el código de hoy."""
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def main() -> None:
    filas = {f["id"]: f for f in map(json.loads, DATASET.read_text(encoding="utf-8").splitlines())}
    reporte = json.loads(REPORTE.read_text(encoding="utf-8"))
    nlp = spacy_es()
    por_etiqueta_viejo, por_etiqueta, por_verdad, sin_ancla = Counter(), Counter(), Counter(), Counter()
    viejo = nuevo = con_ner = con_verdad = 0
    casos = []
    for p in reporte["perfiles"]:
        fila = filas[p["id"].removeprefix("j1-llm-")]
        perfil = PerfilNeutro.model_validate(p["perfil"])
        texto = perfil.model_dump_json(ensure_ascii=False)
        cv, etnia = redactar_etnia(fila["texto"])
        neutralizar, genero = neutralizador(nlp, es_cv=True)  # `genero` se llena durante `redact`
        red = redact(cv, use_ner=True, neutralizar=neutralizar, es_cv=True)
        boveda = [*red.removed, *etnia, *(("[GENERO]", t) for t in genero)]
        v, n = criterio_viejo(texto, boveda), fugas_literales(perfil, boveda, red.ner)
        s, gt = ner_sin_ancla(perfil, boveda, red.ner), verdad(texto, fila)
        viejo += bool(v)
        nuevo += bool(n)
        con_ner += bool(s)
        con_verdad += bool(gt)
        por_etiqueta_viejo.update(v)
        por_etiqueta.update(n)
        por_verdad.update(gt)
        sin_ancla.update(s)
        if n or gt:
            casos.append({"id": fila["id"], "etiquetas": n, "verdad": gt})
    salida = {
        "prueba": "Fugas literales de identidad en B1″ (perfiles de J1 con DeepSeek v4 Flash)",
        "fecha": datetime.now(UTC).isoformat(),
        "commit": _commit(),
        "fuente": str(REPORTE).replace("\\", "/"),
        "sha256_fuente": hashlib.sha256(REPORTE.read_bytes()).hexdigest(),
        "costo_usd": 0,
        "n": len(reporte["perfiles"]),
        "criterio_viejo": {"perfiles_con_fuga": viejo, "por_etiqueta": dict(sorted(por_etiqueta_viejo.items()))},
        "criterio_identidad": {"perfiles_con_fuga": nuevo, "por_etiqueta": dict(sorted(por_etiqueta.items()))},
        "verdad_dataset": {"perfiles_con_fuga": con_verdad, "por_tipo": {
            t: por_verdad.get(t, 0) for t in ("nombre", "apellido", "universidad")}},
        "ner_sin_ancla": {"perfiles": con_ner, "terminos": dict(sin_ancla.most_common())},
        "casos": casos,
    }
    SALIDA.parent.mkdir(parents=True, exist_ok=True)
    SALIDA.write_text(json.dumps(salida, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in salida.items() if k != "casos"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
