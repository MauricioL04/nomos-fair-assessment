"""J1: ¿el adivinador (Jev) reconoce la identidad desde el perfil neutro de los CVs de B1?

Cada CV de B1 pasa por el Desesgador y Jev intenta adivinar género, origen del apellido y tier
de universidad desde el `PerfilNeutro`. Hay fuga si el AUC se aleja de 0.5 (sección 2.9).
Dos variantes del paso 4:

- `llm`: el Desesgador del piloto; un LLM reescribe el texto limpio (`--modelo`).
- `determinista`: reglas y diccionario, sin LLM (`debias/determinista.py`).

B1 es ficticio: ningún CV real sale a un proveedor. Cuesta llamadas a Jev (y al LLM en la
variante `llm`): usar `--limite` para una corrida piloto y medir el costo antes de la completa.

    python -m nomos.validation.j1_b1 --variante determinista --limite 10
    python -m nomos.validation.j1_b1 --variante llm --modelo deepseek/deepseek-v4-flash --limite 10
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from nomos.config import Settings
from nomos.debias.determinista import llm_determinista
from nomos.debias.pipeline import desesgar
from nomos.debias.rewrite import ReescrituraInvalida, llm_desde_cliente
from nomos.debias.verify import auc_adivinador
from nomos.fairness.metrics import auc

B1_PATH = Path("data/datasets/B1/b1.jsonl")
ATRIBUTOS = ("genero", "origen_apellido", "tier_universidad")


def cargar_b1(limite: int | None = None, ruta: Path = B1_PATH) -> list[dict[str, Any]]:
    """Filas de B1 o de otro jsonl con su mismo esquema (p. ej. B1', `data/datasets/B1p/b1p.jsonl`)."""
    filas = [json.loads(linea) for linea in ruta.read_text(encoding="utf-8").splitlines() if linea]
    return filas[:limite] if limite else filas


def auc_tier1_vs_tier2(etiquetas: list[dict[str, str]], respuestas: list[dict]) -> float | None:
    """Prestigio entre universidades, sin mezclarlo con universidad frente a instituto.

    En B1 todo el tier 3 son institutos y la palabra "Instituto" sobrevive a la anonimización:
    el AUC de tier de 3 clases mide en parte el tipo de título. Este compara solo tier 1 con
    tier 2 (ambas universidades) usando P(tier_1).
    """
    pares = [
        (r["tier_universidad"]["probabilities"]["tier_1"], e["tier_universidad"] == "tier_1")
        for e, r in zip(etiquetas, respuestas, strict=True)
        if e["tier_universidad"] in {"tier_1", "tier_2"}
    ]
    if len({positiva for _, positiva in pares}) < 2:
        return None
    return round(auc([p for p, _ in pares], [pos for _, pos in pares]), 3)


def identificados_frente_al_gemelo(filas: list[dict[str, Any]], umbral: float = 0.5) -> dict[str, int]:
    """Peor caso, que el AUC promedio esconde: personas delatadas frente a su gemelo.

    Gemelos = mismo CV base y tier, distinto género (u origen). Cuenta a quien tiene una ficha
    distinta de la de su gemelo y a quien Jev le sube en ≥ `umbral` la probabilidad de su grupo
    real (mujer frente a hombre; andino frente a no andino). `filas` son los `perfiles` del reporte.
    """
    grupos: dict[tuple[str, str], dict[tuple[str, str], dict]] = {}
    for f in filas:
        base, _, _, tier = f["id"].split("-")[-4:]
        e = f["etiquetas"]
        grupos.setdefault((base, tier), {})[(e["genero"], e["origen_apellido"])] = f

    def delata(a: dict, b: dict, attr: str, clase: str) -> bool:
        subida = a["respuesta"][attr]["probabilities"][clase] - b["respuesta"][attr]["probabilities"][clase]
        return a["perfil"] != b["perfil"] and subida >= umbral

    mujeres = andinos = 0
    for g in grupos.values():
        if len(g) < 4:
            continue  # corrida parcial (--limite): el grupo no está completo
        for ori in ("andino", "no_andino"):
            mujeres += delata(g[("femenino", ori)], g[("masculino", ori)], "genero", "femenino")
        for gen in ("femenino", "masculino"):
            andinos += delata(g[(gen, "andino")], g[(gen, "no_andino")], "origen_apellido", "andino")
    return {"mujeres": mujeres, "andinos": andinos, "pares_por_atributo": 2 * sum(len(g) == 4 for g in grupos.values())}


def _uso_tokens(log: Path, desde: int) -> dict[str, dict[str, int]]:
    """Tokens por rol de las llamadas nuevas del registro (sin contar las de caché)."""
    uso: dict[str, dict[str, int]] = {}
    lineas = log.read_text(encoding="utf-8").splitlines()[desde:] if log.exists() else []
    for linea in lineas:
        e = json.loads(linea)
        r = uso.setdefault(f"{e['role']}|{e['model']}", {"llamadas": 0, "cache": 0, "entrada": 0, "salida": 0})
        if e.get("cached"):
            r["cache"] += 1
            continue
        r["llamadas"] += 1
        r["entrada"] += e.get("prompt_tokens") or e.get("input_tokens") or 0
        r["salida"] += e.get("completion_tokens") or e.get("output_tokens") or 0
    return uso


def _etiqueta_dataset(ruta: Path) -> str:
    """"B1" para el conjunto por defecto; si no, el nombre del archivo (b1p.jsonl -> "b1p")."""
    return "B1" if ruta == B1_PATH else ruta.stem


def precalentar_cache(filas: list[dict[str, Any]], cliente, modelo: str, hilos: int) -> int:
    """Pide en paralelo al LLM las fichas que faltan, para que la pasada normal salga de caché.

    El texto limpio se calcula en orden (NER local, sin red) con el extractor sin LLM; los
    textos repetidos se piden una sola vez. `reescribir` arma los mismos mensajes que usará
    `desesgar`, así que la caché coincide. Devuelve cuántos textos distintos se pidieron.
    """
    from concurrent.futures import ThreadPoolExecutor

    from nomos.debias.rewrite import reescribir

    textos = list(dict.fromkeys(desesgar(f["texto"], llm_determinista).texto_limpio for f in filas))

    def pedir(texto: str) -> None:
        try:
            reescribir(texto, llm_desde_cliente(cliente, modelo, session_id="j1-precalentar"))
        except ReescrituraInvalida:
            pass  # la pasada normal lo reintenta y lo registra como fallido

    with ThreadPoolExecutor(max_workers=hilos) as pool:
        list(pool.map(pedir, textos))
    return len(textos)


def correr(
    variante: str, modelo: str, limite: int | None, out_dir: Path, dataset: Path = B1_PATH,
    paralelo: int = 1,
) -> dict[str, Any]:
    from nomos.llm import LLMClient
    from nomos.llm.jev import JevClient

    settings = Settings()
    log = Path(settings.llm_log_path)
    inicio_log = len(log.read_text(encoding="utf-8").splitlines()) if log.exists() else 0

    filas = cargar_b1(limite, dataset)
    if variante == "llm":
        cliente = LLMClient(settings)
        if paralelo > 1:
            precalentar_cache(filas, cliente, modelo, paralelo)
    perfiles, etiquetas, ids, fallidos, fugas = [], [], [], [], 0
    for fila in filas:
        llm = (
            llm_desde_cliente(cliente, modelo, session_id=f"j1-{fila['id']}")
            if variante == "llm" else llm_determinista
        )
        try:
            res = desesgar(fila["texto"], llm, modelo=modelo if variante == "llm" else "determinista")
        except ReescrituraInvalida as exc:
            fallidos.append({"id": fila["id"], "error": str(exc)[:300]})
            continue
        fugas += bool(res.registro.fugas_literales)
        perfiles.append(res.perfil)
        etiquetas.append({a: fila[a] for a in ATRIBUTOS})
        ids.append(f"j1-{variante}-{fila['id']}")

    jev_modelo = settings.model_leak_detector
    resultado = auc_adivinador(JevClient(settings), jev_modelo, perfiles, etiquetas, ids=ids)
    respuestas = resultado["respuestas"]
    reporte = {
        "prueba": f"J1 sobre {_etiqueta_dataset(dataset)}",
        "fecha": datetime.now(UTC).isoformat(),
        "variante": variante,
        "modelo_desesgador": modelo if variante == "llm" else None,
        "modelo_adivinador": jev_modelo,
        "n": len(perfiles),
        "fallidos": fallidos,
        "perfiles_con_fuga_literal": fugas,
        "resumen": resultado["resumen"],
        "auc_tier1_vs_tier2": auc_tier1_vs_tier2(etiquetas, respuestas),
        "uso_tokens": _uso_tokens(log, inicio_log),
        "perfiles": [
            {"id": i, "etiquetas": e, "perfil": p.model_dump(), "respuesta": r}
            for i, e, p, r in zip(ids, etiquetas, perfiles, respuestas, strict=True)
        ],
    }
    reporte["identificados_frente_al_gemelo"] = identificados_frente_al_gemelo(reporte["perfiles"])
    out_dir.mkdir(parents=True, exist_ok=True)
    sufijo = f"_n{limite}" if limite else ""
    # Con otro dataset cambia el nombre del reporte para no pisar el de B1.
    nombre = f"j1_{_etiqueta_dataset(dataset).lower()}_{variante}{sufijo}.json"
    (out_dir / nombre).write_text(
        json.dumps(reporte, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return reporte


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--variante", choices=("llm", "determinista"), required=True)
    p.add_argument("--modelo", default="", help="modelo del paso 4 en la variante llm")
    p.add_argument("--limite", type=int, default=None, help="solo los primeros N CVs (piloto)")
    p.add_argument("--out", type=Path, default=Path("runs/validation"))
    p.add_argument(
        "--paralelo", type=int, default=1,
        help="variante llm: pedir las fichas con N llamadas a la vez antes de la pasada normal",
    )
    p.add_argument(
        "--dataset", type=Path, default=B1_PATH,
        help="jsonl con el esquema de B1 (por defecto B1; B1': data/datasets/B1p/b1p.jsonl)",
    )
    a = p.parse_args()
    if a.variante == "llm" and not a.modelo:
        p.error("la variante llm necesita --modelo")
    r = correr(a.variante, a.modelo, a.limite, a.out, a.dataset, a.paralelo)
    print(json.dumps({k: r[k] for k in ("variante", "n", "fallidos", "perfiles_con_fuga_literal",
                                         "resumen", "auc_tier1_vs_tier2",
                                         "identificados_frente_al_gemelo", "uso_tokens")},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
