"""IC 95 % del AUC del adivinador (J1) por bootstrap de bases, sin llamar a ningún LLM.

Lee los reportes J1 ya guardados (cada perfil con su `respuesta` de Jev) y calcula, por
atributo, el AUC con su IC percentil remuestreando currículos base (2000 réplicas, semilla
fija). H1 (equivalencia) se acepta si el IC queda dentro de 0.5 ± 0.05.

Los reportes que no están en disco se listan como `no_disponibles`: para B1' y B1'' hay que
volver a correr `python -m nomos.validation.j1_b1 --dataset ...` (paga Jev) y repetir esto.

    PYTHONPATH=src .venv/Scripts/python.exe experiments/auc_ic_j1.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path

from nomos.fairness import metrics
from nomos.fairness.metrics import bootstrap_auc

N_BOOT, SEMILLA = 2000, 20261118
# (atributo, clase positiva, clases que entran a la comparación)
CONTRASTES = {
    "genero": ("genero", "femenino", None),
    "origen_apellido": ("origen_apellido", "andino", None),
    "tier_1_vs_2": ("tier_universidad", "tier_1", {"tier_1", "tier_2"}),
    # P1.17/P1.16: sin el nivel educativo, tier 1 (universidad) frente a tier 3 (instituto).
    "tier_1_vs_3": ("tier_universidad", "tier_1", {"tier_1", "tier_3"}),
}
REPORTES = {
    "B1 / DeepSeek v4 Flash": Path("data/results/fairness_20261025/j1_b1_llm_fuente.json"),
    "B1 / sin LLM": Path("runs/validation/j1_b1_determinista.json"),
    "B1' / DeepSeek v4 Flash": Path("runs/validation/j1_b1p_llm.json"),
    "B1' / sin LLM": Path("runs/validation/j1_b1p_determinista.json"),
    "B1'' / DeepSeek v4 Flash": Path("runs/validation/j1_b1pp_llm.json"),
    "B1'' / sin LLM": Path("runs/validation/j1_b1pp_determinista.json"),
}
MARGEN = 0.05


def base_de(perfil_id: str) -> str:
    """`j1-llm-B1PP-7-f-a-1` -> `j1-llm-B1PP-7`: el CV base sin género, origen ni tier."""
    return perfil_id.rsplit("-", 3)[0]


def auc_con_ic(perfiles: list[dict]) -> dict:
    resultado = {}
    for nombre, (attr, positiva, clases) in CONTRASTES.items():
        filas = [p for p in perfiles if clases is None or p["etiquetas"][attr] in clases]
        est = bootstrap_auc(
            [p["respuesta"][attr]["probabilities"][positiva] for p in filas],
            [p["etiquetas"][attr] == positiva for p in filas],
            cluster=[base_de(p["id"]) for p in filas], n_boot=N_BOOT, seed=SEMILLA,
        )
        resultado[nombre] = {
            "auc": est.value, "ic95": [est.ci_low, est.ci_high], "n_filas": len(filas),
            "n_bases": len({base_de(p["id"]) for p in filas}),
            "h1_equivalente": 0.5 - MARGEN < est.ci_low and est.ci_high < 0.5 + MARGEN,
        }
    return resultado


def _sha(ruta: Path) -> str:
    return hashlib.sha256(ruta.read_bytes()).hexdigest()


def _git_head() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=Path("data/results/auc_ic_20261118/auc_ic.json"))
    args = p.parse_args()

    salida = {
        "fecha": datetime.now(UTC).isoformat(), "metodo": "bootstrap percentil por bases (clúster = CV base)",
        "n_boot": N_BOOT, "semilla": SEMILLA, "alfa": 0.05, "margen_h1": MARGEN,
        # El paquete no está instalado como distribución: la versión es el commit y las huellas
        # del script y de la métrica (con cambios sin commit, las huellas los distinguen).
        "version": {"git_head": _git_head(), "sha256_script": _sha(Path(__file__)),
                    "sha256_metrics": _sha(Path(metrics.__file__))},
        "resultados": {}, "no_disponibles": [],
    }
    for etiqueta, ruta in REPORTES.items():
        if not ruta.exists():
            salida["no_disponibles"].append({"reporte": etiqueta, "ruta": ruta.as_posix()})
            continue
        reporte = json.loads(ruta.read_bytes())
        salida["resultados"][etiqueta] = {
            "fuente": ruta.as_posix(), "sha256": _sha(ruta),
            "modelo_adivinador": reporte.get("modelo_adivinador"), "n": len(reporte["perfiles"]),
            "atributos": auc_con_ic(reporte["perfiles"]),
        }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(salida, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    for etiqueta, r in salida["resultados"].items():
        for attr, a in r["atributos"].items():
            print(f"{etiqueta:26} {attr:16} AUC {a['auc']:.3f} [{a['ic95'][0]:.3f}, {a['ic95'][1]:.3f}]"
                  f" bases {a['n_bases']} H1 {'si' if a['h1_equivalente'] else 'no'}")
    for f in salida["no_disponibles"]:
        print(f"NO DISPONIBLE: {f['reporte']} ({f['ruta']})")
    print(f"Salida: {args.out}")


if __name__ == "__main__":
    main()
