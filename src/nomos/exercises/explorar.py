"""Explorar la API de pruebas de un ejercicio de modo "API viva" (herramienta del equipo).

El candidato no usa esta CLI: explora desde el panel «Explorar la API de pruebas» de la web.
Todas las peticiones de una invocación van en la misma sesión, así se ve cómo cambia la
respuesta al repetir una petición (p. ej. un 429 y luego un 200):

    python -m nomos.exercises.explorar EJ-001 "/orders?limit=100" "/orders?limit=100&cursor=c2"

Arriba solo stdlib: `sandbox.runner.explorar_aislado` copia este archivo a un contenedor sin
`nomos` y usa `formatear` con la API oculta de una variante generada.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from urllib.parse import parse_qsl, urlsplit


def _params(query: str) -> dict:
    # El cliente documentado recibe `limit` como número; el resto de parámetros, como texto.
    return {k: int(v) if k == "limit" and v.isdigit() else v for k, v in parse_qsl(query)}


def formatear(api, requests: list[str]) -> str:
    salida = []
    for req in requests:
        parts = urlsplit(req)
        resp = api.get(parts.path, params=_params(parts.query))
        salida.append(f"GET {req}\n  status: {resp.status_code}")
        for name, value in resp.headers.items():
            salida.append(f"  {name}: {value}")
        salida.append(json.dumps(resp.json(), ensure_ascii=False, indent=2))
    return "\n".join(salida)


def explorar(exercise_id: str, requests: list[str], exercises_dir: Path | None = None) -> str:
    from nomos.config import EXERCISES_DIR
    from nomos.exercises.live_api import cliente

    return formatear(cliente(exercise_id, exercises_dir or EXERCISES_DIR), requests)


def main() -> None:
    parser = argparse.ArgumentParser(description="Explora la API de pruebas de un ejercicio")
    parser.add_argument("exercise_id")
    parser.add_argument("requests", nargs="+", help='Rutas con query string, p. ej. "/orders?limit=100"')
    args = parser.parse_args()
    print(explorar(args.exercise_id, args.requests))


if __name__ == "__main__":
    main()
