"""Purga de los datos de un participante o de todos, con acta de borrado (protocolo §5 y §6, T4).

    python -m nomos.purga --runs runs --sesion <session_id> [--acta data/private/actas/x.json]
    python -m nomos.purga --runs runs --todo [--acta ...]
    python -m nomos.purga --ingesta data/private/ingesta [--acta ...]   (.md de `nomos.ingesta`)

**Detener la API antes de purgar:** una petición en curso volvería a guardar la sesión (`_saving`
guarda también al fallar) y un proceso vivo puede tener abierto el SQLite.

Por sesión borra su fila de `sesiones.sqlite` y de `boveda.sqlite` (y compacta con VACUUM para no
dejar restos en páginas libres), `vault/<id>.json`, `sessions/<id>.json`, sus líneas del registro de
LLM y las respuestas en caché que esas líneas nombran. El registro y la caché son los de
`LLM_LOG_PATH` y `LLM_CACHE_DIR` (`Settings`); si alguno queda fuera de `--runs`, la purga se niega a
correr. `--todo` purga así todas las sesiones conocidas y borra además los dos SQLite. Las llamadas
sin `session_id` (experimentos) quedan. Una `--sesion` sin ningún dato falla sin escribir acta.

El acta (JSON) lleva la fecha en hora de Perú, el SHA-256 del id de cada sesión y el SHA-256 previo
de cada objeto borrado: ningún dato en claro. No necesita el secreto (borra sin descifrar). No es
borrado criptográfico: al cierre, el protocolo exige además destruir el contenedor y la clave.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

from nomos.config import Settings

PERU = timezone(timedelta(hours=-5))  # America/Lima, sin horario de verano
_ID = re.compile(r"[A-Za-z0-9_-]+")  # session_id y request_hash: nada de rutas
_TABLAS = (("sesiones.sqlite", "sesiones"), ("boveda.sqlite", "boveda"))


def _sha(datos: bytes | str) -> str:
    return hashlib.sha256(datos.encode("utf-8") if isinstance(datos, str) else datos).hexdigest()


def _conectar(ruta: Path) -> sqlite3.Connection:
    return sqlite3.connect(ruta, isolation_level=None)  # autocommit: VACUUM no va en transacción


def _lineas(log: Path) -> list[tuple[str, dict]]:
    if not log.exists():
        return []
    lineas = []
    for linea in log.read_text(encoding="utf-8").splitlines(keepends=True):
        try:
            registro = json.loads(linea)
        except ValueError:
            registro = None
        lineas.append((linea, registro if isinstance(registro, dict) else {}))
    return lineas


def sesiones_conocidas(runs: Path, log: Path) -> set[str]:
    ids: set[str] = set()
    for archivo, tabla in _TABLAS:
        if (runs / archivo).exists():
            db = _conectar(runs / archivo)
            try:
                ids |= {r[0] for r in db.execute(f"SELECT session_id FROM {tabla}")}
            finally:
                db.close()
    for carpeta in ("vault", "sessions"):
        ids |= {p.stem for p in (runs / carpeta).glob("*.json")}
    ids |= {r["session_id"] for _, r in _lineas(log) if isinstance(r.get("session_id"), str)}
    return {i for i in ids if _ID.fullmatch(i)}


def purgar_sesion(runs: Path, sid: str, log: Path, cache: Path) -> list[dict]:
    """Borra todo lo de la sesión `sid` y devuelve lo borrado (objeto y SHA-256 previo)."""
    if not _ID.fullmatch(sid):
        raise ValueError("session_id inválido")
    borrado: list[dict] = []

    def anotar(objeto: str, datos: bytes | str) -> None:
        borrado.append({"sesion": _sha(sid), "objeto": objeto, "sha256": _sha(datos)})

    for archivo, tabla in _TABLAS:
        if not (runs / archivo).exists():
            continue
        db = _conectar(runs / archivo)
        try:
            for (datos,) in db.execute(f"SELECT datos FROM {tabla} WHERE session_id = ?", (sid,)).fetchall():
                anotar(f"{archivo} (fila)", datos)
            db.execute(f"DELETE FROM {tabla} WHERE session_id = ?", (sid,))
            db.execute("VACUUM")
        finally:
            db.close()
    for carpeta in ("vault", "sessions"):
        ruta = runs / carpeta / f"{sid}.json"
        if ruta.exists():
            anotar(f"{carpeta}/*.json", ruta.read_bytes())
            ruta.unlink()

    lineas = _lineas(log)
    propias = [(linea, r) for linea, r in lineas if r.get("session_id") == sid]
    if propias:
        for linea, _ in propias:
            anotar(f"{log.name} (línea)", linea)
        temporal = log.with_suffix(".tmp")
        temporal.write_text("".join(linea for linea, r in lineas if r.get("session_id") != sid),
                            encoding="utf-8")
        temporal.replace(log)
    # ponytail: una respuesta en caché compartida con otra sesión también se borra (solo se repaga).
    for h in {r.get("request_hash") for _, r in propias}:
        archivo = cache / f"{h}.json"
        if isinstance(h, str) and _ID.fullmatch(h) and archivo.exists():
            anotar(f"{cache.name}/*.json", archivo.read_bytes())
            archivo.unlink()
    return borrado


def _restos(runs: Path, sid: str, log: Path) -> bool:
    """¿Queda algo de la sesión? Filas, JSON o líneas del registro."""
    for archivo, tabla in _TABLAS:
        if (runs / archivo).exists():
            db = _conectar(runs / archivo)
            try:
                if db.execute(f"SELECT 1 FROM {tabla} WHERE session_id = ?", (sid,)).fetchone():
                    return True
            finally:
                db.close()
    if any((runs / c / f"{sid}.json").exists() for c in ("vault", "sessions")):
        return True
    return any(r.get("session_id") == sid for _, r in _lineas(log))


def purgar(runs: Path, sesion: str | None, *, log: Path, cache: Path) -> dict:
    """Purga una sesión (o todas si `sesion` es None) y devuelve el acta."""
    fecha = datetime.now(PERU)
    sids = sorted(sesiones_conocidas(runs, log)) if sesion is None else [sesion]
    borrado = [item for sid in sids for item in purgar_sesion(runs, sid, log, cache)]
    if sesion is None:
        for archivo, _ in _TABLAS:
            if (runs / archivo).exists():
                borrado.append({"sesion": None, "objeto": f"{archivo} (archivo)",
                                "sha256": _sha((runs / archivo).read_bytes())})
                (runs / archivo).unlink()
    return {
        "tipo": "acta_purga",
        "fecha": fecha.isoformat(timespec="seconds"),
        "alcance": "total" if sesion is None else "participante",
        "sesiones": [_sha(sid) for sid in sids],
        "borrado": borrado,
        "verificado": not any(_restos(runs, sid, log) for sid in sids),
        "nota": "SHA-256 previo de cada objeto borrado; sin datos en claro. Firmas de los autores "
                "y salida de `dir` aparte (protocolo §5).",
    }


_DE_INGESTA = ("*.normalizado.md", "*.marcado.md", "*.perfil.json", "indice.json")


def _de_ingesta(carpeta: Path) -> list[Path]:
    return sorted({p for patron in _DE_INGESTA for p in carpeta.glob(patron) if p.is_file()})


def purgar_ingesta(carpeta: Path) -> dict:
    """Borra solo lo que escribe `nomos.ingesta` (.md normalizados y marcados, perfiles, índice);
    la carpeta se quita si queda vacía. Otros archivos no se tocan."""
    fecha = datetime.now(PERU)
    borrado = []
    for archivo in _de_ingesta(carpeta):
        borrado.append({"sesion": None, "objeto": f"ingesta/{archivo.suffix}",
                        "sha256": _sha(archivo.read_bytes())})
        archivo.unlink()
    if not any(carpeta.iterdir()):
        carpeta.rmdir()
    return {"tipo": "acta_purga", "fecha": fecha.isoformat(timespec="seconds"), "alcance": "ingesta",
            "sesiones": [], "borrado": borrado,
            "verificado": not (carpeta.exists() and _de_ingesta(carpeta)),
            "nota": "SHA-256 previo de cada archivo borrado; sin nombres de archivo ni datos en claro."}


def subcarpeta_privada(ruta: Path) -> bool:
    """¿`ruta` está DENTRO de data/private/ (no es data/private misma)? Ahí están el secreto y
    las actas: nunca se escribe ni se purga la carpeta entera."""
    privado = Path("data/private").resolve()
    return ruta.resolve() != privado and ruta.resolve().is_relative_to(privado)


def _dentro(ruta: Path, carpeta: Path) -> bool:
    return ruta.resolve().is_relative_to(carpeta.resolve())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m nomos.purga", description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=Path, help="carpeta de datos (p. ej. runs)")
    alcance = parser.add_mutually_exclusive_group(required=True)
    alcance.add_argument("--sesion", help="session_id del participante")
    alcance.add_argument("--todo", action="store_true", help="todas las sesiones")
    alcance.add_argument("--ingesta", type=Path, help="carpeta de `nomos.ingesta` (en data/private/)")
    parser.add_argument("--acta", type=Path, help="JSON del acta (por defecto data/private/actas/)")
    args = parser.parse_args(argv)
    if args.ingesta is not None:
        if not args.ingesta.is_dir() or not subcarpeta_privada(args.ingesta):
            parser.error("--ingesta debe ser una subcarpeta existente de data/private/")
        if not (args.ingesta / "indice.json").is_file():
            parser.error("--ingesta sin indice.json: no es una carpeta de nomos.ingesta")
        return _escribir_acta(purgar_ingesta(args.ingesta), args.acta)
    if args.runs is None:
        parser.error("--sesion y --todo exigen --runs")
    if args.sesion is not None and not _ID.fullmatch(args.sesion):
        parser.error("--sesion debe ser un session_id (letras, números, _ o -)")
    if not args.runs.is_dir():
        parser.error(f"no existe la carpeta {args.runs}")
    settings = Settings()
    log, cache = Path(settings.llm_log_path), Path(settings.llm_cache_dir)
    for variable, ruta in (("LLM_LOG_PATH", log), ("LLM_CACHE_DIR", cache)):
        if not _dentro(ruta, args.runs):
            parser.error(f"{variable} ({ruta}) está fuera de --runs: la purga no lo tocaría")

    acta = purgar(args.runs, None if args.todo else args.sesion, log=log, cache=cache)
    if args.sesion is not None and not acta["borrado"]:
        print("No hay ningún dato de esa sesión: no se escribe acta.")
        return 1
    return _escribir_acta(acta, args.acta)


def _escribir_acta(acta: dict, ruta: Path | None) -> int:
    ruta = ruta or Path("data/private/actas") / f"acta_purga_{acta['fecha'][:19].replace(':', '')}.json"
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_text(json.dumps(acta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Acta: {ruta} · {len(acta['borrado'])} objetos borrados · verificado={acta['verificado']}")
    return 0 if acta["verificado"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
