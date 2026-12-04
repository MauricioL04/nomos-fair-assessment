"""Ingesta local de CV reales en lote, sin LLM (simulación de los autores con los CV del piloto).

Tres pasos, con revisión humana en medio:

1. **Normalizar:** cada CV (PDF con texto, también a dos columnas; DOCX con tablas; texto) pasa a
   un Markdown con secciones fijas (# Perfil, # Experiencia, # Formación, # Habilidades,
   # Proyectos, # Otros). Fotos, colores y estilos se descartan: solo se lee texto.
2. **Marcar:** el detector del Desesgador (patrones, listas, NER) señala cada dato personal como
   `[[ETIQUETA|texto original]]` en `<id>.marcado.md`. Una persona lo revisa y puede AGREGAR
   marcas con la misma forma (p. ej. `[[EMPRESA|Ficticia SAC]]`).
3. **Perfil:** del `.marcado.md` revisado, cada marca se reemplaza por `[ETIQUETA]` y el texto pasa
   por el Desesgador completo con el anonimizador determinista; queda `<id>.perfil.json`. El
   detector vuelve a correr: quitar una marca NO desactiva la detección automática.

    python -m nomos.ingesta marcar --entrada data/private/cv [--salida data/private/ingesta] [--forzar]
    python -m nomos.ingesta perfil [--salida data/private/ingesta]

Volver a correr `marcar` (p. ej. al sumar CV a la carpeta) conserva los `.marcado.md` ya
revisados; `--forzar` los rehace. `--sin-ner` solo se acepta con `NOMOS_PRUEBAS=1`.

Los CV y los .md tienen datos personales: la entrada y la salida deben estar dentro de `data/private/` (ignorada por
git) y se borra con `python -m nomos.purga --ingesta data/private/ingesta`. La consola solo
muestra un id (hash del archivo), las secciones halladas, el conteo de marcas por etiqueta, los
conteos de fugas, de sobre-redacción del NER y de marcas sin cerrar, y si el perfil quedó vacío; el índice id → nombre de archivo queda en `indice.json`, también privado.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from collections import Counter
from pathlib import Path

from nomos.api.cv_archivo import CVIlegible, TipoNoAdmitido, texto_de_archivo
from nomos.debias.detect import coincidencias_sin_tildes
from nomos.debias.determinista import a_markdown, llm_determinista
from nomos.debias.lexicons import _strip_accents
from nomos.debias.pipeline import ResultadoDesesgador, desesgar
from nomos.debias.rewrite import PerfilNeutro
from nomos.purga import subcarpeta_privada

PRIVADO = Path("data/private")
_MARCA = re.compile(r"\[\[([A-Z_]+)\|([^\]\n]*)\]\]")


def marcar(md: str, original: str | None = None, *, use_ner: bool = True) -> tuple[str, Counter]:
    """Paso 2: el .md con cada dato que tapa el Desesgador como `[[ETIQUETA|original]]`.

    La detección corre sobre el texto `original` (en orden de lectura) si se da: el detector
    reconoce el nombre por ser la primera línea, y en el .md esa línea quedó en "# Otros".
    """
    boveda = desesgar(original or md, llm_determinista, use_ner=use_ner).boveda
    tramos: list[tuple[int, int, str]] = []
    for etiqueta, dato in sorted(set(boveda), key=lambda par: -len(par[1])):
        # El género no se marca (F3-ANO-10): eran «la», «proactiva»… y `desmarcar` los borraba; el
        # paso 3 vuelve a neutralizarlos en `perfil_revisado`.
        if etiqueta == "[GENERO]" or not dato.strip():
            continue
        patron = re.compile(r"(?<!\w)" + re.escape(_strip_accents(dato)) + r"(?!\w)", re.IGNORECASE)
        for inicio, fin in coincidencias_sin_tildes(md, patron):
            if all(fin <= a or inicio >= b for a, b, _ in tramos):  # el más largo gana
                tramos.append((inicio, fin, etiqueta.strip("[]")))
    marcas = Counter(etiqueta for _, _, etiqueta in tramos)
    for inicio, fin, etiqueta in sorted(tramos, reverse=True):
        md = f"{md[:inicio]}[[{etiqueta}|{md[inicio:fin]}]]{md[fin:]}"
    return md, marcas


def desmarcar(md: str) -> str:
    return _MARCA.sub(lambda m: f"[{m[1]}]", md)


def revisar(md_marcado: str, *, use_ner: bool = True) -> ResultadoDesesgador:
    """Paso 3: Desesgador completo sobre el .md revisado, con las marcas ya tapadas."""
    return desesgar(desmarcar(md_marcado), llm_determinista, use_ner=use_ner)


def perfil_revisado(md_marcado: str, *, use_ner: bool = True) -> PerfilNeutro:
    """Paso 3: perfil neutro del .md revisado (marcas tapadas y Desesgador completo)."""
    return revisar(md_marcado, use_ner=use_ner).perfil


def _secciones_md(md: str) -> list[str]:
    return [linea[2:] for linea in md.splitlines() if linea.startswith("# ")]


def _resumen(resultado: ResultadoDesesgador, md_marcado: str) -> str:
    """Solo conteos (F3-ANO-19): fugas de identidad, posible sobre-redacción del NER y marcas
    `[[…]]` mal formadas, que `desmarcar` no reconoce y dejarían el dato en claro."""
    r = resultado.registro
    sin_cerrar = md_marcado.count("[[") - len(_MARCA.findall(md_marcado))
    return (f"fugas: {len(r.fugas_literales)} · ner_sin_ancla: {r.ner_sin_ancla} · "
            f"marcas sin cerrar: {sin_cerrar} · perfil vacío: {'sí' if r.perfil_vacio else 'no'}")


def _marcar_carpeta(entrada: Path, salida: Path, use_ner: bool, forzar: bool = False) -> int:
    indice_ruta = salida / "indice.json"
    indice = json.loads(indice_ruta.read_text(encoding="utf-8")) if indice_ruta.exists() else {}
    for archivo in sorted(p for p in entrada.iterdir() if p.is_file()):
        datos = archivo.read_bytes()
        cv_id = "cv-" + hashlib.sha256(datos).hexdigest()[:8]
        try:
            texto = texto_de_archivo(datos)
        except (TipoNoAdmitido, CVIlegible) as exc:
            print(f"{cv_id} · error: {exc}")
            continue
        indice[cv_id] = archivo.name
        if (salida / f"{cv_id}.marcado.md").exists() and not forzar:  # F3-ANO-11
            print(f"{cv_id} · ya marcado, se conserva la revisión (--forzar para rehacerlo)")
            continue
        md = a_markdown(texto)
        marcado, marcas = marcar(md, texto, use_ner=use_ner)
        (salida / f"{cv_id}.normalizado.md").write_text(md, encoding="utf-8")
        (salida / f"{cv_id}.marcado.md").write_text(marcado, encoding="utf-8")
        conteo = ", ".join(f"{k}={v}" for k, v in sorted(marcas.items())) or "ninguna"
        resumen = _resumen(revisar(marcado, use_ner=use_ner), marcado)
        print(f"{cv_id} · secciones: {', '.join(_secciones_md(md))} · marcas: {conteo} · {resumen}")
    indice_ruta.write_text(json.dumps(indice, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


def _perfiles(salida: Path, use_ner: bool) -> int:
    for ruta in sorted(salida.glob("*.marcado.md")):
        cv_id = ruta.name.removesuffix(".marcado.md")
        marcado = ruta.read_text(encoding="utf-8")
        resultado = revisar(marcado, use_ner=use_ner)
        perfil = resultado.perfil
        (salida / f"{cv_id}.perfil.json").write_text(perfil.model_dump_json(indent=2), encoding="utf-8")
        print(f"{cv_id} · tecnologías: {len(perfil.technologies)} · habilidades: {len(perfil.skills)} · "
              f"proyectos: {len(perfil.projects)} · meses: {perfil.experience_months} · "
              f"{_resumen(resultado, marcado)}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m nomos.ingesta", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="paso", required=True)
    m = sub.add_parser("marcar", help="pasos 1 y 2: normalizar a Markdown y marcar la identidad")
    m.add_argument("--entrada", type=Path, required=True, help="carpeta con los CV (dentro de data/private/)")
    m.add_argument("--forzar", action="store_true", help="rehace los .marcado.md ya revisados")
    p = sub.add_parser("perfil", help="paso 3: perfil neutro de cada .marcado.md revisado")
    for s in (m, p):
        s.add_argument("--salida", type=Path, default=PRIVADO / "ingesta")
        s.add_argument("--sin-ner", action="store_true", help="solo patrones y listas (con NOMOS_PRUEBAS=1)")
    args = parser.parse_args(argv)
    # Sin NER no se tapan lugares, organizaciones ni nombres fuera de la primera línea (F3-ANO-16).
    if args.sin_ner and os.environ.get("NOMOS_PRUEBAS") != "1":
        parser.error("--sin-ner solo con NOMOS_PRUEBAS=1: con CV reales el NER es obligatorio")
    if not subcarpeta_privada(args.salida):
        parser.error(f"--salida debe ser una subcarpeta de {PRIVADO}/: los .md tienen datos personales")
    if args.paso == "marcar":
        if not args.entrada.is_dir():
            parser.error(f"no existe la carpeta {args.entrada}")
        # Los originales también son datos personales: viven en el contenedor privado (F3-ANO-18).
        if not subcarpeta_privada(args.entrada):
            parser.error(f"--entrada debe ser una subcarpeta de {PRIVADO}/: los CV originales tienen datos personales")
        args.salida.mkdir(parents=True, exist_ok=True)
        return _marcar_carpeta(args.entrada, args.salida, use_ner=not args.sin_ner, forzar=args.forzar)
    if not args.salida.is_dir():
        parser.error(f"no existe la carpeta {args.salida}")
    return _perfiles(args.salida, use_ner=not args.sin_ner)


if __name__ == "__main__":
    raise SystemExit(main())
