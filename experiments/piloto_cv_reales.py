"""Piloto preliminar con CV reales: ingesta de los formatos reales y fugas del A1 LOCAL.

Sin LLM ni servicios externos: los CV son datos personales (Ley 29733) y no salen de la máquina.
Solo procesa los archivos listados en `CVreales/autorizados.txt` (uno por línea, con
consentimiento); si no existe, no procesa nada. Por cada CV: (1) ingesta con
`api.cv_archivo.texto_de_archivo`, (2) A1 en modo de datos reales (`local=True`: reglas +
Presidio/spaCy y paso 4 determinista, el mismo de B2) y (3) busca en el perfil neutro
identificadores directos del CV original. Guarda e imprime SOLO agregados: ni texto, ni
nombres, ni nombres de archivo, ni hashes.

    PYTHONPATH=src .venv/Scripts/python.exe experiments/piloto_cv_reales.py
"""

from __future__ import annotations

import json
import re
import subprocess
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from nomos.agents.anonymizer import anonymize
from nomos.api.cv_archivo import CVIlegible, TipoNoAdmitido, texto_de_archivo
from nomos.debias.detect import _strip_accents, spacy_es
from nomos.debias.gender import _CV_TERMS
from nomos.debias.lexicons import load
from nomos.debias.pipeline import VERSION
from nomos.debias.rewrite import PerfilNeutro

CARPETA = Path("CVreales")
SALIDA = Path("data/results/piloto_cv_reales_20261128/piloto.json")

_PATRONES = {
    "correo": re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"),
    # Móvil peruano (9 dígitos que empiezan en 9, con o sin +51) y fijo de Lima (01 + 7 dígitos).
    "telefono": re.compile(r"(?<!\d)(?:\+?51[\s-]?)?9\d{2}[\s-]?\d{3}[\s-]?\d{3}(?!\d)"
                           r"|(?<!\d)\(?01\)?[\s-]?\d{3}[\s-]?\d{4}(?!\d)"),
    "url_perfil": re.compile(r"https?://\S+|www\.\S+|\b(?:linkedin|github|gitlab|bitbucket|behance)"
                             r"\.com/\S+", re.IGNORECASE),
    "dni": re.compile(r"(?<!\d)\d{8}(?!\d)"),
    # ponytail: vía + nombre + número, o manzana/lote; una dirección sin número no se cuenta.
    "direccion": re.compile(r"\b(?:av|avda|avenida|jr|jir[oó]n|calle|psje|pasaje|urb|urbanizaci[oó]n)"
                            r"\.?\s+[^\W\d_][\w .]{0,40}?\s\d{1,5}\b"
                            r"|\bmz\.?\s*[a-z]\d*\s*,?\s*(?:lt|lote)\.?\s*\d+", re.IGNORECASE),
}
# Identificadores directos: cuentan para la tasa de CV sin fugas. `genero_marcado` va aparte: es
# cota superior (incluye el masculino genérico, «desarrollador de software»).
TIPOS_DIRECTOS = [*_PATRONES, "nombre_persona", "universidad"]
TIPOS = [*TIPOS_DIRECTOS, "nombre_cabecera", "genero_marcado"]
# «técnica» es también «técnica de pruebas»: no marca género.
_GENERO = sorted({_strip_accents(f).lower() for par in _CV_TERMS if par != ("técnico", "técnica")
                  for f in par})
# Causa genérica de un CV ilegible, por el mensaje fijo de `cv_archivo` (no cita el CV).
_CAUSAS = {"no tiene texto": "sin_texto", "tardó": "tiempo", "contraseña": "protegido",
           "páginas": "demasiadas_paginas", "supera": "demasiado_grande"}
_INSTITUCION = re.compile(r"universidad|instituto|escuela", re.IGNORECASE)


def nlp_es():
    return spacy_es()


def _norm(texto: str) -> str:
    return _strip_accents(texto).lower()


def _esta(termino: str, texto_norm: str) -> bool:
    """Palabra completa sin tildes ni caja; `/` cuenta como parte de la palabra («egresado/a»)."""
    return re.search(rf"(?<![\w/]){re.escape(_norm(termino))}(?![\w/])", texto_norm) is not None


def _texto_perfil(perfil: PerfilNeutro) -> str:
    partes = [*perfil.skills, *perfil.technologies]
    for p in perfil.projects:
        partes += [p.summary, *p.technologies]
    return "\n".join(partes)


def medir_fugas(original: str, perfil: PerfilNeutro, *, boveda: list[tuple[str, str]], nlp,
                buscados: Counter | None = None) -> dict[str, int]:
    """Por tipo, cuántos identificadores distintos del CV original quedan en el perfil neutro.
    `buscados` suma cuántos nombres e instituciones se detectaron en el original: un 0 de fugas
    solo vale si hubo algo que buscar."""
    texto = _texto_perfil(perfil)
    norm = _norm(texto)
    fugas = {t: len(set(p.findall(texto))) for t, p in _PATRONES.items()}
    doc = nlp(original)
    tecnicos = {_norm(t) for t in [*load("tecnologias.txt"), *load("no_redactar_ner.txt")]}
    # ponytail: el NER toma por persona algún término técnico que no está en las listas; por eso va
    # también `nombre_cabecera`, solo con las palabras que están en las 3 primeras líneas del CV.
    tokens = {_norm(w) for e in doc.ents if e.label_ == "PER"
              for w in re.findall(r"[^\W\d_]{3,}", e.text)} - tecnicos
    fugados = {t for t in tokens if _esta(t, norm)}
    cabecera = _norm(" ".join([ln for ln in original.splitlines() if ln.strip()][:3]))
    fugas["nombre_persona"] = len(fugados)
    fugas["nombre_cabecera"] = sum(_esta(t, cabecera) for t in fugados)
    orig_norm = _norm(original)
    instituciones = {u for u in load("universidades_peru.txt") if _esta(u, orig_norm)}
    instituciones |= {e.text.strip() for e in doc.ents if e.label_ == "ORG" and _INSTITUCION.search(e.text)}
    instituciones |= {o.strip() for e, o in boveda if e == "[UNIVERSIDAD]"}
    fugas["universidad"] = len({_norm(u) for u in instituciones if u and _esta(u, norm)})
    fugas["genero_marcado"] = sum(_esta(f, norm) for f in _GENERO)
    if buscados is not None:
        buscados.update(tokens_nombre=len(tokens), instituciones=len({_norm(u) for u in instituciones if u}),
                        cv_con_nombre=bool(tokens), cv_con_institucion=bool(instituciones))
    return fugas


def cargar_autorizados(carpeta: Path) -> list[str] | None:
    lista = carpeta / "autorizados.txt"
    if not lista.is_file():
        return None
    lineas = lista.read_text(encoding="utf-8-sig").splitlines()
    return [ln.strip() for ln in lineas if ln.strip() and not ln.lstrip().startswith("#")]


def _formato(datos: bytes) -> str:
    return "pdf" if datos.startswith(b"%PDF-") else "docx" if datos.startswith(b"PK\x03\x04") else "texto"


def _sin_llm(*_a, **_k):
    raise RuntimeError("el piloto con CV reales no llama a ningún LLM")


def _commit() -> dict:
    def git(*args: str) -> str | None:
        try:
            return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return None
    estado = git("status", "--porcelain", "--", "experiments/piloto_cv_reales.py", "src")
    return {"commit": git("rev-parse", "HEAD"), "codigo_sin_commit": bool(estado) if estado is not None else None}


def procesar(carpeta: Path = CARPETA, *, salida: Path | None = None, nlp=None) -> dict | None:
    nombres = cargar_autorizados(carpeta)
    if nombres is None:
        return None
    nlp = nlp or nlp_es()
    formatos, fallos, con_fuga, totales, buscados = Counter(), Counter(), Counter(), Counter(), Counter()
    anonimizados = sin_fugas = vacios = literales_a1 = 0
    for nombre in nombres:
        ruta = carpeta / nombre
        if Path(nombre).name != nombre or not ruta.is_file():
            fallos["no_encontrado"] += 1
            continue
        datos = ruta.read_bytes()
        try:
            texto = texto_de_archivo(datos)
        except TipoNoAdmitido:
            fallos[f"tipo_no_admitido_{_formato(datos)}"] += 1
            continue
        except CVIlegible as exc:
            causa = next((c for k, c in _CAUSAS.items() if k in str(exc)), "ilegible")
            fallos[f"{causa}_{_formato(datos)}"] += 1
            continue
        formatos[_formato(datos)] += 1
        try:
            anon = anonymize({"raw_cv": texto, "session_id": "piloto-local"}, llm=_sin_llm,
                             model="local", use_ner=True, local=True)
        except Exception:  # noqa: BLE001 — la causa puede citar el CV: solo se cuenta
            fallos["a1_error"] += 1
            continue
        anonimizados += 1
        vacios += anon.record.perfil_vacio
        literales_a1 += bool(anon.record.fugas_literales)
        fugas = medir_fugas(texto, anon.profile, boveda=anon.vault, nlp=nlp, buscados=buscados)
        for tipo, n in fugas.items():
            con_fuga[tipo] += n > 0
            totales[tipo] += n
        sin_fugas += not any(fugas[t] for t in TIPOS_DIRECTOS)
    agregados = {
        "prueba": "Piloto preliminar con CV reales: ingesta y fugas del A1 local en el perfil neutro",
        "fecha": datetime.now(UTC).isoformat(),
        "codigo": _commit(),
        "modo": {"a1_local": True, "llm": False, "servicios_externos": False, "use_ner": True,
                 "desesgador": VERSION},
        "n_autorizados": len(nombres),
        "n_ingeridos": sum(formatos.values()),
        "ingeridos_por_formato": dict(sorted(formatos.items())),
        "n_fallos": sum(fallos.values()),
        "fallos": dict(sorted(fallos.items())),
        "n_anonimizados": anonimizados,
        "perfiles_vacios": vacios,
        "cv_con_fuga_literal_segun_a1": literales_a1,
        "fugas": {t: {"cv_con_fuga": con_fuga[t], "total": totales[t]} for t in TIPOS},
        "detectado_en_originales": {k: buscados[k] for k in
                                    ("cv_con_nombre", "tokens_nombre", "cv_con_institucion", "instituciones")},
        "tipos_en_tasa": TIPOS_DIRECTOS,
        "cv_sin_fugas": sin_fugas,
        "tasa_cv_sin_fugas": round(sin_fugas / anonimizados, 4) if anonimizados else None,
    }
    if salida is not None:
        salida.parent.mkdir(parents=True, exist_ok=True)
        salida.write_text(json.dumps(agregados, ensure_ascii=False, indent=2) + "\n",
                          encoding="utf-8", newline="\n")
    return agregados


def main() -> None:
    agregados = procesar(CARPETA, salida=SALIDA)
    if agregados is None:
        print(f"No existe {CARPETA / 'autorizados.txt'}: no se procesa ningún CV.")
        return
    print(json.dumps(agregados, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
