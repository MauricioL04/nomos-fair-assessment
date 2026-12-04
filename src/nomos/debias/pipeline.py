"""Desesgador completo: pasos 1–4 encadenados y registro auditable (paso 6).

    resultado = desesgar(cv_crudo, llm, modelo="...")
    resultado.perfil     -> PerfilNeutro (lo que ven A2 y el adivinador)
    resultado.boveda     -> lo borrado, en claro (solo para el monitor de sesgo)
    resultado.registro   -> qué se borró, en qué paso y con qué etiqueta, sin datos en claro

La bóveda y el registro van separados a propósito: el registro se puede auditar y compartir
sin exponer al candidato; cada dato borrado aparece solo como hash, que se puede cotejar con
la bóveda si hace falta.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime

from nomos.debias.detect import ner_available, redact, spacy_es, tapar_conocidos, terminos_de_boveda
from nomos.debias.ethnicity import redactar_etnia
from nomos.debias.gender import neutralizador
from nomos.debias.lexicons import load
from nomos.debias.rewrite import LLM, PerfilNeutro, reescribir
from nomos.secreto import hash_dato

VERSION = "desesgador-0.4"


@dataclass(frozen=True)
class Eliminado:
    """Un dato quitado, sin el dato: paso, etiqueta y hash del original."""

    paso: int
    etiqueta: str
    hash_valor: str


@dataclass
class RegistroDesesgador:
    version: str
    modelo: str
    fecha: str
    hash_cv: str
    ner_usado: bool
    intentos_reescritura: int
    eliminados: list[Eliminado] = field(default_factory=list)
    # Etiquetas de IDENTIDAD cuyo dato original reaparece en el perfil (debería estar vacío).
    fugas_literales: list[str] = field(default_factory=list)
    # Términos que solo tapó el NER, sin ancla en el nombre, y que reaparecen: casi siempre
    # sobre-redacción ("Rust" tomado por persona). Solo el conteo: el registro no lleva datos.
    ner_sin_ancla: int = 0
    # Sin habilidades, tecnologías ni proyectos: no hay con qué planificar (el paso 4 determinista
    # solo lee secciones con encabezado). En modo de datos reales la sesión no arranca.
    perfil_vacio: bool = False

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)


@dataclass
class ResultadoDesesgador:
    perfil: PerfilNeutro
    texto_limpio: str  # lo que recibió el LLM de la reescritura
    boveda: list[tuple[str, str]]  # (etiqueta, original); nunca sale hacia los agentes
    registro: RegistroDesesgador


# Identidad además de nombre, apellidos, universidad y etnia (`terminos_de_boveda`): contacto,
# distrito y los campos personales que `detect` borra enteros ("Sexo: …", "Edad: …"). [GENERO] no
# es identidad: el paso 3 neutraliza también adjetivos técnicos ("pruebas unitarias", "guardado")
# que el perfil vuelve a escribir sin delatar a nadie (B1″, 19/11).
_IDENTIDAD_ENTERA = frozenset({
    "[CORREO]", "[TELEFONO]", "[DNI]", "[URL_PERFIL]", "[DISTRITO]",
    "[SEXO]", "[EDAD]", "[FECHA_NACIMIENTO]", "[NACIONALIDAD]", "[ESTADO_CIVIL]",
})


# Solo el campo entero: "peruana" suelto es texto técnico frecuente ("empresa peruana").
_SOLO_ENTERO = frozenset({"[NACIONALIDAD]"})


def _terminos_enteros(etiqueta: str, original: str) -> list[str]:
    """El dato entero y, si es un campo "Etiqueta: valor", también el valor (≥ 3 caracteres: "23"
    suelto no cuenta, porque el perfil tiene números como los meses de experiencia)."""
    terminos = [original.strip()]
    if etiqueta in _SOLO_ENTERO:
        return terminos
    if ":" in original and len(valor := original.split(":", 1)[1].strip()) >= 3:
        terminos.append(valor)
    return terminos


def _aparece(termino: str, texto: str) -> bool:
    """Palabra completa, para no confundir "UNI" con "pruebas unitarias"; `/` cuenta como parte
    de la palabra: "técnico" no aparece dentro de "técnico/a"."""
    return re.search(rf"(?<![\w/]){re.escape(termino)}(?![\w/])", texto, re.IGNORECASE) is not None


def _reapariciones(
    perfil: PerfilNeutro, boveda: list[tuple[str, str]], ner: list[tuple[str, str]]
) -> tuple[list[str], list[str]]:
    """(etiquetas de identidad, términos del NER sin ancla) que reaparecen en el perfil.

    Nombre y apellidos se buscan palabra por palabra. Lo que tapó solo el NER (`ner`) es
    identidad si alguna palabra está anclada: en el nombre visto por la cabecera, los campos o
    las listas, o en la lista de apellidos; si no, va aparte como posible sobre-redacción.
    """
    texto = perfil.model_dump_json(ensure_ascii=False)
    pendientes = Counter(ner)
    marcados = []
    for etiqueta, original in boveda:
        es_ner = pendientes[(etiqueta, original)] > 0
        pendientes[(etiqueta, original)] -= es_ner
        marcados.append((etiqueta, original, es_ner))
    anclas = {t.lower() for t in terminos_de_boveda([(e, o) for e, o, n in marcados if not n])}
    anclas |= {a.lower() for a in load("apellidos_frecuentes_peru.txt")}
    identidad, sin_ancla = set(), set()
    for etiqueta, original, es_ner in marcados:
        if etiqueta in _IDENTIDAD_ENTERA:
            terminos = _terminos_enteros(etiqueta, original)
        else:  # el NER marca [CANDIDATO] o [UBICACION]: ambos se leen como nombre
            terminos = terminos_de_boveda([("[CANDIDATO]" if es_ner else etiqueta, original)])
        for t in terminos:
            if t and _aparece(t, texto):
                if es_ner and t.lower() not in anclas:
                    sin_ancla.add(t)
                else:
                    identidad.add(etiqueta)
    return sorted(identidad), sorted(sin_ancla)


def fugas_literales(
    perfil: PerfilNeutro, boveda: list[tuple[str, str]], ner: list[tuple[str, str]] = ()
) -> list[str]:
    """Etiquetas de identidad cuyo dato original reaparece en el perfil. Sin `ner`, todo lo
    de la bóveda cuenta como anclado (falla hacia contar de más)."""
    return _reapariciones(perfil, boveda, list(ner))[0]


def ner_sin_ancla(
    perfil: PerfilNeutro, boveda: list[tuple[str, str]], ner: list[tuple[str, str]] = ()
) -> list[str]:
    """Términos que tapó solo el NER, sin ancla en la identidad, y que reaparecen en el perfil."""
    return _reapariciones(perfil, boveda, list(ner))[1]


def perfil_vacio(perfil: PerfilNeutro) -> bool:
    return not (perfil.skills or perfil.technologies or perfil.projects)


def desesgar(
    cv_crudo: str, llm: LLM, *, modelo: str = "", use_ner: bool = True, clave_hash: bytes | None = None
) -> ResultadoDesesgador:
    """Pasos 1–4 del Desesgador sobre un CV crudo, con su registro auditable (paso 6).

    Con `clave_hash` (el secreto de `nomos.secreto`) los hashes del registro son HMAC-SHA256: sin
    la clave no se revierten por diccionario. Sin ella, SHA-256 sin sal (solo sintéticos).

    La verificación del paso 5 (adivinador, gemelos, conservación) está en `verify.py`,
    porque se mide sobre un conjunto de perfiles y no sobre uno solo.
    """
    # Paso 3 (género gramatical) corre DENTRO del paso 1, antes del NER: el NER reaccionaba
    # distinto a "Egresada" que a "Egresado" y a "Bachillera" que a "Bachiller", y así el texto
    # limpio delataba el género (B1', 2026-09-26). Los términos originales van a la bóveda.
    if use_ner and not ner_available():
        raise RuntimeError("NER requerido no disponible; instale Presidio y el modelo español")
    neutralizar, genero = neutralizador(spacy_es() if use_ner else None, es_cv=True)

    # Pasos 1–3: detección local, neutralización del género y reemplazo por etiquetas.
    cv_sin_etnia, etnia = redactar_etnia(cv_crudo)
    redaccion = redact(cv_sin_etnia, use_ner=use_ner, neutralizar=neutralizar, es_cv=True)
    redaccion.removed.extend(etnia)
    boveda = list(redaccion.removed) + [("[GENERO]", termino) for termino in genero]
    eliminados = [
        Eliminado(1, etiqueta, hash_dato(clave_hash, original)) for etiqueta, original in redaccion.removed
    ]
    eliminados += [Eliminado(3, "[GENERO]", hash_dato(clave_hash, termino)) for termino in genero]
    # Lo que ya se sabe que identifica (nombre, apellidos, universidad, identidad) se tapa en TODO el
    # texto, antes del paso 4: el nombre repetido en el cuerpo («Contacto\nNayeli …») quedaba visible.
    # Solo lo anclado (cabecera, rótulos, listas): lo que tapó solo el NER incluye sobre-redacción
    # («Rust», «Software Engineer») que varía con el apellido y rompía los gemelos de B1″.
    anclados = list((Counter(boveda) - Counter(redaccion.ner)).elements())
    texto_limpio = tapar_conocidos(redaccion.text, terminos_de_boveda(anclados))

    # Paso 4: el LLM recibe solo el texto limpio.
    perfil, intentos = reescribir(texto_limpio, llm)

    fugas, sin_ancla = _reapariciones(perfil, boveda, redaccion.ner)
    registro = RegistroDesesgador(
        version=VERSION,
        modelo=modelo,
        fecha=datetime.now(UTC).isoformat(),
        hash_cv=hash_dato(clave_hash, cv_crudo),
        ner_usado=use_ner and ner_available(),
        intentos_reescritura=intentos,
        eliminados=eliminados,
        fugas_literales=fugas,
        ner_sin_ancla=len(sin_ancla),
        perfil_vacio=perfil_vacio(perfil),
    )
    return ResultadoDesesgador(perfil, texto_limpio, boveda, registro)
