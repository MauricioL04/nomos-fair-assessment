"""Redacción de identidad no nominal solo en el CV: no cambia sanitize ni los léxicos de J1.

Etnia (`identidad_etnica.txt`) y organizaciones o espacios que delatan el género
(`identidad_genero.txt`, F3-ANO-14). Lo de género queda como [CANDIDATO] en el texto: una
etiqueta propia diría «aquí había algo de mujeres»; la bóveda conserva [IDENTIDAD_GENERO].
"""

import re
import unicodedata

from nomos.debias.detect import coincidencias_sin_tildes
from nomos.debias.lexicons import _strip_accents, load

_LEXICONES = (  # (lista, etiqueta en la bóveda, etiqueta en el texto)
    ("identidad_etnica.txt", "[IDENTIDAD_ETNICA]", "[IDENTIDAD_ETNICA]"),
    ("identidad_genero.txt", "[IDENTIDAD_GENERO]", "[CANDIDATO]"),
)


def redactar_etnia(texto: str) -> tuple[str, list[tuple[str, str]]]:
    texto = unicodedata.normalize("NFC", texto)
    removed = []
    for lista, etiqueta, en_texto in _LEXICONES:
        for term in sorted(load(lista), key=len, reverse=True):
            pattern = re.compile(rf"(?<!\w){re.escape(_strip_accents(term))}(?!\w)", re.IGNORECASE)
            for inicio, fin in reversed(coincidencias_sin_tildes(texto, pattern)):
                removed.append((etiqueta, texto[inicio:fin]))
                texto = texto[:inicio] + en_texto + texto[fin:]
    return texto, removed
