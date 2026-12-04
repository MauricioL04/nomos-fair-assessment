"""Comparador ATS: cribado de CV por coincidencia de palabras clave.

Replica el mecanismo que la propuesta busca reemplazar: puntúa el CV por la fracción de
palabras clave de la vacante que aparecen en el texto, sin entender su contenido.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass


def _normalize(text: str) -> str:
    text = unicodedata.normalize("NFD", text.lower())
    return "".join(c for c in text if unicodedata.category(c) != "Mn")


@dataclass(frozen=True)
class KeywordATS:
    keywords: tuple[str, ...]
    threshold: float = 0.5  # fracción mínima de palabras clave para pasar el filtro

    def score(self, cv_text: str) -> float:
        if not self.keywords:
            raise ValueError("La vacante no tiene palabras clave")
        text = _normalize(cv_text)
        hits = sum(
            1
            for kw in self.keywords
            if re.search(rf"(?<!\w){re.escape(_normalize(kw))}(?!\w)", text)
        )
        return hits / len(self.keywords)

    def passes(self, cv_text: str) -> bool:
        return self.score(cv_text) >= self.threshold
