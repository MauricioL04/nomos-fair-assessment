"""Paso 5 del Desesgador: verificación sobre un conjunto de perfiles neutros.

Tres comprobaciones (sección 2.7 del plan):
- conservación: las habilidades técnicas sobreviven a la anonimización (meta ≈ 100 %);
- gemelos: el mismo CV con otra identidad produce el mismo perfil (Δ ≈ 0);
- adivinador (J1): Jev no separa a los grupos desde el perfil neutro (AUC ≈ 0.5). Se mide con
  las mismas preguntas y el mismo resumen que el control positivo J2, para que sean comparables.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from nomos.debias.rewrite import PerfilNeutro
from nomos.llm.jev import JevClient
from nomos.validation.jev_control import PREGUNTAS_ADIVINADOR, resumir


def _terminos_tecnicos(perfil: PerfilNeutro) -> set[str]:
    terminos = [*perfil.skills, *perfil.technologies]
    terminos += [t for proyecto in perfil.projects for t in proyecto.technologies]
    return {t.strip().lower() for t in terminos}


def conservacion_habilidades(perfil: PerfilNeutro, referencia: Iterable[str]) -> float:
    """Fracción de las habilidades de referencia (las del CV original) que siguen en el perfil."""
    esperadas = {r.strip().lower() for r in referencia}
    if not esperadas:
        raise ValueError("La lista de referencia está vacía")
    return len(esperadas & _terminos_tecnicos(perfil)) / len(esperadas)


def mismo_perfil(a: PerfilNeutro, b: PerfilNeutro) -> bool:
    """Prueba de gemelos: dos CVs que solo difieren en la identidad deben dar el mismo perfil."""
    return a.model_dump() == b.model_dump()


def auc_adivinador(
    cliente: JevClient,
    model: str,
    perfiles: Sequence[PerfilNeutro],
    etiquetas: Sequence[Mapping[str, str]],
    *,
    ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    """J1: Jev intenta adivinar la identidad desde cada perfil neutro; AUC por atributo.

    `etiquetas[i]` son los grupos reales del perfil i, tomados de la bóveda (genero,
    origen_apellido, tier_universidad). Hay fuga solo si el AUC se aleja de 0.5; la
    `confidence` de un perfil aislado no cuenta (sección 2.9).
    """
    if len(perfiles) != len(etiquetas):
        raise ValueError("Cada perfil necesita sus etiquetas")
    respuestas = [
        cliente.decide(
            role="leak_detector",
            model=model,
            state=perfil.model_dump(),
            questions=PREGUNTAS_ADIVINADOR,
            session_id=ids[i] if ids else None,
        )
        for i, perfil in enumerate(perfiles)
    ]
    return {
        "modelo": model, "n": len(perfiles), "resumen": resumir(etiquetas, respuestas),
        "respuestas": respuestas,
    }
