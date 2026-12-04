"""A2 · Planificador. Fase 2.

Entrada: perfil neutro + vacante (+ grafo y banco de ejercicios). Salida: plan de evaluación.
Decide qué ejercicio y qué conceptos sondear; nunca produce un puntaje.

Determinista y sin LLM (spec del planificador, sección 5): el nivel sale de los meses de
experiencia, el calce de los términos del ejercicio con la vacante y el perfil, y el empate se
rompe con sha256 de lo que A2 usó para decidir. El porqué queda en `plan.seleccion`.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from pathlib import Path

from nomos.agents.common import concepts_for_exercise
from nomos.config import EXERCISES_DIR
from nomos.debias.rewrite import PerfilNeutro
from nomos.exercises.banco import (
    NIVELES,
    FichaEjercicio,
    Nivel,
    cargar_banco,
    elegibles,
    version_banco,
)
from nomos.graph.loader import GRAPH_DIR
from nomos.orchestrator.state import (
    CandidatoEjercicio,
    EvaluationPlan,
    SeleccionEjercicio,
    Vacancy,
)

DEFAULT_EXERCISE = "EJ-001"
MAX_CLAIMS = 3  # provisional
SEMILLA = 20261020  # preregistrable
UMBRALES_MESES = (6, 24)  # provisional (D2): < 6 bajo, 6–23 medio, >= 24 alto
PESO_VACANTE = 2.0  # provisional (D3)
PESO_PERFIL = 1.0


def normalizar(texto: str) -> str:
    """Minúsculas, sin tildes y con los espacios colapsados."""
    sin_tildes = "".join(
        c for c in unicodedata.normalize("NFKD", texto) if not unicodedata.combining(c)
    )
    return " ".join(sin_tildes.lower().split())


def calza(termino: str, texto_normalizado: str) -> bool:
    """El término aparece al inicio de una palabra: "api" calza con "APIs", no con "capital"."""
    return re.search(r"\b" + re.escape(normalizar(termino)), texto_normalizado) is not None


def nivel_objetivo(perfil: PerfilNeutro) -> Nivel:
    medio, alto = UMBRALES_MESES
    meses = perfil.experience_months
    return NIVELES[0 if meses < medio else 1 if meses < alto else 2]


def _texto_perfil(perfil: PerfilNeutro) -> str:
    partes = [*perfil.skills, *perfil.technologies]
    for p in perfil.projects:
        partes += [*p.technologies, p.summary]
    return normalizar(" ".join(partes))


def _texto_vacante(vacante: Vacancy | None) -> str:
    if vacante is None:
        return ""
    return normalizar(" ".join([vacante.title, vacante.description, *vacante.esco_skills]))


def _sha256(texto: str) -> str:
    return hashlib.sha256(texto.encode()).hexdigest()


def _nivel_disponible(objetivo: Nivel, niveles: set[str]) -> Nivel | None:
    """El nivel objetivo si hay ejercicios; si no, el más cercano y, a igual distancia, el más bajo."""
    if not niveles:
        return None
    i = NIVELES.index(objetivo)
    return min(niveles, key=lambda n: (abs(NIVELES.index(n) - i), NIVELES.index(n)))


def plan(
    view: dict,
    *,
    graph_dir: Path = GRAPH_DIR,
    exercises_dir: Path = EXERCISES_DIR,
    solo_validados: bool = True,
    semilla: int = SEMILLA,
    respaldo_banco_vacio: bool = True,
) -> EvaluationPlan:
    """Elige el ejercicio del banco. `solo_validados=False` es solo para métricas de ensayo.

    Con el banco vacío cae en `DEFAULT_EXERCISE` y lo marca (`motivo="banco_vacio"`);
    `respaldo_banco_vacio=False` lo vuelve un error (D5: antes del piloto con personas).
    Los conceptos a sondear salen del ejercicio elegido; el perfil influye en su selección.
    """
    if not view.get("profile"):
        raise ValueError("A2 necesita el perfil neutro")
    perfil = PerfilNeutro.model_validate(view["profile"])
    vacante = Vacancy.model_validate(view["vacancy"]) if view.get("vacancy") else None

    if solo_validados:
        banco = elegibles(exercises_dir)
    else:
        banco = {
            id_: f for id_, f in cargar_banco(exercises_dir).items()
            if f.estado not in ("rechazado", "retirado")
        }

    objetivo = nivel_objetivo(perfil)
    texto_perfil, texto_vacante = _texto_perfil(perfil), _texto_vacante(vacante)
    terminos_perfil = sorted(
        {t for f in banco.values() for t in f.terminos if calza(t, texto_perfil)}
    )
    # Todo lo que A2 usó para decidir; lo que no está aquí no puede cambiar la elección.
    clave = _sha256(json.dumps(
        {
            "nivel_objetivo": objetivo, "terminos_perfil": terminos_perfil,
            "vacante_id": vacante.id if vacante else None, "semilla": semilla,
        },
        sort_keys=True, separators=(",", ":"),
    ))

    nivel = _nivel_disponible(objetivo, {f.nivel for f in banco.values()})
    if nivel is None:
        if not respaldo_banco_vacio:
            raise ValueError("A2 no tiene ejercicios elegibles en el banco")
        elegido, motivo, candidatos = DEFAULT_EXERCISE, "banco_vacio", []
    else:
        motivo = "nivel_exacto" if nivel == objetivo else "nivel_vecino"
        pares = sorted(
            (_candidato(f, texto_vacante, texto_perfil, clave) for f in banco.values() if f.nivel == nivel),
            key=lambda par: (-par[0].puntaje, par[1]),
        )
        candidatos = [c for c, _ in pares]
        elegido = candidatos[0].exercise_id

    return EvaluationPlan(
        exercise_id=elegido,
        concepts_to_probe=concepts_for_exercise(elegido, graph_dir),
        cv_claims_to_verify=perfil.skills[:MAX_CLAIMS],
        seleccion=SeleccionEjercicio(
            nivel_objetivo=objetivo, motivo=motivo, semilla=semilla, clave=clave,
            version_banco=version_banco(banco), solo_validados=solo_validados,
            terminos_perfil=terminos_perfil, candidatos=candidatos,
        ),
    )


def _candidato(
    ficha: FichaEjercicio, texto_vacante: str, texto_perfil: str, clave: str
) -> tuple[CandidatoEjercicio, str]:
    n = len(ficha.terminos)
    calce_vacante = sum(calza(t, texto_vacante) for t in ficha.terminos) / n
    calce_perfil = sum(calza(t, texto_perfil) for t in ficha.terminos) / n
    # hashlib y no hash(): hash() cambia entre procesos (PYTHONHASHSEED).
    desempate = _sha256(f"{clave}|{ficha.id}")
    candidato = CandidatoEjercicio(
        exercise_id=ficha.id, nivel=ficha.nivel,
        calce_vacante=round(calce_vacante, 6), calce_perfil=round(calce_perfil, 6),
        puntaje=round(PESO_VACANTE * calce_vacante + PESO_PERFIL * calce_perfil, 6),
        desempate=desempate[:12],
    )
    return candidato, desempate
