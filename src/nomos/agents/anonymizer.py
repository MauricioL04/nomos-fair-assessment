"""A1 · Anonimizador. Fase 2.

Entrada: CV crudo. Salida: perfil neutro (esquema cerrado) + lo borrado para la bóveda + el
registro auditable. Todo el trabajo lo hace el Desesgador (`debias.pipeline.desesgar`, pasos
1–4 y 6): detección local, etiquetas, género gramatical y reescritura LLM del texto ya limpio
a `PerfilNeutro`. El LLM que reescribe recibe solo ese texto, nunca el CV crudo (*Bias in the
Tails*, sección 2.7).

La verificación del paso 5 (J1 con Jev, gemelos, conservación) se mide sobre un conjunto de
perfiles, no por sesión: está en `debias.verify`.

Modo de datos reales (`local=True`): el paso 4 es `debias.determinista`, sin LLM; ni el CV crudo
ni el redactado salen de la máquina. `secreto` firma los hashes del registro con HMAC.
"""

from __future__ import annotations

from dataclasses import dataclass

from nomos.agents.common import ChatLLM
from nomos.debias.determinista import llm_determinista
from nomos.debias.pipeline import RegistroDesesgador, desesgar
from nomos.debias.rewrite import PerfilNeutro, llm_desde_cliente
from nomos.orchestrator.state import Demographics


@dataclass
class Anonymized:
    profile: PerfilNeutro
    from_cv: Demographics  # lo que el CV revela y el análisis de sesgo necesita (la universidad)
    vault: list[tuple[str, str]]  # (etiqueta, original): solo para la bóveda
    record: RegistroDesesgador  # sin datos en claro: va al registro auditable


def anonymize(
    view: dict, *, llm: ChatLLM, model: str, use_ner: bool = True, local: bool = False,
    secreto: bytes | None = None,
) -> Anonymized:
    """Desesga el CV de la vista y separa lo que va a cada destino.

    Género y origen del apellido no se infieren: los declara la persona en el consentimiento y
    los agrega el orquestador a la bóveda.
    """
    result = desesgar(
        view["raw_cv"],
        llm_determinista if local else llm_desde_cliente(llm, model, session_id=view["session_id"]),
        modelo=model,
        use_ner=use_ner,
        clave_hash=secreto,
    )
    universities = [original for label, original in result.boveda if label == "[UNIVERSIDAD]"]
    return Anonymized(
        profile=result.perfil,
        from_cv=Demographics(university=universities[0] if universities else None),
        vault=result.boveda,
        record=result.registro,
    )
