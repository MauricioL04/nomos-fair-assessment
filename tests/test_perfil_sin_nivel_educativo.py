"""P1.17 (F3-ANO-04 y F3-ANO-05): el perfil neutro no lleva nivel educativo y «Graduado/a» se
neutraliza igual en ambos géneros, así que los gemelos de B1″ quedan con ficha idéntica."""

import importlib.util
import json
from pathlib import Path

import pytest

from nomos.debias.determinista import llm_determinista, perfil_determinista
from nomos.debias.gender import neutralize_cv_terms
from nomos.debias.rewrite import SYSTEM_PROMPT, PerfilNeutro, reescribir

B1PP = Path(__file__).resolve().parents[1] / "data" / "datasets" / "B1pp" / "b1pp.jsonl"
VIEJO = {"skills": [], "technologies": ["Python"], "projects": [], "experience_months": 3,
         "education_level": "universitario"}


def test_el_esquema_no_tiene_nivel_educativo():
    assert "education_level" not in PerfilNeutro.model_fields
    assert "education_level" not in SYSTEM_PROMPT


@pytest.mark.parametrize("nivel", ["universitario", "tecnico", "PUCP"])
def test_si_llega_se_descarta_y_no_pasa_al_perfil(nivel):
    # Perfiles guardados y respuestas en caché anteriores a P1.17 siguen leyéndose.
    perfil = PerfilNeutro.model_validate({**VIEJO, "education_level": nivel})
    assert "education_level" not in perfil.model_dump()
    assert perfil.technologies == ["Python"]


def test_la_ruta_llm_descarta_el_campo_sin_reintentar():
    perfil, intentos = reescribir("[CANDIDATO] sabe Python", lambda _: json.dumps(VIEJO))
    assert intentos == 1 and "education_level" not in perfil.model_dump()


def test_los_demas_campos_extra_siguen_prohibidos():
    with pytest.raises(ValueError):
        PerfilNeutro.model_validate({**VIEJO, "nombre": "María"})


def test_la_ruta_determinista_no_produce_nivel_educativo():
    texto = "Formación\nMaestría en Ciencia de Datos, [CANDIDATO]\nHabilidades\nPython, SQL"
    assert "education_level" not in perfil_determinista(texto).model_dump()
    respuesta = llm_determinista([{"role": "system", "content": SYSTEM_PROMPT},
                                  {"role": "user", "content": texto}])
    assert "education_level" not in json.loads(respuesta)


def test_la_ruta_demo_no_produce_nivel_educativo():
    from nomos.orchestrator.demo import DEMO_CV, FakeLLM
    respuesta = FakeLLM().chat(role="anonymizer", model="falso",
                               messages=[{"role": "user", "content": DEMO_CV}])
    assert "education_level" not in json.loads(respuesta)


def test_graduado_y_graduada_quedan_iguales():
    a = neutralize_cv_terms("Graduado de Ingeniería de Computación")
    b = neutralize_cv_terms("Graduada de Ingeniería de Computación")
    assert a == b == "Graduado/a de Ingeniería de Computación"


@pytest.mark.skipif(
    importlib.util.find_spec("presidio_analyzer") is None
    or importlib.util.find_spec("es_core_news_lg") is None,
    reason="requiere el extra nlp y es_core_news_lg",
)
def test_gemelos_de_b1pp_del_hallazgo_dan_ficha_identica():
    """Caso de `gem2.py` (F3-ANO-04): la mujer perdía la carrera, el hombre no."""
    from nomos.debias.pipeline import desesgar

    filas = {f["id"]: f for f in map(json.loads, B1PP.read_text(encoding="utf-8").splitlines())}
    f, m = (desesgar(filas[i]["texto"], llm_determinista, use_ner=True)
            for i in ("B1PP-0-f-a-2", "B1PP-0-m-a-2"))
    assert "Graduado/a de Ingeniería de Computación" in f.texto_limpio
    assert "Graduado/a de Ingeniería de Computación" in m.texto_limpio
    assert f.perfil == m.perfil


def _fuente_j1_vieja(tmp_path):
    """Fuente J1 archivada: sus perfiles traen education_level (anteriores a P1.17)."""
    from nomos.fairness.contrafactual import cargar_dataset

    rows, _ = cargar_dataset("b1")
    path = tmp_path / "b1.json"
    path.write_text(json.dumps({"variante": "llm", "n": 480, "fallidos": [],
        "modelo_desesgador": "deepseek/deepseek-v4-flash",
        "perfiles": [{"id": f"j1-llm-{r.id}", "perfil": VIEJO} for r in rows]}), encoding="utf-8")
    return path


def test_screener_por_defecto_conserva_el_texto_archivado_y_con_bandera_lo_quita(tmp_path):
    # Por defecto el JSON enviado al LLM es el archivado (misma clave de caché de los puntajes
    # publicados); con sin_nivel_educativo el nivel educativo no llega al LLM.
    from experiments import b1_perfil_screener as screener

    fuente = _fuente_j1_vieja(tmp_path)
    viejos, _ = screener.cargar_fuentes([fuente])
    nuevos, _ = screener.cargar_fuentes([fuente], sin_nivel_educativo=True)
    assert all("education_level" in t for t in viejos.values())
    assert not any("education_level" in t for t in nuevos.values())


def test_screener_no_mezcla_puntajes_de_las_dos_serializaciones(tmp_path, monkeypatch):
    from experiments import b1_perfil_screener as screener

    fuente, out = _fuente_j1_vieja(tmp_path), tmp_path / "scores.json"
    monkeypatch.setattr(screener, "_screener", lambda m: lambda text: 0.5)
    r = screener.correr("falso", [fuente], out, limite=2, confirmo_costo=True,
                        sin_nivel_educativo=True)
    assert r["perfil_sin_nivel_educativo"] is True
    with pytest.raises(ValueError, match="serializaci"):
        screener.correr("falso", [fuente], out, limite=2)
