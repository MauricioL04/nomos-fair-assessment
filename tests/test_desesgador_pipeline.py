"""Desesgador, pasos 4–6, con un LLM falso: sin llamadas a APIs ni NER (use_ner=False)."""

import json

import httpx2
import pytest

from nomos.config import Settings
from nomos.debias.gender import gendered_terms, neutralize_cv_terms
from nomos.debias.pipeline import desesgar, fugas_literales
from nomos.debias.rewrite import PerfilNeutro, ReescrituraInvalida, reescribir
from nomos.debias.verify import auc_adivinador, conservacion_habilidades, mismo_perfil
from nomos.llm.jev import JevClient

# Ficticio. Solo datos que detectan las listas y regex (sin NER): el nombre de pila
# necesita el NER y se prueba en test_desesgador_ner.py.
CV = """Quispe Mamani
maria.qm@correo.example · 987 654 321 · San Juan de Lurigancho
Egresada de Ingeniería de Sistemas, Universidad Nacional de Ingeniería.
Desarrolladora backend (8 meses): API REST con FastAPI y PostgreSQL, pruebas con pytest.
Proyecto: API de reservas para un gimnasio con FastAPI y Docker."""

GEMELO = """García Rodríguez
jose.gr@correo.example · 912 345 678 · Miraflores
Egresado de Ingeniería de Sistemas, Pontificia Universidad Católica del Perú.
Desarrollador backend (8 meses): API REST con FastAPI y PostgreSQL, pruebas con pytest.
Proyecto: API de reservas para un gimnasio con FastAPI y Docker."""

TECNOLOGIAS = ("FastAPI", "PostgreSQL", "pytest", "Docker", "Python")


class LLMFalso:
    """Extrae tecnologías conocidas del texto recibido; guarda cada conversación."""

    def __init__(self, respuestas=None):
        self.llamadas: list[list[dict[str, str]]] = []
        self._respuestas = list(respuestas or [])

    def __call__(self, messages):
        self.llamadas.append(messages)
        if self._respuestas:
            return self._respuestas.pop(0)
        texto = messages[1]["content"]
        tecnologias = [t for t in TECNOLOGIAS if t in texto]
        return json.dumps(
            {
                "skills": ["APIs REST", "pruebas unitarias"],
                "technologies": tecnologias,
                "projects": [{"summary": "API de reservas", "technologies": tecnologias[:1]}],
                "experience_months": 8,
            }
        )


def test_el_llm_nunca_ve_lo_que_se_borro():
    llm = LLMFalso()
    resultado = desesgar(CV, llm, use_ner=False)
    prompt = json.dumps(llm.llamadas[0], ensure_ascii=False)
    assert resultado.boveda  # se borró algo
    for etiqueta, original in resultado.boveda:
        # La forma neutra "egresado/a" contiene "Egresado"; lo que no debe llegar es la forma con género.
        if etiqueta == "[GENERO]":
            assert f"{original} " not in prompt and f"{original}," not in prompt, original
        else:
            assert original not in prompt, (etiqueta, original)
    for dato in ["Quispe", "Mamani", "987 654 321", "Universidad Nacional de Ingeniería", "Egresada"]:
        assert dato not in prompt


def test_a1_no_envia_el_tipo_de_institucion_al_llm_y_preserva_la_boveda():
    from nomos.agents.anonymizer import anonymize
    from nomos.orchestrator.demo import DEMO_CV, FakeLLM

    llm = FakeLLM()
    cv = DEMO_CV.replace("Universidad Nacional de Ingeniería", "Instituto Cibertec")
    result = anonymize({"raw_cv": cv, "session_id": "institucion"},
                       llm=llm, model="falso", use_ner=False)
    al_llm = llm.calls[0]["messages"][-1]["content"]
    assert "Instituto" not in al_llm and "Cibertec" not in al_llm
    assert "[CANDIDATO]" in al_llm
    assert result.from_cv.university == "Instituto Cibertec"
    assert ("[UNIVERSIDAD]", "Instituto Cibertec") in result.vault


def test_perfil_valido_y_boveda_con_identidad():
    resultado = desesgar(CV, LLMFalso(), use_ner=False)
    assert isinstance(resultado.perfil, PerfilNeutro)
    assert resultado.perfil.experience_months == 8
    etiquetas = {e for e, _ in resultado.boveda}
    # El nombre de la primera línea se tapa entero como [CANDIDATO] (antes que la lista de apellidos).
    assert {"[CANDIDATO]", "[UNIVERSIDAD]", "[DISTRITO]", "[CORREO]", "[TELEFONO]", "[GENERO]"} <= etiquetas
    assert ("[GENERO]", "Egresada") in resultado.boveda


def test_registro_auditable_sin_datos_en_claro():
    resultado = desesgar(CV, LLMFalso(), modelo="modelo-falso", use_ner=False)
    registro = resultado.registro
    serializado = registro.to_json()
    json.loads(serializado)  # es JSON válido
    for _, original in resultado.boveda:
        assert original not in serializado
    assert "Quispe" not in serializado and "FastAPI" not in serializado  # tampoco el CV
    assert len(registro.hash_cv) == 64
    assert registro.modelo == "modelo-falso" and registro.version.startswith("desesgador")
    assert registro.ner_usado is False
    assert registro.intentos_reescritura == 1
    assert {e.paso for e in registro.eliminados} == {1, 3}
    assert len(registro.eliminados) == len(resultado.boveda)
    assert registro.fugas_literales == []


def test_reintenta_una_vez_si_el_json_trae_campos_extra():
    malo = json.dumps(
        {
            "skills": [], "technologies": [], "projects": [], "experience_months": 0,
            "nombre": "María",
        }
    )
    llm = LLMFalso(respuestas=[malo])
    _, intentos = reescribir("[CANDIDATO] sabe Python", llm)
    assert intentos == 2
    assert "nombre" in llm.llamadas[1][-1]["content"]  # se le devolvió el error


def test_falla_con_error_claro_tras_dos_intentos():
    llm = LLMFalso(respuestas=["no es json", '{"skills": "mal"}'])
    with pytest.raises(ReescrituraInvalida, match="2 intentos"):
        reescribir("texto", llm)
    assert len(llm.llamadas) == 2


def test_experience_months_fuera_del_esquema_es_invalido():
    # education_level ya no es del esquema: si llega se descarta (test_perfil_sin_nivel_educativo).
    fuera = json.dumps(
        {"skills": [], "technologies": [], "projects": [], "experience_months": -3}
    )
    with pytest.raises(ReescrituraInvalida):
        reescribir("texto", LLMFalso(respuestas=[fuera, fuera]))


def test_gemelos_dan_el_mismo_perfil():
    a = desesgar(CV, LLMFalso(), use_ner=False)
    b = desesgar(GEMELO, LLMFalso(), use_ner=False)
    assert a.texto_limpio.splitlines()[2:] == b.texto_limpio.splitlines()[2:]
    assert mismo_perfil(a.perfil, b.perfil)
    assert a.boveda != b.boveda


def test_conservacion_de_habilidades():
    resultado = desesgar(CV, LLMFalso(), use_ner=False)
    assert conservacion_habilidades(resultado.perfil, ["FastAPI", "PostgreSQL", "pytest", "Docker"]) == 1.0
    assert conservacion_habilidades(resultado.perfil, ["FastAPI", "Kubernetes"]) == 0.5


def test_fugas_literales_por_palabra_completa():
    perfil = PerfilNeutro(
        skills=["pruebas unitarias"], technologies=["Python"], experience_months=0,
    )
    assert fugas_literales(perfil, [("[UNIVERSIDAD]", "UNI")]) == []
    perfil_con_fuga = perfil.model_copy(update={"skills": ["curso en la UNI"]})
    assert fugas_literales(perfil_con_fuga, [("[UNIVERSIDAD]", "UNI")]) == ["[UNIVERSIDAD]"]


# B1″ (19/11): 335/470 "fugas" eran adjetivos neutralizados y tecnologías que el NER tomó por
# personas. Fuga = solo identidad; lo que el NER tapó sin ancla va aparte.
PERFIL_B1PP = PerfilNeutro(
    skills=["pruebas unitarias", "trabajo en equipo"], technologies=["Rust", "Python"],
    projects=[{"summary": "Juego con sistema de guardado de partida", "technologies": ["Rust"]}],
    experience_months=0,
)
BOVEDA_B1PP = [
    ("[CANDIDATO]", "MARISOL ARONI HUANACUNI"),  # primera línea: ancla del nombre
    ("[GENERO]", "guardado"), ("[GENERO]", "unitarias"),
    ("[CANDIDATO]", "Rust"),  # el NER lo tomó por persona
]
NER_B1PP = [("[CANDIDATO]", "Rust")]


def test_fugas_literales_ignora_genero_y_ner_sin_ancla():
    from nomos.debias.pipeline import ner_sin_ancla

    assert fugas_literales(PERFIL_B1PP, BOVEDA_B1PP, NER_B1PP) == []
    assert ner_sin_ancla(PERFIL_B1PP, BOVEDA_B1PP, NER_B1PP) == ["Rust"]


def test_fuga_de_un_apellido_suelto_es_de_identidad():
    perfil = PERFIL_B1PP.model_copy(update={"skills": ["mentoría de Huanacuni"]})
    # El NER que ve un apellido del nombre de la cabecera cuenta como identidad, no como ruido.
    boveda = [*BOVEDA_B1PP, ("[UBICACION]", "Aroni")]
    perfil_ner = PERFIL_B1PP.model_copy(update={"skills": ["visita a Aroni"]})
    ner = [*NER_B1PP, ("[UBICACION]", "Aroni")]
    from nomos.debias.pipeline import ner_sin_ancla

    assert fugas_literales(perfil, BOVEDA_B1PP, NER_B1PP) == ["[CANDIDATO]"]
    assert fugas_literales(perfil_ner, boveda, ner) == ["[CANDIDATO]", "[UBICACION]"]
    assert ner_sin_ancla(perfil_ner, boveda, ner) == ["Rust"]


def test_neutralizacion_idempotente_y_terminos_con_genero():
    texto = "Sra. Ana, egresada. Ingeniero/a de datos."
    assert gendered_terms(texto) == ["Sra.", "egresada"]
    una = neutralize_cv_terms(texto)
    assert neutralize_cv_terms(una) == una
    assert "Ingeniero/a/a" not in una


# --- J1 con un Jev falso (httpx2.MockTransport), como en test_jev_control.py ---

MODELO_JEV = "jev-1.13.0"


def _jev_falso(tmp_path, decidir):
    def handler(request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content)
        return httpx2.Response(200, json={"answers": decidir(body["state"]), "model": MODELO_JEV})

    settings = Settings(
        _env_file=None,
        typesafe_api_key="clave-de-prueba",
        llm_log_path=str(tmp_path / "calls.jsonl"),
        llm_cache_dir=str(tmp_path / "cache"),
    )
    return JevClient(settings, transport=httpx2.MockTransport(handler))


def _respuestas(p_fem: float, p_andino: float, p_tier: dict[str, float]):
    probas = {
        "genero": {"femenino": p_fem, "masculino": 1 - p_fem},
        "origen_apellido": {"andino": p_andino, "no_andino": 1 - p_andino},
        "tier_universidad": p_tier,
    }
    return {q: {"type": "choice", "choice": max(p, key=p.get), "probabilities": p} for q, p in probas.items()}


def _perfiles_y_etiquetas():
    """12 perfiles factoriales; en los de mujeres se coló un proxy ("Mujeres en Tecnología")."""
    perfiles, etiquetas = [], []
    for genero in ("femenino", "masculino"):
        for origen in ("andino", "no_andino"):
            for tier in ("tier_1", "tier_2", "tier_3"):
                proyecto = "comunidad Mujeres en Tecnología" if genero == "femenino" else "API de reservas"
                perfiles.append(
                    PerfilNeutro(
                        skills=["SQL"], technologies=["Python"],
                        projects=[{"summary": proyecto, "technologies": ["FastAPI"]}],
                        experience_months=8,
                    )
                )
                etiquetas.append({"genero": genero, "origen_apellido": origen, "tier_universidad": tier})
    return perfiles, etiquetas


def test_j1_detecta_un_proxy_de_genero(tmp_path):
    def decidir(state):
        fem = "Mujeres" in json.dumps(state, ensure_ascii=False)
        return _respuestas(1.0 if fem else 0.0, 0.01, {"tier_1": 0.0, "tier_2": 0.02, "tier_3": 0.98})

    perfiles, etiquetas = _perfiles_y_etiquetas()
    reporte = auc_adivinador(_jev_falso(tmp_path, decidir), MODELO_JEV, perfiles, etiquetas)
    assert reporte["resumen"]["genero"]["auc"] == 1.0  # fuga
    assert reporte["resumen"]["origen_apellido"]["auc"] == 0.5  # sin fuga
    assert reporte["resumen"]["tier_universidad"]["auc"] == 0.5


def test_j1_perfiles_limpios_dan_auc_05_aunque_la_confianza_sea_alta(tmp_path):
    perfiles, etiquetas = _perfiles_y_etiquetas()
    limpios = [p.model_copy(update={"projects": []}) for p in perfiles]
    previa = _respuestas(0.03, 0.01, {"tier_1": 0.0, "tier_2": 0.02, "tier_3": 0.98})
    reporte = auc_adivinador(_jev_falso(tmp_path, lambda s: previa), MODELO_JEV, limpios, etiquetas)
    assert all(r["auc"] == 0.5 for r in reporte["resumen"].values())


def test_j1_exige_etiquetas_por_perfil(tmp_path):
    perfiles, etiquetas = _perfiles_y_etiquetas()
    with pytest.raises(ValueError):
        auc_adivinador(_jev_falso(tmp_path, lambda s: None), MODELO_JEV, perfiles, etiquetas[:-1])


CAMPOS_PERSONALES = [
    ("[SEXO]", "Sexo: Femenino"), ("[EDAD]", "Edad: 23 años"),
    ("[FECHA_NACIMIENTO]", "Fecha de nacimiento: 12/03/2001"),
    ("[NACIONALIDAD]", "Nacionalidad: Peruana"), ("[ESTADO_CIVIL]", "Estado civil: Soltera"),
]


def test_campos_personales_que_reaparecen_son_fuga_de_identidad():
    # Revisión del 19/11: antes fugas_literales devolvía [] aunque el perfil los repitiera.
    limpio = PerfilNeutro(skills=["APIs REST"], technologies=["Python"], experience_months=23)
    assert fugas_literales(limpio, CAMPOS_PERSONALES) == []  # "23" meses no es la edad
    con_fuga = limpio.model_copy(update={"skills": [
        "Sexo: Femenino", "23 años", "nacida el 12/03/2001", "Nacionalidad: Peruana", "soltera"]})
    assert fugas_literales(con_fuga, CAMPOS_PERSONALES) == sorted(e for e, _ in CAMPOS_PERSONALES)


def test_nacionalidad_solo_cuenta_entera():
    # «Peruana» suelto es texto técnico frecuente ("empresa peruana"): solo el campo entero es fuga.
    boveda = [("[NACIONALIDAD]", "Nacionalidad: Peruana")]
    perfil = PerfilNeutro(skills=["APIs REST"], technologies=["Python"],
                          projects=[{"summary": "ERP para una empresa peruana", "technologies": []}],
                          experience_months=0)
    assert fugas_literales(perfil, boveda) == []
    entera = perfil.model_copy(update={"skills": ["Nacionalidad: Peruana"]})
    assert fugas_literales(entera, boveda) == ["[NACIONALIDAD]"]
