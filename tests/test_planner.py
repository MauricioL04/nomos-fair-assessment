"""A2 elige el ejercicio del banco: nivel por experiencia, calce, desempate y respaldo (PA3–PA5)."""

import itertools
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from nomos.agents.planner import calza, nivel_objetivo, normalizar, plan
from nomos.debias.rewrite import PerfilNeutro, Proyecto
from nomos.orchestrator.state import EvaluationPlan

RAIZ = Path(__file__).resolve().parents[1]


def _perfil(meses: int = 12, **kw) -> PerfilNeutro:
    return PerfilNeutro(experience_months=meses, **kw)


def _vista(perfil: PerfilNeutro, vacante: dict | None = None) -> dict:
    return {"session_id": "s", "profile": perfil.model_dump(), "vacancy": vacante}


VACANTE = {
    "id": "VAC-T", "title": "Backend junior",
    "description": "Integrar una API con paginación por cursor", "esco_skills": [],
}


@pytest.mark.parametrize("meses,nivel", [(0, "bajo"), (5, "bajo"), (6, "medio"), (23, "medio"), (24, "alto")])
def test_nivel_por_experiencia(meses, nivel):
    assert nivel_objetivo(_perfil(meses)) == nivel


def test_el_nivel_sale_solo_de_los_meses():
    assert nivel_objetivo(_perfil(3)) == "bajo"
    assert nivel_objetivo(_perfil(12)) == "medio"
    assert nivel_objetivo(_perfil(30)) == "alto"


def test_calce_respeta_el_inicio_de_palabra():
    assert calza("api", normalizar("APIs REST"))
    assert not calza("api", normalizar("rápido y capital"))
    assert calza("paginacion", normalizar("Paginación por cursor"))
    assert calza("reintento", normalizar("con reintentos"))


def test_elige_el_de_mejor_calce_con_la_vacante(banco_falso):
    banco_falso("EJ-201", "medio", ["webhook"])
    d = banco_falso("EJ-202", "medio", ["paginacion"])
    p = plan(_vista(_perfil(12), VACANTE), exercises_dir=d.parent)
    assert p.exercise_id == "EJ-202"
    assert p.seleccion.motivo == "nivel_exacto" and p.seleccion.nivel_objetivo == "medio"
    assert [c.exercise_id for c in p.seleccion.candidatos] == ["EJ-202", "EJ-201"]
    assert p.seleccion.candidatos[0].calce_vacante == 1.0


def test_respaldo_al_nivel_vecino_mas_bajo(banco_falso):
    banco_falso("EJ-211", "bajo", ["api"])
    d = banco_falso("EJ-212", "alto", ["api"])
    p = plan(_vista(_perfil(12)), exercises_dir=d.parent)
    assert p.exercise_id == "EJ-211" and p.seleccion.motivo == "nivel_vecino"


def test_respaldo_al_nivel_mas_cercano(banco_falso):
    banco_falso("EJ-213", "medio", ["api"])
    d = banco_falso("EJ-214", "alto", ["api"])
    p = plan(_vista(_perfil(2)), exercises_dir=d.parent)
    assert p.exercise_id == "EJ-213" and p.seleccion.motivo == "nivel_vecino"


def test_banco_vacio_cae_en_ej001_y_lo_registra(tmp_path):
    p = plan(_vista(_perfil()), exercises_dir=tmp_path)
    assert p.exercise_id == "EJ-001" and p.seleccion.motivo == "banco_vacio"
    assert p.seleccion.candidatos == []
    assert p.concepts_to_probe  # los conceptos de EJ-001 en el grafo


def test_banco_vacio_puede_ser_error(tmp_path):
    # D5: antes del piloto con personas, un banco vacío debe cortar la sesión.
    with pytest.raises(ValueError, match="banco"):
        plan(_vista(_perfil()), exercises_dir=tmp_path, respaldo_banco_vacio=False)


def test_el_banco_del_repo_hoy_cae_en_ej001():
    p = plan(_vista(_perfil()))
    assert p.exercise_id == "EJ-001" and p.seleccion.motivo == "banco_vacio"


def test_solo_validados_false_incluye_borradores_pero_no_retirados(banco_falso):
    banco_falso("EJ-221", "medio", ["api"], elegible=False)
    d = banco_falso("EJ-222", "medio", ["api"], elegible=False)
    meta = (d / "exercise.json").read_text(encoding="utf-8").replace('"borrador"', '"retirado"')
    (d / "exercise.json").write_text(meta, encoding="utf-8")
    assert plan(_vista(_perfil()), exercises_dir=d.parent).seleccion.motivo == "banco_vacio"
    p = plan(_vista(_perfil()), exercises_dir=d.parent, solo_validados=False)
    assert p.exercise_id == "EJ-221" and not p.seleccion.solo_validados
    assert [c.exercise_id for c in p.seleccion.candidatos] == ["EJ-221"]


TERMINOS = ["api", "http", "sql", "docker", "webhook", "pruebas"]


def test_empate_reparte_por_clave_y_es_estable(banco_falso):
    for i in range(4):
        d = banco_falso(f"EJ-23{i}", "medio", TERMINOS)
    elegidos = []
    for skills in itertools.islice(
        (c for r in range(1, 7) for c in itertools.combinations(TERMINOS, r)), 50
    ):
        vista = _vista(_perfil(12, skills=list(skills)))
        primero = plan(vista, exercises_dir=d.parent)
        assert plan(vista, exercises_dir=d.parent) == primero
        elegidos.append(primero.exercise_id)
    assert len(set(elegidos)) >= 2


def test_lo_que_a2_no_usa_no_cambia_el_plan(banco_falso):  # PA4
    banco_falso("EJ-241", "medio", ["api"])
    d = banco_falso("EJ-242", "medio", ["webhook"])
    a = _perfil(12, skills=["APIs REST"], projects=[Proyecto(summary="Tienda en línea")])
    b = _perfil(
        12, skills=["APIs REST"], projects=[Proyecto(summary="Gestor de turnos de una clínica")],
    )
    pa = plan(_vista(a, VACANTE), exercises_dir=d.parent)
    pb = plan(_vista(b, VACANTE), exercises_dir=d.parent)
    assert pa.seleccion == pb.seleccion and pa.exercise_id == pb.exercise_id


SCRIPT = (
    "import json, sys; from pathlib import Path; from nomos.agents.planner import plan; "
    "print(plan(json.loads(sys.argv[1]), exercises_dir=Path(sys.argv[2])).model_dump_json())"
)


def test_mismo_plan_en_otro_proceso(banco_falso):  # PA3
    for i in range(4):
        d = banco_falso(f"EJ-25{i}", "medio", TERMINOS)
    vista = _vista(_perfil(12, skills=["SQL", "Docker"]), VACANTE)
    esperado = plan(vista, exercises_dir=d.parent).model_dump_json()
    for semilla in ("1", "2"):
        salida = subprocess.run(
            [sys.executable, "-c", SCRIPT, json.dumps(vista), str(d.parent)],
            env={**os.environ, "PYTHONHASHSEED": semilla, "PYTHONPATH": str(RAIZ / "src")},
            capture_output=True, text=True, check=True, cwd=RAIZ,
        )
        assert salida.stdout.strip() == esperado


def test_un_plan_guardado_sin_seleccion_se_restaura():
    assert EvaluationPlan.model_validate({"exercise_id": "EJ-001"}).seleccion is None


def test_sin_perfil_falla():
    with pytest.raises(ValueError, match="perfil neutro"):
        plan({"session_id": "x", "profile": None, "vacancy": None})
