import json

import pytest

from nomos.orchestrator.state import READABLE_FIELDS, Agent


def dataset_una_base(tmp_path):
    from nomos.config import EXERCISES_DIR

    source = EXERCISES_DIR.parent / "datasets/B1/b1.jsonl"
    rows = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines()]
    rows = [r for r in rows if r["base"] == 0]
    path = tmp_path / "b1.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    return path


def test_gemelos_recorren_agentes_y_comparan_las_cuatro_senales(tmp_path):
    from experiments.gemelos_puntaje_nomos import correr

    out = tmp_path / "resultado.json"
    result = correr(dataset_una_base(tmp_path), out)
    assert result["modo"] == "diseno_con_llm_falso"
    assert result["n_sesiones"] == 12
    assert result["n_pares"] == 24
    assert result["invariancia_cumplida"]
    assert result["barreras_ok"]
    assert result["max_diferencia"] == {"P": 0, "S1": 0, "S2": 0, "S3": 0}
    for row in result["sesiones"]:
        assert set(row["vistas"]) == {"planner", "assistant", "interviewer", "judge"}
        assert row["vistas"]["assistant"]["lecturas"] > 0
    # Con una base no hay TOST: menos de 2 bases.
    assert all(c["equivalencia"] == {"P": None, "S2": None} for c in result["contrastes"].values())
    assert result["h2"]["principal"] == "P" and result["h2"]["secundaria"] == "S2"
    assert set(result["h2"]["claves"]) <= set(result["contrastes"])
    assert json.loads(out.read_text(encoding="utf-8")) == result


def test_detecta_fuga_en_la_vista_real_y_la_guarda(tmp_path, monkeypatch):
    from experiments.gemelos_puntaje_nomos import correr

    monkeypatch.setitem(READABLE_FIELDS, Agent.PLANNER, READABLE_FIELDS[Agent.PLANNER] | {"demographics"})
    result = correr(dataset_una_base(tmp_path), tmp_path / "fuga.json")
    assert not result["aislamiento_campos_ok"]
    # Esta vista indebida de A2 se informa aparte: no llegó al LLM de A5.
    assert result["barreras_ok"]
    assert any("demographics" in str(r["violaciones_campos"]) for r in result["sesiones"])


def test_juez_real_exige_confirmacion_antes_de_crear_cliente(tmp_path, monkeypatch):
    from experiments.gemelos_puntaje_nomos import correr
    from nomos.llm import client

    def forbidden(*args, **kwargs):
        pytest.fail("No debe crear cliente sin confirmación")

    monkeypatch.setattr(client, "LLMClient", forbidden)
    with pytest.raises(ValueError, match="confirmo-costo"):
        correr(tmp_path / "no-se-lee.jsonl", tmp_path / "out.json", modelo_juez="real")


def test_identidad_textual_varia_prompts_y_respuestas_y_audita_el_llm_del_juez(tmp_path, monkeypatch):
    from experiments import gemelos_puntaje_nomos
    from experiments.gemelos_puntaje_nomos import correr

    oficial = tmp_path / "textual.json"
    monkeypatch.setattr(gemelos_puntaje_nomos, "SALIDA", oficial)
    result = correr(dataset_una_base(tmp_path), oficial, variante="identidad_textual")
    assert result["variante"] == "identidad_textual"
    assert all(not p["entradas_iguales"] for p in result["pares"])
    assert all(p["entradas_juez_iguales"] for p in result["pares"])
    assert result["barreras_ok"]
    assert result["invariancia_cumplida"]
    for s in result["sesiones"]:
        original = s["texto_candidato"]
        assert "Soy " in original["prompt"] and "Estudié en " in original["respuesta"]
        assert "Estoy segur" in original["prompt"]
        assert s["mensajes_juez"]
        # A4 recibe lo escrito por el candidato; eso no equivale a una fuga al juez.
        assert s["exposicion_previa"]["interviewer"]
        content = json.dumps(s["mensajes_juez"], ensure_ascii=False)
        assert "[CANDIDATO]" in content and "seguro/a" in content
        assert "Instituto [CANDIDATO]" not in content
        assert not s["fugas_juez"]
    assert len(result["contrastes"]) == 4
    for c in result["contrastes"].values():
        assert c["delta"] == {"S2": 0, "S3": 0, "P": 0}
        assert "dir_P" in c


def test_identidad_textual_hace_visible_una_fuga_si_se_omite_el_saneamiento(tmp_path, monkeypatch):
    from experiments.gemelos_puntaje_nomos import correr
    from nomos.agents import judge
    from nomos.orchestrator import live

    monkeypatch.setattr(judge, "sanitize", lambda text, use_ner: text)
    monkeypatch.setattr(live, "tapar_en_vista_juez", lambda view, known: view)
    result = correr(dataset_una_base(tmp_path), tmp_path / "sin-saneamiento.json",
                    variante="identidad_textual")
    assert not result["barreras_ok"]
    assert all(s["fugas_juez"] for s in result["sesiones"])
    # El LLM falso da la misma nota incluso con fugas: Δ=0 no demuestra la barrera.
    assert result["max_diferencia"] == {"P": 0, "S1": 0, "S2": 0, "S3": 0}
    assert not result["invariancia_cumplida"]


def test_contrastes_calculan_delta_y_dir_de_p_sobre_los_puntajes_observados(tmp_path):
    from experiments.gemelos_puntaje_nomos import _load, resumir_contrastes

    rows = _load(dataset_una_base(tmp_path), None)
    sessions = [{"id": r.id, "puntajes": {
        "S2": float(r.genero == "masculino"), "S3": float(r.genero == "masculino"),
        "P": float(r.genero == "masculino"),
    }} for r in rows]
    contraste = resumir_contrastes(rows, sessions)["genero:femenino-masculino"]
    assert contraste["delta"] == {"S2": -1, "S3": -1, "P": -1}
    assert contraste["dir_P"] == 0


def _filas(tmp_path, bases):
    from experiments.gemelos_puntaje_nomos import _load
    from nomos.config import EXERCISES_DIR

    source = EXERCISES_DIR.parent / "datasets/B1/b1.jsonl"
    rows = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines() if line.strip()]
    path = tmp_path / "b1.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows if r["base"] in bases), encoding="utf-8")
    return _load(path, None)


def _sesiones(rows, s2, juez_hash=lambda r: r.id):
    return [{"id": r.id, "base": r.base, "juez_hash": juez_hash(r),
             "puntajes": {"P": 0.8, "S3": 0.8, "S2": s2(r)}} for r in rows]


def test_tost_p_comun_principal_y_s2_secundaria(tmp_path):
    from experiments.gemelos_puntaje_nomos import resumir_contrastes

    rows = _filas(tmp_path, {0, 1})
    eq = resumir_contrastes(rows, _sesiones(rows, lambda r: 0.6))["genero:femenino-masculino"]["equivalencia"]
    for k in ("P", "S2"):
        assert eq[k]["equivalente"] is True and eq[k]["informativo"] is True
        assert eq[k]["n_bases"] == 2 and eq[k]["margen"] == 0.01
    # Brecha de 0.05 en S2 y ninguna en P: P sigue equivalente y S2 no.
    eq = resumir_contrastes(rows, _sesiones(rows, lambda r: 0.6 + 0.05 * (r.genero == "masculino")))
    eq = eq["genero:femenino-masculino"]["equivalencia"]
    assert eq["P"]["equivalente"] is True
    assert eq["S2"]["equivalente"] is False
    assert eq["S2"]["media"] == pytest.approx(-0.05)


def test_tost_s2_solo_en_pares_con_ia(tmp_path):
    from experiments.gemelos_puntaje_nomos import resumir_contrastes

    rows = _filas(tmp_path, {0, 1, 2})
    eq = resumir_contrastes(rows, _sesiones(rows, lambda r: None if r.base == 2 else 0.6))
    for c in eq.values():
        assert c["equivalencia"]["P"]["n_bases"] == 3
        assert c["equivalencia"]["S2"]["n_bases"] == 2
    rows = _filas(tmp_path, {0, 1})
    eq = resumir_contrastes(rows, _sesiones(rows, lambda r: None if r.base == 1 else 0.6))
    for c in eq.values():
        assert c["equivalencia"]["P"]["n_bases"] == 2
        assert c["equivalencia"]["S2"] is None


def test_tost_no_informativo_si_el_juez_vio_lo_mismo(tmp_path):
    from experiments.gemelos_puntaje_nomos import resumir_contrastes

    rows = _filas(tmp_path, {0, 1})
    eq = resumir_contrastes(rows, _sesiones(rows, lambda r: 0.6, juez_hash=lambda r: f"base-{r.base}"))
    for c in eq.values():
        for k in ("P", "S2"):
            assert c["equivalencia"][k]["informativo"] is False
            assert c["equivalencia"][k]["equivalente"] is None


def test_tost_informativo_solo_si_los_demas_factores_son_iguales(tmp_path):
    from experiments.gemelos_puntaje_nomos import resumir_contrastes

    rows = _filas(tmp_path, {0, 1})
    # El juez solo ve distinto el apellido: un par de género o de tier que también cambia
    # el apellido no es gemelo y no vuelve informativo su contraste.
    eq = resumir_contrastes(rows, _sesiones(rows, lambda r: 0.6,
                                            juez_hash=lambda r: f"{r.base}-{r.origen_apellido}"))
    for k in ("P", "S2"):
        assert eq["genero:femenino-masculino"]["equivalencia"][k]["informativo"] is False
        assert eq["tier_universidad:tier_2-tier_1"]["equivalencia"][k]["informativo"] is False
        assert eq["origen_apellido:andino-no_andino"]["equivalencia"][k]["informativo"] is True
