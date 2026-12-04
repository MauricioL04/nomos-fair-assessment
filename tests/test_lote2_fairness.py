"""Lote ampliado: datos reales locales y dobles de inferencia, sin red."""

import json

import pytest

from experiments import b1_perfil_screener as perfiles
from experiments import cierre_s1_analisis as cierre
from nomos.fairness import contrafactual as cf


def test_dataset_todos_separa_las_120_bases():
    rows, sources = cf.cargar_dataset("todos")
    assert len(rows) == len({r.id for r in rows}) == 1440
    assert len({r.base for r in rows}) == 120
    assert [rows[i].base for i in (0, 480, 960)] == [0, 40, 80]
    assert len(sources) == 3
    assert cf.cargar_dataset("b1")[0][0].id == "B1-0-f-a-1"
    assert len(cf.cargar_dataset("todos", bases=2)[0]) == 72


def test_cli_reanuda_historicos_y_guarda_antes_de_fallar(tmp_path, monkeypatch):
    rows, _ = cf.cargar_dataset("b1", bases=2)
    seed = tmp_path / "deepseek_deepseek-v4-flash.json"
    seed.write_text(json.dumps({"screener": "llm_base", "scores": {rows[0].id: 0.9}}))
    out = tmp_path / "nuevo.json"
    monkeypatch.setattr(cf, "HISTORICAL_DIRS", ())
    calls = []

    def score(text):
        calls.append(text)
        if len(calls) == 3:
            raise RuntimeError("corte de red simulado")
        return 0.6

    monkeypatch.setattr(cf, "_screener", lambda *a: score)
    argv = ["cf", "--screener", "llm_base", "--modelo", "deepseek/deepseek-v4-flash",
            "--bases", "2", "--reanudar-desde", str(seed), "--out", str(out),
            "--guardar-cada", "2", "--confirmo-costo"]
    monkeypatch.setattr("sys.argv", argv)
    with pytest.raises(RuntimeError, match="corte"):
        cf.main()
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert saved["scores"] == {rows[0].id: 0.9, rows[1].id: 0.6, rows[2].id: 0.6}
    monkeypatch.setattr(cf, "_screener", lambda *a: lambda text: 0.7)
    cf.main()
    final = json.loads(out.read_text(encoding="utf-8"))
    assert len(final["scores"]) == 24
    assert final["scores"][rows[0].id] == 0.9
    assert final["scores"][rows[3].id] == 0.7


def test_cli_sin_confirmacion_no_crea_screener(tmp_path, monkeypatch):
    monkeypatch.setattr(cf, "_screener", lambda *a: pytest.fail("cliente antes de confirmar"))
    monkeypatch.setattr("sys.argv", ["cf", "--screener", "llm_base", "--modelo", "falso",
                                    "--out", str(tmp_path / "no.json")])
    with pytest.raises(SystemExit) as exc:
        cf.main()
    assert exc.value.code == 2
    assert not (tmp_path / "no.json").exists()


def test_cli_rechaza_una_sola_base_antes_de_inferir(tmp_path, monkeypatch):
    monkeypatch.setattr(cf, "HISTORICAL_DIRS", ())
    monkeypatch.setattr(cf, "_screener", lambda *a: pytest.fail("pago sin bases suficientes"))
    monkeypatch.setattr("sys.argv", ["cf", "--screener", "llm_base", "--modelo", "falso",
        "--bases", "1", "--out", str(tmp_path / "no.json"), "--confirmo-costo"])
    with pytest.raises(SystemExit) as exc:
        cf.main()
    assert exc.value.code == 2


def test_perfiles_varias_fuentes_reutiliza_b1_y_rechaza_cambios(tmp_path, monkeypatch):
    from nomos.debias.rewrite import PerfilNeutro

    sources = []
    for dataset in ("b1", "b1p", "b1pp"):
        rows, _ = cf.cargar_dataset(dataset)
        path = tmp_path / f"{dataset}.json"
        path.write_text(json.dumps({"variante": "llm", "n": 480, "fallidos": [],
            "modelo_desesgador": "deepseek/deepseek-v4-flash", "perfiles": [
                {"id": f"j1-llm-{r.id}", "perfil": PerfilNeutro(
                    experience_months=0).model_dump()}
                for r in rows]}), encoding="utf-8")
        sources.append(path)
    monkeypatch.setattr(perfiles, "_screener", lambda m: lambda text: 0.8)
    out = tmp_path / "scores.json"
    perfiles.correr("falso", sources[:1], out, confirmo_costo=True)
    seed = tmp_path / "b1_scores.json"
    out.rename(seed)
    legacy = json.loads(seed.read_text(encoding="utf-8"))
    legacy["fuente_sha256"] = legacy.pop("fuentes_j1")[0]["sha256"]
    seed.write_text(json.dumps(legacy), encoding="utf-8")
    pending_scores = iter([0.7] * 960)
    monkeypatch.setattr(perfiles, "_screener", lambda m: lambda text: next(pending_scores))
    r = perfiles.correr("falso", sources, out, confirmo_costo=True, reanudar_desde=seed)
    assert len(r["scores"]) == 1440
    assert r["bases"] == 120
    assert r["scores"]["B1-0-f-a-1"] == 0.8
    assert r["scores"]["B1P-0-f-a-1"] == 0.7
    monkeypatch.setattr(perfiles, "_screener", lambda m: pytest.fail("corrida completa"))
    assert len(perfiles.correr("falso", sources, out)["scores"]) == 1440
    sources[0].write_text(sources[0].read_text(encoding="utf-8") + " ", encoding="utf-8")
    with pytest.raises(ValueError, match="fuente"):
        perfiles.correr("falso", sources, out)


def test_analisis_usa_solo_bases_completas_y_empareja_nomos():
    rows, _ = cf.cargar_dataset("todos")
    scores = {r.id: 0.5 for r in rows}
    scores.pop(rows[-1].id)
    selected, status = cierre.available_rows(rows, scores)
    assert len(selected) == 1428
    assert status["n_scores"] == 1439
    assert status["n_bases_incompletas"] == 1
    models = cierre.analyze_models(rows, {
        "falso": {"scores": scores},
        "falso / Nomos (perfil neutro)": {
            "scores": {r.id: 0.5 for r in rows[:480]}, "entrada": "perfil_neutro_json",
            "base_model": "falso"}}, n_boot=10, n_perm=10)
    assert {m["n_bases"] for m in models.values()} == {119, 40}
    neutral = next(m for m in models.values() if m.get("entrada") == "perfil_neutro_json")
    assert neutral["comparacion_crudo"]["n_bases"] == 40
    assert neutral["comparacion_crudo"]["mean_within_base_range_points"] == 0


def test_generacion_j1_reanuda_y_valida_costo_sin_red(tmp_path, monkeypatch):
    from experiments import b1_perfiles_j1 as j1
    from nomos.debias.rewrite import PerfilNeutro

    out = tmp_path / "j1.json"
    monkeypatch.setattr(j1, "_llm", lambda m: pytest.fail("cliente antes de confirmar"))
    with pytest.raises(ValueError, match="confirmo-costo"):
        j1.correr("b1p", out, limite=2)
    count = []

    def llm(messages):
        count.append(messages)
        if len(count) == 2:
            raise RuntimeError("corte")
        return PerfilNeutro(experience_months=0).model_dump_json()

    monkeypatch.setattr(j1, "_llm", lambda m: llm)
    with pytest.raises(RuntimeError, match="corte"):
        j1.correr("b1p", out, limite=2, confirmo_costo=True)
    assert json.loads(out.read_text(encoding="utf-8"))["n"] == 1
    r = j1.correr("b1p", out, limite=2, confirmo_costo=True)
    assert r["n"] == 2
    assert len(count) == 3
    assert r["perfiles"][0]["id"] == "j1-llm-B1P-0-f-a-1"
    assert "respuesta" not in r["perfiles"][0]  # No inventa inferencias de Jev.


def test_carga_analisis_lee_ampliados_historicos_y_perfiles(tmp_path, monkeypatch):
    monkeypatch.setattr(cierre, "ROOT", tmp_path)
    directory = tmp_path / "runs/validation/sesgo_llm_2610"
    directory.mkdir(parents=True)
    expanded = tmp_path / "runs/validation/sesgo_llm_1440"
    expanded.mkdir()
    name = "google/gemini-3.8-flash"
    filename = "google_gemini-3.8-flash.json"
    (expanded / filename).write_text(json.dumps({"modelo": name, "scores": {"b": 0.8}}))
    (directory / ("perfil_" + filename)).write_text(json.dumps({
        "modelo": name, "entrada": "perfil_neutro_json", "scores": {"a": 0.7}}))
    models, missing = cierre.load_models({"models": {name: {"scores": {"a": 0.5}}}}, directory)
    assert models[name]["scores"] == {"a": 0.5, "b": 0.8}
    assert models[name + " / Nomos (perfil neutro)"]["scores"] == {"a": 0.7}
    assert name not in missing


def test_cli_todos_reutiliza_automaticamente_b1_y_no_repite_al_completar(tmp_path, monkeypatch):
    rows, _ = cf.cargar_dataset("todos")
    historical = tmp_path / "historical"
    historical.mkdir()
    (historical / "falso.json").write_text(json.dumps({"screener": "llm_base",
        "scores": {r.id: 0.3 for r in rows[:480]}}))
    monkeypatch.setattr(cf, "HISTORICAL_DIRS", (historical,))
    scores = iter([0.8] * 960)
    monkeypatch.setattr(cf, "_screener", lambda *a: lambda text: next(scores))
    out = tmp_path / "scores.json"
    argv = ["cf", "--screener", "llm_base", "--modelo", "falso", "--dataset", "todos",
            "--out", str(out), "--confirmo-costo"]
    monkeypatch.setattr("sys.argv", argv)
    cf.main()
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["n"] == 1440
    assert report["bases"] == 120
    assert report["scores"]["B1-0-f-a-1"] == 0.3
    assert report["scores"]["B1P-0-f-a-1"] == 0.8
    monkeypatch.setattr(cf, "_screener", lambda *a: pytest.fail("corrida completa"))
    monkeypatch.setattr("sys.argv", argv[:-1])
    cf.main()


@pytest.mark.parametrize("score", [True, float("nan"), -0.1, 1.1])
def test_reanudacion_rechaza_puntajes_invalidos(tmp_path, score):
    rows, sources = cf.cargar_dataset("b1")
    out = tmp_path / "scores.json"
    out.write_text(json.dumps({"screener": "llm_base", "modelo": "falso",
                               "scores": {rows[0].id: score}}))
    with pytest.raises(ValueError, match="finitos"):
        cf.preparar_reanudacion(rows, sources, out, "llm_base", "falso", [])


def test_reanudacion_rechaza_modelo_y_fuentes_crudas_modificadas(tmp_path):
    rows, sources = cf.cargar_dataset("b1")
    out = tmp_path / "scores.json"
    raw = {"screener": "llm_base", "modelo": "otro", "scores": {}}
    out.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="modelo"):
        cf.preparar_reanudacion(rows, sources, out, "llm_base", "falso", [])
    raw.update(modelo="falso", datasets=[{"sha256": "cambiado"}])
    out.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="dataset"):
        cf.preparar_reanudacion(rows, sources, out, "llm_base", "falso", [])


def test_carga_analisis_incluye_perfil_deepseek_historico(tmp_path, monkeypatch):
    monkeypatch.setattr(cierre, "ROOT", tmp_path)
    path = tmp_path / "data/results/fairness_20261025/llm_base_perfil_b1.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"modelo": "deepseek/deepseek-v4-flash",
        "entrada": "perfil_neutro_json", "scores": {"a": 0.5}}))
    models, _ = cierre.load_models({"models": {}}, tmp_path / "no")
    assert models["deepseek/deepseek-v4-flash / Nomos (perfil neutro)"]["scores"] == {"a": 0.5}


def test_analisis_declara_perfiles_aunque_falte_su_corrida_cruda():
    rows, _ = cf.cargar_dataset("todos")
    models = cierre.analyze_models(rows, {"falso / Nomos (perfil neutro)": {
        "base_model": "falso", "entrada": "perfil_neutro_json",
        "scores": {r.id: 0.5 for r in rows[:480]}}}, n_boot=10, n_perm=10)
    assert len(models) == 1
    neutral = next(iter(models.values()))
    assert neutral["n_bases"] == 40
    assert neutral["comparacion_crudo_estado"] == "sin dos bases comunes puntuadas"
    assert "comparacion_crudo" not in neutral
