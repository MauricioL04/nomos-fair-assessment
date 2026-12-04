"""ATS frente a Nomos (N4a, opción A): equidad en gemelos, validez, exclusión y manipulabilidad."""

import json

import pytest

from experiments import ats_vs_nomos as av
from nomos.baselines.llm_base import ats_para
from nomos.datasets.b1 import generar_b1
from nomos.fairness.contrafactual import DATASETS, load_rows

ATS = ats_para()
FILAS = generar_b1(n_bases=6)
GENERO = "genero:masculino-femenino"


def test_ats_k_brecha_cero_no_informativa_y_dir_umbral_uno():
    textos = {f.id: f.texto for f in FILAS}
    scores = {i: ATS.score(t) for i, t in textos.items()}
    r = av.equidad(FILAS, scores, av.entradas_ats(ATS, textos), n_boot=200)
    for e in r["m1"].values():
        assert e["diferencia"] == 0 and e["ic90"] == [0, 0]
        assert e["pares_distintos"] == 0 and e["informativo"] is False and e["equivalente"] is None
    for d in r["m2"].values():
        assert d["por_construccion"] is True
        assert d["dir_umbral"] in (1.0, None)  # None solo si nadie pasa el umbral
    assert any(d["dir_umbral"] == 1.0 for d in r["m2"].values())


def test_ats_sintetico_sesgado_da_brecha_menos_cinco_y_no_equivalente():
    scores = {f.id: 0.5 + (0.05 if f.genero == "femenino" else 0) for f in FILAS}
    r = av.equidad(FILAS, scores, {f.id: f.id for f in FILAS}, n_boot=200)
    assert r["m1"][GENERO]["diferencia"] == pytest.approx(-5)
    assert r["m1"][GENERO]["equivalente"] is False and r["m1"][GENERO]["informativo"] is True
    assert r["m2"]["genero:femenino/masculino"]["por_construccion"] is False


def test_gemini_cv_crudo_coincide_con_el_archivo():
    filas, _ = load_rows(DATASETS)
    m1 = av.verificar_llm_archivado(filas, ["google/gemini-3.8-flash"])
    gem = m1["google/gemini-3.8-flash"]
    assert gem[GENERO]["coincide_archivo"] is True
    assert gem[GENERO]["diferencia"] == pytest.approx(-0.98, abs=0.01)


def test_cv_de_juguete_pasa_con_relleno_y_cae_con_sinonimos():
    debil = "Sé algo de Excel."
    fuerte = "Python, FastAPI, Django, PostgreSQL, SQL, Docker, Git, APIs REST y pruebas unitarias."
    assert not ATS.passes(debil) and ATS.passes(av.rellenar(debil, ATS))
    assert ATS.passes(fuerte) and ATS.score(av.sinonimos(fuerte)) == 0
    # Realistas: solo cambian postgresql, pruebas unitarias y apis rest → quedan 6 de 9.
    assert ATS.score(av.sinonimos(fuerte, av.SINONIMOS_REALISTAS)) == pytest.approx(6 / 9)


def test_regla_eliminatoria_descarta_cero_meses_y_acepta_seis():
    texto = "Python, FastAPI, Django, PostgreSQL, SQL"
    assert not av.pasa_ko(ATS, 0.5, texto, meses=0, minimo=6)
    assert av.pasa_ko(ATS, 0.5, texto, meses=6, minimo=6)
    assert not av.pasa_ko(ATS, 0.5, texto, meses=6, minimo=12)


def test_las_cifras_de_m3_y_m4_salen_de_pasa_ko(monkeypatch):
    monkeypatch.setattr(av, "pasa_ko", lambda *a, **k: False)
    r = av.validez_exclusion(av.muestra_b1_cvs(), n_boot=10)
    d = r["m3_aptos_descartados"]["backend-python"]["0.3"]["ATS-K"]["nivel>=4"]
    assert d["descartados"] == d["n"] == 28
    assert r["m4_sin_experiencia"]["backend-python"]["0.3"]["ATS-K"]["descartados"] == 8


def test_entrada_al_juez_de_nomos_no_cambia_con_el_texto_del_cv(tmp_path):
    r = av.invariancia_nomos(max_bases=1, tmp=tmp_path)
    assert r["n_sesiones"] == 12 and r["variantes"] == ["original", "relleno", "sinonimos"]
    # El CV sí llega a los agentes (sus vistas cambian) y la entrada al juez queda idéntica.
    assert r["vistas_distintas"]["sinonimos"] == "12/12"
    assert r["juez_hash_identico"] is True and r["invariante"] is True
    # Control por P: por construcción (juez falso, banco vacío), declarado no informativo.
    assert r["motivo_seleccion"] == ["banco_vacio"]
    assert r["control_p"]["informativo"] is False and r["control_p"]["p_identico"] is True
    assert len(set(r["ats_k_medio"].values())) > 1


def test_reproduce_los_conteos_del_piloto():
    r = av.validez_exclusion(av.muestra_b1_cvs(), n_boot=200)
    back = r["m3_aptos_descartados"]["backend-python"]["0.5"]["ATS-K"]["nivel>=4"]
    assert (back["descartados"], back["n"]) == (13, 28)
    m6 = r["m6_manipulabilidad"]["0.5"]
    assert (m6["relleno"]["antes"], m6["relleno"]["despues"], m6["relleno"]["n"]) == (4, 7, 7)
    completo, realista = m6["sinonimos_completo"], m6["sinonimos_realistas"]
    assert (completo["antes"], completo["despues"], completo["n"]) == (15, 0, 28)
    assert (realista["antes"], realista["despues"]) == (15, 6)
    assert r["m5_spearman"]["backend-python"]["rho"] == pytest.approx(0.19, abs=0.01)
    assert r["m5_spearman"]["todas"]["rho"] == pytest.approx(0.69, abs=0.01)


def test_validez_del_juez_b3_desde_la_matriz_archivada():
    v = av.validez_juez_b3()
    assert v["spearman"] == pytest.approx(0.855, abs=0.001) and v["n"] == 95


def test_json_de_resultados_completo():
    r = json.loads((av.OUT / "ats_vs_nomos.json").read_text(encoding="utf-8"))
    for k in ("fecha", "commit", "sucio", "api_spend_usd", "semilla", "n_boot", "margen", "k_fraccion",
              "fuentes", "sistemas", "m1_brecha", "m2_dir", "m3_aptos_descartados",
              "m4_sin_experiencia", "m5_spearman", "m6_manipulabilidad", "limites"):
        assert k in r, k
    assert r["api_spend_usd"] == 0 and r["limites"]
    assert set(r["m1_brecha"]) == {"ATS-K", "ATS-LLM", "Nomos"}
    assert r["m6_manipulabilidad"]["nomos"]["juez_hash_identico"] is True
    assert r["m6_manipulabilidad"]["nomos"]["n_sesiones"] == 24  # --max-bases-nomos 2
    assert r["m6_manipulabilidad"]["nomos"]["control_p"]["informativo"] is False
    assert r["falsacion"]["1_aptos_descartados_menos_10pct"]["falsa"] is True
    assert all("diferencia" not in e and e["ic90"] is None for e in r["m1_brecha"]["Nomos"].values())
