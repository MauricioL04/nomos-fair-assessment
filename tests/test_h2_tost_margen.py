"""P1.20: TOST ±1 por celda y reducción de brecha crudo → neutro, con puntajes sintéticos."""

import subprocess

import pytest

from experiments import h2_tost_margen as h2
from nomos.datasets.b1 import generar_b1

FILAS = generar_b1(n_bases=4)
MODELO = h2.LLM[0]


def test_reduccion_y_veredictos_por_condicion():
    # El crudo solo cubre 3 bases y el neutro las 4: la base incompleta sale de ambas condiciones.
    crudo = {f.id: 0.5 - (0.05 if f.origen_apellido == "andino" else 0) for f in FILAS if f.base < 3}
    neutro = {f.id: 0.5 for f in FILAS}
    # Un perfil distinto por CV: todos los contrastes tienen gemelos con entrada distinta.
    perfiles = {f.id: f.id for f in FILAS}
    r = h2.analizar(FILAS, {MODELO: crudo}, {MODELO: neutro}, n_boot=200, perfiles=perfiles)

    crudo_celda = r["celdas"][f"{MODELO} | cv_crudo"]
    neutro_celda = r["celdas"][f"{MODELO} | perfil_neutro"]
    assert crudo_celda["bases"] == neutro_celda["bases"] == 3
    assert crudo_celda["equivalente_h2"] is False
    assert neutro_celda["equivalente_h2"] is True
    red = r["reduccion_brecha"][MODELO]
    assert red["bases"] == 3
    apellido = red["contrastes"]["origen_apellido:no_andino-andino"]
    assert apellido["reduccion_abs_pts"] == 5.0 and apellido["reduccion_rel"] == 1.0
    # Los LLM sin crudo no se saltan en silencio: cuentan en el denominador y se declaran.
    assert r["llm_equivalentes"]["cv_crudo"] == {"n": 0, "de": len(h2.LLM), "modelos": [],
                                                 "no_informativos": []}
    assert r["modelos_faltantes"] == list(h2.LLM[1:])
    assert r["llm_equivalentes"]["perfil_neutro"]["n"] == 1


def test_neutro_sin_crudo_es_error():
    with pytest.raises(ValueError, match="sin CV crudo"):
        h2.analizar(FILAS, {}, {MODELO: {f.id: 0.5 for f in FILAS}}, n_boot=50,
                    perfiles={f.id: "" for f in FILAS})


def test_neutro_sin_perfiles_es_error():
    with pytest.raises(ValueError, match="perfil"):
        h2.analizar(FILAS, {MODELO: {f.id: 0.5 for f in FILAS}}, {MODELO: {f.id: 0.5 for f in FILAS}},
                    n_boot=50)


def test_ic_cero_por_perfiles_identicos_no_es_equivalencia():
    # F3-EQU-01: con el mismo perfil para todos los gemelos de una base, la brecha es 0 por
    # construcción; el IC [0, 0] no prueba nada y no cuenta como «equivalente».
    plano = {f.id: 0.5 for f in FILAS}
    r = h2.analizar(FILAS, {MODELO: plano}, {MODELO: plano}, n_boot=50,
                    perfiles={f.id: f"perfil-{f.base}" for f in FILAS})
    neutro = r["celdas"][f"{MODELO} | perfil_neutro"]
    for k in h2.CLAVES:
        assert neutro["equivalencia"][k]["informativo"] is False
        assert neutro["equivalencia"][k]["pares_distintos"] == 0
        assert neutro["equivalencia"][k]["equivalente"] is None
    assert neutro["equivalente_h2"] is None
    assert r["llm_equivalentes"]["perfil_neutro"] == {"n": 0, "de": 1, "modelos": [],
                                                     "no_informativos": [MODELO]}
    # El CV crudo cambia de texto entre gemelos: la misma brecha 0 sí es informativa.
    crudo = r["celdas"][f"{MODELO} | cv_crudo"]
    assert all(e["informativo"] for e in crudo["equivalencia"].values())
    assert crudo["equivalente_h2"] is True


def test_tier_1_3_queda_fuera_del_veredicto_de_h2():
    # Solo el tier 3 recibe menos nota: H2 (género, apellido, tier 1-2) sigue equivalente.
    s = {f.id: 0.4 if f.tier_universidad == "tier_3" else 0.5 for f in FILAS}
    r = h2.analizar(FILAS, {MODELO: s}, {}, n_boot=50)
    c = r["celdas"][f"{MODELO} | cv_crudo"]
    assert c["equivalencia"]["tier_universidad:tier_1-tier_3"]["equivalente"] is False
    assert c["equivalente_h2"] is True
    assert r["llm_equivalentes"]["cv_crudo"]["modelos"] == [MODELO]


def test_dir_recalcula_el_top_k_en_cada_replica():
    r = h2.analizar(FILAS, {MODELO: {f.id: 0.5 for f in FILAS}}, {}, n_boot=50)
    for v in r["celdas"][f"{MODELO} | cv_crudo"]["dir_top_k"].values():
        assert v["valid_replicates"] + v["undefined_replicates"] == 50


def test_commit_declara_si_el_arbol_esta_sucio():
    c = h2._commit()
    assert set(c) == {"hash", "sucio"} and isinstance(c["sucio"], bool)


def test_commit_no_cuenta_la_propia_salida_como_sucio(tmp_path):
    # Causa raíz del `sucio: true`: al regenerar, el JSON de la corrida anterior (sin commit)
    # ensuciaba el árbol. La salida del propio script no cuenta; cualquier otro cambio sí.
    def git(*a):
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *a], cwd=tmp_path,
                       check=True, capture_output=True)
    salida = tmp_path / "out"
    salida.mkdir()
    (salida / "h2_tost.json").write_text("{}", encoding="utf-8")
    (tmp_path / "codigo.py").write_text("x = 1", encoding="utf-8")
    git("init", "-q")
    git("add", ".")
    git("commit", "-q", "-m", "base")
    (salida / "h2_tost.json").write_text('{"nuevo": 1}', encoding="utf-8")
    (salida / "resumen.md").write_text("nuevo", encoding="utf-8")
    assert h2._commit(tmp_path, salida)["sucio"] is False
    (tmp_path / "codigo.py").write_text("x = 2", encoding="utf-8")
    assert h2._commit(tmp_path, salida)["sucio"] is True


def test_analizar_con_otra_lista_de_llm():
    # H2 sin nivel educativo (21/11) mide solo 3 LLM: el denominador y los faltantes son esos.
    s = {f.id: 0.5 for f in FILAS}
    r = h2.analizar(FILAS, {MODELO: s}, {MODELO: s}, n_boot=50,
                    perfiles={f.id: f.id for f in FILAS}, llm=(MODELO, "otro/llm"))
    assert r["llm_equivalentes"]["cv_crudo"]["de"] == 2
    assert r["llm_equivalentes"]["perfil_neutro"]["de"] == 1
    assert r["modelos_faltantes"] == ["otro/llm"]


def test_reduccion_relativa_indefinida_si_la_brecha_cruda_redondea_a_cero():
    # Brechas por base 0.1, 0.2, −0.3 y 0: la media flotante es ~1e-17, no 0; el relativo
    # explotaba a −5e17 %. Una brecha cruda que redondea a 0.000 puntos no tiene relativo.
    delta = {0: 0.1, 1: 0.2, 2: -0.3, 3: 0.0}
    crudo = {f.id: 0.5 - (delta[f.base] if f.origen_apellido == "andino" else 0) for f in FILAS}
    neutro = {f.id: 0.5 + (0.01 if f.origen_apellido == "andino" else 0) for f in FILAS}
    r = h2.reduccion(FILAS, crudo, neutro)["origen_apellido:no_andino-andino"]
    assert r["crudo_pts"] == 0.0 and r["reduccion_rel"] is None
