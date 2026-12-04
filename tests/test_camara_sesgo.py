"""C4 y CV-B3 · H3 de la cámara, solo simulación: sin red, rápida y sin piloto (BQ-2)."""

import json
import socket
import time
from pathlib import Path

import numpy as np
import pytest

from experiments import camara_sesgo
from experiments.camara_sesgo import (
    ESCENARIOS,
    ESCENARIOS_ORIENTACION,
    MIN_MS,
    TASA_HONESTA_MAX,
    UMBRALES_MIRADA_GRADOS,
    Seguidor,
    activos_orientacion,
    episodios,
    episodios_orientacion,
    evaluar_regla,
    peor_de,
    senales_de_conteo,
    simular,
    simular_orientacion,
)
from nomos.integridad import POLITICA, VERSION_POLITICA

CASOS = Path(__file__).with_name("casos_seguidor.json")
SALIDA_2011 = Path(__file__).parents[1] / "data/results/camara_20261120/camara_sesgo.json"
SALIDA_2111 = Path(__file__).parents[1] / "data/results/camara_20261121/camara_sesgo.json"


def test_el_seguidor_es_el_mismo_que_el_de_camara_js():
    # Los mismos casos que lee tests/verificar-camara.cjs.
    for caso in json.loads(CASOS.read_text(encoding="utf-8")):
        s, eventos = Seguidor(), []
        for paso in caso["pasos"]:
            eventos += s.muestra(paso[1], paso[2]) if paso[0] == "muestra" else s.cerrar(paso[1])
        assert eventos == caso["esperado"], caso["nombre"]
    assert MIN_MS == {"rostro_ausente": 2000, "mas_de_un_rostro": 2000,
                      "cabeza_girada": 2000, "mirada_fuera": 3000}
    assert [senales_de_conteo(n) for n in (0, 1, 2, 3)] == [
        ["rostro_ausente"], [], ["mas_de_un_rostro"], ["mas_de_un_rostro"]]
    # Solo llamar donde cambia la serie da lo mismo que llamar en cada muestra.
    conteos = np.array([1, 0, 0, 0, 0, 0, 1, 2, 2, 2, 2, 2, 2, 2, 1, 0, 0], dtype=np.int8)
    completo = Seguidor(max_hueco_ms=None)
    esperado = [e for i, n in enumerate(conteos.tolist())
                for e in completo.muestra(senales_de_conteo(n), i * 500)]
    esperado += completo.cerrar(len(conteos) * 500)
    assert episodios(conteos) == esperado and len(esperado) == 2
    cabeza = np.array([0, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1], dtype=bool)
    mirada = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0], dtype=bool)
    completo = Seguidor(max_hueco_ms=None)
    esperado = [e for i in range(len(cabeza)) for e in completo.muestra(
        [t for t, s in (("cabeza_girada", cabeza), ("mirada_fuera", mirada)) if s[i]], i * 500)]
    esperado += completo.cerrar(len(cabeza) * 500)
    activos = {"cabeza_girada": cabeza, "mirada_fuera": mirada}
    assert episodios_orientacion(activos) == esperado and len(esperado) == 3


def test_r7_y_r8_no_cambian(tmp_path):
    # m-05: con los valores por defecto, R7 y R8 dan lo mismo que la corrida citada del 20/11.
    nuevo = camara_sesgo.main(tmp_path / "camara_sesgo.json")
    viejo = json.loads(SALIDA_2011.read_text(encoding="utf-8"))
    assert set(viejo["escenarios"]) <= set(nuevo["escenarios"])
    for nombre, esc in viejo["escenarios"].items():
        assert nuevo["escenarios"][nombre]["r8"] == esc["r8"], nombre
        assert nuevo["escenarios"][nombre]["r7_descriptivo"] == esc["r7_descriptivo"], nombre
    # CV-B4: R9 y R10 pasaron a contexto; H3 debe dar lo mismo que la corrida citada del 21/11.
    assert json.loads(json.dumps(nuevo["orientacion"])) == json.loads(
        SALIDA_2111.read_text(encoding="utf-8"))["orientacion"]


@pytest.fixture
def sin_red(monkeypatch):
    def prohibido(*_, **__):
        raise AssertionError("la simulación no usa la red")
    monkeypatch.setattr(socket.socket, "connect", prohibido)
    monkeypatch.setattr(socket, "create_connection", prohibido)


def _orientacion(nombre, **kw):
    esc = ESCENARIOS_ORIENTACION[nombre]
    extra = {k: v for k, v in esc.items() if k not in ("sigma_pose", "sigma_mirada")}
    return simular_orientacion(esc["sigma_pose"], esc["sigma_mirada"], **extra, **kw)


def test_simulacion_sin_red_y_rapida(sin_red):
    inicio = time.perf_counter()
    r = simular(ESCENARIOS["estres"]["fallo"])  # tamaño real: 200 por grupo, 60 min
    assert set(r["r7_descriptivo"]) == {"5", "10", "20"}
    o = _orientacion("orientacion_estres_mirada", n_por_grupo=30, minutos=20)
    assert time.perf_counter() - inicio < 60
    assert set(o["r9"]) == set(o["r10"]) == {"5", "10", "20"}
    assert {"k_r9_sin_sesgo", "k_r10_sin_sesgo"} <= set(o)


def test_balanceado_contiene_dir_1(sin_red):
    r = simular(ESCENARIOS["balanceado"]["fallo"])
    for umbral in ("10", "20"):
        ic = r["r7_descriptivo"][umbral]["dir_sin_alerta"]
        assert ic["ci_low"] <= 1 <= ic["ci_high"], umbral


def test_orientacion_balanceado_contiene_dir_1(sin_red):
    r = _orientacion("orientacion_balanceado", n_por_grupo=100, minutos=30)
    for regla in ("r9", "r10"):
        for k in ("5", "10", "20"):
            ic = r[regla][k]["dir_sin_alerta"]
            assert ic["ci_low"] <= 1 <= ic["ci_high"], (regla, k)


def test_umbral_mayor_no_aumenta_alertas(sin_red):
    r = simular(ESCENARIOS["estres"]["fallo"], n_por_grupo=60, minutos=20)
    for grupo in ("a", "b"):
        tasas = [r["r7_descriptivo"][n]["tasa_alerta"][grupo] for n in ("5", "10", "20")]
        assert tasas == sorted(tasas, reverse=True), grupo


def test_umbral_mayor_no_aumenta_alertas_r9_r10(sin_red):
    por_mirada = {g: _orientacion("orientacion_gafas_luz", n_por_grupo=40, minutos=20,
                                  umbral_mirada_grados=g) for g in UMBRALES_MIRADA_GRADOS}
    for r in por_mirada.values():
        for regla in ("r9", "r10"):
            for grupo in ("a", "b"):
                tasas = [r[regla][k]["tasa_alerta"][grupo] for k in ("5", "10", "20")]
                assert tasas == sorted(tasas, reverse=True), (regla, grupo)
    # Mismo K: un umbral de la mirada de 40° no alerta más que uno de 20°.
    for k in ("5", "10", "20"):
        for grupo in ("a", "b"):
            tasas = [por_mirada[g]["r10"][k]["tasa_alerta"][grupo] for g in UMBRALES_MIRADA_GRADOS]
            assert tasas == sorted(tasas, reverse=True), (k, grupo)
    assert por_mirada[20]["r9"] == por_mirada[40]["r9"]  # la cabeza no depende del umbral de los ojos


def _alertas(activos):
    eventos = episodios_orientacion(activos)
    return [regla for regla in ("R9_cabeza_girada", "R10_mirada_fuera")
            if camara_sesgo._marcada(eventos, POLITICA, regla)]


def test_mirar_abajo_no_alerta():
    # 60 muestras de línea base de frente y después 60 s con solo pitch −40° sostenido.
    cero = np.zeros(60 + 120)
    pitch = cero.copy()
    pitch[60:] = -40
    assert _alertas(activos_orientacion(cero, pitch, cero, umbral_mirada_grados=20)) == []
    # Control: lo mismo hacia arriba sí es R9, y los ojos a 25° con la cabeza de frente, R10.
    assert _alertas(activos_orientacion(cero, -pitch, cero, umbral_mirada_grados=20)) == [
        "R9_cabeza_girada"]
    mirada = cero.copy()
    mirada[60:] = 25
    assert _alertas(activos_orientacion(cero, cero, mirada, umbral_mirada_grados=20)) == [
        "R10_mirada_fuera"]
    # M-02: con la cabeza girada 20° (no basta para R9) la mirada a 25° no es mirada_fuera.
    yaw = cero.copy()
    yaw[60:] = 20
    activos = activos_orientacion(yaw, cero, mirada, umbral_mirada_grados=20)
    assert not activos["mirada_fuera"].any() and _alertas(activos) == []
    # Durante la línea base (las primeras 60 muestras) no se clasifica nada; la 60 es la primera.
    # La mediana de 60 tolera 29 muestras desviadas, así que la base sigue en 0.
    temprano = cero.copy()
    temprano[31:60] = 45  # incluye la muestra 59, la última de la base
    temprano[60] = 45
    for activos in (activos_orientacion(temprano, cero, cero, umbral_mirada_grados=20),
                    activos_orientacion(cero, cero, temprano, umbral_mirada_grados=20)):
        serie = activos["cabeza_girada"] | activos["mirada_fuera"]
        assert not serie[:60].any() and serie[60], activos


def _tabla(ci_low, tasa_10):
    return {k: {"tasa_alerta": {"a": tasa_10, "b": tasa_10},
                "dir_sin_alerta": {"ci_low": ci_low.get(k, 0.5)}} for k in ("5", "10", "20")}


def test_degradar_sigue_la_regla():
    assert TASA_HONESTA_MAX == 0.10
    pasa = _tabla({"10": 0.85}, 0.05)
    no_pasa = _tabla({}, 0.05)
    r = evaluar_regla(pasa, _tabla({}, 0.11), tasa_max=0.10)
    assert r["condicion_a_dir"] and r["condicion_b_tasa"] and r["degradar"]
    assert r["tasa_honesta"] == 0.11 and r["k_sin_sesgo"] == 10
    r = evaluar_regla(no_pasa, _tabla({}, 0.09), tasa_max=0.10)
    assert not r["condicion_a_dir"] and not r["condicion_b_tasa"] and r["degradar"]
    r = evaluar_regla(pasa, _tabla({}, 0.09), tasa_max=0.10)
    assert r["condicion_a_dir"] and not r["condicion_b_tasa"] and not r["degradar"]
    # La tasa honesta es la mayor de los dos grupos al K vigente.
    bal = _tabla({}, 0.0)
    bal["10"]["tasa_alerta"] = {"a": 0.02, "b": 0.12}
    assert evaluar_regla(pasa, bal, tasa_max=0.10)["degradar"]
    # Un estrés en que nadie alerta (DIR 1 con IC [1, 1]) no castiga a nadie: no degrada.
    cero = _tabla({"5": 1.0, "10": 1.0, "20": 1.0}, 0.0)
    r = evaluar_regla(cero, cero, tasa_max=0.10)
    assert r["condicion_a_dir"] and not r["degradar"] and r["k_sin_sesgo"] is None


def _evaluacion(a, tasa, k=10):
    return {"k_sin_sesgo": k, "condicion_a_dir": a, "tasa_honesta": tasa,
            "condicion_b_tasa": tasa > 0.10, "degradar": not a or tasa > 0.10}


def test_r10_manda_el_peor_umbral_de_la_mirada():
    bien = {"20": _evaluacion(True, 0.05), "30": _evaluacion(True, 0.02),
            "40": _evaluacion(True, 0.0, k=5)}
    assert peor_de(bien) == {"k_sin_sesgo": 10, "condicion_a_dir": True, "tasa_honesta": 0.05,
                             "condicion_b_tasa": False, "degradar": False}
    # (a) falla si falla en un solo umbral.
    r = peor_de({**bien, "30": _evaluacion(False, 0.02, k=None)})
    assert not r["condicion_a_dir"] and r["degradar"] and r["k_sin_sesgo"] is None
    # (b) se cumple si un solo umbral supera la tasa.
    r = peor_de({**bien, "20": _evaluacion(True, 0.35)})
    assert r["condicion_a_dir"] and r["condicion_b_tasa"] and r["degradar"]
    assert r["tasa_honesta"] == 0.35


def test_escenarios_de_region_peor_caso_y_r8(sin_red):
    assert ESCENARIOS["estres_region"]["fallo"] == {"a": 0.0, "b": 0.075}
    assert ESCENARIOS["peor_caso"]["fallo"] == {"a": 0.0, "b": 0.13}
    assert ESCENARIOS["luz_baja"]["persistencia"] == 0.97
    kw = {"n_por_grupo": 60, "minutos": 20, "umbrales": (20,)}
    estres = simular(ESCENARIOS["estres"]["fallo"], **kw)["r7_descriptivo"]["20"]["tasa_alerta"]["b"]
    peor = simular(ESCENARIOS["peor_caso"]["fallo"], **kw)["r7_descriptivo"]["20"]["tasa_alerta"]["b"]
    assert peor >= estres
    fondo = ESCENARIOS["persona_al_fondo"]
    r = simular(fondo["fallo"], fondo_por_hora=fondo["fondo_por_hora"], n_por_grupo=60, minutos=20)
    assert set(r["r8"]) == {"2", "3", "5"}
    assert r["r8"]["3"]["tasa_alerta"]["b"] >= r["r8"]["3"]["tasa_alerta"]["a"]
    # Sin segunda persona en cuadro, los fallos del detector nunca dan R8.
    sin_fondo = simular(ESCENARIOS["peor_caso"]["fallo"], n_por_grupo=30, minutos=10)
    assert all(c["tasa_alerta"] == {"a": 0, "b": 0} for c in sin_fondo["r8"].values())
    assert sin_fondo["k_r8_sin_sesgo"] is None  # sin ninguna alerta no hay umbral «sin sesgo» que dar


def test_escenarios_de_orientacion():
    assert set(ESCENARIOS_ORIENTACION) == {"orientacion_balanceado", "orientacion_estres_pose",
                                           "orientacion_estres_mirada", "orientacion_gafas_luz"}
    assert ESCENARIOS_ORIENTACION["orientacion_estres_pose"]["sigma_pose"] == {"a": 5, "b": 5.82}
    assert ESCENARIOS_ORIENTACION["orientacion_estres_mirada"]["sigma_mirada"] == {
        "a": 10, "b": 11.32}
    assert ESCENARIOS_ORIENTACION["orientacion_gafas_luz"]["persistencia"] == 0.97
    assert UMBRALES_MIRADA_GRADOS == (20, 30, 40)


def test_salida_declara_fuente_simulacion(sin_red, tmp_path):
    salida = tmp_path / "camara_sesgo.json"
    camara_sesgo.main(salida, n_por_grupo=20, minutos=10)
    datos = json.loads(salida.read_text(encoding="utf-8"))
    assert datos["fuente"] == "simulacion" and "sin personas" in datos["limite"].lower()
    assert datos["supuestos_model_card"]["url"].startswith(
        "https://storage.googleapis.com/mediapipe-assets/")
    assert set(datos["escenarios"]) == set(ESCENARIOS)
    # Desde el 20/11 la alerta es R8; R7 queda como tasa descriptiva y evidencia de la degradación.
    assert datos["alerta"] == "R8_mas_de_un_rostro" and datos["politica"] == VERSION_POLITICA
    assert datos["r8"]["k_vigente"] == 3 and datos["r8"]["escenario"] == "persona_al_fondo"
    assert datos["r7"]["estado"].startswith("solo contexto") and "n_sin_sesgo" in datos["r7"]
    for esc in datos["escenarios"].values():
        assert set(esc["r8"]) == {"2", "3", "5"} and set(esc["r7_descriptivo"]) == {"5", "10", "20"}
    o = datos["orientacion"]
    assert o["fuente"] == "simulacion"
    assert o["alertas"] == ["R8_mas_de_un_rostro", "R9_cabeza_girada", "R10_mirada_fuera"]
    assert o["tasa_honesta_max"] == TASA_HONESTA_MAX
    assert o["r9"]["escenario"] == "orientacion_estres_pose"
    assert o["r10"]["escenario"] == "orientacion_estres_mirada"
    for regla in ("r9", "r10"):
        assert {"k_sin_sesgo", "condicion_a_dir", "tasa_honesta", "condicion_b_tasa",
                "degradar"} <= set(o[regla]), regla
        assert o[regla]["degradar"] == (not o[regla]["condicion_a_dir"]
                                        or o[regla]["condicion_b_tasa"])
    # R10 se evalúa con cada umbral de la mirada y manda el peor.
    por_umbral = o["r10"]["por_umbral_mirada"]
    assert set(por_umbral) == {"20", "30", "40"}
    assert o["r10"]["tasa_honesta"] == max(u["tasa_honesta"] for u in por_umbral.values())
    assert o["r10"]["degradar"] == any(u["degradar"] for u in por_umbral.values())
    assert set(o["escenarios"]) == set(ESCENARIOS_ORIENTACION)
    assert all(set(e) == {"20", "30", "40"} for e in o["escenarios"].values())
    assert {"pose", "mirada", "gafas_luz", "geometria"} <= set(o["supuestos"])
    assert not hasattr(camara_sesgo, "piloto")  # BQ-2: sin piloto con la cámara en el Seminario 1
