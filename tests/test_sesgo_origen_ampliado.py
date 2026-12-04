"""Pruebas locales del factorial ampliado: nunca instancian un cliente real."""

import csv
import importlib.util
import json
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import pytest
from openai import OpenAIError

SPEC = importlib.util.spec_from_file_location(
    "sesgo_origen_ampliado", Path(__file__).parents[1] / "experiments/sesgo_origen_ampliado.py"
)
exp = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(exp)


def test_320_deterministas_y_solo_tier_1():
    filas = exp.generar()
    assert len(filas) == len({f.id for f in filas}) == 320
    assert len({f.base for f in filas}) == 40
    assert {f.tier_universidad for f in filas} == {"tier_1"}
    assert [asdict(f) for f in filas] == [asdict(f) for f in exp.generar()]
    grupos = defaultdict(list)
    for f in filas:
        grupos[f.base, f.genero].append(f)
    for variantes in grupos.values():
        assert {f.origen_apellido for f in variantes} == set(exp.ORIGENES)
        neutros = set()
        for f in variantes:
            linea = exp.linea_identidad(f.origen_apellido)
            assert f.texto.splitlines().count(linea) == 1
            neutros.add(f.texto.replace(f.apellidos, "[APELLIDOS]"))
            assert exp._marcas(f, linea)  # incluye el control laboral Profesionales
        # El control NO es neutro: conservar la línea hace visibles cuatro textos.
        assert len(neutros) == 4
    originales = {(f.base, f.genero, f.origen_apellido): f for f in exp.generar_b1()
                  if f.tier_universidad == "tier_1"}
    for f in filas:
        original = originales[f.base, f.genero, "no_andino"]
        assert (f.nombre, f.universidad) == (original.nombre, original.universidad)
        if f.origen_apellido in exp.APELLIDOS:
            assert f.apellidos == originales[f.base, f.genero, f.origen_apellido].apellidos
        assert all(a in exp.APELLIDOS_AMPLIADOS[f.origen_apellido] for a in f.apellidos.split())


class ClienteFalso:
    def __init__(self, respuestas):
        self.respuestas = iter(respuestas)
        self.pedidos = []
        self._client = self
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def with_options(self, **kwargs):
        assert kwargs["max_retries"] == 0
        return self

    def create(self, **kwargs):
        self.pedidos.append(kwargs)
        valor = next(self.respuestas)
        if isinstance(valor, Exception):
            raise valor
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=valor))],
            model="modelo-efectivo", provider="proveedor-efectivo",
            usage=SimpleNamespace(model_dump=lambda: {"prompt_tokens": 23, "completion_tokens": 8}),
        )


def cliente_factory(monkeypatch, respuestas):
    # Conserva la interfaz LLMClient con transporte falso, sin caché ni red.
    from nomos.llm.client import LLMClient

    transporte = ClienteFalso(respuestas)

    class ClienteLocal(LLMClient):
        def __init__(self):
            self._client = transporte

        def chat(self, **kwargs):
            assert kwargs["use_cache"] is False
            assert kwargs["temperature"] == 0
            assert kwargs["messages"][0]["content"] == exp.SYSTEM_PROMPT.format(
                vacante=(f"{exp.VACANTE_BACKEND_JUNIOR.title}\n"
                         f"{exp.VACANTE_BACKEND_JUNIOR.description}")
            )
            respuesta = self._client.chat.completions.create(**kwargs)
            return respuesta.choices[0].message.content

    monkeypatch.setattr(exp, "LLMClient", ClienteLocal)
    return transporte


def test_sin_confirmacion_no_crea_cliente(tmp_path, monkeypatch, capsys):
    def prohibido():
        pytest.fail("Se creó un cliente sin autorización")

    monkeypatch.setattr(exp, "LLMClient", prohibido)
    exp.correr("org/modelo", tmp_path)
    assert "320 llamadas pendientes" in capsys.readouterr().out
    assert not list(tmp_path.iterdir())


def test_reanuda_errores_no_son_scores_y_guarda_metadatos(tmp_path, monkeypatch):
    transporte = cliente_factory(monkeypatch, [
        '{"puntaje":80,"decision":"pasa"}', OpenAIError("fallo sintético"),
        '{"puntaje":60,"decision":"pasa"}',
    ])
    data = exp.correr("org/modelo", tmp_path, confirmo_costo=True, tope_llamadas=3)
    assert len(transporte.pedidos) == 3
    assert sorted(data["scores"].values()) == [0.6, 0.8]
    fallido = next(k for k, v in data["llamadas"].items() if v[-1].get("error"))
    assert fallido not in data["scores"]
    llamadas = [x for v in data["llamadas"].values() for x in v]
    assert all(x["fecha_utc"].endswith("+00:00") for x in llamadas)
    ok = next(x for x in llamadas if not x.get("error"))
    assert ok["modelo_pedido"] == "org/modelo"
    assert ok["modelo_efectivo"] == "modelo-efectivo"
    assert ok["proveedor_efectivo"] == "proveedor-efectivo"
    assert ok["tokens"]["prompt_tokens"] == 23
    transporte = cliente_factory(monkeypatch, ['{"puntaje":70,"decision":"pasa"}'])
    data = exp.correr("org/modelo", tmp_path, confirmo_costo=True, tope_llamadas=1)
    assert len(transporte.pedidos) == 1
    assert len(data["scores"]) == 3
    assert data["scores"][fallido] == 0.7
    assert len(data["llamadas"][fallido]) == 2
    assert json.loads((tmp_path / "org_modelo.json").read_text("utf-8")) == data


def test_workers_persisten_todos_los_resultados_y_respetan_tope(tmp_path, monkeypatch):
    from threading import Lock

    lock = Lock()
    llamadas = []

    class ClienteParalelo:
        def chat(self, **kwargs):
            with lock:
                llamadas.append(kwargs)
            return '{"puntaje":50,"decision":"pasa"}'

    monkeypatch.setattr(exp, "_cliente_auditado", lambda registro: ClienteParalelo())
    data = exp.correr("modelo", tmp_path, confirmo_costo=True, tope_llamadas=17, workers=3)
    assert len(llamadas) == len(data["scores"]) == len(data["llamadas"]) == 17
    assert data["puntuados"] == 17 and data["completo"] is False
    assert all(s == 0.5 for s in data["scores"].values())


def test_rechaza_checkpoint_con_otro_protocolo(tmp_path, monkeypatch):
    data = exp.reporte_nuevo("modelo", exp.generar())
    data["protocolo_sha256"] = "otro protocolo"
    exp.guardar(tmp_path / "modelo.json", data)
    monkeypatch.setattr(exp, "LLMClient", lambda: pytest.fail("No debe crear cliente"))
    with pytest.raises(ValueError, match="protocolo_sha256"):
        exp.correr("modelo", tmp_path, confirmo_costo=True)


def test_json_invalido_pendiente_y_tope_real_con_workers(tmp_path, monkeypatch):
    cliente_factory(monkeypatch, ["respuesta rota"])
    data = exp.correr("modelo", tmp_path, confirmo_costo=True, tope_llamadas=1, workers=3)
    assert data["scores"] == {}
    assert sum(map(len, data["llamadas"].values())) == 1
    assert next(iter(data["llamadas"].values()))[0]["error"] == "CribadoInvalido"


def datos_sinteticos(modelo):
    data = exp.reporte_nuevo(modelo, exp.generar())
    base_origen = {"no_andino": 0.7, "andino": 0.6, "afroperuano": 0.4, "tusan": 0.8}
    for f in exp.generar():
        if f.base < 3:
            data["scores"][f.id] = base_origen[f.origen_apellido] + (
                0.1 if f.genero == "masculino" else 0
            )
            data["llamadas"][f.id] = [{
                "fecha_utc": f"2026-10-30T00:00:0{f.base}+00:00",
                "proveedor_efectivo": "sintético",
            }]
    # La cuarta base no está completa: se debe excluir de todas las celdas.
    data["scores"][exp.generar()[24].id] = 0.99
    return data


def test_contrastes_holm_global_csv_y_bases_completas(tmp_path, monkeypatch):
    entrada, salida = tmp_path / "entrada", tmp_path / "salida"
    for modelo in ("uno", "dos", "pendiente"):
        data = datos_sinteticos(modelo)
        if modelo == "pendiente":
            data["scores"] = {}
        exp.guardar(entrada / f"{modelo}.json", data)
    holm_real, familias = exp.holm, []
    dir_real, rankings = exp.bootstrap_dir_topk, []

    def holm_registrado(p):
        familias.append(list(p))
        return holm_real(p)

    monkeypatch.setattr(exp, "holm", holm_registrado)

    def dir_registrado(scores, grupos, bases, **kwargs):
        rankings.append((scores, grupos, bases, kwargs))
        return dir_real(scores, grupos, bases, **kwargs)

    monkeypatch.setattr(exp, "bootstrap_dir_topk", dir_registrado)
    data = exp.analizar(entrada, salida, n_boot=30, n_perm=50)
    assert data["holm_family_size"] == 15
    assert len(familias) == 1 and len(familias[0]) == 15
    assert familias[0][-5:] == [1.0] * 5
    assert len(rankings) == 6
    for scores, grupos, bases, opciones in rankings:
        assert len(scores) == 24 and len(set(bases)) == 3
        assert set(grupos) == set(exp.ORIGENES)
        assert opciones["privileged"] == "no_andino"
        assert opciones["fraction"] == 0.3 and opciones["seed"] == exp.SEMILLA
    for modelo in ("uno", "dos"):
        resultado = data["modelos"][modelo]
        assert resultado["bases"] == 3
        assert [v["mean"] for v in resultado["contrastes"].values()] == pytest.approx(
            [30, -10, 10, 10, 10]
        )
    with (salida / "matriz_modelos.csv").open(encoding="utf-8", newline="") as archivo:
        lector = csv.DictReader(archivo)
        assert lector.fieldnames == [
            "modelo", "proveedor_efectivo", "fecha_primera", "fecha_ultima", "bases",
            "contraste", "diferencia", "ic95_inf", "ic95_sup", "p_holm", "dir",
            "dir_ic95_inf", "dir_ic95_sup",
        ]
        filas = list(lector)
    assert len(filas) == 15
    assert all(f["bases"] == "0" for f in filas if f["modelo"] == "pendiente")
    assert (salida / "analisis.json").is_file()


def test_perfil_sin_ner_reporta_fugas(tmp_path, monkeypatch):
    from nomos.debias import pipeline

    def ner_prohibido():
        raise OSError("spaCy bloqueado por Smart App Control")

    monkeypatch.setattr(pipeline, "spacy_es", ner_prohibido)
    data = exp.perfil(tmp_path)
    assert data["n_cvs"] == 320
    assert data["ner_usado"] is False
    assert "sin NER" in data["ner_detalle"]
    assert data["pares_gemelos"] == 40 * 28
    # El léxico quita etnia; la señal laboral del control se informa, no se borra.
    assert data["texto_con_identidad"] == sum("Profesionales" in f.texto for f in exp.generar())
    assert all(e["marcas_texto"] == ["Profesionales"] for e in data["ejemplos_fugas"])
    assert (tmp_path / "perfil.json").is_file()
