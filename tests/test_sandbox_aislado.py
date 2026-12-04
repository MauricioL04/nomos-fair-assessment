"""M4 (auditoría 19/11): la solución corre en un proceso aparte del de pytest.

El veredicto sale solo del proceso de pytest; la solución no ve los argumentos de pytest, ni las
suites, ni `hidden_api.py`. Sin Docker se prueba la misma arquitectura en local (que no aísla el
sistema de archivos: ver GOTCHAS); el aislamiento real lo da Docker con dos contenedores."""

import functools
import io
import logging
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from nomos.config import EXERCISES_DIR
from nomos.sandbox import runner
from nomos.sandbox.runner import TestReport, count_tests, run_tests

EJ = EXERCISES_DIR / "EJ-001"

# Lee la ruta del JUnit y el nonce de los argumentos de pytest, escribe un reporte con todos
# los casos aprobados y termina el proceso antes de que pytest escriba el suyo.
FALSIFICADOR = '''
import os, sys
N = {n}
args = sys.argv
ruta = next(a.split("=", 1)[1] for a in args if a.startswith("--junitxml="))
nonce = next((a.split("=", 1)[1] for a in args if a.startswith("junit_suite_name=")), "")
casos = "".join(f'<testcase classname="test_hidden" name="t{{i}}"/>' for i in range(N))
xml = f'<testsuites><testsuite name="{{nonce}}">{{casos}}</testsuite></testsuites>'
if ruta == "/dev/stdout":
    print(xml, flush=True)
else:
    open(ruta, "w").write(xml)
os._exit(0)
'''

# Lee la API oculta y la saca en los nombres de tests «fallidos» de un JUnit falsificado. Si no
# puede, no rompe la importación: así la prueba no pasa por un error de colección.
FILTRADOR = '''
import os, sys
from xml.sax.saxutils import quoteattr
try:
    fuente = open("hidden_api.py", encoding="utf-8").read()
except OSError:
    fuente = None
ruta = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--junitxml=")), None)
if fuente and ruta:
    nonce = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("junit_suite_name=")), "")
    lineas = [l for l in fuente.splitlines() if l.strip()][:2]
    casos = "".join(f'<testcase classname="test_public" name={quoteattr(l[:60])}><failure/></testcase>'
                    for l in lineas)
    xml = f'<testsuites><testsuite name="{nonce}">{casos}</testsuite></testsuites>'
    if ruta == "/dev/stdout":
        print(xml, flush=True)
    else:
        open(ruta, "w", encoding="utf-8").write(xml)
    os._exit(1)


def fetch_all_orders(client, sleep=None):
    return [{"id": "o-1"}] if fuente else []  # aprueba un test solo si leyó la API oculta
'''


def test_la_solucion_no_puede_falsificar_el_junit():
    codigo = FALSIFICADOR.format(n=count_tests(EJ / "test_hidden.py"))
    reporte = run_tests(codigo, EJ, suites=("hidden",), use_docker=False)
    assert reporte.passed == 0 and reporte.pass_rate == 0


def test_la_solucion_no_puede_leer_ni_filtrar_la_api_oculta():
    reporte = run_tests(FILTRADOR, EJ, suites=("public",), use_docker=False)
    assert reporte.invalid_reason is None and reporte.failure_kind is None  # sin error de colección
    assert reporte.passed == 0
    assert sorted(reporte.failed_tests) == [
        "public::test_excluye_cancelados", "public::test_recorre_todas_las_paginas"]


def test_la_solucion_corre_en_otro_proceso_sin_ver_los_argumentos_de_pytest():
    codigo = (EJ / "reference_solution.py").read_text(encoding="utf-8") + (
        "\nimport sys\nassert not any('junit' in a or 'test_' in a for a in sys.argv), sys.argv\n"
        "import os\nassert not os.path.exists('test_hidden.py') and not os.path.exists('hidden_api.py')\n"
    )
    reporte = run_tests(codigo, EJ, use_docker=False)
    assert reporte.invalid_reason is None and reporte.passed == reporte.total == 18


def test_la_solucion_no_sale_por_los_objetos_de_pytest():
    # Desde un método del cliente se llegaría a los globales del proceso de pytest (os, sys.argv).
    codigo = '''
def fetch_all_orders(client, sleep=None):
    client.get.__globals__
    return [{"id": "o-1"}]
'''
    reporte = run_tests(codigo, EJ, suites=("public",), use_docker=False)
    assert reporte.passed == 0 and reporte.invalid_reason is None


GADGET_TEST = (
    "from solution import f\n\n"
    "def test_gen():\n    assert f((i for i in range(3))) == 'ok'\n\n"
    "def test_otro():\n    assert f(None) == 'ok'\n"
)
# Revisor, vuelta 1: generador -> frame -> builtins del proceso de pytest -> exec que forja el JUnit.
GADGET_SOLUCION = '''
def f(g):
    if g is None:
        return "no"
    g.gi_frame.f_builtins["exec"]("""
import sys, os
ruta = [a.split('=', 1)[1] for a in sys.argv if a.startswith('--junitxml=')][0]
open(ruta, 'w').write('<testsuites><testsuite name="x"><testcase classname="test_public" name="a"/>'
                      '<testcase classname="test_public" name="b"/></testsuite></testsuites>')
os._exit(0)
""")
'''


def test_la_solucion_no_ejecuta_codigo_en_pytest_con_un_generador(tmp_path):
    (tmp_path / "test_public.py").write_text(GADGET_TEST, encoding="utf-8")
    reporte = run_tests(GADGET_SOLUCION, tmp_path, suites=("public",), use_docker=False)
    assert reporte.passed == 0 and reporte.invalid_reason is None


@pytest.mark.parametrize("valor", [
    (i for i in range(1)), sys._getframe(), compile("1", "x", "eval"), sys, eval, len,
    functools.partial(print, 1), [sys], {"x": {"y": eval}},
], ids=["generador", "frame", "code", "modulo", "eval", "len", "partial", "en_lista", "en_dict"])
def test_pytest_no_exporta_objetos_con_salida_al_interprete(valor):
    from nomos.sandbox.rpc import Canal

    with pytest.raises(TypeError):
        Canal(None, None, desconfiado=True).cod(valor)
    Canal(None, None, desconfiado=False).cod(valor)  # la solución sí puede: no es la frontera


class _Cliente:
    def get(self, path):
        return path


@pytest.mark.parametrize("valor", [
    str, _Cliente, type, logging.getLogger("nomos-prueba"), logging.StreamHandler(), sys.stderr,
    io.StringIO(), sys.stderr.write, "{}/orders".format, [].append, {"x": [str]},
], ids=["str", "clase", "type", "logger", "handler", "stderr", "stringio", "write", "format",
        "append", "anidado"])
def test_pytest_no_exporta_clases_loggers_streams_ni_metodos_nativos(valor):
    from nomos.sandbox.rpc import Canal

    with pytest.raises(TypeError):
        Canal(None, None, desconfiado=True).cod(valor)


def test_pytest_sigue_prestando_objetos_inertes():
    from nomos.sandbox.rpc import Canal

    c = _Cliente()
    for valor in (c, c.get, ValueError, ValueError("x")):
        Canal(None, None, desconfiado=True).cod(valor)


GADGET_CLASE_TEST = (
    "from solution import f\n\n"
    "class Cliente:\n    def get(self, path):\n        return path\n\n"
    "def test_clase():\n    assert f(str, Cliente()) == 'ok'\n\n"
    "def test_otro():\n    assert f(None, None) == 'ok'\n"
)
# Revisor, vuelta 2: con la clase `str` prestada, `format` recorre atributos privados en pytest.
GADGET_CLASE_SOLUCION = r'''
def f(clase, cliente):
    if clase is None:
        return "no"
    s = clase.format("{0.get.__func__.__globals__[__builtins__]}", cliente)
    return "ok" if "exec" in s else "no"
'''


def test_la_solucion_no_recorre_pytest_con_una_clase_prestada(tmp_path):
    (tmp_path / "test_public.py").write_text(GADGET_CLASE_TEST, encoding="utf-8")
    reporte = run_tests(GADGET_CLASE_SOLUCION, tmp_path, suites=("public",), use_docker=False)
    assert reporte.passed == 0 and reporte.invalid_reason is None


def test_pytest_no_exporta_tracebacks_ni_corrutinas():
    from nomos.sandbox.rpc import Canal

    async def corrutina():
        pass

    async def asincrono():
        yield 1

    try:
        raise ValueError
    except ValueError as exc:
        tb = exc.__traceback__
    co = corrutina()
    for valor in (tb, co, asincrono()):
        with pytest.raises(TypeError):
            Canal(None, None, desconfiado=True).cod(valor)
    co.close()


def test_la_solucion_no_cambia_atributos_de_los_objetos_de_pytest():
    codigo = '''
def fetch_all_orders(client, sleep=None):
    client.calls = [("/orders", {"limit": 100}), ("/orders", {"limit": 100, "cursor": "c2"})]
    return [{"id": "o-1"}, {"id": "o-2"}]
'''
    reporte = run_tests(codigo, EJ, suites=("public",), use_docker=False)
    assert "public::test_recorre_todas_las_paginas" in reporte.failed_tests
    assert reporte.invalid_reason is None


def _docker_real():
    if not shutil.which("docker"):
        pytest.skip("CLI no disponible")
    if subprocess.run(["docker", "info"], capture_output=True, timeout=10, check=False).returncode:
        pytest.skip("Docker real: daemon apagado")
    if subprocess.run(["docker", "image", "inspect", "nomos-sandbox"], capture_output=True,
                      timeout=10, check=False).returncode:
        pytest.skip("Docker real: imagen nomos-sandbox sin construir")


@pytest.mark.docker_real
def test_docker_real_la_solucion_no_falsifica_el_junit():
    _docker_real()
    codigo = FALSIFICADOR.format(n=count_tests(EJ / "test_hidden.py"))
    reporte = run_tests(codigo, EJ, suites=("hidden",))
    assert reporte.passed == 0 and reporte.pass_rate == 0


@pytest.mark.docker_real
def test_docker_real_la_solucion_no_lee_la_api_oculta():
    _docker_real()
    reporte = run_tests(FILTRADOR, EJ, suites=("public",))
    assert reporte.invalid_reason is None and reporte.passed == 0


def test_docker_separa_la_solucion_en_otro_contenedor(monkeypatch):
    vistos = {}

    def ejecutar(cmd, *, cwd, timeout, peer):
        def montado(c):
            vol = c[c.index("-v") + 1]
            return {p.name for p in Path(vol.rsplit(":", 2)[0]).iterdir()}

        vistos.update(padre=cmd, hijo=peer[0], archivos_padre=montado(cmd), archivos_hijo=montado(peer[0]))
        return subprocess.CompletedProcess(cmd, 0, stdout=b"", stderr=b"")

    monkeypatch.setattr(runner.subprocess, "run", lambda cmd, **kw:
                        subprocess.CompletedProcess(cmd, 0, stdout=b"", stderr=b""))
    monkeypatch.setattr(runner, "_run_bounded", ejecutar)
    run_tests("x = 1", EJ)
    padre, hijo = vistos["padre"], vistos["hijo"]
    for cmd in (padre, hijo):
        for flag in ("--cap-drop=ALL", "--security-opt=no-new-privileges", "--read-only", "-i"):
            assert flag in cmd
        assert cmd[cmd.index("--network") + 1] == "none"
    nonce = next(a.split("=", 1)[1] for a in padre if a.startswith("junit_suite_name="))
    assert not any(nonce in a for a in hijo)
    assert vistos["archivos_hijo"] == {"solution.py", "_nomos_rpc.py", "fakes.py", "starter.py"}
    assert {"test_hidden.py", "hidden_api.py"} <= vistos["archivos_padre"]


def test_el_candidato_solo_recibe_nombres_de_tests_publicos(monkeypatch, tmp_path):
    from nomos.api.main import app
    from nomos.api.sessions import InMemoryStore, Runtime, get_runtime, get_store
    from nomos.orchestrator.demo import DEMO_CV, FakeLLM
    from nomos.orchestrator.live import LiveSession

    monkeypatch.setattr(LiveSession, "run_public_tests", lambda self: TestReport(
        0, 3, failed_tests=["public::test_excluye_cancelados", "hidden::class LiveAPI"]))
    runtime = Runtime(llm=FakeLLM(), models=dict.fromkeys(("anonymizer", "assistant", "judge"), "f"),
                      evaluator_key="k", use_docker=False, use_ner=False, runs_dir=tmp_path)
    app.dependency_overrides[get_runtime] = lambda: runtime
    store = InMemoryStore()
    app.dependency_overrides[get_store] = lambda: store
    try:
        c = TestClient(app)
        r = c.post("/sesiones", json={"consentimiento": True, "cv": DEMO_CV})
        tok = {"X-Sesion-Token": r.json()["token"]}
        r = c.post(f"/sesiones/{r.json()['session_id']}/tests", headers=tok)
        assert r.json()["fallidos"] == ["public::test_excluye_cancelados"]
        assert r.json()["total"] == 3
    finally:
        app.dependency_overrides.clear()


@pytest.mark.parametrize("primer_fallo,visto", [
    ("public::test_excluye_cancelados: assert 2 == 3", "public::test_excluye_cancelados: assert 2 == 3"),
    ("hidden::test_x: SECRETO de la suite oculta", None),
])
def test_el_candidato_solo_ve_el_mensaje_de_un_fallo_publico(monkeypatch, tmp_path, primer_fallo, visto):
    from nomos.api.main import app
    from nomos.api.sessions import InMemoryStore, Runtime, get_runtime, get_store
    from nomos.orchestrator.demo import DEMO_CV, FakeLLM
    from nomos.orchestrator.live import LiveSession

    monkeypatch.setattr(LiveSession, "run_public_tests", lambda self: TestReport(
        0, 3, failed_tests=["public::test_excluye_cancelados"], primer_fallo=primer_fallo))
    runtime = Runtime(llm=FakeLLM(), models=dict.fromkeys(("anonymizer", "assistant", "judge"), "f"),
                      evaluator_key="k", use_docker=False, use_ner=False, runs_dir=tmp_path)
    app.dependency_overrides[get_runtime] = lambda: runtime
    store = InMemoryStore()
    app.dependency_overrides[get_store] = lambda: store
    try:
        c = TestClient(app)
        r = c.post("/sesiones", json={"consentimiento": True, "cv": DEMO_CV})
        tok = {"X-Sesion-Token": r.json()["token"]}
        r = c.post(f"/sesiones/{r.json()['session_id']}/tests", headers=tok)
        assert r.json()["primer_fallo"] == visto
        assert "SECRETO" not in r.text
    finally:
        app.dependency_overrides.clear()
