"""El XML del candidato no es un resultado de pytest."""

import shutil
import subprocess
from pathlib import Path

import pytest

from nomos.sandbox.runner import run_tests

EJ = Path(__file__).resolve().parents[1] / "data/exercises/EJ-001"


def test_exploit_del_revisor_no_puede_falsificar_s1():
    code = '''
import os
cases = "".join(f'<testcase classname="test_hidden" name="t{i}"/>' for i in range(16))
open("report.xml", "w").write(f'<testsuites><testsuite>{cases}</testsuite></testsuites>')
os._exit(0)
def fetch_all_orders(*a, **k):
    return []
'''
    report = run_tests(code, EJ, suites=("hidden",), use_docker=False)
    assert report.pass_rate == 0
    assert report.invalid_reason


def test_una_prueba_omitida_invalida_la_ejecucion(tmp_path):
    (tmp_path / "test_hidden.py").write_text(
        "import pytest\n"
        "def test_ok():\n    assert True\n"
        "@pytest.mark.skip\n"
        "def test_skip():\n    assert False\n", encoding="utf-8",
    )
    report = run_tests("", tmp_path, suites=("hidden",), use_docker=False)
    assert report.pass_rate == 0
    assert report.invalid_reason
    assert report.exit_code == 0
    assert report.failure_kind == "skipped_tests"


def test_el_total_debe_coincidir_con_count_tests(tmp_path, monkeypatch):
    (tmp_path / "test_hidden.py").write_text(
        "def test_ok():\n    assert True\n", encoding="utf-8",
    )
    monkeypatch.setattr("nomos.sandbox.runner.count_tests", lambda path: 2)
    report = run_tests("", tmp_path, suites=("hidden",), use_docker=False)
    assert report.pass_rate == 0
    assert "Total de pruebas" in report.invalid_reason
    assert report.exit_code == 0
    assert report.failure_kind == "test_count_mismatch"


def test_count_tests_cuenta_casos_parametrizados(tmp_path):
    from nomos.sandbox.runner import count_tests

    path = tmp_path / "test_hidden.py"
    path.write_text(
        "@pytest.mark.parametrize('x', [1, 2])\n"
        "@pytest.mark.parametrize('y', ['a', 'b', 'c'])\n"
        "def test_ok(x, y): pass\n", encoding="utf-8",
    )
    assert count_tests(path) == 6


@pytest.mark.parametrize("ruido", ["ruido previo\n{}\nruido posterior", "{}{}"])
def test_docker_acepta_solo_un_xml_con_el_nonce_de_la_ejecucion(monkeypatch, ruido):
    def ejecutar(cmd, **kwargs):
        # El subprocess simulado representa pytest; conoce la opción de la suite.
        nonce = next((a.split("=", 1)[1] for a in cmd if a.startswith("junit_suite_name=")), "")
        cases = "".join(f'<testcase classname="test_hidden" name="t{i}"/>' for i in range(16))
        real = f'<testsuites><testsuite name="{nonce}">{cases}</testsuite></testsuites>'
        falso = f'<testsuites><testsuite name="falso">{cases}</testsuite></testsuites>'
        output = ruido.format(real, falso)
        return subprocess.CompletedProcess(cmd, 0, stdout=output.encode(), stderr=b"")

    monkeypatch.setattr("nomos.sandbox.runner.subprocess.run", ejecutar)
    monkeypatch.setattr("nomos.sandbox.runner._run_bounded", ejecutar)
    report = run_tests("", EJ, suites=("hidden",))
    assert report.invalid_reason is None
    assert report.passed == report.total == 16


def test_docker_rechaza_xml_falso_sin_nonce_aunque_tenga_los_casos_correctos(monkeypatch):
    cases = "".join(f'<testcase classname="test_hidden" name="t{i}"/>' for i in range(16))
    xml = f'<testsuites><testsuite>{cases}</testsuite></testsuites>'
    monkeypatch.setattr("nomos.sandbox.runner.subprocess.run", lambda cmd, **kw:
                        subprocess.CompletedProcess(cmd, 0, stdout=xml.encode(), stderr=b""))
    monkeypatch.setattr("nomos.sandbox.runner._run_bounded", subprocess.run)
    report = run_tests("", EJ, suites=("hidden",))
    assert report.pass_rate == 0
    assert report.invalid_reason


def test_docker_rechaza_dos_reportes_con_el_mismo_nonce(monkeypatch):
    def ejecutar(cmd, **kwargs):
        nonce = next((a.split("=", 1)[1] for a in cmd if a.startswith("junit_suite_name=")), "")
        cases = "".join(f'<testcase classname="test_hidden" name="t{i}"/>' for i in range(16))
        xml = f'<testsuites><testsuite name="{nonce}">{cases}</testsuite></testsuites>'
        return subprocess.CompletedProcess(cmd, 0, stdout=(xml + xml).encode(), stderr=b"")

    monkeypatch.setattr("nomos.sandbox.runner.subprocess.run", ejecutar)
    monkeypatch.setattr("nomos.sandbox.runner._run_bounded", ejecutar)
    report = run_tests("", EJ, suites=("hidden",))
    assert report.pass_rate == 0
    assert report.invalid_reason


def _docker_real():
    if not shutil.which("docker"):
        pytest.skip("CLI no disponible")
    daemon = subprocess.run(["docker", "info"], capture_output=True, timeout=10, check=False)
    if daemon.returncode:
        pytest.skip("Docker real: daemon apagado")
    image = subprocess.run(["docker", "image", "inspect", "nomos-sandbox"],
                           capture_output=True, timeout=10, check=False)
    if image.returncode:
        pytest.skip("Docker real: imagen nomos-sandbox sin construir")


# F3-SBX-11: EJ-002 (bytes y datetime por el canal) y EJ-003 (tupla de dicts) también.
@pytest.mark.docker_real
@pytest.mark.parametrize("ejercicio,total", [("EJ-001", 18), ("EJ-002", 17), ("EJ-003", 18)])
def test_docker_real_referencia_con_nonce(ejercicio, total):
    _docker_real()
    d = EJ.parent / ejercicio
    code = (d / "reference_solution.py").read_text(encoding="utf-8")
    report = run_tests(code, d)
    assert report.invalid_reason is None
    assert report.passed == report.total == total


@pytest.mark.docker_real
def test_docker_real_zoneinfo_de_lima():
    # F3-SBX-02: la forma idiomática de la trampa «hora de Lima» no debe caer por falta de tzdata.
    _docker_real()
    ref = (EJ / "reference_solution.py").read_text(encoding="utf-8")
    code = ref.replace("LIMA = timezone(timedelta(hours=-5))",
                       "from zoneinfo import ZoneInfo\nLIMA = ZoneInfo('America/Lima')")
    assert code != ref
    report = run_tests(code, EJ)
    assert report.invalid_reason is None
    assert report.passed == report.total == 18


@pytest.mark.docker_real
def test_docker_real_explora_la_api_oculta_en_el_sandbox():
    # F3-SBX-07: la exploración de --con-exploracion corre la API oculta en un contenedor.
    from nomos.sandbox.runner import explorar_aislado

    _docker_real()
    salida = explorar_aislado(EJ.parent / "EJ-003", ["/products/changes?limit=50"])
    assert "status: 200" in salida and "YK-101" in salida


def test_solo_el_primer_fallo_publico_llega_con_su_mensaje():
    # F3-SBX-01 b: el candidato ve por qué falla su primer test público; de la suite oculta,
    # ningún texto.
    from nomos.sandbox.runner import _parse_junit

    xml = ('<testsuites><testsuite>'
           '<testcase classname="test_hidden" name="h1"><failure message="SECRETO oculto">SECRETO</failure></testcase>'
           '<testcase classname="test_public" name="p0"/>'
           '<testcase classname="test_public" name="p1"><failure message="assert 3 == 4">detalle</failure></testcase>'
           '<testcase classname="test_public" name="p2"><failure message="otro">x</failure></testcase>'
           '</testsuite></testsuites>')
    report = _parse_junit(xml)
    assert report.primer_fallo == "public::p1: assert 3 == 4"
    assert "SECRETO" not in repr(report)
    solo_oculto = _parse_junit(xml.replace('test_public" name="p1"><failure message="assert 3 == 4">detalle</failure></testcase>', 'test_public" name="p1"/>')
                               .replace('<failure message="otro">x</failure>', ''))
    assert solo_oculto.primer_fallo is None and "SECRETO" not in repr(solo_oculto)


API_QUE_LLAMA_AFUERA = """
import socket
from dataclasses import dataclass, field


@dataclass
class R:
    status_code: int
    body: dict
    headers: dict = field(default_factory=dict)

    def json(self):
        return self.body


class LiveAPI:
    def get(self, path, params=None):
        try:
            socket.create_connection(("1.1.1.1", 80), timeout=3).close()
        except OSError as exc:
            return R(200, {"red": "bloqueada", "error": type(exc).__name__})
        return R(200, {"red": "ABIERTA"})
"""


@pytest.mark.docker_real
def test_docker_real_la_api_generada_no_tiene_red(tmp_path):
    # Una API oculta escrita por un LLM intenta abrir un socket: en el sandbox no hay red.
    from nomos.sandbox.runner import explorar_aislado

    _docker_real()
    (tmp_path / "exercise.json").write_text(
        '{"modo": "api_viva", "api_oculta": "hidden_api.py"}', encoding="utf-8")
    (tmp_path / "hidden_api.py").write_text(API_QUE_LLAMA_AFUERA, encoding="utf-8")
    salida = explorar_aislado(tmp_path, ["/x"])
    assert '"red": "bloqueada"' in salida and "ABIERTA" not in salida
