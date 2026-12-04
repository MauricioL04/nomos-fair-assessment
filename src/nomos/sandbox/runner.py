"""Ejecución aislada del código del candidato contra los tests del ejercicio (parte de S1).

El código del candidato es código ajeno: se ejecuta en un contenedor Docker sin red,
con memoria, CPU y procesos limitados. El modo local (`use_docker=False`) existe solo
para verificar soluciones de referencia propias durante el desarrollo.
"""

from __future__ import annotations

import ast
import json
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import xml.etree.ElementTree as ET
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from nomos.exercises.live_api import hidden_api_file

SANDBOX_IMAGE = "nomos-sandbox"
RPC_FILE = Path(__file__).with_name("rpc.py")
EXPLORAR_FILE = Path(__file__).parents[1] / "exercises" / "explorar.py"
# Lo que los tests importan como `solution`: cada nombre se pide al proceso de la solución.
SOLUCION_SUSTITUTA = "from _nomos_rpc import modulo_solucion as __getattr__  # noqa: F401\n"
MAX_OUTPUT_BYTES = 1_048_576
SUITE_FILES = {"public": "test_public.py", "hidden": "test_hidden.py"}
# starter.py también: el candidato lo ve y puede importar de él (p. ej. las excepciones).
SUPPORT_FILES = ("fakes.py", "starter.py")
FailureKind = Literal[
    "timeout", "collection_error", "process_error", "launch_error", "invalid_report",
    "skipped_tests", "test_count_mismatch", "output_limit",
]


class InfrastructureError(RuntimeError):
    """El entorno no permite evaluar: no es un fallo del candidato."""

    def __init__(self, message, *, failure_kind="launch_error", exit_code=None):
        super().__init__(message)
        self.failure_kind = failure_kind
        self.exit_code = exit_code


class OutputLimitError(RuntimeError):
    pass


def _puente(origen, destino):
    """Copia el canal entre pytest y la solución; si el destino murió, sigue drenando el origen."""
    vivo = True
    while chunk := origen.read1(65_536):
        if vivo:
            try:
                destino.write(chunk)
                destino.flush()
            except (OSError, ValueError):
                vivo = False
    try:
        destino.close()
    except (OSError, ValueError):
        pass


def _run_bounded(cmd, *, cwd, timeout, peer):
    """`cmd` es pytest y `peer` = (comando, cwd) la solución; se hablan por stdin/stdout a
    través de este proceso. El veredicto sale solo del stderr de pytest, drenado sin acumular más
    de 1 MiB (mata la CLI al excederlo). La salida de la solución se descarta."""
    proc = subprocess.Popen(cmd, cwd=cwd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE)
    try:
        hijo = subprocess.Popen(peer[0], cwd=peer[1], stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    except OSError:
        proc.kill()
        proc.wait(timeout=5)
        raise
    for origen, destino in ((proc.stdout, hijo.stdin), (hijo.stdout, proc.stdin)):
        threading.Thread(target=_puente, args=(origen, destino), daemon=True).start()
    output = bytearray()
    exceeded = threading.Event()

    def read():
        while chunk := proc.stderr.read(65_536):
            room = MAX_OUTPUT_BYTES - len(output)
            output.extend(chunk[:room])
            if len(chunk) > room:
                exceeded.set()
                proc.kill()
                break

    reader = threading.Thread(target=read, daemon=True)
    reader.start()
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)
        raise
    finally:
        hijo.kill()
        hijo.wait(timeout=5)
        reader.join(timeout=2)
        if not reader.is_alive():
            proc.stderr.close()
    if exceeded.is_set():
        raise OutputLimitError("Salida del sandbox excede 1 MiB")
    return subprocess.CompletedProcess(cmd, proc.returncode, stdout=bytes(output), stderr=b"")


@contextmanager
def _carpeta_temporal(prefix: str):
    """Como `TemporaryDirectory`, pero reintenta el borrado: en Windows, con la máquina cargada,
    la carpeta de un proceso recién terminado puede seguir tomada un momento (WinError 32)."""
    path = Path(tempfile.mkdtemp(prefix=prefix))
    try:
        yield path
    finally:
        for intento in range(10):
            try:
                shutil.rmtree(path)
                break
            except FileNotFoundError:
                break
            except PermissionError:
                if intento == 9:
                    raise
                time.sleep(0.2)


def _execute(cmd, *, cwd, timeout, containers, peer):
    try:
        return _run_bounded(cmd, cwd=cwd, timeout=timeout, peer=peer)
    finally:
        for container in containers:
            # Matar la CLI no basta: también hay que detener el contenedor remoto.
            try:
                subprocess.run(["docker", "rm", "-f", container], stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL, timeout=10, check=False)
            except (OSError, subprocess.TimeoutExpired) as exc:
                raise InfrastructureError("No se pudo limpiar el contenedor Docker") from exc


@dataclass
class TestReport:
    __test__ = False  # no es una clase de tests de pytest

    passed: int
    total: int
    by_suite: dict[str, tuple[int, int]] = field(default_factory=dict)  # suite -> (pasados, total)
    failed_tests: list[str] = field(default_factory=list)  # "suite::nombre_del_test"
    timed_out: bool = False
    invalid_reason: str | None = None
    exit_code: int | None = None
    failure_kind: FailureKind | None = None
    # «public::nombre: mensaje» del primer test público que falla. Nunca texto de otra suite.
    primer_fallo: str | None = None

    @property
    def pass_rate(self) -> float:
        return self.passed / self.total if self.total and not self.invalid_reason else 0.0


def count_tests(path: Path) -> int:
    """Casos previstos: funciones test_ y parametrizaciones literales, sin importar la suite."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    total = 0
    for node in tree.body:
        if not isinstance(node, ast.FunctionDef) or not node.name.startswith("test_"):
            continue
        cases = 1
        for decorator in node.decorator_list:
            if (isinstance(decorator, ast.Call) and isinstance(decorator.func, ast.Attribute)
                    and decorator.func.attr == "parametrize"):
                values = decorator.args[1] if len(decorator.args) > 1 else next(
                    kw.value for kw in decorator.keywords if kw.arg == "argvalues"
                )
                if not isinstance(values, (ast.List, ast.Tuple)):
                    raise ValueError(f"Parametrización no literal en {path}:{node.lineno}")
                cases *= len(values.elts)
        total += cases
    return total


MAX_PRIMER_FALLO = 500


def _parse_junit(xml: str) -> TestReport:
    root = ET.fromstring(xml)
    by_suite: dict[str, list[int]] = {}
    failed: list[str] = []
    primer_fallo = None
    for case in root.iter("testcase"):
        module = case.get("classname", "").split(".")[0]
        suite = next((s for s, f in SUITE_FILES.items() if f.removesuffix(".py") == module), module)
        if any(child.tag == "skipped" for child in case):
            return TestReport(
                0, 0, invalid_reason="La suite omitió pruebas", failure_kind="skipped_tests",
            )
        ok = not any(child.tag in {"failure", "error"} for child in case)
        if not ok:
            failed.append(f"{suite}::{case.get('name')}")
            if suite == "public" and primer_fallo is None:
                fallo = next(c for c in case if c.tag in {"failure", "error"})
                mensaje = (fallo.get("message") or fallo.text or "").strip()
                primer_fallo = f"public::{case.get('name')}: {mensaje}"[:MAX_PRIMER_FALLO]
        counts = by_suite.setdefault(suite, [0, 0])
        counts[0] += int(ok)
        counts[1] += 1
    passed = sum(c[0] for c in by_suite.values())
    total = sum(c[1] for c in by_suite.values())
    return TestReport(passed, total, {s: (c[0], c[1]) for s, c in by_suite.items()}, failed,
                      primer_fallo=primer_fallo)


def comprobar_docker() -> None:
    """Daemon encendido e imagen construida; si no, `InfrastructureError` (antes de gastar nada)."""
    try:
        daemon = subprocess.run(
            ["docker", "info", "--format", "{{.ServerVersion}}"],
            capture_output=True, timeout=10, check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise InfrastructureError("Docker no está disponible") from exc
    if daemon.returncode:
        raise InfrastructureError("Docker no está disponible: inicie el daemon y reintente",
                                  failure_kind="process_error", exit_code=daemon.returncode)
    try:
        image = subprocess.run(
            ["docker", "image", "inspect", SANDBOX_IMAGE],
            capture_output=True, timeout=10, check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise InfrastructureError("No se pudo comprobar la imagen Docker") from exc
    if image.returncode:
        raise InfrastructureError(f"La imagen Docker {SANDBOX_IMAGE} no está disponible",
                                  failure_kind="process_error", exit_code=image.returncode)


def _docker(container: str, carpeta: Path, args: list[str]) -> list[str]:
    """`docker run` sin red, sin privilegios, con recursos limitados y la carpeta de solo lectura."""
    return [
        "docker", "run", "-i", "--rm", "--name", container,
        "--cap-drop=ALL", "--security-opt=no-new-privileges",
        "--network", "none",
        "--memory", "256m",
        "--cpus", "1",
        "--pids-limit", "64",
        "--read-only", "--tmpfs", "/tmp:rw,noexec,nosuid,size=64m",
        "-v", f"{carpeta}:/work:ro",
        "-w", "/work",
        SANDBOX_IMAGE, "python", *args,
    ]


# Corre dentro del contenedor: solo stdlib, `explorar.py` y la API oculta.
_EXPLORAR = ("import importlib, json, sys; from explorar import formatear; "
             "print(formatear(importlib.import_module(sys.argv[1]).LiveAPI(), "
             "json.loads(sys.argv[2])))")


def explorar_aislado(exercise_dir: Path, pedidos: list[str], *, timeout: int = 60) -> str:
    """La salida de `explorar` con la API oculta corriendo en un contenedor sin red.

    Su código puede venir de un LLM (variantes): no se ejecuta en el proceso del anfitrión.
    """
    nombre = hidden_api_file(exercise_dir)
    if nombre is None:
        raise ValueError(f"{exercise_dir.name} no es un ejercicio de modo API viva")
    comprobar_docker()
    with _carpeta_temporal("nomos-exp-") as carpeta:
        shutil.copy(exercise_dir / nombre, carpeta / nombre)
        shutil.copy(EXPLORAR_FILE, carpeta / "explorar.py")
        container = "nomos-exp-" + secrets.token_hex(16)
        cmd = _docker(container, carpeta,
                      ["-B", "-c", _EXPLORAR, Path(nombre).stem, json.dumps(pedidos)])
        try:
            proc = subprocess.run(cmd, capture_output=True, timeout=timeout, check=False)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise InfrastructureError(f"No se pudo explorar la API en el sandbox: {exc}") from exc
        finally:
            subprocess.run(["docker", "rm", "-f", container], stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL, timeout=10, check=False)
    if proc.returncode or len(proc.stdout) > MAX_OUTPUT_BYTES:
        raise InfrastructureError(
            f"La exploración en el sandbox falló (código {proc.returncode}): "
            f"{proc.stderr.decode('utf-8', 'replace')[-500:]}",
            failure_kind="process_error", exit_code=proc.returncode)
    return proc.stdout.decode("utf-8").rstrip()


def run_tests(
    solution_code: str,
    exercise_dir: Path,
    *,
    suites: tuple[str, ...] = ("public", "hidden"),
    use_docker: bool = True,
    timeout: int = 60,
) -> TestReport:
    """Ejecuta las suites y verifica sus totales y el identificador aleatorio del JUnit.

    pytest y la solución corren en procesos aparte (en Docker, en dos contenedores) unidos por
    el canal de `rpc.py`: la solución no ve los argumentos de pytest (el nonce), ni las suites,
    ni `hidden_api.py`, y no escribe en la salida de pytest, de donde sale el veredicto. El nonce
    sigue descartando XML que pytest pudiera mostrar copiado de un valor de la solución.
    Docker limita recursos y acceso al host. El modo local reproduce los dos procesos pero NO
    aísla el sistema de archivos: solo admite código propio. Ver GOTCHAS.md.
    """
    expected = {s: count_tests(exercise_dir / SUITE_FILES[s]) for s in suites}
    if use_docker:
        comprobar_docker()

    def invalid(
        reason: str, kind: FailureKind, *, timed_out: bool = False, exit_code: int | None = None,
    ) -> TestReport:
        if kind == "launch_error":
            raise InfrastructureError(reason, failure_kind=kind, exit_code=exit_code)
        return TestReport(
            0, sum(expected.values()), {s: (0, n) for s, n in expected.items()},
            timed_out=timed_out, invalid_reason=reason, exit_code=exit_code, failure_kind=kind,
        )

    # El reporte local queda fuera del cwd del candidato. Este modo NO aísla código
    # hostil: comparte permisos del usuario y solo se usa para desarrollo/regresión.
    with (
        _carpeta_temporal("nomos-") as work,
        _carpeta_temporal("nomos-sol-") as sol,
        _carpeta_temporal("nomos-report-") as report_tmp,
    ):
        # `work` (pytest): suites, fakes, API oculta y un `solution.py` sustituto que pide cada
        # nombre al otro proceso. `sol` (la solución): solo lo que el candidato ya ve.
        (sol / "solution.py").write_text(solution_code, encoding="utf-8")
        (work / "solution.py").write_text(SOLUCION_SUSTITUTA, encoding="utf-8")
        for carpeta in (work, sol):
            shutil.copy(RPC_FILE, carpeta / "_nomos_rpc.py")
        for name in SUPPORT_FILES:
            if (exercise_dir / name).exists():
                shutil.copy(exercise_dir / name, sol / name)
        # En modo "API viva" los tests ocultos usan la API de pruebas: el sandbox la necesita,
        # aunque el candidato y el prompt one-shot nunca vean su código.
        hidden_api = hidden_api_file(exercise_dir)
        for name in ("fakes.py", *([hidden_api] if hidden_api else [])):
            if (exercise_dir / name).exists():
                shutil.copy(exercise_dir / name, work / name)
        test_files = [SUITE_FILES[s] for s in suites]
        for name in test_files:
            shutil.copy(exercise_dir / name, work / name)

        report = report_tmp / "report.xml"
        # El JUnit sale por stderr de pytest, que la solución no escribe. Aun así se exige un
        # solo bloque con el nonce: pytest puede citar en su salida valores de la solución.
        nonce = secrets.token_hex(32)
        target = "/dev/stderr" if use_docker else str(report)
        # -B: sin .pyc en las carpetas (en Docker son de solo lectura; en Windows, un .pyc recién
        # escrito puede quedar tomado y frenar el borrado de la carpeta temporal).
        pytest_args = [
            "-B", "_nomos_rpc.py", "pytest", "-q", "-p", "no:cacheprovider", f"--junitxml={target}",
            *test_files,
        ]
        solucion_args = ["-B", "_nomos_rpc.py", "solucion"]
        if use_docker:
            pytest_args.extend(["-o", f"junit_suite_name={nonce}"])
            containers = ["nomos-" + secrets.token_hex(16), "nomos-sol-" + secrets.token_hex(16)]

            cmd = _docker(containers[0], work, pytest_args)
            peer = (_docker(containers[1], sol, solucion_args), sol)
        else:
            containers = []
            cmd = [sys.executable, *pytest_args]
            peer = ([sys.executable, *solucion_args], sol)

        try:
            proc = _execute(cmd, cwd=work, timeout=timeout, containers=containers, peer=peer)
        except OutputLimitError as exc:
            return invalid(str(exc), "output_limit")
        except subprocess.TimeoutExpired:
            return invalid("Tiempo de ejecución agotado", "timeout", timed_out=True)
        except OSError as exc:
            return invalid(f"No se pudo iniciar el sandbox: {exc}", "launch_error")
        if proc.returncode not in (0, 1, 2):
            return invalid(
                f"pytest terminó con código {proc.returncode}",
                "process_error",
                exit_code=proc.returncode,
            )
        try:
            if use_docker:
                output = proc.stdout.decode("utf-8", errors="replace")
                matches = []
                for block in re.findall(r"<testsuites\b[^>]*>.*?</testsuites>", output, re.DOTALL):
                    try:
                        root = ET.fromstring(block)
                    except ET.ParseError:
                        continue
                    suites_xml = root.findall("testsuite")
                    if suites_xml and all(s.get("name") == nonce for s in suites_xml):
                        matches.append(block)
                if len(matches) != 1:
                    return invalid(
                        "Reporte de pytest ausente, ambiguo o sin nonce válido", "invalid_report",
                        exit_code=proc.returncode,
                    )
                xml = matches[0]
            else:
                if report.stat().st_size > MAX_OUTPUT_BYTES:
                    return invalid("Reporte de pytest excede 1 MiB", "output_limit")
                xml = report.read_text(encoding="utf-8")
            if proc.returncode == 2:
                # Código 2 también puede ser una interrupción o un error en la propia
                # suite. Solo atribuimos al modelo una colección fallida de solution.py.
                errors = list(ET.fromstring(xml).iter("error"))
                solution_error = errors and all(
                    e.get("message") == "collection failure"
                    and re.search(r"\bsolution\.py\b", e.text or "")
                    for e in errors
                )
                return invalid(
                    "pytest terminó con código 2",
                    "collection_error" if solution_error else "process_error", exit_code=2,
                )
            parsed = _parse_junit(xml)
        except (OSError, ValueError, ET.ParseError):
            return invalid(
                "Reporte de pytest ausente o inválido", "invalid_report", exit_code=proc.returncode,
            )
        if parsed.invalid_reason:
            return invalid(parsed.invalid_reason, parsed.failure_kind, exit_code=proc.returncode)
        actual = {s: n for s, (_, n) in parsed.by_suite.items()}
        if actual != expected:
            return invalid(
                f"Total de pruebas distinto del previsto: {actual}; esperado: {expected}",
                "test_count_mismatch", exit_code=proc.returncode,
            )
        parsed.exit_code = proc.returncode
        return parsed
