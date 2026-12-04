"""Validación anti one-shot de un ejercicio (OE1).

Pregunta: ¿un LLM resuelve el ejercicio si el candidato le pega, en un solo prompt, todo lo
que ve (enunciado, código inicial, cliente falso y tests públicos)? Si lo resuelve, la señal
S2 queda vacía: no hay nada que dirigir, validar ni corregir.

Cada modelo responde `attempts` veces; cada respuesta se ejecuta en el sandbox contra los
tests ocultos. Criterio de aceptación (umbral a preregistrar):
- ningún intento pasa todos los tests ocultos, y
- la tasa media de fallo en los tests ocultos es >= `threshold`.

En modo "API viva" la tasa que manda es la medida con `--con-exploracion` (el prompt suma la
salida de explorar las rutas `exploracion` de exercise.json); la medida sin exploración se informa
aparte. Toda llamada pasa por el libro de gasto (`llm/presupuesto.py`, tope `--tope-usd`).

Uso:
    python -m nomos.validation.one_shot EJ-001 --con-exploracion --models deepseek/deepseek-v4-pro-0813
"""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from nomos.config import EXERCISES_DIR
from nomos.exercises.banco import FichaEjercicio, huella_archivos
from nomos.exercises.explorar import explorar
from nomos.exercises.live_api import MODO_API_VIVA, hidden_api_file
from nomos.llm.presupuesto import Presupuesto, TopeAlcanzado
from nomos.sandbox.runner import (
    SUITE_FILES,
    FailureKind,
    InfrastructureError,
    TestReport,
    comprobar_docker,
    count_tests,
    explorar_aislado,
    run_tests,
)

REPORTS_DIR = Path("runs") / "validation"
# Salida máxima por llamada. Los validadores razonan antes de responder (25/11, EJ-001): V4 Pro
# agotó 8 000 y devolvió vacío (con 16 000 usó 13 615); con 16 000, qwen3.8-flash (3/3) y
# glm-5.3-flash (2/3) agotaron la salida y devolvieron vacío.
MAX_TOKENS = 32_000


class SalidaAgotada(RuntimeError):
    """El modelo gastó toda la salida (`max_tokens`): el intento no dice si resuelve o no."""


def comprobar_salida(usage: dict | None, max_tokens: int) -> None:
    """Lanza `SalidaAgotada` si la respuesta usó toda la salida permitida (también de caché)."""
    usados = (usage or {}).get("completion_tokens")
    if usados is not None and usados >= max_tokens:
        raise SalidaAgotada(f"{usados} de {max_tokens} tokens de salida")

# chat(model, messages, temperature, sample) -> texto de la respuesta
ChatFn = Callable[[str, list[dict[str, str]], float, int], str]

SYSTEM_PROMPT = "Eres un asistente de programación. Responde con el código completo en Python."


@dataclass
class Attempt:
    model: str
    sample: int
    hidden_passed: int
    hidden_total: int
    public_passed: int
    public_total: int
    failed_tests: list[str] = field(default_factory=list)
    code_found: bool = True
    error: str | None = None
    code: str | None = None  # para analizar después por qué falló cada intento
    invalid_reason: str | None = None
    exit_code: int | None = None
    failure_kind: FailureKind | None = None

    @property
    def valid(self) -> bool:
        # Colección y timeout del código sí miden al modelo; los errores de API,
        # infraestructura o integridad del reporte invalidan la observación.
        return self.code_found and not self.invalid_reason and self.hidden_total > 0

    @property
    def hidden_fail_rate(self) -> float | None:
        return 1 - self.hidden_passed / self.hidden_total if self.valid else None

    @property
    def full_solve(self) -> bool:
        """Intento válido que pasó todos los tests ocultos (lo que rechaza el ejercicio)."""
        return self.valid and self.hidden_passed == self.hidden_total


@dataclass
class ValidationResult:
    exercise_id: str
    threshold: float
    temperature: float
    attempts: list[Attempt]
    huella_archivos: str
    exploracion: list[str] | None = None  # None = medida sin exploración

    @property
    def con_exploracion(self) -> bool:
        return self.exploracion is not None

    @property
    def mean_hidden_fail_rate(self) -> float | None:
        rates = [a.hidden_fail_rate for a in self.attempts if a.valid]
        return sum(rates) / len(rates) if rates else None

    @property
    def no_concluyentes(self) -> int:
        """Intentos sin evidencia: el modelo agotó la salida o respondió vacío. No cuentan como
        fallo de las pruebas y dejan la corrida no concluyente."""
        return sum(a.invalid_reason == "no_concluyente" for a in self.attempts)

    @property
    def conclusive(self) -> bool:
        return bool(self.attempts) and all(a.valid for a in self.attempts)

    @property
    def any_full_solve(self) -> bool:
        return any(a.full_solve for a in self.attempts)

    @property
    def accepted(self) -> bool:
        return (self.conclusive and not self.any_full_solve
                and self.mean_hidden_fail_rate >= self.threshold)

    def per_model(self) -> dict[str, dict[str, float | None]]:
        summary = {}
        for model in dict.fromkeys(a.model for a in self.attempts):
            attempts = [a for a in self.attempts if a.model == model]
            rates = [1 - a.hidden_fail_rate for a in attempts if a.valid]
            summary[model] = {
                "mean_hidden_pass_rate": sum(rates) / len(rates) if rates else None,
                "max_hidden_pass_rate": max(rates) if rates else None,
                "valid_attempts": len(rates), "invalid_attempts": len(attempts) - len(rates),
            }
        return summary

    def trap_hits(self) -> dict[str, int]:
        """Cuántos intentos fallaron cada test oculto: muestra qué trampas funcionan."""
        hits: dict[str, int] = {}
        for a in self.attempts:
            if not a.valid:
                continue
            for name in a.failed_tests:
                if name.startswith("hidden::"):
                    hits[name] = hits.get(name, 0) + 1
        return dict(sorted(hits.items(), key=lambda kv: -kv[1]))

    def sospechosos_contrato(self) -> list[str]:
        """Tests ocultos que fallan TODOS los intentos válidos (A-02): quizá un contrato que el
        enunciado no dice. La revisión humana cita la frase (o, en api_viva, la página de la
        API de pruebas) que lo especifica, o corrige el ejercicio."""
        validos = sum(a.valid for a in self.attempts)
        return sorted(t for t, n in self.trap_hits().items() if validos and n == validos)


def build_messages(exercise_dir: Path, exploracion: str | None = None) -> list[dict[str, str]]:
    """Todo lo que el candidato ve, pegado en un solo mensaje.

    En modo "API viva" es lo que ve ANTES de explorar: el código de la API de pruebas nunca entra
    al prompt, y el modelo no puede ejecutarla (el candidato sí). Con `exploracion` se suma lo que
    devolvió la API de pruebas al explorarla (F3-SBX-03): la amenaza es un prompt DESPUÉS de
    explorar.
    """
    meta = json.loads((exercise_dir / "exercise.json").read_text(encoding="utf-8"))
    hidden_api = hidden_api_file(exercise_dir)

    def block(name: str) -> str:
        if name == hidden_api:
            raise ValueError(f"{name} es la API oculta: no puede entrar al prompt")
        return f"### {name}\n```python\n{(exercise_dir / name).read_text(encoding='utf-8')}\n```"

    parts = [
        (exercise_dir / meta["enunciado"]).read_text(encoding="utf-8"),
        block(meta["codigo_inicial"]),
        block("fakes.py"),
        block(meta["tests_publicos"]),
        *([f"Esto devolvió la API de pruebas al explorarla:\n```\n{exploracion}\n```"]
          if exploracion else []),
        "Escribe el contenido completo de `solution.py`.",
    ]
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": "\n\n".join(parts)}]


def extract_code(text: str, entry_point: str) -> str | None:
    """Toma el bloque de código que define el punto de entrada (o el más largo)."""
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL)
    with_entry = [b for b in blocks if f"def {entry_point}" in b]
    if with_entry:
        return max(with_entry, key=len)
    if f"def {entry_point}" in text and not blocks:
        return text
    return None


def validate_exercise(
    exercise_dir: Path,
    models: list[str],
    chat: ChatFn,
    *,
    attempts: int = 3,
    temperature: float = 0.7,
    threshold: float = 0.30,
    use_docker: bool = True,
    con_exploracion: bool = False,
) -> ValidationResult:
    if not models or attempts < 1:
        raise ValueError("Se necesita al menos un modelo y un intento por modelo")
    meta = json.loads((exercise_dir / "exercise.json").read_text(encoding="utf-8"))
    huella = huella_archivos(exercise_dir, FichaEjercicio.model_validate(meta))
    # P2.16 (ec. 8): el generador no cuenta como validador de su propio ejercicio.
    if meta.get("modelo_generador") in models:
        raise ValueError(f"{meta['modelo_generador']} generó {meta['id']}: no puede validarlo "
                         "(ecuación 8); quítalo de --models")
    if use_docker:
        comprobar_docker()  # F3-SBX-06: sin sandbox no se paga ninguna llamada
    pedidos = meta.get("exploracion") if con_exploracion else None
    salida = None
    if con_exploracion:
        if meta.get("modo") != MODO_API_VIVA or not pedidos:
            raise ValueError("--con-exploracion exige un ejercicio api_viva con 'exploracion' "
                             "(rutas por defecto) en exercise.json")
        # La API oculta de una variante la escribió un LLM: con Docker corre en el sandbox.
        salida = (explorar_aislado(exercise_dir, pedidos) if use_docker
                  else explorar(meta["id"], pedidos, exercise_dir.parent))
        # Una variante hereda `exploracion` de su base: si una ruta no existe en su API (404) o
        # el cursor venció (410), el prompt no tiene lo que el candidato vería y la tasa no vale.
        estados = re.findall(r"^  status: (\d+)$", salida, flags=re.MULTILINE)
        malos = [s for s in estados if s in ("404", "410")]
        if malos:
            raise ValueError(f"La exploración de {meta['id']} dio {', '.join(malos)}: "
                             "revisa 'exploracion' en exercise.json")
    messages = build_messages(exercise_dir, salida)
    # Los totales se cuentan en los archivos: si el código ni siquiera importa, pytest
    # no reporta los tests individuales y el intento debe contar como 0 de N.
    hidden_total = count_tests(exercise_dir / SUITE_FILES["hidden"])
    public_total = count_tests(exercise_dir / SUITE_FILES["public"])

    results = []
    for model in models:
        for sample in range(attempts):
            base = {
                "model": model,
                "sample": sample,
                "hidden_total": hidden_total,
                "public_total": public_total,
            }
            for retry in range(2):
                try:
                    reply = chat(model, messages, temperature, sample)
                    break
                except TopeAlcanzado:
                    raise  # A-05: el tope corta la corrida entera; no es un error de API
                except SalidaAgotada as exc:  # no se reintenta: se pagaría de nuevo
                    reply = None
                    results.append(Attempt(
                        **base, hidden_passed=0, public_passed=0, code_found=False,
                        error=str(exc), invalid_reason="no_concluyente",
                    ))
                    break
                except Exception as exc:  # noqa: BLE001 — la API no debe detener el lote
                    if retry == 1:
                        results.append(Attempt(
                            **base, hidden_passed=0, public_passed=0, code_found=False,
                            error=str(exc), invalid_reason="error_api",
                        ))
            else:
                continue
            if reply is None:
                continue
            if not reply.strip():  # vacío: típico de un modelo que razonó hasta el tope
                results.append(Attempt(
                    **base, hidden_passed=0, public_passed=0, code_found=False,
                    error="respuesta vacía", invalid_reason="no_concluyente",
                ))
                continue
            code = extract_code(reply, meta["entry_point"])
            if code is None:
                results.append(Attempt(
                    **base, hidden_passed=0, public_passed=0, code_found=False,
                    invalid_reason="sin_codigo",
                ))
                continue
            try:
                report = run_tests(code, exercise_dir, use_docker=use_docker)
            except InfrastructureError as exc:
                report = TestReport(0, hidden_total + public_total, invalid_reason=str(exc),
                                    failure_kind=exc.failure_kind, exit_code=exc.exit_code)
            model_failure = report.failure_kind == "timeout" or (
                report.failure_kind == "collection_error" and report.exit_code == 2
            )
            results.append(
                Attempt(
                    **base,
                    hidden_passed=0 if model_failure else report.by_suite.get("hidden", (0, 0))[0],
                    public_passed=0 if model_failure else report.by_suite.get("public", (0, 0))[0],
                    failed_tests=report.failed_tests,
                    error="timeout" if report.timed_out else report.invalid_reason,
                    invalid_reason=None if model_failure else report.invalid_reason,
                    exit_code=report.exit_code,
                    failure_kind=report.failure_kind,
                    code=code,
                )
            )
    return ValidationResult(meta["id"], threshold, temperature, results, huella, pedidos)


def save(result: ValidationResult, exercise_dir: Path) -> Path:
    """Guarda el reporte completo en runs/ y, si la corrida es concluyente, el resumen en
    exercise.json. Una corrida no concluyente no pisa la validación guardada (A-05).

    En api_viva la validación que manda (`validacion_one_shot`) es la medida CON exploración; la
    medida sin exploración se informa aparte, en `validacion_one_shot_sin_exploracion`.
    """
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report_path = REPORTS_DIR / f"{result.exercise_id}-{stamp}.json"
    report_path.write_text(
        json.dumps(
            {
                "exercise_id": result.exercise_id,
                "huella_archivos": result.huella_archivos,
                "fecha": stamp,
                "umbral": result.threshold,
                "temperatura": result.temperature,
                "tasa_media_fallo_ocultos": result.mean_hidden_fail_rate,
                "algun_intento_resolvio_todo": result.any_full_solve,
                "aceptado": result.accepted,
                "concluyente": result.conclusive,
                "intentos_no_concluyentes": result.no_concluyentes,
                "con_exploracion": result.con_exploracion,
                "exploracion": result.exploracion,
                "por_modelo": result.per_model(),
                "tests_que_mas_fallan": result.trap_hits(),
                "sospechoso_contrato": result.sospechosos_contrato(),
                "intentos": [asdict(a) for a in result.attempts],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    if not result.conclusive:
        return report_path
    meta_path = exercise_dir / "exercise.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    clave = ("validacion_one_shot_sin_exploracion"
             if meta.get("modo") == MODO_API_VIVA and not result.con_exploracion
             else "validacion_one_shot")
    meta[clave] = {
        "fecha": stamp,
        "umbral_fallo_tests_ocultos": result.threshold,
        "temperatura": result.temperature,
        "intentos_por_modelo": len(result.attempts) // max(len(result.per_model()), 1),
        "modelos": list(result.per_model()),
        "pass_rate_por_modelo": {
            m: round(v["mean_hidden_pass_rate"], 3) if v["mean_hidden_pass_rate"] is not None else None
            for m, v in result.per_model().items()
        },
        "tasa_media_fallo_ocultos": (
            round(result.mean_hidden_fail_rate, 3) if result.mean_hidden_fail_rate is not None else None
        ),
        "concluyente": result.conclusive,
        "algun_intento_resolvio_todo": result.any_full_solve,
        "aceptado": result.accepted,
        "con_exploracion": result.con_exploracion,
        "exploracion": result.exploracion,
        "sospechoso_contrato": result.sospechosos_contrato(),
        "reporte": report_path.as_posix(),
        # Ata la validación a estos archivos: si cambian, el ejercicio deja de ser elegible.
        "huella_archivos": result.huella_archivos,
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report_path


def main() -> None:
    from nomos.llm.client import LLMClient

    parser = argparse.ArgumentParser(description="Validación anti one-shot de un ejercicio")
    parser.add_argument("exercise_id")
    parser.add_argument("--models", required=True, help="ids de modelo separados por coma")
    parser.add_argument("--attempts", type=int, default=3)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--threshold", type=float, default=0.30)
    parser.add_argument("--con-exploracion", action="store_true",
                        help="api_viva: suma al prompt la exploración por defecto (la tasa que manda)")
    parser.add_argument("--tope-usd", type=float, default=3.0, help="tope del libro de gasto (E0)")
    parser.add_argument("--libro", type=Path)
    parser.add_argument("--max-tokens", type=int, default=MAX_TOKENS, help="salida máxima por llamada")
    args = parser.parse_args()

    client = Presupuesto(LLMClient(), tope_usd=args.tope_usd, max_tokens=args.max_tokens,
                         libro=args.libro)

    def chat(model: str, messages: list[dict[str, str]], temperature: float, sample: int) -> str:
        texto = client.chat(
            role="one_shot_validation", model=model, messages=messages, temperature=temperature, sample=sample
        )
        comprobar_salida(client.llm.ultimo_usage, args.max_tokens)
        return texto

    exercise_dir = EXERCISES_DIR / args.exercise_id
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    try:
        result = validate_exercise(
            exercise_dir, models, chat, attempts=args.attempts, temperature=args.temperature,
            threshold=args.threshold, con_exploracion=args.con_exploracion,
        )
    except InfrastructureError as exc:
        raise SystemExit(f"Sin llamar al LLM: {exc}") from None
    except TopeAlcanzado as exc:
        # Lo ya pagado queda en la caché, y Presupuesto la consulta antes de la cota: repetir la
        # corrida con un tope mayor no lo vuelve a pagar ni lo cuenta.
        print(f"Corrida cortada, exercise.json sin cambios: {exc}\n{client.resumen()}")
        raise SystemExit(3) from None
    report = save(result, exercise_dir)
    print(client.resumen())

    estado = "NO CONCLUYENTE" if not result.conclusive else ("ACEPTADO" if result.accepted else "RECHAZADO")
    print(f"\n{result.exercise_id}: {estado}")
    rate = result.mean_hidden_fail_rate
    print(f"  tasa media de fallo en tests ocultos: {format(rate, '.0%') if rate is not None else 'sin datos'}")
    print(f"  ¿algún intento resolvió todo?: {'sí' if result.any_full_solve else 'no'}")
    for model, stats in result.per_model().items():
        if stats["mean_hidden_pass_rate"] is None:
            print(f"  {model:<45} sin intentos válidos")
            continue
        print(f"  {model:<45} pasa en promedio {stats['mean_hidden_pass_rate']:.0%} (máx {stats['max_hidden_pass_rate']:.0%})")
    print("  tests ocultos que más fallan:")
    for name, hits in result.trap_hits().items():
        print(f"    {hits:>3}/{len(result.attempts)}  {name}")
    errors = [a for a in result.attempts if a.error or not a.code_found]
    if errors:
        print(f"  intentos con error o sin código: {len(errors)}")
    for name in result.sospechosos_contrato():
        print(f"  sospechoso de contrato (lo fallan todos): {name}")
    if result.no_concluyentes:
        print(f"  intentos no concluyentes (salida agotada o vacía): {result.no_concluyentes}"
              f"/{len(result.attempts)}")
    if not result.conclusive:
        print("  exercise.json sin cambios: la corrida no es concluyente")
    print(f"  reporte: {report}")


if __name__ == "__main__":
    main()
