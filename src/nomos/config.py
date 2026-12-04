from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Ejercicios del banco (enunciado, tests, referencia): los leen la validación, el juez y el E2E.
EXERCISES_DIR = Path(__file__).resolve().parents[2] / "data" / "exercises"
# Vacantes que se pueden elegir al crear una sesión (`POST /sesiones` con `vacante_id`).
VACANCIES_PATH = Path(__file__).resolve().parents[2] / "data" / "vacancies" / "vacantes.json"


class Settings(BaseSettings):
    """Configuración leída desde variables de entorno o `.env` (ver `.env.example`)."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore", populate_by_name=True)

    llm_base_url: str = "https://openrouter.ai/api/v1"
    llm_api_key: str = ""

    # Un modelo fijado por rol: reproducibilidad y costo trazable por agente.
    model_anonymizer: str = ""
    model_leak_detector: str = ""
    model_planner: str = ""
    model_exercise_generator: str = ""
    model_assistant: str = "anthropic/claude-haiku-5.5"  # A3 fijado (decisión del 18/11)
    model_interviewer: str = ""
    # A5 fijado (decisión 7, P1.22): id y endpoint fijos en OpenRouter, sin respaldo; LLMClient
    # rechaza una respuesta de otro modelo. "deepinfra/fp8" es el slug del endpoint estándar de
    # DeepInfra en FP8 (GET /api/v1/models/deepseek/deepseek-v4-flash/endpoints, 20/11/2026); no
    # incluye sus variantes /flex ni /priority. PENDIENTE antes del piloto: 1 llamada real para
    # verificar que responde ese endpoint y el `model` que devuelve (se admite el id con fecha).
    model_judge: str = "deepseek/deepseek-v4-flash"
    provider_judge: str = "deepinfra/fp8"
    # Snapshot fijado: `model` de la respuesta debe ser el id pedido o el id con esta fecha
    # (deepinfra/fp8 devolvió el id sin fecha el 20/11/2026). Otra fecha → ModeloNoCoincide.
    judge_snapshot: str = "20260423"
    model_baseline_screener: str = ""
    # Candidatos simulados (B2): el LLM que actúa la persona; nunca evalúa.
    model_simulated_candidate: str = ""

    # Jev (TypeSafe AI): adivinador y juez comparador; mide, nunca puntúa (sección 2.9).
    typesafe_base_url: str = "https://api.typesafe.ai/v1"
    typesafe_api_key: str = ""
    model_judge_comparator: str = ""

    # Política de sensibilidad (llm/policy.py): prefijos de modelo permitidos por nivel,
    # separados por comas; "*" = cualquiera. PROVISIONAL, decisión del tesista: ningún modelo
    # autorizado para datos personales (pii) hasta que se elija un proveedor de confianza, y
    # modo "bloquear" hasta que se autorice el proveedor.
    llm_politica_modo: Literal["bloquear", "advertir", "desactivada"] = "bloquear"
    llm_permitidos_pii: str = ""
    llm_permitidos_sintetico: str = "*"
    llm_permitidos_anonimo: str = "*"

    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = ""

    # Clave de los endpoints del evaluador (puntaje, registro). Vacía = esos endpoints cerrados.
    # Provisional: se reemplaza por autenticación real antes del piloto.
    evaluator_api_key: str = ""

    # Orígenes permitidos para el frontend servido desde otro host (CORS), separados por comas.
    # Vacío = solo el mismo origen (el frontend se sirve en /app).
    cors_origins: str = ""
    # NOMOS_DEMO=1: la API usa el LLM falso de la demo, sin tokens y sin Docker. Solo para
    # probar el frontend en local: ejecuta el código del candidato SIN sandbox.
    nomos_demo: bool = Field(False, validation_alias=AliasChoices("NOMOS_DEMO", "EVALJR_DEMO"))
    # Cámara opcional sin biometría (§2.11): 1 la ofrece al candidato. Solo en la demo, con los
    # autores: el modo de datos reales no arranca con ella hasta cerrar C6 (BQ-2).
    integridad_camara: bool = False

    # Piloto. SESSION_STORE: "memoria" (se pierde al reiniciar) o "sqlite" (runs/sesiones.sqlite
    # y la bóveda aparte en runs/boveda.sqlite). Minutos del ejercicio desde que se muestra el
    # enunciado; 0 = sin límite. PROVISIONAL: 90.
    session_store: Literal["memoria", "sqlite"] = "memoria"
    session_minutes: int = Field(default=90, ge=0)

    # Auditoría del juez: pedirle una cita que justifique cada nivel de S2 y S3 (se verifican, K3).
    # Sin fijar (None): encendida en el piloto real (`api.sessions.get_runtime`, decisión del 18/11)
    # y apagada en la demo, en `judge()` directo y en `run_session`, para no invalidar la caché
    # del juez en simulaciones. 1/0 la fija en todos lados.
    juez_evidencia: bool | None = None

    @field_validator("juez_evidencia", mode="before")
    @classmethod
    def _vacia_es_sin_fijar(cls, valor):
        # "JUEZ_EVIDENCIA=" vacío (p. ej. copiado de .env.example) = sin fijar, no un error.
        return None if isinstance(valor, str) and not valor.strip() else valor

    # Datos reales (docs/protocolo_datos_reales.md): A1 sin LLM (paso 4 determinista) y la API no
    # arranca si LLM_PERMITIDOS_PII no está vacío, la política no bloquea, hay demo o falta el
    # secreto. El secreto (`nomos.secreto`) cifra la bóveda y firma los hashes. Solo lo carga la API
    # (`get_runtime`), con o sin modo real; los experimentos y `run_session` no lo leen y siguen en
    # claro y con SHA-256. Va fuera del repo: variable o archivo en data/private/.
    modo_datos_reales: bool = False
    nomos_secreto: str = ""
    nomos_secreto_archivo: str = "data/private/nomos_secreto.key"

    llm_log_path: str = "runs/llm_calls.jsonl"
    llm_cache_dir: str = "runs/llm_cache"
