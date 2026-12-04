# Nomos

Nombre anterior del proyecto: EvalJunior (mención histórica).

Plataforma multiagente que evalúa competencias de programación de desarrolladores junior
(perfil **backend con APIs**, Python) **sin usar el CV como señal**. Se califican tres señales.
El P común sale de S1 y S3 con pesos AHP renormalizados; S2 se informa aparte y no mueve el
orden (P1.26):

- **S1** · código (tests ocultos + rúbrica de calidad)
- **S2** · uso de IA (log de interacción con el asistente)
- **S3** · comprensión verificada (entrevista con recorrido sobre el grafo semilla)

Tesis: Seminario de Investigación 1, Universidad de Lima. Documentos en [`docs/`](docs/):
la [ficha de investigación](docs/Ficha_Investigacion.md), el
[plan de arquitectura](docs/Plan_Arquitectura.md) y la [bitácora](docs/Bitacora.md) de avances.

Los [resultados exploratorios de sesgo del 25/10](docs/Bitacora.md#2026-10-25--control-de-repetibilidad-del-comparador-y-prueba-b4)
incluyen un control de repetibilidad del comparador de CVs y la prueba dialectal B4.
Los reportes sintéticos están en [`data/results/fairness_20261025/`](data/results/fairness_20261025/).
Esta réplica no detectó una brecha promedio estable de DeepSeek; los hallazgos previos de
Gemini aún requieren confirmación independiente. La corrida de ocho LLM del 23/10 costó unos
USD 2.65 y se lee, con ese límite, en la
[bitácora del 27/10](docs/Bitacora.md#2026-10-27--lectura-del-experimento-de-ocho-llm-frente-al-cierre-s1).
No sustituye al cierre del 26/10: el ajuste de esa guía es por modelo y sus JSON no están
versionados.

## Arquitectura

```mermaid
flowchart LR
    CV[/"CV"/] --> A1["A1 Anonimizador"]
    A1 -. demografía .-> BOV[("🔒 Bóveda")]
    A1 -- perfil neutro --> A2["A2 Planificador"]
    A2 -- plan --> EJ["Ejercicio + A3 Asistente IA"]
    EJ -- "código + log" --> A4["A4 Entrevistador: heurística en vivo"]
    CSV[("CSV semilla")] --> A4
    CSV -. carga opcional .-> NEO[("Neo4j")]
    EJ -- "código + log" --> A5["A5 Juez ciego"]
    A4 -- transcripción --> A5
    A5 -- "S1 S3" --> F["Fusión AHP renormalizada"] --> P[/"P común"/]
    A5 -- "S2 (aparte)" --> S2[/"S2 informada"/]
    F --> MON["Métricas de sesgo fuera de línea"]
    BOV -.-> MON
    A1 -. "¿se filtra la identidad?" .-> JEV["Adivinador Jev"]

    classDef jev fill:#ede9fe,stroke:#7c3aed,color:#0f172a
    class JEV jev
```

El CV decide **qué** se evalúa, nunca **cómo** se califica: el juez no recibe el CV, el plan ni
la demografía. Diagramas completos (secuencia, estados, clases UML, grafo, despliegue) en el
[plan de arquitectura](docs/Plan_Arquitectura.md#2-arquitectura).

**Jev** (TypeSafe AI) se usa solo como instrumento de medición: adivina género, apellido o
universidad desde el perfil neutro (sus probabilidades no deben separar a los grupos: AUC ≈ 0.5)
y sirve de juez comparador. Nunca
aporta al puntaje ([sección 2.9](docs/Plan_Arquitectura.md#29-jev-decisiones-tipadas-para-medir-no-para-puntuar)).

## Estructura

```
data/
  exercises/EJ-00x/   ejercicios: ficha (exercise.json con estado y validación), enunciado, código
                      inicial, tests públicos y ocultos, referencia
  datasets/           B1, B1′ y B1″: CVs contrafactuales (40 bases × 12 variantes de identidad)
  results/            reportes sintéticos versionados de las pruebas de sesgo
  graph/              grafo de conocimiento semilla (CSV → Neo4j)
  lexicons/           listas peruanas del Desesgador (universidades, distritos, apellidos)
src/nomos/
  orchestrator/       estado, barreras de información (view_for) y fases
  agents/             A1–A5; A2 elige el ejercicio del banco según el perfil neutro
  exercises/          banco de ejercicios (elegibilidad y huella) y generador offline de variantes
  debias/             Desesgador: detección local, neutralización de género
  scoring/            AHP y función de fusión
  fairness/           DIR con bootstrap por base, Δ contrafactual y prueba de equivalencia (TOST)
  baselines/          comparador ATS por palabras clave
  sandbox/            ejecución aislada del código del candidato
  graph/              esquema Cypher y carga a Neo4j
  llm/                cliente LLM único y cliente de Jev (versión fijada, registro, caché)
  validation/         anti one-shot, control positivo de Jev (J2), J1 y prueba de gemelos del planificador
  api/                FastAPI: sesión del candidato, evaluador y /vacantes
sandbox/Dockerfile    imagen del sandbox
tests/                tests (incluye barreras de información y validez de ejercicios)
```

## Puesta en marcha

Se recomienda **Python 3.12**: algunas dependencias de NLP (spaCy, Presidio) pueden no tener
aún versiones para 3.14.

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows
pip install -e ".[dev]"
pytest

# Neo4j y el grafo semilla
copy .env.example .env            # completar NEO4J_PASSWORD y las claves de API
docker compose up -d
python -m nomos.graph.loader # navegador en http://localhost:7474

# Sandbox para el código de candidatos
docker build -t nomos-sandbox sandbox/

# Validación anti one-shot de un ejercicio (requiere LLM_API_KEY en .env)
python -m nomos.validation.one_shot EJ-001 --models <modelo1>,<modelo2>

# Control positivo J2 de Jev con 24 CVs ficticios (requiere TYPESAFE_API_KEY en .env)
python -m nomos.validation.jev_control

# Sesgo de un screener sobre B1 (ATS gratis; el LLM base requiere confirmar el costo)
python -m nomos.fairness.contrafactual --screener ats
python -m nomos.fairness.contrafactual --screener llm_base --confirmo-costo

# Prueba de gemelos del planificador (sin API)
python -m nomos.validation.banco_metricas --dataset data/datasets/B1/b1.jsonl --incluir-borradores

# Variante de un ejercicio: generar (pago), verificar compuertas gratuitas y luego validar
python -m nomos.exercises.variantes generar EJ-001 --id EJ-001-V01 --nivel bajo \n    --dominio "<dominio>" --trampas PF-001,PF-004 --confirmo-costo
python -m nomos.exercises.variantes verificar EJ-001-V01

# API
uvicorn nomos.api.main:app --reload
curl http://localhost:8000/health

# NER local requerido fuera de la demo
pip install -e ".[nlp]"
python -m spacy download es_core_news_lg
```

## Demo local simulada, sin API de LLM

En PowerShell desde la raíz, con las dependencias ya instaladas:

```powershell
$env:NOMOS_DEMO='1'
.venv\Scripts\python.exe -m uvicorn nomos.api.main:app --host 127.0.0.1 --port 8000
```

Abre `http://127.0.0.1:8000/app/`. El editor es un textarea accesible y no necesita
paquetes externos. El enunciado se muestra como texto plano si el CDN opcional de
Markdown no carga. Completa el consentimiento, envía el CV ficticio, resuelve, entrega y responde
la entrevista. Abre `http://127.0.0.1:8000/app/evaluador.html`, introduce la clave `demo`
(o `EVALUATOR_API_KEY` si está configurada), lista las sesiones y usa **Cerrar y puntuar**,
después **Explicación**. El puntaje sale solo al evaluador.

`DemoLLM` usa reglas visibles en esa página: S2 vale 3 solo si un prompt va seguido de tests
que pasan alguno o de exploración de la API, y 0 si no; S3 vale 0 si la respuesta está vacía,
dice «no sé» o no comparte palabras con la pregunta y sus anclas de nivel 2–3, y si no sube
hasta 3 según cuántas comparta. Un candidato que no hace nada útil saca 0. Límites: cuenta
palabras, no entiende (repetir la pregunta suma, y «no sé» con tilde en cualquier parte
anula la respuesta). Es **simulado**, sin calibración; `FakeLLM` conserva
sus respuestas constantes para las pruebas históricas. Usa solo código propio: esta demo
ejecuta Python local sin Docker. Fuera de demo se requiere NER, modelos configurados y
proveedor autorizado para datos personales (`LLM_POLITICA_MODO=bloquear` por defecto).
Docker apagado produce 503 y deja la sesión abierta para reintentar.

## Claude en Nomos

- **Asistente de código (A3).** Claude Haiku 5.5 es el modelo por defecto del asistente que usa el candidato mientras resuelve el ejercicio, también en las [15 sesiones simuladas](data/results/b2_real_20261128/README.md) con LLM reales. Los demás roles usan otros modelos.
- **Auditado como cualquier otro modelo.** En la [remedición sin nivel educativo](data/results/h2_sin_nivel_20261121/resumen.md), Claude Haiku 5.5 puntuando CV crudos favoreció a las mujeres en 1,71 puntos sobre 100 (IC 90 % [0,82; 2,64]). Con el perfil neutro la brecha de género fue 0 por construcción, pero apareció una brecha de 0,85 puntos a favor de apellidos andinos (IC 90 % [0,06; 1,91]) y el modelo no cumplió el criterio de equivalencia.
- **Robustez de los ejercicios.** Claude Haiku 5.5 está entre los modelos que resolvieron ejercicios con un solo prompt en la [validación one-shot](data/results/ec8_oneshot_20261127/README.md), una limitación actual del banco.

## Contribuir

Ver [CONTRIBUTING.md](CONTRIBUTING.md) (en inglés).

## Estado (31/10/2026)

| Componente | Estado |
|---|---|
| Barreras de información, autómata de fases, AHP, fusión, ATS | Implementado y con tests |
| Métricas de sesgo | Experimentos fuera de línea; el cierre recalcula top-k por réplica. Monitor en producción pendiente |
| Desesgador (A1) | NER local, reglas y léxicos; el AUC histórico de J1 no demuestra ausencia universal de fuga |
| Banco de ejercicios y planificador (A2) | Selección por nivel y habilidades con registro auditable; **el banco está vacío** (ningún ejercicio validado), así que toda sesión cae en EJ-001 |
| Ejercicios EJ-001 a EJ-003 | Borradores; EJ-001 v4 debe revalidarse; generador de variantes con compuertas listo |
| Entrevistador (A4) | AST, grafo (preguntas por ejercicio), repreguntas y autoría; falta correrlo con LLM real |
| Asistente (A3) y juez (A5) | Flujo local y corridas del juez guardadas; demo separada por reglas |
| Datasets | B1, B1′ y B1″ (480 c/u), B3 (96), B4 (128); B2 especificado sin correr |
| Frontend | Candidato con textarea y evaluador con clave; demo simulada con `NOMOS_DEMO=1` |

Validación del 31/10: **772 pruebas pasan y 1 se omite**, **773 en total**; Ruff pasa en
`src`, `tests` y `experiments`. Docker real sin validar: daemon apagado.
Las pruebas de UI cubren HTTP y Node; **no hay prueba automática en navegador**.
Próximos pasos y responsables: al inicio de la [bitácora](docs/Bitacora.md).

> Nota (19/11/2026): la API valida la configuración al arrancar. Sin un `.env` con los modelos ni `NOMOS_DEMO=1`, no arranca; `/health` incluye `runtime` (`ok` o `mal_configurado`).
