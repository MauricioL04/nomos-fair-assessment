# Nomos · Fair Assessment

**Nomos** is an open-source, multi-agent platform that assesses the programming skills of junior developers **without relying on their résumé**. Candidates solve a realistic Python backend exercise with an AI assistant allowed, then explain their own code in an interview. The platform measures the demographic bias of its own score.

> *Versión en español: [README.es.md](README.es.md).*

It was developed as a thesis project at Universidad de Lima (2026) by Mauricio Linares Matos and Alvaro Salazar Carpio.

## Why

Automated résumé screening is spreading, and large language models (LLMs) that read résumés show gender and racial bias. Junior candidates also lack verifiable signals of competence. Nomos replaces the résumé with evidence produced during the assessment and checks that the score does not change when only the candidate's identity changes.

## How it works

The session follows a fixed sequence enforced by a deterministic finite automaton. Information barriers are implemented in code, not in prompts.

| Phase | Component | What it does |
|---|---|---|
| 1 | **A1 · Anonymizer** | Turns the CV into a neutral profile locally (regex patterns, gender-neutral rewriting, Presidio + spaCy NER). With real data, no CV text leaves the machine. |
| 2 | **A2 · Planner** | Deterministic rule that picks the exercise from the neutral profile. |
| 3 | **A3 · AI assistant** | LLM assistant available while coding; every prompt, acceptance and rejection is logged as evidence. Code runs in a Docker sandbox without network. |
| 4 | **A4 · Interviewer** | Analyzes the submitted code (AST detectors) and asks questions drawn from a Neo4j knowledge graph of AI failure patterns. |
| 5 | **A5 · Judge** | LLM judge with 0–3 anchored rubrics that cites the evidence for each level. |
| 6 | **AHP fusion** | Combines the indicators with Analytic Hierarchy Process weights. |
| 7 | **Bias monitor & integrity layer** | Counterfactual-twin bias metrics and integrity rules that only flag sessions for human review; they never change the score. |

**Indicators**

- **S1 · Practical competence:** hidden tests plus a code-quality rubric.
- **S2 · AI fluency:** how the candidate directs, validates and corrects the assistant. Reported separately.
- **S3 · Verified understanding:** interview about the candidate's own code.
- **Common score P** = (w1·S1 + w3·S3) / (w1 + w3).

## Key results (synthetic data)

- **Anonymization:** an external classifier could not infer gender (AUC 50.0%, 95% CI [50.0, 50.0]) or surname origin (AUC 50.2%, 95% CI [49.4, 51.4]) from the neutral profile, versus 100% from the raw CV.
- **LLM bias:** with raw résumés, 3 of 7 LLMs gave women 0.68 to 1.13 more points (Holm-corrected). In a later re-test of 3 LLMs with the neutral profile (education level removed), the gender gap was 0 by construction, but none of the 3 met the ±1-point equivalence margin on all hypothesis contrasts ([details](data/results/h2_sin_nivel_20261121/resumen.md)).
- **Judge calibration:** QWK 0.848, 95% CI [0.788, 0.904], against reference ratings.
- **Validity:** across 15 simulated sessions, only S3 ranked candidates by their expected level (Spearman ρ = 0.743, p = 0.002).
- **Real-CV pilot:** 10 consented résumés processed locally with no LLM; none of the 8 readable profiles kept a direct identifier.

**Limitations:** results come mainly from synthetic data; the three current exercises can be solved by a current LLM with a single prompt; expert-derived weights are not yet available, so equal weights are used.

## Claude in Nomos

- **Coding assistant (A3).** Claude Haiku 5.5 is the default model of the assistant that candidates use while solving the exercise, including the [15 simulated sessions](data/results/b2_real_20261128/README.md) run with real LLMs. Other roles use other models.
- **Audited like any other model.** In the [re-test without education level](data/results/h2_sin_nivel_20261121/resumen.md), Claude Haiku 5.5 scoring raw résumés favored women by 1.71 points out of 100 (90% CI [0.82, 2.64]). With the neutral profile the gender gap was 0 by construction, but a 0.85-point gap in favor of Andean surnames appeared (90% CI [0.06, 1.91]), and the model did not meet the equivalence criterion.
- **Exercise robustness.** Claude Haiku 5.5 is among the models that solved exercises from a single prompt in the [one-shot validation](data/results/ec8_oneshot_20261127/README.md), a current limitation of the exercise bank.

## Methods

AUC with bootstrap confidence intervals · paired counterfactual differences with TOST equivalence testing · paired permutation tests with Holm correction · disparate impact ratio · quadratic weighted kappa (QWK) and ICC · Spearman correlation with permutation p-values · AHP with consistency ratio · Aiken's V for content validity.

## Quick start

Requirements: Python 3.12, Docker (sandbox and Neo4j). The NER step needs Linux, macOS or a Windows setup that allows spaCy's compiled libraries.

```bash
pip install -e ".[dev,nlp]"
python -m spacy download es_core_news_lg
cp .env.example .env              # set NEO4J_PASSWORD and LLM settings
docker compose up -d              # Neo4j
python -m nomos.graph.loader      # load the knowledge graph
docker build -t nomos-sandbox sandbox/
pytest
```

**Local demo (no LLM, no Docker):**

```bash
NOMOS_DEMO=1 python -m uvicorn nomos.api.main:app --port 8000
```

Open `http://127.0.0.1:8000/app/` (candidate) and `http://127.0.0.1:8000/app/evaluador.html` (evaluator, key `demo`). The demo uses a simulated, uncalibrated judge.

**With real LLMs:** set the model variables in `.env` (OpenAI-compatible API, e.g. OpenRouter) and start the API without `NOMOS_DEMO`. For real candidate data, set `MODO_DATOS_REALES=1`, which keeps anonymization fully local.

## Repository layout

| Path | Contents |
|---|---|
| `src/nomos/` | Agents, orchestrator, scoring, fairness metrics, sandbox, API |
| `web/` | Candidate and evaluator interfaces |
| `data/` | Exercises, knowledge graph, rubrics, synthetic datasets, aggregated results |
| `experiments/` | Scripts that reproduce the reported results |
| `tests/` | Automated test suite |

The code, comments and interface are in Spanish, the language of the target population (Lima, Peru).

## Privacy

No real résumés or consent forms are included. All datasets are synthetic or aggregated, and the real-CV pilot results contain only aggregate counts. Data handling follows Peru's personal data protection law (Ley 29733).

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

[MIT](LICENSE)
