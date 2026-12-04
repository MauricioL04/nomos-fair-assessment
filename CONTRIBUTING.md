# Contributing to Nomos

Code, comments and the interface are in Spanish. Issues and pull requests are welcome in Spanish or English.

## Setup

Python 3.12 is required. Docker is only needed for the sandbox and Neo4j.

```bash
pip install -e ".[dev,analysis]"
ruff check .
pytest -m "not docker_real"
```

Tests that need the local NER model are skipped unless you also install the `nlp` extra and `es_core_news_lg` (see the [README](README.md#quick-start)).

## Before editing

Read [GOTCHAS.md](GOTCHAS.md) and the `GOTCHAS.md` of the folder you are changing.

## Rules

- Never commit `.env`, API keys, real résumés, consent forms or any other personal data (Peru's law 29733).
- Tests must not make paid LLM calls.
- Changing a prompt or an LLM input invalidates the response cache; say so in the pull request.
- Report results as measured, including negative ones and their limitations.
