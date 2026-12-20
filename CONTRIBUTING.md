# Contributing to DemandCast

Thanks for your interest in DemandCast, a production ML forecasting system by Muhammad Umer.

## Setup

```bash
python -m venv .venv
pip install -r requirements.txt
pip install -e .
```

## Run

```bash
docker compose up --build
```

Then open http://localhost:8000/docs for the interactive API.

## Tests

```bash
pytest -v
ruff check .
```

## Rules

- Work on the main branch unless a maintainer asks for a branch.
- Keep changes small and explain the reason in the commit message.
- Do not commit data files, model weights, secrets, or local environment files.
- Report results honestly. Do not change metrics, benchmarks, or test counts without rerunning them.
