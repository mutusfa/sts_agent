# STS agent — common workflows
# Run `just` to see available recipes.

# Run tests (fast, no build)
test:
    python -m pytest tests/ -q

# Run tests with verbose output
test-v:
    python -m pytest tests/ -v

# Run a specific test file or pattern
# Usage: just run tests/test_random_agent.py
run *ARGS:
    python -m pytest {{ARGS}}

# CPython runs, Acts 1–2 (default .venv via direnv)
run-sim *ARGS:
    uv run python run_hermes.py --agent sim {{ARGS}}

run-llm *ARGS:
    uv run python run_hermes.py --agent llm {{ARGS}}

# PyPy SimAgent env (sim-only; no dspy/full mlflow)
pypy-sync:
    env -u VIRTUAL_ENV UV_PROJECT_ENVIRONMENT=.venv-pypy uv sync --python pypy@3.11 --no-group llm

pypy-run *ARGS:
    env -u VIRTUAL_ENV UV_PROJECT_ENVIRONMENT=.venv-pypy uv run --python pypy@3.11 --no-group llm --no-sync python run_hermes.py --agent sim {{ARGS}}

pypy-test *ARGS:
    env -u VIRTUAL_ENV UV_PROJECT_ENVIRONMENT=.venv-pypy uv run --python pypy@3.11 --no-group llm --no-sync python -m pytest {{ARGS}}

pypy-shell:
    env -u VIRTUAL_ENV UV_PROJECT_ENVIRONMENT=.venv-pypy uv run --python pypy@3.11 --no-group llm --no-sync $SHELL
