# sts-agent

Slay the Spire AI agent for full Act 1 runs — MCTS/tree-search battle planners plus strategy agents (simulation probes or LLM).

## Setup

Default environment (CPython 3.13, full stack including LLM deps):

```bash
uv sync
```

PyPy environment for faster SimAgent runs (sim-only; no `dspy` / full `mlflow`):

```bash
just pypy-sync
```

Two venvs coexist: `.venv` (direnv default) and `.venv-pypy`. Selection is per-command via `just` recipes — no manual activation swap.

## Running Act 1

Both paths use [run_hermes.py](run_hermes.py) (`MCTSPlanner` + strategy agent, MLflow tracing to `traces.db`).

**SimStrategyAgent (CPython):**

```bash
just run-sim --seed 42
# or: uv run python run_hermes.py --agent sim --seed 42
```

**SimStrategyAgent (PyPy 3.11, ~40% faster on long runs):**

```bash
just pypy-run --seed 42
```

Re-run `just pypy-sync` after dependency changes.

**LLM strategy agent (CPython only):**

```bash
just run-llm --seed 42
```

Requires `DEEPSEEK_API_KEY` in `.env` (see [llm_agent.py](src/sts_agent/strategy/llm_agent.py)). Uses `dspy` + full `mlflow` (including DSPy autolog).

## Single-combat CLI

```bash
sts-agent --encounter cultist --seed 0 --agent tree
sts-agent --encounter jaw_worm --seed 0 --agent mcts --simulations 1000
sts-agent battle --encounter small_slimes --seed 42 --agent random -vv
```

## Tests

```bash
just test              # CPython, quiet
just test-v            # CPython, verbose
just run tests/test_cli.py -v

just pypy-test tests/strategy/ -q   # PyPy (sim/battle subset)
python -m pytest --run-slow         # opt-in slow tests
```

## Dependencies

| Path | Interpreter | Groups | Use |
|------|-------------|--------|-----|
| `.venv` | CPython 3.13 | base + dev + llm | sim, LLM, dev |
| `.venv-pypy` | PyPy 3.11 | base + dev | sim only |

Base deps are PyPy-safe (`mlflow-skinny`, `sqlalchemy`, `alembic`, …). The `llm` group adds `dspy-ai` and full `mlflow` (CPython only).
