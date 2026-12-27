# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

```bash
just test              # Run all tests (quiet, CPython)
just test-v            # Run all tests (verbose)
just run <ARGS>        # Run pytest with custom args

# Full runs, Acts 1–2 by default (run_hermes.py; --final-act 1 for Act-1-only)
just run-sim --seed 42           # SimStrategyAgent on CPython (.venv)
just run-llm --seed 42           # LLM StrategyAgent on CPython (needs DEEPSEEK_API_KEY)
just pypy-sync                   # Create/sync .venv-pypy (once, after dep changes)
just pypy-run --seed 42          # SimStrategyAgent on PyPy 3.11 (~40% faster)
just pypy-test tests/strategy/ -q
just pypy-shell                  # Interactive PyPy shell in .venv-pypy

# Single test file or pattern
python -m pytest tests/test_cli.py -v
python -m pytest -k "test_tree_search" -v
python -m pytest --run-slow   # Include @pytest.mark.slow tests
```

Run a single battle via CLI:
```bash
sts-agent --encounter cultist --seed 0 --agent tree
sts-agent --encounter jaw_worm --seed 0 --agent mcts --simulations 1000
sts-agent battle --encounter small_slimes --seed 42 --agent random -vv
```

## Python environments

Two venvs; selection is explicit per `just` recipe (no global toggle):

- **`.venv`** — CPython 3.13, direnv-activated (`.envrc`). `uv sync` installs base + dev + `llm` group (`dspy-ai`, full `mlflow`). Use for sim, LLM, and normal dev.
- **`.venv-pypy`** — PyPy 3.11, sim-only. `just pypy-sync` installs base + dev, excludes `llm`. PyPy recipes use `env -u VIRTUAL_ENV UV_PROJECT_ENVIRONMENT=.venv-pypy` so direnv's CPython venv does not hijack uv.

Entry points must not import `StrategyAgent` at module level on the PyPy path — `run_hermes.py` lazy-imports it only for `--agent llm`. `strategy/__init__.py` lazy-loads LLM exports via PEP 562 `__getattr__`.

## Concerns

sts_agent only concerns itself with decisions an agent playing a game needs to make. It does not concern itself with the game itself. Things like which cards should I pick are agent's concerns, while what are the available options for picking are environment's concerns.

## Architecture

This is a Slay the Spire AI agent that plays full runs through Act 2 (victory = beating the Act 2 boss). There are two distinct layers of decision-making:

**Battle layer** (`src/sts_agent/battle/`): In-combat card play. Three implementations:
- `RandomAgent` — uniform random over legal actions
- `TreeSearchPlanner` — exhaustive minimax DFS with alpha-pruning and transposition table
- `MCTSPlanner` — open-loop UCT (stochastic transitions absorbed into value estimates, not branched)

Both `TreeSearchPlanner` and `MCTSPlanner` clone the `Combat` object to simulate branches without side-effects. Terminal scoring: `damage_taken` if alive, `damage_taken * 2` if dead (ensures surviving branches dominate).

**Strategy layer** (`src/sts_agent/strategy/`): Run-level decisions (route, card rewards, rest, shop, relics). Three implementations:
- `BaseStrategyAgent` — random valid choices, serves as the base class
- `SimStrategyAgent` — uses MCTS probes to evaluate card choices and route options
- `StrategyAgent` (LLM) — `dspy.ReAct` with tools `simulate_upcoming` and `try_card`; needs `DEEPSEEK_API_KEY` in `.env` (CPython only)

**Run orchestrator** (`src/sts_agent/run.py`): Chains combats into full runs. `run_game(final_act=2)` walks each act's generated map (Act 1 then Act 2; `run_act1()` = `final_act=1`), calling the battle planner for each combat and the strategy agent for all other decisions. MLflow spans are emitted per-floor. Returns a `RunResult` dataclass.

**CLI** (`src/sts_agent/cli.py`): Entry point `sts-agent`. Exit codes: 0 win, 1 died, 2 node budget exceeded.

## Key Design Decisions

**Protocol-based battle agents**: `BattleAgent` and `BattlePlanner` are `Protocol` classes (structural typing), not base classes. `BattleAgent.act(obs, actions)` gets no environment access; `BattlePlanner.act(combat)` gets the full clonable `Combat`.

**Open-loop MCTS**: The MCTS does not branch on stochastic events (shuffles, enemy intents). Each simulation reseeds independently, so variance appears in edge statistics rather than tree structure. This keeps the tree manageable.

**Transposition table (tree search)**: State key normalizes hand/discard/exhaust as sorted sets (order-invariant), but preserves draw pile order. Memoizes terminal scores to prune duplicate subtrees.

**Strategy agent injection**: `run_game(planner, seed, strategy_agent=None)` defaults to `BaseStrategyAgent(seed=seed)` if `None`. Swap implementations without changing run logic.

**MLflow tracing**: `setup_tracing()` in `tracing.py` writes to `sqlite:///traces.db`. On CPython with the `llm` group installed, it also enables `mlflow.dspy.autolog()`. On PyPy (`mlflow-skinny` only), experiment/span logging still works; DSPy autolog is skipped. `run_game` and floor spans use `@mlflow.trace`.

## Testing Notes

- `conftest.py` provides `ironclad_vs_cultist` and `ironclad_vs_jaw_worm` fixtures.
- Long tests are marked `@pytest.mark.slow` and skipped by default (use `--run-slow`).
- Tests are deterministic: same seed → same action sequence.
- `pytest-explicit` plugin enforces the `--run-slow` / `--run-all` opt-in for slow tests.
