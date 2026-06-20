# Experiments

Informal write-ups of design explorations: what we tried, what we rejected, and why the final shape looks the way it does.

These are **argument records**, not rerunnable experiment harnesses. Benchmark numbers are snapshots at the time of writing; reproducing them today would require matching code + flags from that era (or re-deriving from tests and a fresh bench script).

| Experiment | Summary |
|------------|---------|
| [MCTS early stop](./mcts-early-stop/) | PV-terminal stop, root-stable stop (breadth + convergence OR separability), pointer-walk infra |

When adding a new write-up, create a subdirectory with a `README.md` (or topic-specific name) and optional frozen artifacts (`bench_snapshot.json`, figures, etc.).
