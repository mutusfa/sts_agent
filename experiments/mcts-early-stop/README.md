# MCTS early stop (battle layer)

**Status:** implemented behind flags (`pv_early_stop`, `root_stable_early_stop`), default off.  
**Code:** `src/sts_agent/battle/mcts.py`  
**Tests:** `tests/battle/test_mcts_pv_early_stop.py`, `tests/battle/test_mcts_root_stable_stop.py`, `tests/battle/test_mcts.py` (single-action short-circuit)  
**Bench snapshot:** [`bench_snapshot_2025-06-13.json`](./bench_snapshot_2025-06-13.json) (frozen copy of run at end of this exploration)

---

## Problem

`MCTSPlanner.act()` runs a fixed simulation budget every turn. Many turns are “easy”:

- **Trivial kills** — lex-best line reaches `done` with near-zero damage.
- **Order permutations** — Block-then-Strike vs Strike-then-Block land in the same combat state; continuing search wastes sims.
- **Clear winners** — Demon Form vs attacking: paths diverge but one line is materially better once explored.

We want **anytime early termination** that preserves the same root action as full-budget search, while cutting sim count (and wall time) on easy turns.

**Non-goal:** stopping because some interior node’s variance looks flat. Early stop targets **decision settled at the root** (or PV reaches terminal), not generic “MCTS converged somewhere deep in the tree.”

---

## What we tried (chronological)

### 1. PV-terminal early stop with combat replay

**Idea:** Walk the principal variation (lex-best child at each hop). If every hop on that line has `n >= min_n` and the line ends combat, stop.

**Implementation (v0):** `_pv_well_visited_edge` cloned combat and called `step()` at each PV hop to find the child node — because edges stored stats only, not child links.

**Result:** Huge wins on trivial fights (~93% sim savings), but **~40% wall-clock regression** on hard fights where PV never terminates. Every sim paid clone + resolve + step for a check that never triggered early stop.

**Verdict:** Correct criterion for kills; **unacceptable overhead** when stop rarely fires.

---

### 2. Cached edge links + throttled pointer-walk (infra fix)

**Idea:** At expansion time, record on each edge:

- `child_state_key` — MCTS state key after the action
- `leads_to_terminal` — whether that step ended combat

PV descent becomes dict lookups + lex-min over edges — **no combat replay**.

**Throttling:** Check PV (and later root-stable) every `_pv_check_period()` = `max(1, floor(sqrt(budget)))` sims, not every sim.

**Rejected:** Incremental/dirty PV cache (suffix invalidation on backup). Saves only `O(pv_depth × branching)` pointer work; almost all benefit is from eliminating replay. Not worth the extra logic.

**Result:** Hard-fight overhead went from **~40% slower → ~neutral / slightly faster**. Trivial-fight savings unchanged. Action match 100%.

**Verdict:** **Ship this infra** regardless of stop criteria. Required for all later root-stable work.

---

### 3. Root-stable v1 — CI separation on top-two lex edges

**Idea:** Stop when root is fully expanded and the top-two lex-ranked edges each have `n >= min_n`, then treat as “stable” if lex-equal, negligible effect size, or **non-overlapping CIs** on tier-encoded means.

**Result:** Looked great on paper (~93% sim savings) but **90% action match**. Two jaw_worm cases mismatched with `damage_delta=0` — same outcome, different action order (permutation).

**Why it was a no-op in disguise:** User observation: with single `k=2`, for any two distinct lex keys with `n >= 2`, either CIs overlap (stable) or they don’t (also stable). The `n >= 2` guard was unreachable once `min_n ≈ sqrt(budget) ≥ 31`. In practice the criterion collapsed to:

```
fully expanded root AND ≥2 edges with n >= min_n
```

That stops **~7% into budget** as soon as two root edges are well-visited — far too aggressive, and it doesn’t distinguish permutations from real ties.

**Verdict:** **Rejected.** CI math on raw edge means does not encode “same state” and always returns stable for separated lex keys.

---

### 4. Root-stable v2 — breadth gate + state convergence only

**Idea:** Require **breadth** before any tie test:

1. Root fully expanded  
2. ≥2 root edges  
3. **Every** root edge has `n >= min_n` (not just top two)

Then: pointer-walk lex-best lines from the top-two edges; stop if their state-key sets **intersect** (`_children_converge`).

**Grounding:** `_state_key_base` (shared with tree search) keys on energy, powers, hand/discard/exhaust as **sorted sets**. Block-first vs Strike-first → same key. Demon Form vs attacks → different energy/powers/piles → keys diverge → don’t stop.

**Result:** **100% action match** on bench corpus. ~**45%** overall sim savings. Hard buckets: 51–89% savings. Obvious kills: **0%** (convergence doesn’t fire; paths don’t share keys on kill lines).

**Verdict:** **Safe and useful** for multi-action hard turns. Too conservative for kill turns and for divergent-but-clear winners.

---

### 5. Root-stable v3 (final) — breadth + (convergence OR separability)

**Clarified spec:**

1. **Breadth is required** (always).  
2. **Then** either **state equivalence** OR **statistical separability** is sufficient to stop.

**Separability:** `best.mean + k·SE < runner.mean − k·SE` on tier-encoded UCB means (`k = 2`). Only applies when paths **diverge** but the gap is statistically clear (e.g. Demon Form vs strikes).

**Result (final bench snapshot):**

| Arm | Overall sim savings | Action match |
|-----|---------------------|--------------|
| `pv_terminal` only | 34% | 100% |
| `root_stable` only | 64% | 100% |
| `combined` (both flags) | **82%** | **100%** |

Marginal from separability over convergence-only: ~**+19pp** overall (mostly obvious_kill / short_fight). Marginal from adding PV on top of root_stable: ~**+18pp** (PV wins on terminal zero-damage lines).

**Verdict:** **Final design.** Combined mode is the deployment target when early stop is enabled.

---

### 6. Single-action short-circuit (orthogonal)

**Idea:** If `_ordered_actions(combat)` has length 1 (e.g. only END_TURN at 0 energy), skip the sim loop entirely.

**Cost:** Trivial. **Benefit:** Rare in practice but free when it fires. `early_stop_reason="single_action"`, `simulations=0`.

---

## Final design

### Stop criteria (in check order, throttled)

```mermaid
flowchart TD
    start[Every sqrt budget sims] --> single{Only one legal action?}
    single -->|yes| stopSingle[Return immediately]
    single -->|no| pv{pv_early_stop AND PV terminal?}
    pv -->|yes| stopPV[early_stop_reason = pv_terminal]
    pv -->|no| rs{root_stable_early_stop AND root stable?}
    rs -->|yes| stopRS[early_stop_reason = root_stable]
    rs -->|no| continue[Continue sim loop]
```

### `_root_is_stable` (root-stable path)

**Required:**

- `root.is_fully_expanded()`
- `len(root.edges) >= 2`
- `all(e.n >= min_n for e in root.edges.values())` where `min_n = max(10, floor(sqrt(simulations)))`

**Then stop if either:**

| Condition | Meaning | Typical case |
|-----------|---------|--------------|
| `_children_converge(best, runner)` | Lex-best pointer-walk lines share a state key | Block/Strike order permutations |
| `_edges_statistically_separable(best, runner)` | Tier-encoded CIs don’t overlap | Clear winner, divergent paths |

Top-two edges are the lex-best and runner-up by `_edge_lex_key` (death rate, mean damage alive, etc.).

Pointer walks cap at `_ROOT_CONVERGE_MAX_DEPTH = 16`.

### Shared constants

| Symbol | Value | Role |
|--------|-------|------|
| `min_n` | `max(10, floor(sqrt(budget)))` | PV descent threshold **and** breadth gate |
| Check period | `max(1, floor(sqrt(budget)))` | Throttle expensive checks |
| `_ROOT_STABLE_CI_K` | `2.0` | Separability only (not used for convergence) |
| `_ROOT_CONVERGE_MAX_DEPTH` | `16` | Cap convergence pointer-walk |

### Flags (defaults off)

- `pv_early_stop=False`
- `root_stable_early_stop=False`

Recommended when enabling: **both** (`combined` arm in bench).

### Telemetry (`last_stats`)

- `early_stop_reason`: `""` | `"pv_terminal"` | `"root_stable"` | `"single_action"`
- `root_stable`, `pv_terminal`, `pv_zero_damage_confirmed`, `simulations` (actual count)

---

## Benchmark snapshot (2025-06-13)

Corpus: 5 encounter buckets × 4 budgets (500, 1k, 5k, 10k) = 20 runs per arm.  
See [`bench_snapshot_2025-06-13.json`](./bench_snapshot_2025-06-13.json) for full JSON.

### Overall

| Arm | Sim savings | Time savings | Action match |
|-----|-------------|--------------|--------------|
| `pv_terminal` | 34% | 30% | 100% |
| `root_stable` | 63% | 64% | 100% |
| `combined` | **82%** | **83%** | **100%** |

### By bucket (`combined`)

| Bucket | Sim savings | Who stops |
|--------|-------------|-----------|
| `obvious_kill` (cultist 1 HP) | 93% | PV terminal |
| `short_fight` (cultist 12 HP) | 77% | PV terminal |
| `multi_turn` (jaw worm t0) | 77% | Root stable |
| `mid_combat` (jaw worm t2) | 72% | Root stable |
| `high_hp` (cultist 80 HP) | 89% | Root stable |

Hard buckets: `root_stable_rate = 1.0`, `pv_terminal_rate = 0.0`.  
Kill buckets: PV dominates; root_stable adds partial savings when separability fires before PV line is fully well-visited.

### Pre-pointer-walk regression (historical)

When PV checks replayed combat every sim and never stopped on hard fights:

| Bucket | Time vs baseline |
|--------|------------------|
| obvious_kill | ~90% faster |
| multi_turn / mid_combat / high_hp | **~38–40% slower** |

Pointer-walk + throttling fixed the hard-fight regression.

### CI-only root-stable (historical, rejected)

| Metric | Value |
|--------|-------|
| Sim savings | ~93% |
| Action match | **90%** |
| Failure mode | jaw_worm permutations, `damage_delta=0` |

---

## Design arguments (why this shape)

1. **Two stop modes are complementary.** PV-terminal handles “line ends combat.” Root-stable handles “root choice doesn’t matter or is already decided.” Neither subsumes the other.

2. **Breadth before tie test.** Requiring every root edge `n >= min_n` prevents stopping after only two actions got explored while a third legal play remains starved. The CI v1 failure was partly “top-two visited ⇒ stop” without exploring the full root fanout.

3. **State convergence for permutations, separability for real gaps.** Lex order alone can’t treat Block-first ≡ Strike-first. State keys can. Conversely, convergence correctly **refuses** to stop when Demon Form and attacks lead to genuinely different states — unless separability says the gap is statistically decisive.

4. **Separability is gated by breadth.** The old `n >= 2` check on separability is redundant in production (breadth already enforces `n >= min_n`). It remains for unit tests with synthetic edges.

5. **Don’t stop on interior variance.** `sqrt(N)` visits on one node is the wrong mental model for open-loop MCTS here. We stop when **root** is settled or **PV hits terminal**, not when some deep node’s rollouts look flat.

6. **Pointer-walk is the right abstraction.** Sorting edges in a heap doesn’t help — lex keys change every backup; cost is dominated by combat `step()`, not `min()` over ~10 edges.

7. **Defaults stay off until product wants them.** Bench shows combined mode at 100% action match on this corpus, but flags remain opt-in so callers explicitly accept anytime behavior.

---

## What we deliberately did not do

- **Incremental PV cache** — complexity >> benefit after pointer-walk.
- **CI-only root stability** — mathematically collapses to “two edges visited”; wrong on permutations.
- **Require both convergence and separability** — user spec: breadth, then **either** is fine.
- **Rerunnable experiment package** — bench script (`bench_mcts_pv_stop.py`) exists but flag surface is messy; this write-up + snapshot preserve the argument without committing to a harness.

---

## Reproducing (optional)

Not required for understanding the design. Rough path if needed:

1. Unit/integration tests above (fast, deterministic).
2. `python bench_mcts_pv_stop.py --modes baseline pv_terminal root_stable combined` (~15 min full sweep).
3. Compare to `bench_snapshot_2025-06-13.json`.

Expect numbers to drift if MCTS rollout mode, lex key, or encounter fixtures change.
