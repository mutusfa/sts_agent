# ROADMAP

Working notes on where `sts_agent` is headed, distilled from design discussion.
This is a thinking document, not a spec — it records *decisions and their
rationale* so the "why" survives.

## Current scope (today)

- **Acts 1–2, Ironclad**, ascension 0 combat rules; victory = beating the Act 2
  boss (`run_game(final_act=2)`; `final_act=1` keeps Act-1-only runs).
- Orchestrator (`sts_env`) exercises every map decision of both acts: Neow, map
  start/branch, combat, card reward, rest, events, shop, boss relic, potion
  discard.
- Battle pilots: `RandomAgent`, `TreeSearchPlanner`, `MCTSPlanner` (open-loop UCT).
- Strategy agents: `BaseStrategyAgent` (random), `SimStrategyAgent` (MCTS probes
  for cards/shop), `StrategyAgent` (LLM + simulation tools).

See the audit discussion for the full implemented-vs-missing breakdown.

## Near-term gaps to address

Concrete, scoped, no research required:

1. **Treasure rooms** — `TREASURE_ROOM_CHANCE = 0.0` in `sts_env` map gen, so
   treasure rooms never spawn. Logic exists; enable + verify reward flow.
   - Route planning does **not** need to account for treasures: every path
     passes through the fixed treasure row, so they're undodgeable.
2. **Stub relics** — most relics in reward pools are metadata-only (no effect).
   - Valuation is **not** the blocker: a stubbed relic produces no signal in
     any simulation, so no amount of data collection can value it. The fix is
     *implementing the effect in `sts_env`*, after which run-level sim measures
     its value automatically (no per-relic heuristic needed).
   - Split by value type: run-economy relics (gold/draw/energy/HP) → implement
     in env, let sim measure. Purely situational/informational relics → lean on
     LLM-prior strategic notes.
3. **Global route planning is not wired.** `plan_route` exists on the agent
   protocol and `SimStrategyAgent`, but the orchestrator never calls it — it
   walks the map one fork at a time via `pick_branch` (`_run_map`). The agent
   *can* plan; `sts_env` doesn't *ask* it to. To make planning take effect, the
   orchestrator must call `plan_route` once and follow it (re-plan only on
   material HP/relic change).

## Boss relics: now leverage

While the run ended at the Act 1 boss, the boss relic was never used and was
left random. With Act 2 in play, the Act 1 boss relic shapes all of Act 2 (all 22
Ironclad boss relics are functional in `sts_env`), so the strategy agents
should start valuing it. The pick after the final act's boss still has no effect.

## The strategic value oracle (the big idea)

Goal: a learned model that evaluates a *state* (deck + relics + HP + potions +
enemy) without running sims at decision time. Replaces/augments expensive probes,
serves as a truncation baseline for rollouts, and produces grounded numbers to
feed LLM strategic notes (instead of letting the LLM invent values).

### Two oracles, different targets — split by "does it heal?"

- **Mid-act matchup oracle** — `V(combat-entry state, enemy) → outcome
  distribution`. Predict **`P(death)` + damage-taken quantiles**, NOT a point
  estimate (StS combats are bimodal: stabilize or snowball-lose). Damage taken
  mid-act is permanent and compounds with no heal, so the distribution matters.
  Training labels: net HP cost from combat `room_delta` (env ground truth), not
  the pilot's `effective_damage_taken`. See run-trace benchmarking below.
  This is the *easy, high-ROI* oracle: cheap dense labels from the combat sims
  we already run, strong structure, small representation (multiset card counts +
  relics + HP + potions + enemy id). Trees/MLP suffice. "Gremlin Nob kills this
  deck" lives here.
- **Act-boundary oracle** — `V(act-boss-entry / act-entry state) → P(win the
  act)`. Near-**binary**, because the post-boss heal (~80–100% of missing HP)
  compresses exit-HP differences: as long as you won, you top back up. The
  variable that actually carries across the boundary is **max HP** (+ deck /
  relics / gold), not current HP. So predict win-prob + carry max HP; current-HP
  distribution mostly washes out.
  - Corollary for piloting: at an act boss the correct risk attitude is
    HP-reckless (minimize death prob, spend everything — you heal after). At a
    mid-act elite the pilot must trade survival vs HP. The target shape dictates
    the in-fight risk posture.

### Acts compose via a Markov cut

The act-entry state (deck + relics + HP + gold) is a sufficient statistic for
everything that act and beyond does. So per-act oracles *factor* full-run value
rather than approximate it:

```
value(act-1 decision) ≈ P(survive act 1) × E[ V₂(resulting act-2 entry state) ]
```

This is a 1-step TD bootstrap across the act boundary. It captures cross-act
value *through the bootstrap term* while keeping every training signal
within-act (cheap, low-variance) — and it sidesteps the trajectory-correlation
problem (below), because we never propagate a single trajectory across all acts.

**Staging:**
1. `V₁` = win-prob (+ max-HP carry) at the act-1 boss, trained purely within-act,
   no bootstrap. Immediately useful; at high ascension Act 1 is the dominant
   death filter, so this alone covers most decision-making.
2. Add the bootstrap term `E[V₂(entry state)]` once `V₂` exists — this is how
   cross-act scaling/thinning investments get credit without longer raw rollouts.

### The horizon must extend down for Act 3 / Heart

Late bosses are *specific-property* checks against a *known* (revealed on act
entry) boss:
- **Time Eater** — punishes weak infinites / high cards-per-turn that don't close.
- **Donu & Deca** — punish slow scaling / long setups.
- **Awakened One** — punishes power-heavy decks.

These are *dynamic* deck properties (infinite quality, scaling speed, power
density) — exactly what a static bag-of-cards oracle represents worst. So at the
deep end you likely need either engineered dynamic features distilled from sims
(expected cards-played-per-turn, damage curve over first N turns, power count) or
the actual matchup *simulation* against the known boss. Strongest argument for
keeping sims as ground truth at Act 3 / Heart. `V₂`'s horizon may need to reach
*through* the Act 3 boss to credit scaling — validate empirically; "survived Act 2
comfortably" ≠ "beats Time Eater".

### Representation note: deck multiset is sufficient

The multiset (+ relics, HP, enemy) is a sufficient statistic for the outcome
*distribution* — draw order, shuffle, intents are RNG you integrate over.
Consistency ("will I draw my combo in time") IS a function of composition. So the
oracle isn't blind to draw order: train it on many sim rollouts per deck varying
draw RNG, and the empirical outcome distribution *is* the consistency signal. The
difficulty is function approximation of combinatorial AND-interactions, which is
sample-hungry — engineered features (expected-turn-to-draw, energy-vs-combo-cost,
draw-card density) linearize it and cut sample needs.

## Data collection ("for science" = exploration runs)

Plan: collect many full runs, distill per-decision strategic notes. Use SMC-style
resampling at act boundaries — simulate ~1M Act 1 runs, keep survivors, extend
into Act 2, refill, repeat per act. Acts are a natural checkpoint (amortizes the
shared prefix — never re-sim Act 1 to study Act 3).

### Known statistical traps

- **Particle depletion.** Refilling 1M from `P·1M` survivors by *duplication*
  means effective sample size = distinct survivors, shrinking multiplicatively
  (`P₁·P₂·P₃·…`). By the Heart, "1M runs" may descend from very few distinct
  ancestors. The decisions we most want notes for (early, deck-defining picks)
  get their signal from the far future — exactly where diversity has collapsed.
  - Mitigations: stratified resampling (bin survivors by archetype/HP/key relics,
    resample within bins to preserve rare-but-viable builds); track effective
    sample size and attach distinct-ancestor counts to early-decision notes;
    hybrid — fresh independent runs for early acts (prefix is cheap), resample for
    late acts (prefix is expensive).
  - **Deck-augmentation jitter** (roughening / regularized particle filter): at
    act boundaries, perturb resampled decks slightly (in addition to reseeding) —
    "this deck survived; it probably would've with minor perturbations; let's see
    how it fares." Much cheaper than a genuine new ancestor, but worse data, and
    the worseness has a specific shape:
    - **Good as value-oracle training augmentation** (free regularization, fills
      input-space gaps). **Biased as a reach-distribution estimate** — jittered
      decks put mass on configurations the policy never builds, so don't use them
      to weight `E[V₂(entry state)]` in the bootstrap. Train the oracle on them;
      don't let them define "what states occur."
    - Does **not** un-deplete: a perturbed copy shares ~all the ancestor's
      history, so it smears each lineage into a local cloud rather than adding
      distinct lineages — effective ancestor count barely moves. Coverage/variance
      trick, not an early-decision-credit fix. Also, perturbing *at the boundary*
      adds act-2/3 entry-state diversity but no new act-1 decision contexts.
    - Make the kernel **policy-plausible** (bias toward realizable counterfactual
      choices like "took card B not A at that reward") rather than uniform deck
      noise — keeps it near the reachable manifold and approximates a real
      alternate ancestor. Arbitrary edits can fabricate decks the policy can't hold.
    - Anneal bandwidth with depth: jitter compounds across boundaries (1→2 and
      2→3 stack), drifting further from any real deck each act.
- **Duplicates need independent downstream RNG**, or copies replay identically and
  add zero information. Reseeding gives many *futures* per entry state (good for
  evaluating that act's decisions) but never more distinct *entry states*.
- **Exploration skews the reach distribution.** "For science" (off-policy) Act 1
  play yields survivors from the *exploratory* distribution, not what the deployed
  agent faces. Fine for coverage; skewed for on-policy entry-state estimation. Be
  explicit per batch which one you're buying.
- **Get numbers from statistics, synergy from the LLM.** Don't ask the LLM to
  invent card values — aggregate sim outcomes give value directly. Reserve the LLM
  for conditional/synergy prose ("Pommel Strike is strong with a draw payoff") that
  numbers can't express. Freeze notes for v1 (re-collecting with the noted agent is
  a policy-iteration loop — defer).

### Counterfactual rollouts (for per-decision value)

Fork a run at the decision being graded, change one choice, play both branches
with common random numbers, measure the outcome delta. Notes:
- The measured delta is the **total causal effect** under the policy (includes
  downstream "drift") — that's the right quantity for a card pick; we *want* to
  credit a card for the better decks it enables. The drift is variance, not bias;
  the mean over many CRN-paired rollouts is unbiased.
- **Discipline: one fork = one attributable datapoint.** Don't harvest late-decision
  values off a run already perturbed early — those are contaminated. To grade a
  floor-12 decision, fork at floor 12.
- **Truncate + bootstrap** with the value oracle to cap variance: roll forward K
  floors/actions, then score the state with the oracle instead of playing to the end.
- The principled variance fix is advantage-vs-baseline (the oracle). That's an
  AlphaZero-style value-iteration loop if the oracle trains on rollouts that used
  it — powerful but non-stationary; keep v1 supervised + frozen.

### Run traces, labels, and benchmarking

Collect full Act 1 runs to JSONL (`ProbeCollector` in `probe_data.py` via
`run_data_collection_batch.py` and friends). Each line is a discriminated record:
`outcome`, `room_delta`, `character_state`, `probe`, `decision`, `path_step`, …

**Ground truth lives in `sts_env`, not the pilot.** For combat rooms,
`room_delta.changes` includes an `hp` delta: net change in `player_hp` across
the whole room visit, *after* env-side post-combat relic heals (Burning Blood,
Meat on the Bone, etc.). That is the run-layer permanent HP cost — what actually
compounds through the act. Prefer it over the pilot's
`effective_damage_taken` for oracle labels and pilot benchmarks; the latter is
an internal scoring convenience and can drift or bug independently of env
truth. `outcome.damage_taken` is still useful (combat-local raw damage,
`survived`, `turns`, `encounter_id`) but is not a substitute for the room diff
when heals apply.

**Tag which pilot produced each batch.** Oracle and probe distributions measure
value *for the agent that collected the data*, not abstract deck strength. Every
collection run should record (in JSONL metadata or MLflow params at minimum):

- Combat: planner class, `simulations`, `max_nodes`, `rollout_mode`,
  early-stop flags, potion virtual-cost mode
- Strategy: agent class, probe `simulations` / `max_nodes`, `max_encounters`,
  decision timeout

Without this, a rollout-policy change silently invalidates comparisons against
older traces and looks like an oracle regression when it is a policy shift.

**Guard against `sts_env` / run-layer drift.** Replay fixtures rebuild combats
via `build_combat(enc_type, enc_id, enc_seed, character)` with
`enc_seed = run_seed * 1000 + floor`. That only stays valid if combat rules,
relic implementations, and room bookkeeping in `sts_env` are unchanged. Pin an
`sts_env` revision (git ref or package version) on every fixture corpus and on
each collection batch; re-validate or discard holdout fixtures when env combat
or `finish_room` / `room_delta` semantics change. Agent-side changes to move
ordering or MCTS do *not* invalidate fixtures; env-side relic or damage fixes
do.

**Two benchmarks from the same traces — don't conflate them.**

| Bench | Question | Primary label |
|-------|----------|---------------|
| Matchup / oracle | Does predicted `V(state, enemy)` match reality? | `room_delta` hp on combat rooms; death from `outcome.survived` |
| Combat pilot | Did a pilot change help or hurt on real deck×enemy pairs? | Same labels, replayed with frozen `enc_seed` + entry character |

For the pilot bench specifically:

1. **Extract** combat-entry checkpoints: join each combat `outcome` with the
   pre-fight character (last `character_state` or `room_delta` chain on that
   floor).
2. **Stratify** — don't uniform-sample JSONL or the corpus becomes mostly
   hallway fights. Stratify on `encounter_id`, `room_type`, floor band, deck
   shape, HP fraction; cap per stratum.
3. **Hold out** by seed (or stratum) for tuning vs gate — never tune rollout
   policy on the holdout set (same discipline as counterfactual forks above).
4. **Replay** under new pilot config at fixed budget; compare Δ net HP /
   death rate vs baseline collected under the tagged pilot.

Hand-picked micro-benches (MCTS early-stop corpus, cultist-hp1, jaw-worm t0)
stay as fast regression tests. The run-derived stratified corpus is the
distribution-faithful gate for pilot and oracle work.

**Probe vs outcome residuals** (same trace, no extra sims): compare
`probe.distribution` to realized `room_delta` / `outcome` on the fight that
actually happened. Large systematic gaps on `(encounter_id, deck archetype)`
pairs prioritize pilot work before oracle training eats biased labels.

## RNG re-keying (prerequisite for clean counterfactuals)

Combat is already insulated per floor (`combat_seed = seed*1000 + floor_num`), so
in-combat decisions (e.g. drawing an extra card) do NOT change downstream
enemies/events/rewards — they only alter the rest of that fight.

What breaks common-random-numbers is the **run-level shared streams**
(`encounter_rng`, `reward_rng`): single advancing streams whose *position* depends
on how much randomness has been consumed. A counterfactual that changes the
number/order of draws — or which room is entered — desyncs everything downstream.

Fix (how the real game works): make run-level RNG **position-independent** — seed
each consumption from a stable location key (floor + domain + index), not a running
shared stream. Then changing the deck, an in-combat choice, or a reward leaves the
map/shop/event RNG at later floors untouched. Residual you can't remove: a different
deck shuffled with the same seed still draws in a different order — but layout,
stock, intents, and event identity stay pinned. "Didn't matter so far"; matters for
attributable counterfactuals.

## Combat pilot

**Decision: stick with high-sim-count MCTS as the pilot for now.** Do not invest in
a better combat pilot yet.

- This is self-consistent: while pilot = data-collector = deployment agent, the
  oracle correctly predicts "outcome when *our* MCTS flies this deck" — which is
  what happens at runtime. The oracle measures value *for the agent*, not deck
  strength as played by an expert. Keep notes/oracle scoped to that; don't let them
  masquerade as universal deckbuilding truth.

### Known pilot limitations

The limitations below are accepted for the current scope. Each also creates a
**pivot-avoidance bias**: the agent declines to pick up the enabler that leads to
the broken archetype, not just fails to play it once built.

1. **Infinite / high-draw decks** — open-loop MCTS cannot condition on what you
   drew mid-turn. Sim count buys breadth across RNG samples, not closed-loop
   planning. More sims won't fix the inability to sequence on the cards currently
   in hand. Ironclad has few such decks (they need rare card/relic combos like
   Corruption + Dead Branch), so the blind spot is narrow — but it is systematic.
   See *Deferred: horizon for high-action-count decks* below.

2. **Block-as-damage archetypes (Body Slam + Calipers)** — this is primarily a
   **strategy probe failure**, not a combat pilot failure. When Body Slam is
   actually in hand, the MCTS tree (2-3 actions deep) can find the correct
   within-turn ordering: "Defend → Body Slam" fits inside the PV and the tree
   explores it directly. The combat pilot would likely play it correctly.
   The problem is that the card never gets picked up, because probes are
   dominated by the greedy rollout across many turns and multiple encounters.
   The rollout plays Body Slam before block cards every time it controls play
   (`ATTACK` tier 50 < `BLOCK` tier 60), so the measured value of adding Body
   Slam to the deck is systematically depressed. This is pure pivot-avoidance
   bias: the card appears weak at pick time, gets passed, and the archetype
   never forms.
   Calipers compounds this: retained block makes block a genuine cross-turn
   resource (not just ephemeral), but the rollout can't see cross-turn value,
   so the synergy is doubly invisible to the probe.

### Deferred: archetype validation corpus

The limitations above are currently argued from mechanism (rollout ordering,
open-loop structure, probe depth). To make them rigorous without waiting for
full run traces, build a **frozen archetype corpus** and measure where the
pilot/probe stack actually fails.

**Source:** Ironclad deck archetypes from community docs (e.g. Slay the Spire
wiki) — hypothesis generators, not ground truth. Wiki "good deck" ≠ positive
probe delta under *our* agent; the bench validates *our* blind spots.

**Corpus shape** (~8–12 entries): for each archetype, a minimal
Act-1-realizable deck (starter + a few key cards + 0–2 obtainable relics),
one **pivot card** the archetype depends on, and a small encounter panel
(stratified: scaling elites, multi-hit, burst hallway, etc.). Truncate wiki
lists to cards/relics reachable in Act 1; note Act 2+ enablers as
"expected invisible until later."

**Two-layer measurement** — separates pivot-avoidance from pilot failure:

| Layer | Question | How |
|-------|----------|-----|
| Probe delta | Does adding the pivot card look good at pick time? | `probe_with_card` vs baseline at **SimStrategyAgent budgets** (5k nodes/sims, multi-encounter panel) |
| Combat pilot | Given the finished deck, does MCTS play it well? | Full combat replay (`MCTSPlanner` loop), same seeds |

Interpretation: probe wrong + combat OK → pivot-avoidance (Body Slam). Both
wrong → open-loop / infinite-style pilot limit. Probe OK + combat wrong → rare
(tree enough to value, not to execute). Aggro/Anger-style decks are sanity
controls — kill-first rollout should look strong.

**Deliverable (when revisited):** `data/archetype_corpus.json` + a slow test or
bench script emitting archetype × pivot × expected failure class × measured
probe Δ × combat outcome. Gate rollout-policy changes on this corpus *and* the
run-derived holdout (see *Deferred: rollout / completion policy*); micro-benches
alone are not enough.

Not scheduled for implementation now — notes only.

### Deferred: horizon for high-action-count decks

Best current idea for piloting high-action decks: horizon measured as **X actions
ahead, not X turns ahead** — which could also handle infinites (mid-turn evals get
messy). Caveats for when this is picked up:
- Depth alone is half the beast. True infinites also need within-turn branching
  control (the per-turn action tree explodes) and loop/transposition detection
  (don't re-search equivalent states).
- Extra cards arrive mid-turn, so good piloting is also the *closed-loop* axis
  (react to what you drew) — coupled to horizon, not separate. Expect to need some
  closed-loop branching + loop detection, not just more depth.
- Separate can of worms. Deliberately deferred.

### Cost note

High-sim MCTS over ~1M runs/act is compute-heavy. Later relief without "a better
pilot": once the matchup oracle exists, use it as the MCTS leaf evaluator to
shorten rollouts — same algorithm, cheaper search.

### Deferred: rollout / completion policy

Current shared move ordering (`_ordered_actions` in `tree_search.py`) is
**kill-first** (attack before block) — lifted from tree-search alpha pruning,
where finding a fast zero-damage kill line unlocks massive cutoffs. Open-loop
MCTS inherits the greedy rollout bias without the pruning payoff; see run-trace
benchmarking above for measuring where that hurts (e.g. sentries, scaling
fights, intentional early damage).

Candidate directions when revisited — after a stratified holdout corpus exists
(and ideally the *archetype validation corpus* above):

- Fight-conditioned rollout mode (scaling / multi-hit patterns vs stabilize)
- Rollout truncation when already worse than best alive seen (telemetry hook
  exists as `would_alpha_cut_at_rollout_frac`)
- Learned completion policy / oracle-as-leaf replacing `_heuristic_rollout`

Gate any change on the run-derived pilot bench, not micro-bench alone.

## Out of scope for "full StS" (env work, not agent work)

Acts 2–3 + Heart, other characters (Silent/Defect/Watcher), Ascension 1–20 combat
rules, campfire Dig/Lift/Toke, remaining Act 1 events (~half), full relic/potion
fidelity. These gate the agent but are `sts_env` content, not decision logic.
