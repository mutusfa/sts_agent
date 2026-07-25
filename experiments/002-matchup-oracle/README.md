# Experiment 002: Matchup Oracle (Realized Combat)

**Date:** June 2026  
**Status:** Trained on 10k MLflow DB (`experiments/2026_06_10k_run/`)

## Hypothesis

A LightGBM model on deck multiset + relics + potions + HP + floor + encounter id can predict **realized** fight damage and death fast enough to replace per-decision MCTS at strategy time.

## Method

1. `load_combat_matchup_rows` on `data_collection_traces.db` — monster/elite/boss floor spans with pre-combat state.
2. `FeatureBuilder`: multiset card counts + relic/potion multi-hot + scalars + encounter one-hot.
3. Train `LGBMRegressor` on `damage_taken` and death (`1 - survived`).
4. Hold out 20% of **trace ids** (`GroupShuffleSplit`).
5. Report MAE/R², death AUC, inference latency.

Legacy MCTS distillation mode (probe JSONL targets) remains available via `--data smoke_probes`.

## Results (10k MLflow DB, ~25.7k runs)

| Metric | Value |
|--------|-------|
| Combat rows | 218,207 |
| Test rows | 43,390 |
| Damage MAE | 5.07 |
| Damage R² | 0.84 |
| Death AUC | 0.99 |
| Per-row predict latency | ~0.95 ms |

Top features: `hp_frac`, `floor`, encounter one-hots (`Lagavulin`, `guardian`, …), key cards (`Metallicize`, `SpotWeakness`, …).

**Interpretation:** Realized-outcome training on full-fidelity pre-combat states works well at scale. Death is rare (~4.4% test positive rate) but well calibrated. Compare damage residuals to experiment 001 for probe-vs-reality gap when evaluating MCTS replacement.

## Usage

```bash
# Default: 10k MLflow DB
./experiments/002-matchup-oracle/run.sh

# Legacy MCTS distillation on probe JSONL
./experiments/002-matchup-oracle/run.sh --data smoke_probes
```

## Files

- `scripts/train.py`
- `results/damage_model.txt`, `results/death_model.txt` (gitignored)
- `results/metrics.json`
