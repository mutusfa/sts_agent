# Experiment 003: Act Value Function `V(state, floor) → P(beat boss)`

**Date:** June 2026  
**Status:** Full train on 10k MLflow DB (`experiments/2026_06_10k_run/`)

## Hypothesis

One on-policy value model per floor answers multiple strategic questions:

1. Deck strength vs population at this floor
2. Long-term card pick value (`argmax V(deck+card, floor)`)
3. Greed vs safety (spread of `V` across branches)
4. Risk/reward when upside is small
5. Run win probability

Pre-boss deaths are **label 0**, not censored data.

## Method

**Training row:** every floor snapshot in a run.  
**Features:** `deck_multiset`, relics, potions, gold, hp, `floor` (first-class).  
**Label:** 1 iff run beats act boss (`boss` span `survived=true`), else 0.

**Data:** `load_floor_spans(experiments/2026_06_10k_run/data_collection_traces.db)` — per-floor before-state + terminal label via trace id. ~402k rows from ~25.7k runs, full deck/relic/gold fidelity.

Models: `LGBMClassifier` + `LogisticRegression` baseline. Split by **trace id**.

## Results (10k MLflow DB)

| Metric | LGBM | LogReg |
|--------|------|--------|
| AUC | 0.72 | 0.69 |
| Rows | 401,735 | |
| Positive rate | 64.7% | |

Floor sanity: `mean_pred` and actual win rate both rise with floor (0.62 → 0.66 actual, 0.63 → 0.68 predicted by floor 16) as weak runs die off — much better separation than the coarse paired_runs prototype (AUC 0.57).

Top features: `hp_frac`, `floor`, `deck_size`, card counts (`ThunderClap`, `Inflame`, `ShrugItOff`, …).

**On-policy note:** `V` = P(beat boss | state, data-collection agent finishes the run), not universal deck strength.

## Usage

```bash
# Default: 10k MLflow DB
./experiments/003-act-value-function/run.sh

# Optional coarse fallback
./experiments/003-act-value-function/run.sh --paired-runs data/paired_runs_10k_es.jsonl
```

## Files

- `scripts/train.py`
- `results/act_value_model.txt`, `results/metrics.json`, `results/floor_sanity.png` (gitignored)
