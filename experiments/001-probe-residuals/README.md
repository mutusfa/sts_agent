# Experiment 001: Probe Residuals

**Date:** June 2026  
**Status:** Prototype complete (`smoke_probes/`)

## Hypothesis

MCTS probe `expected_damage` and `death_rate` correlate with realized combat outcomes. Large systematic residuals on `(encounter_id, floor band)` pairs indicate biased probe labels before training a matchup oracle on them.

## Method

1. Load `ProbeCollector` JSONL from `--data` (default `smoke_probes/`).
2. Join `probe` rows to `outcome` rows on `run_seed` + floor + `encounter_id` (relaxed join when outcomes lack deck multiset).
3. Compare `pred_expected_damage` vs `actual_damage_taken`; `pred_death_rate` vs `1 - survived`.
4. Stratify residuals by encounter and floor band; emit calibration table + scatter/histogram plots.

## Results (smoke_probes, 33 seeds)

| Metric | Value |
|--------|-------|
| Probes | 6,613 |
| Outcomes | 404 |
| Joined fights | 39 |
| Damage MAE | 12.1 |
| Damage bias (pred − actual) | +4.1 |
| Damage R² | −0.06 |
| Death calibration AUC | 0.99 |

**Interpretation:** Join count is low because most probes evaluate *upcoming* encounters at decision time, not the fight that actually resolved on that floor. Death-rate calibration on the 39 aligned fights looks strong; damage point prediction is noisy on this tiny join set. Re-run on full probe JSONL + MLflow db floor spans for env-truth `net_hp_delta` labels once the clean `data_collection_traces.db` lands.

## Usage

```bash
./experiments/001-probe-residuals/run.sh --data smoke_probes
# or
python experiments/001-probe-residuals/scripts/run.py --data smoke_probes --out experiments/001-probe-residuals/results
```

## Files

- `scripts/run.py` — main analysis
- `results/metrics.json` — regenerated metrics (gitignored)
- `results/residual_*.png` — plots (gitignored)
