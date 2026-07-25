#!/usr/bin/env python3
"""Experiment 001: probe prediction vs realized combat outcomes."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.lib.joins import join_probes_to_outcomes
from experiments.lib.metrics import classification_metrics, regression_metrics, write_metrics
from experiments.lib.traces import load_probe_dir, records_to_dataframe


def _floor_band(floor: int) -> str:
  if floor <= 3:
    return "early"
  if floor <= 8:
    return "mid"
  if floor <= 12:
    return "late"
  return "boss_adjacent"


def _stratified_residuals(joined: pd.DataFrame) -> dict[str, dict[str, float]]:
  joined = joined.copy()
  joined["residual"] = joined["actual_damage_taken"] - joined["pred_expected_damage"]
  joined["floor_band"] = joined["floor"].map(lambda f: _floor_band(int(f)))
  out: dict[str, dict[str, float]] = {}
  for key, group in joined.groupby("encounter_id"):
    out[f"encounter:{key}"] = regression_metrics(
        group["actual_damage_taken"].to_numpy(),
        group["pred_expected_damage"].to_numpy(),
    )
  for key, group in joined.groupby("floor_band"):
    out[f"floor_band:{key}"] = regression_metrics(
        group["actual_damage_taken"].to_numpy(),
        group["pred_expected_damage"].to_numpy(),
    )
  return out


def _death_calibration(joined: pd.DataFrame) -> dict:
  combat = joined[joined["actual_survived"].notna()].copy()
  if combat.empty:
    return {}
  y_true = (~combat["actual_survived"].astype(bool)).astype(int).to_numpy()
  y_prob = combat["pred_death_rate"].fillna(0.0).to_numpy()
  return classification_metrics(y_true, y_prob)


def _plot_residuals(joined: pd.DataFrame, out_dir: Path) -> None:
  out_dir.mkdir(parents=True, exist_ok=True)
  fig, ax = plt.subplots(figsize=(6, 6))
  ax.scatter(joined["pred_expected_damage"], joined["actual_damage_taken"], alpha=0.4, s=12)
  lim = max(
      joined["pred_expected_damage"].max(),
      joined["actual_damage_taken"].max(),
      1.0,
  )
  ax.plot([0, lim], [0, lim], "--", color="gray", linewidth=1)
  ax.set_xlabel("Probe expected_damage")
  ax.set_ylabel("Actual damage_taken")
  ax.set_title("Probe vs outcome (001)")
  fig.tight_layout()
  fig.savefig(out_dir / "residual_scatter.png", dpi=120)
  plt.close(fig)

  joined = joined.copy()
  joined["residual"] = joined["actual_damage_taken"] - joined["pred_expected_damage"]
  fig, ax = plt.subplots(figsize=(7, 4))
  ax.hist(joined["residual"].dropna(), bins=40)
  ax.set_xlabel("actual - predicted damage")
  ax.set_ylabel("count")
  ax.set_title("Residual distribution")
  fig.tight_layout()
  fig.savefig(out_dir / "residual_hist.png", dpi=120)
  plt.close(fig)


def run(data_dir: Path, out_dir: Path) -> dict:
  grouped = load_probe_dir(data_dir)
  probes = records_to_dataframe(grouped.get("probe", []), "probe")
  outcomes = records_to_dataframe(grouped.get("outcome", []), "outcome")
  joined = join_probes_to_outcomes(probes, outcomes)

  if joined.empty:
    payload = {
        "n_joined": 0,
        "error": "no probe/outcome joins — check data path",
    }
    write_metrics(out_dir / "metrics.json", payload)
    return payload

  overall = regression_metrics(
      joined["actual_damage_taken"].to_numpy(),
      joined["pred_expected_damage"].to_numpy(),
  )
  payload = {
      "data_dir": str(data_dir),
      "n_probes": int(len(probes)),
      "n_outcomes": int(len(outcomes)),
      "n_joined": int(len(joined)),
      "overall_damage": overall,
      "stratified": _stratified_residuals(joined),
      "death_calibration": _death_calibration(joined),
  }
  write_metrics(out_dir / "metrics.json", payload)
  joined.to_parquet(out_dir / "joined.parquet", index=False)
  _plot_residuals(joined, out_dir)
  return payload


def main(argv: list[str] | None = None) -> int:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--data", type=Path, default=Path("smoke_probes"))
  parser.add_argument("--out", type=Path, default=Path("experiments/001-probe-residuals/results"))
  args = parser.parse_args(argv)
  payload = run(args.data, args.out)
  print(json.dumps(payload, indent=2))
  return 0 if payload.get("n_joined", 0) > 0 else 1


if __name__ == "__main__":
  sys.exit(main())
