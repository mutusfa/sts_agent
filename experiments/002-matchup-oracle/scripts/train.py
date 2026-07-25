#!/usr/bin/env python3
"""Experiment 002: fast matchup oracle (realized combat or MCTS distillation)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from experiments.lib.features import FeatureBuilder
from experiments.lib.metrics import classification_metrics, regression_metrics, write_metrics
from experiments.lib.mlflow_db import load_combat_matchup_rows
from experiments.lib.traces import load_probe_dir, records_to_dataframe

_DEFAULT_DB = Path("experiments/2026_06_10k_run/data_collection_traces.db")


def _state_row(row: pd.Series) -> dict:
  return {
      "deck_multiset": row.get("deck_multiset") or {},
      "relics": row.get("relics") or [],
      "potions": row.get("potions") or [],
      "player_hp": row.get("player_hp"),
      "player_max_hp": row.get("player_max_hp"),
      "gold": row.get("gold"),
      "floor": row.get("floor"),
  }


def _train_models(
    rows: pd.DataFrame,
    *,
    damage_col: str,
    death_col: str,
    out_dir: Path,
    test_fraction: float,
    meta: dict,
) -> dict:
  rows = rows.dropna(subset=[damage_col, death_col, "run_seed"])
  if rows.empty:
    payload = {"error": "no training rows", **meta}
    write_metrics(out_dir / "metrics.json", payload)
    return payload

  states = [_state_row(r) for _, r in rows.iterrows()]
  builder = FeatureBuilder().fit(states)
  enc_ids = rows["encounter_id"].fillna("").tolist()
  floors = rows["floor"].fillna(0).astype(int).tolist()
  X, columns = builder.transform(states, encounter_ids=enc_ids, floors=floors)
  y_damage = rows[damage_col].to_numpy(dtype=float)
  y_death = rows[death_col].to_numpy(dtype=float)
  groups = rows["run_seed"].astype(str).to_numpy()

  splitter = GroupShuffleSplit(n_splits=1, test_size=test_fraction, random_state=42)
  train_idx, test_idx = next(splitter.split(X, y_damage, groups))

  damage_model = lgb.LGBMRegressor(
      n_estimators=300,
      learning_rate=0.05,
      num_leaves=31,
      random_state=42,
      verbose=-1,
  )
  damage_model.fit(X[train_idx], y_damage[train_idx])
  damage_pred = damage_model.predict(X[test_idx])

  death_model = lgb.LGBMRegressor(
      n_estimators=300,
      learning_rate=0.05,
      num_leaves=31,
      random_state=42,
      verbose=-1,
  )
  death_model.fit(X[train_idx], y_death[train_idx])
  death_pred = np.clip(death_model.predict(X[test_idx]), 0.0, 1.0)

  t0 = time.perf_counter()
  for i in test_idx:
    damage_model.predict(X[i : i + 1])
  per_row_ms = (time.perf_counter() - t0) / len(test_idx) * 1000

  t0 = time.perf_counter()
  damage_model.predict(X[test_idx])
  batch_ms = (time.perf_counter() - t0) * 1000

  payload = {
      **meta,
      "n_rows": int(len(rows)),
      "n_train": int(len(train_idx)),
      "n_test": int(len(test_idx)),
      "feature_columns": len(columns),
      "damage": regression_metrics(y_damage[test_idx], damage_pred),
      "death": regression_metrics(y_death[test_idx], death_pred),
      "death_auc": classification_metrics(
          (y_death[test_idx] > 0.5).astype(int), death_pred
      ),
      "latency_ms": {
          "per_row_predict": per_row_ms,
          "batch_predict_total": batch_ms,
      },
      "top_damage_features": sorted(
          zip(columns, damage_model.feature_importances_.tolist(), strict=True),
          key=lambda x: x[1],
          reverse=True,
      )[:15],
  }
  out_dir.mkdir(parents=True, exist_ok=True)
  damage_model.booster_.save_model(str(out_dir / "damage_model.txt"))
  death_model.booster_.save_model(str(out_dir / "death_model.txt"))
  write_metrics(out_dir / "metrics.json", payload)
  return payload


def run_from_db(
    db_path: Path,
    out_dir: Path,
    *,
    test_fraction: float = 0.2,
) -> dict:
  rows = load_combat_matchup_rows(db_path)
  return _train_models(
      rows,
      damage_col="damage_taken",
      death_col="died",
      out_dir=out_dir,
      test_fraction=test_fraction,
      meta={
          "source": "mlflow_db",
          "db_path": str(db_path),
          "sources": rows["source"].value_counts().to_dict() if not rows.empty else {},
      },
  )


def run_from_probes(
    data_dir: Path,
    out_dir: Path,
    *,
    test_fraction: float = 0.2,
) -> dict:
  grouped = load_probe_dir(data_dir)
  probes = records_to_dataframe(grouped.get("probe", []), "probe")
  probes = probes.dropna(subset=["pred_expected_damage", "run_seed"])
  probes = probes.rename(
      columns={
          "pred_expected_damage": "damage_taken",
          "pred_death_rate": "died",
      }
  )
  return _train_models(
      probes,
      damage_col="damage_taken",
      death_col="died",
      out_dir=out_dir,
      test_fraction=test_fraction,
      meta={
          "source": "probe_jsonl",
          "data_dir": str(data_dir),
      },
  )


def main(argv: list[str] | None = None) -> int:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
      "--db",
      type=Path,
      default=_DEFAULT_DB,
      help="MLflow sqlite db with floor combat spans (default training source)",
  )
  parser.add_argument(
      "--data",
      type=Path,
      default=None,
      help="Probe JSONL directory for legacy MCTS distillation mode",
  )
  parser.add_argument("--out", type=Path, default=Path("experiments/002-matchup-oracle/results"))
  args = parser.parse_args(argv)
  if args.data is not None:
    payload = run_from_probes(args.data, args.out)
  elif args.db.exists():
    payload = run_from_db(args.db, args.out)
  else:
    payload = {"error": f"db not found: {args.db}"}
    write_metrics(args.out / "metrics.json", payload)
  print(json.dumps(payload, indent=2))
  return 0 if "error" not in payload else 1


if __name__ == "__main__":
  sys.exit(main())
