#!/usr/bin/env python3
"""Experiment 003: per-floor act value function V(state,floor) -> P(beat boss)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

from experiments.lib.features import FeatureBuilder
from experiments.lib.metrics import classification_metrics, write_metrics
from experiments.lib.mlflow_db import load_floor_spans, terminal_outcome_by_trace
from experiments.lib.paired_runs import load_paired_runs_act_value_rows

_DEFAULT_DB = Path("experiments/2026_06_10k_run/data_collection_traces.db")


def _rows_from_mlflow_db(db_path: Path) -> pd.DataFrame:
  floors = load_floor_spans(db_path, experiment_id=11)
  if floors.empty:
    return pd.DataFrame()
  labels = terminal_outcome_by_trace(floors)
  rows: list[dict] = []
  for _, span in floors.iterrows():
    trace_id = span.get("mlflow_trace_id")
    if not trace_id:
      continue
    rows.append(
        {
            "run_seed": trace_id,
            "floor": int(span["floor"]),
            "deck_multiset": span.get("deck_multiset") or {},
            "relics": span.get("relics") or [],
            "potions": span.get("potions") or [],
            "player_hp": span.get("hp_before"),
            "player_max_hp": span.get("max_hp_before"),
            "gold": span.get("gold_before"),
            "beat_boss": labels.get(str(trace_id), 0),
            "source": "mlflow_db",
        }
    )
  return pd.DataFrame(rows)


def _state_from_row(row: pd.Series) -> dict:
  return {
      "deck_multiset": row.get("deck_multiset") or {},
      "relics": row.get("relics") or [],
      "potions": row.get("potions") or [],
      "player_hp": row.get("player_hp"),
      "player_max_hp": row.get("player_max_hp"),
      "gold": row.get("gold"),
      "floor": row.get("floor"),
  }


def _floor_sanity(y_true: np.ndarray, y_prob: np.ndarray, floors: np.ndarray) -> list[dict]:
  out = []
  for floor in sorted(set(floors.tolist())):
    mask = floors == floor
    if mask.sum() < 5:
      continue
    out.append(
        {
            "floor": int(floor),
            "count": int(mask.sum()),
            "actual_win_rate": float(y_true[mask].mean()),
            "mean_pred": float(y_prob[mask].mean()),
        }
    )
  return out


def _plot_floor_sanity(sanity: list[dict], out_dir: Path) -> None:
  if not sanity:
    return
  floors = [row["floor"] for row in sanity]
  actual = [row["actual_win_rate"] for row in sanity]
  pred = [row["mean_pred"] for row in sanity]
  fig, ax = plt.subplots(figsize=(8, 4))
  ax.plot(floors, actual, label="actual win rate", marker="o")
  ax.plot(floors, pred, label="mean predicted V", marker="x")
  ax.set_xlabel("floor")
  ax.set_ylabel("P(beat boss)")
  ax.legend()
  ax.set_title("Floor-conditioned sanity (003)")
  fig.tight_layout()
  fig.savefig(out_dir / "floor_sanity.png", dpi=120)
  plt.close(fig)


def run(
    *,
    paired_runs: Path | None,
    db_path: Path | None,
    out_dir: Path,
    test_fraction: float = 0.2,
) -> dict:
  frames: list[pd.DataFrame] = []
  if paired_runs and paired_runs.exists():
    frames.append(load_paired_runs_act_value_rows(paired_runs))
  if db_path and db_path.exists():
    frames.append(_rows_from_mlflow_db(db_path))
  if not frames:
    payload = {"error": "no training data source found"}
    write_metrics(out_dir / "metrics.json", payload)
    return payload

  data = pd.concat(frames, ignore_index=True)
  data = data.dropna(subset=["beat_boss", "floor"])
  states = [_state_from_row(r) for _, r in data.iterrows()]
  builder = FeatureBuilder().fit(states)
  floors = data["floor"].astype(int).tolist()
  X, columns = builder.transform(states, floors=floors)
  y = data["beat_boss"].astype(int).to_numpy()
  groups = data["run_seed"].astype(str).to_numpy()

  splitter = GroupShuffleSplit(n_splits=1, test_size=test_fraction, random_state=42)
  train_idx, test_idx = next(splitter.split(X, y, groups))

  lgbm = lgb.LGBMClassifier(
      n_estimators=400,
      learning_rate=0.05,
      num_leaves=31,
      random_state=42,
      verbose=-1,
  )
  lgbm.fit(X[train_idx], y[train_idx])
  lgbm_prob = lgbm.predict_proba(X[test_idx])[:, 1]

  scaler = StandardScaler()
  X_train_scaled = scaler.fit_transform(X[train_idx])
  logreg = LogisticRegression(max_iter=1000, random_state=42)
  logreg.fit(X_train_scaled, y[train_idx])
  logreg_prob = logreg.predict_proba(scaler.transform(X[test_idx]))[:, 1]

  sanity = _floor_sanity(y[test_idx], lgbm_prob, data.iloc[test_idx]["floor"].to_numpy())

  payload = {
      "db_path": str(db_path) if db_path else None,
      "sources": data["source"].value_counts().to_dict(),
      "n_rows": int(len(data)),
      "n_train": int(len(train_idx)),
      "n_test": int(len(test_idx)),
      "positive_rate": float(y.mean()),
      "lgbm": classification_metrics(y[test_idx], lgbm_prob),
      "logreg_baseline": classification_metrics(y[test_idx], logreg_prob),
      "floor_sanity": sanity,
      "top_features": sorted(
          zip(columns, lgbm.feature_importances_.tolist(), strict=True),
          key=lambda x: x[1],
          reverse=True,
      )[:20],
      "on_policy_note": (
          "V estimates P(beat boss | state, data-collection agent finishes run), "
          "not universal deck strength."
      ),
  }
  out_dir.mkdir(parents=True, exist_ok=True)
  lgbm.booster_.save_model(str(out_dir / "act_value_model.txt"))
  write_metrics(out_dir / "metrics.json", payload)
  _plot_floor_sanity(sanity, out_dir)
  return payload


def main(argv: list[str] | None = None) -> int:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
      "--paired-runs",
      type=Path,
      default=None,
      help="Optional coarse paired_runs JSONL fallback",
  )
  parser.add_argument(
      "--db",
      type=Path,
      default=_DEFAULT_DB,
      help="MLflow sqlite db with per-floor spans",
  )
  parser.add_argument("--out", type=Path, default=Path("experiments/003-act-value-function/results"))
  args = parser.parse_args(argv)
  payload = run(paired_runs=args.paired_runs, db_path=args.db, out_dir=args.out)
  print(json.dumps(payload, indent=2))
  return 0 if "error" not in payload else 1


if __name__ == "__main__":
  sys.exit(main())
