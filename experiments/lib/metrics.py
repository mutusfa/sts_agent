"""Shared evaluation helpers for oracle experiments."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import (
    brier_score_loss,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
)


def reliability_bins(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    n_bins: int = 10,
) -> list[dict[str, float]]:
  bins: list[dict[str, float]] = []
  edges = np.linspace(0.0, 1.0, n_bins + 1)
  for low, high in zip(edges[:-1], edges[1:], strict=True):
    mask = (y_prob >= low) & (y_prob < high if high < 1.0 else y_prob <= high)
    if not np.any(mask):
      continue
    bins.append(
        {
            "bin_low": float(low),
            "bin_high": float(high),
            "count": float(mask.sum()),
            "mean_pred": float(y_prob[mask].mean()),
            "mean_actual": float(y_true[mask].mean()),
        }
    )
  return bins


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
  return {
      "mae": float(mean_absolute_error(y_true, y_pred)),
      "r2": float(r2_score(y_true, y_pred)),
      "bias": float(np.mean(y_pred - y_true)),
  }


def classification_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, Any]:
  out: dict[str, Any] = {
      "brier": float(brier_score_loss(y_true, y_prob)),
      "positive_rate": float(y_true.mean()),
      "mean_pred": float(y_prob.mean()),
  }
  if len(np.unique(y_true)) > 1:
    out["auc"] = float(roc_auc_score(y_true, y_prob))
  else:
    out["auc"] = None
  out["reliability"] = reliability_bins(y_true, y_prob)
  return out


def write_metrics(path: Path, payload: dict[str, Any]) -> None:
  path.parent.mkdir(parents=True, exist_ok=True)
  path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
