#!/usr/bin/env python3
"""Evaluate default vs trained score model on labeled feature rows.

Usage:
  python backend/scripts/evaluate_model.py
  python backend/scripts/evaluate_model.py --data backend/app/model_artifacts/training_examples.jsonl
  python backend/scripts/evaluate_model.py --threshold 8
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from statistics import mean
from typing import Dict, List, Tuple

# Make backend/app importable when running from repo root.
BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.model_tuning import (
    DEFAULT_MODEL,
    FEATURE_ORDER,
    TRAINING_FILE,
    load_score_model,
    predict_score,
)


def load_rows(path: Path) -> List[Dict]:
    if not path.exists():
        return []

    rows: List[Dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue

            features = row.get("features")
            target = row.get("target_score")
            if not isinstance(features, dict) or target is None:
                continue

            normalized_features = {key: float(features.get(key, 0.0)) for key in FEATURE_ORDER}
            rows.append({"features": normalized_features, "target_score": float(target)})

    return rows


def mae(y_true: List[float], y_pred: List[float]) -> float:
    return mean(abs(a - b) for a, b in zip(y_true, y_pred))


def rmse(y_true: List[float], y_pred: List[float]) -> float:
    return math.sqrt(mean((a - b) ** 2 for a, b in zip(y_true, y_pred)))


def within_threshold(y_true: List[float], y_pred: List[float], threshold: float) -> float:
    hits = [1 for a, b in zip(y_true, y_pred) if abs(a - b) <= threshold]
    return (sum(hits) / max(1, len(y_true))) * 100.0


def evaluate(rows: List[Dict], model: Dict, threshold: float) -> Dict[str, float]:
    y_true = [float(r["target_score"]) for r in rows]
    y_pred = [predict_score(r["features"], model) for r in rows]

    return {
        "mae": round(mae(y_true, y_pred), 4),
        "rmse": round(rmse(y_true, y_pred), 4),
        "within_threshold_pct": round(within_threshold(y_true, y_pred, threshold), 2),
    }


def compare(rows: List[Dict], threshold: float) -> Tuple[Dict, Dict]:
    default_metrics = evaluate(rows, DEFAULT_MODEL, threshold)
    trained_metrics = evaluate(rows, load_score_model(), threshold)
    return default_metrics, trained_metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate score calibration quality")
    parser.add_argument(
        "--data",
        type=Path,
        default=TRAINING_FILE,
        help="Path to JSONL labeled rows with features + target_score",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=10.0,
        help="Acceptable absolute score error threshold",
    )
    args = parser.parse_args()

    rows = load_rows(args.data)
    if len(rows) < 3:
        print(f"Not enough labeled rows in {args.data}. Need at least 3 rows.")
        return

    default_metrics, trained_metrics = compare(rows, args.threshold)

    print(f"Rows evaluated: {len(rows)}")
    print(f"Threshold: +/-{args.threshold}")
    print("\nDefault model")
    print(f"  MAE: {default_metrics['mae']}")
    print(f"  RMSE: {default_metrics['rmse']}")
    print(f"  Within threshold: {default_metrics['within_threshold_pct']}%")

    print("\nTrained model")
    print(f"  MAE: {trained_metrics['mae']}")
    print(f"  RMSE: {trained_metrics['rmse']}")
    print(f"  Within threshold: {trained_metrics['within_threshold_pct']}%")

    delta_mae = round(default_metrics["mae"] - trained_metrics["mae"], 4)
    delta_rmse = round(default_metrics["rmse"] - trained_metrics["rmse"], 4)
    delta_within = round(
        trained_metrics["within_threshold_pct"] - default_metrics["within_threshold_pct"],
        2,
    )
    print("\nImprovement (trained - default)")
    print(f"  MAE improvement: {delta_mae}")
    print(f"  RMSE improvement: {delta_rmse}")
    print(f"  Within-threshold improvement: {delta_within}%")


if __name__ == "__main__":
    main()
