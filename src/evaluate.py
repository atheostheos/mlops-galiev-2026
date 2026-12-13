"""Стадия evaluate.

Считает метрики обученной модели на отложенном test-наборе
и проверяет порог качества evaluate.min_roc_auc.
Завершается с кодом 1, если ROC-AUC ниже порога — так CI не пустит
плохую модель дальше.

Запуск: python -m src.evaluate
"""

from __future__ import annotations

import json
import os
import sys
from typing import Any, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score, roc_curve
from sklearn.pipeline import Pipeline

from src.config import TARGET, feature_columns, load_params, resolve
from src.logging_setup import setup_logging

log = setup_logging()


def compute_metrics(
    params: dict[str, Any], pipe: Pipeline, df: pd.DataFrame, compute_roc: bool = False
) -> tuple[dict[str, float], np.ndarray, Optional[list[dict[str, float]]]]:
    thresh = params["evaluate"]["threshold"]

    y_true = df[TARGET]

    y_proba = pipe.predict_proba(df[feature_columns(params)])[:, 1]
    y_pred = (y_proba >= thresh).astype(int)

    roc_points = None
    if compute_roc:
        fpr, tpr, _ = roc_curve(y_true, y_proba)
        step = max(1, len(fpr) // 200)
        roc_points = [
            {"fpr": float(a), "tpr": float(b)} for a, b in zip(fpr[::step], tpr[::step], strict=True)
        ]

    return (
        {
            "roc_auc": float(roc_auc_score(y_true, y_proba)),
            "pr_auc": float(average_precision_score(y_true, y_proba)),
            "f1": float(f1_score(y_true, y_pred)),
        },
        y_proba,
        roc_points,
    )


def compute_metrics_segment(
    params: dict[str, Any], pipe: Pipeline, df: pd.DataFrame
) -> dict[str, dict[str, dict[str, any]]]:
    data = df.copy()
    data["tenure_group"] = pd.cut(
        data["tenure_months"],
        bins=[0, 12, 36, float("inf")],
        labels=["new (1-12)", "middle (13-36)", "old (37+)"],
    )

    metrics_by_segment = {}
    for column in ["contract_type", "internet_service", "tenure_group"]:
        metrics_by_segment[column] = {}
        for segment_name, segment_df in data.groupby(column, observed=True):
            segment_metrics: dict[str, any] = {
                "n": len(segment_df),
                "roc_auc": None,
            }
            if segment_df[TARGET].nunique() >= 2:
                proba = pipe.predict_proba(segment_df[feature_columns(params)])[:, 1]
                roc_auc = float(roc_auc_score(segment_df[TARGET], proba))
                segment_metrics["roc_auc"] = roc_auc

            metrics_by_segment[column][str(segment_name)] = segment_metrics

    return metrics_by_segment


def main() -> None:
    params = load_params()

    model_path = os.path.join(resolve(params["train"]["save_dir"]), "model.joblib")
    if not os.path.exists(model_path):
        log.error(f"Model not found: {model_path}. Run `make train` first")
        sys.exit(1)
    pipe = joblib.load(model_path)
    log.info(f"Model loaded from: {model_path}")

    test = pd.read_csv(os.path.join(resolve(params["data"]["processed_dir"]), "test.csv"))
    log.info("Test data loaded")

    metrics, _, roc_points = compute_metrics(params, pipe, test, compute_roc=True)
    log.info(f"Test metrics: {metrics}")
    metrics["metrics_by_segment"] = compute_metrics_segment(params, pipe, test)

    reports_dir = resolve(params["reports"]["dir"])
    os.makedirs(reports_dir, exist_ok=True)
    reports_path = os.path.join(reports_dir, "eval_metrics.json")
    with open(reports_path, "w") as f:
        json.dump(metrics, f, indent=2)
        f.write("\n")
    log.info(f"Metrics saved to: {reports_path}")

    roc_path = os.path.join(reports_dir, "roc.json")
    with open(roc_path, "w", encoding="utf-8") as f:
        json.dump(roc_points, f, indent=2)
        f.write("\n")

    min_roc_auc = params["evaluate"]["min_roc_auc"]
    if metrics["roc_auc"] < min_roc_auc:
        log.error(f"ROC-AUC {metrics['roc_auc']:.4f} is lower than specified threshold {min_roc_auc:.4f}")
        sys.exit(1)
    log.info(f"Quality gate passed: ROC-AUC {metrics['roc_auc']:.4f} >= {min_roc_auc:.4f}")

    min_roc_auc_segment = params["evaluate"]["min_roc_auc_segment"]
    failed_segments = [
        (column, segment, segment_metrics)
        for column, segments in metrics["metrics_by_segment"].items()
        for segment, segment_metrics in segments.items()
        if segment_metrics["n"] > 200
        and segment_metrics["roc_auc"] is not None
        and segment_metrics["roc_auc"] < min_roc_auc_segment
    ]
    if failed_segments:
        for column, segment, segment_metrics in failed_segments:
            log.error(
                f"Segment {column}={segment!r} ROC-AUC {segment_metrics['roc_auc']:.4f} "
                f"is lower than specified threshold {min_roc_auc_segment:.4f}"
            )
        sys.exit(1)
    log.info(f"Segment quality gate passed: ROC-AUC >= {min_roc_auc_segment:.4f}")


if __name__ == "__main__":
    main()
