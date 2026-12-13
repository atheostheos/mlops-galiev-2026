import argparse
import json

import pandas as pd

from src.config import TARGET, feature_columns, load_params


def build_report(reference: pd.DataFrame, current: pd.DataFrame, columns: list):
    from evidently.metric_preset import DataDriftPreset, TargetDriftPreset
    from evidently.report import Report

    presets = [DataDriftPreset()]
    if TARGET in reference.columns and TARGET in current.columns:
        presets.append(TargetDriftPreset())

    keep = [c for c in columns + [TARGET] if c in reference.columns and c in current.columns]
    report = Report(metrics=presets)
    report.run(reference_data=reference[keep], current_data=current[keep])
    return report


def summarize(report) -> dict:
    """Достаём из отчёта то немногое, по чему принимается решение."""
    payload = report.as_dict()
    result = payload["metrics"][0]["result"]
    by_column = [
        metric["result"]["drift_by_columns"]
        for metric in payload["metrics"]
        if "drift_by_columns" in metric["result"]
    ][0]

    return {
        "dataset_drift": bool(result.get("dataset_drift", False)),
        "share_of_drifted_columns": float(result.get("share_of_drifted_columns", 0.0)),
        "n_drifted_columns": int(result.get("number_of_drifted_columns", 0)),
        "drifted_columns": sorted(n for n, i in by_column.items() if i.get("drift_detected")),
    }


def main():
    params = load_params()
    argparser = argparse.ArgumentParser()
    argparser.add_argument("--reference", default="data/processed/train.csv")
    argparser.add_argument("--current", default="data/raw/fresh.csv")
    argparser.add_argument("--columns", nargs="+", default=feature_columns(params))
    args = argparser.parse_args()

    report = build_report(
        reference=pd.read_csv(args.reference), current=pd.read_csv(args.current), columns=args.columns
    )

    report.save_html("reports/drift.html")
    summary = summarize(report)
    with open("reports/drift.json", "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
