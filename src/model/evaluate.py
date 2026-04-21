from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix


def evaluate_model(model_pkl: Path, feature_csv: Path, output_json: Path) -> None:
    bundle = joblib.load(model_pkl)
    model = bundle["model"]
    feature_columns = bundle["feature_columns"]

    df = pd.read_csv(feature_csv)
    if "split" in df.columns:
        test_df = df[df["split"] == "test"].copy()
        if test_df.empty:
            test_df = df.copy()
    else:
        test_df = df.copy()

    x_test = test_df[feature_columns].values
    y_true = test_df["label"].values
    y_pred = model.predict(x_test)

    labels = sorted(set(y_true) | set(y_pred))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    report = classification_report(y_true, y_pred, output_dict=True)

    payload = {
        "labels": labels,
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
    }

    output_json.parent.mkdir(parents=True, exist_ok=True)
    with open(output_json, "w", encoding="utf-8") as file_obj:
        json.dump(payload, file_obj, ensure_ascii=False, indent=2)

    print(f"评估结果已保存: {output_json}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="生成模型评估 JSON 报告")
    parser.add_argument("--model-pkl", type=Path, required=True)
    parser.add_argument("--feature-csv", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, default=Path("reports") / "evaluation_report.json")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    evaluate_model(model_pkl=args.model_pkl, feature_csv=args.feature_csv, output_json=args.output_json)
