from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.utils.paths import MODELS_DIR, REPORTS_DIR


def _feature_columns(df: pd.DataFrame) -> list[str]:
    exclude = {"file_path", "label", "split", "source", "notes"}
    return [column for column in df.columns if column not in exclude]


def _select_split(df: pd.DataFrame, split_name: str) -> pd.DataFrame:
    if "split" not in df.columns:
        raise ValueError("feature csv 缺少 split 列，无法进行严格验证")
    part = df[df["split"] == split_name].copy()
    if part.empty:
        raise ValueError(f"split={split_name} 为空")
    return part


def _evaluate_block(model: SVC, x: pd.DataFrame, y: pd.Series, labels: list[str]) -> dict[str, object]:
    y_pred = model.predict(x.values)
    return {
        "macro_f1": float(f1_score(y, y_pred, average="macro")),
        "confusion_matrix": confusion_matrix(y, y_pred, labels=labels).tolist(),
        "classification_report": classification_report(y, y_pred, output_dict=True),
    }


def run_strict_validation(
    feature_csv: Path,
    model_output: Path,
    json_output: Path,
    txt_output: Path,
) -> None:
    df = pd.read_csv(feature_csv)
    cols = _feature_columns(df)
    if not cols:
        raise ValueError("未找到可用特征列")

    train_df = _select_split(df, "train")
    val_df = _select_split(df, "val")
    test_df = _select_split(df, "test")

    scaler = StandardScaler()
    scaler.fit(train_df[cols])

    x_train = pd.DataFrame(scaler.transform(train_df[cols]), columns=cols)
    y_train = train_df["label"].astype(str)

    x_val = pd.DataFrame(scaler.transform(val_df[cols]), columns=cols)
    y_val = val_df["label"].astype(str)

    x_test = pd.DataFrame(scaler.transform(test_df[cols]), columns=cols)
    y_test = test_df["label"].astype(str)

    param_grid = {
        "kernel": ["rbf", "linear"],
        "C": [0.5, 1.0, 2.0, 5.0],
        "gamma": ["scale", "auto"],
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    search = GridSearchCV(
        estimator=SVC(probability=True),
        param_grid=param_grid,
        cv=cv,
        scoring="f1_macro",
        n_jobs=-1,
        refit=True,
    )
    search.fit(x_train.values, y_train.values)

    best_model = search.best_estimator_
    labels = sorted(df["label"].astype(str).unique().tolist())

    train_metrics = _evaluate_block(best_model, x_train, y_train, labels)
    val_metrics = _evaluate_block(best_model, x_val, y_val, labels)
    test_metrics = _evaluate_block(best_model, x_test, y_test, labels)

    payload = {
        "best_params": search.best_params_,
        "cv_best_macro_f1": float(search.best_score_),
        "labels": labels,
        "metrics": {
            "train": train_metrics,
            "val": val_metrics,
            "test": test_metrics,
        },
    }

    model_output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": best_model,
            "scaler": scaler,
            "feature_columns": cols,
            "best_params": search.best_params_,
            "cv_best_macro_f1": float(search.best_score_),
        },
        model_output,
    )

    json_output.parent.mkdir(parents=True, exist_ok=True)
    with open(json_output, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    with open(txt_output, "w", encoding="utf-8") as f:
        f.write("=== Strict Validation Report ===\n")
        f.write(f"feature_csv: {feature_csv}\n")
        f.write(f"best_params: {search.best_params_}\n")
        f.write(f"cv_best_macro_f1: {search.best_score_:.4f}\n")
        f.write(f"train_macro_f1: {train_metrics['macro_f1']:.4f}\n")
        f.write(f"val_macro_f1: {val_metrics['macro_f1']:.4f}\n")
        f.write(f"test_macro_f1: {test_metrics['macro_f1']:.4f}\n")

    print(f"strict_model: {model_output}")
    print(f"strict_json_report: {json_output}")
    print(f"strict_txt_report: {txt_output}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="严格验证版训练与评估")
    parser.add_argument("--feature-csv", type=Path, required=True)
    parser.add_argument("--model-output", type=Path, default=MODELS_DIR / "svm_classifier_strict.pkl")
    parser.add_argument("--json-output", type=Path, default=REPORTS_DIR / "strict_validation_report.json")
    parser.add_argument("--txt-output", type=Path, default=REPORTS_DIR / "strict_validation_report.txt")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_strict_validation(
        feature_csv=args.feature_csv,
        model_output=args.model_output,
        json_output=args.json_output,
        txt_output=args.txt_output,
    )
