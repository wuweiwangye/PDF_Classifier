from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.svm import SVC

from src.utils.paths import MODELS_DIR


def _feature_columns(df: pd.DataFrame) -> list[str]:
    exclude = {"file_path", "label", "split", "source", "notes"}
    return [column for column in df.columns if column not in exclude]


def _split_data(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    if "split" in df.columns and set(df["split"].dropna().unique()) >= {"train", "test"}:
        train_df = df[df["split"] == "train"].copy()
        test_df = df[df["split"] == "test"].copy()
        if len(train_df) > 0 and len(test_df) > 0:
            return train_df, test_df

    train_df, test_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df["label"])
    return train_df, test_df


def train_svm(feature_csv: Path, model_output: Path, report_output: Path) -> None:
    df = pd.read_csv(feature_csv)
    cols = _feature_columns(df)
    if not cols:
        raise ValueError("未找到可用特征列")

    train_df, test_df = _split_data(df)

    x_train = train_df[cols].values
    y_train = train_df["label"].values
    x_test = test_df[cols].values
    y_test = test_df["label"].values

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
    search.fit(x_train, y_train)

    best_model = search.best_estimator_
    predictions = best_model.predict(x_test)

    report_text = classification_report(y_test, predictions, digits=4)
    macro_f1 = f1_score(y_test, predictions, average="macro")

    model_output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": best_model,
            "feature_columns": cols,
            "best_params": search.best_params_,
            "macro_f1": macro_f1,
        },
        model_output,
    )

    report_output.parent.mkdir(parents=True, exist_ok=True)
    with open(report_output, "w", encoding="utf-8") as file_obj:
        file_obj.write("=== SVM Evaluation Report ===\n")
        file_obj.write(f"best_params: {search.best_params_}\n")
        file_obj.write(f"macro_f1: {macro_f1:.4f}\n\n")
        file_obj.write(report_text)

    print(f"模型已保存: {model_output}")
    print(f"评估报告已保存: {report_output}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="训练 SVM PDF 分类模型")
    parser.add_argument("--feature-csv", type=Path, required=True)
    parser.add_argument("--model-output", type=Path, default=MODELS_DIR / "svm_classifier.pkl")
    parser.add_argument("--report-output", type=Path, default=Path("reports") / "svm_eval_report.txt")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_svm(feature_csv=args.feature_csv, model_output=args.model_output, report_output=args.report_output)
