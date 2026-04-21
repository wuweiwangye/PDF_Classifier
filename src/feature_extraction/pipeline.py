from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

from src.feature_extraction.fusion import extract_fused_features
from src.utils.paths import FEATURE_DIR


def build_feature_table(input_csv: Path, dpi: int = 150, max_pages: int = 5) -> pd.DataFrame:
    records = pd.read_csv(input_csv)
    if "file_path" not in records.columns or "label" not in records.columns:
        raise ValueError("输入CSV必须包含 file_path,label 列")

    feature_rows: list[dict[str, float | str]] = []
    for row in tqdm(records.itertuples(index=False), total=len(records), desc="Extracting features"):
        pdf_path = Path(getattr(row, "file_path"))
        base_row = row._asdict()
        features = extract_fused_features(pdf_path=pdf_path, dpi=dpi, max_pages=max_pages)
        feature_rows.append({**base_row, "file_path": str(pdf_path), **features})

    return pd.DataFrame(feature_rows)


def fit_and_save_scaler(feature_df: pd.DataFrame, output_scaler_path: Path) -> pd.DataFrame:
    exclude_columns = {"file_path", "label", "split", "source", "notes"}
    feature_columns = [col for col in feature_df.columns if col not in exclude_columns]

    fit_df = feature_df
    if "split" in feature_df.columns:
        train_df = feature_df[feature_df["split"] == "train"]
        if not train_df.empty:
            fit_df = train_df

    scaler = StandardScaler()
    scaler.fit(fit_df[feature_columns])
    scaled_values = scaler.transform(feature_df[feature_columns])

    scaled_df = feature_df.copy()
    scaled_df.loc[:, feature_columns] = scaled_values

    output_scaler_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(scaler, output_scaler_path)
    return scaled_df


def run(
    input_csv: Path,
    output_feature_csv: Path,
    output_raw_feature_csv: Path,
    output_scaler_pkl: Path,
    dpi: int,
    max_pages: int,
) -> None:
    FEATURE_DIR.mkdir(parents=True, exist_ok=True)

    feature_df = build_feature_table(input_csv=input_csv, dpi=dpi, max_pages=max_pages)
    output_raw_feature_csv.parent.mkdir(parents=True, exist_ok=True)
    feature_df.to_csv(output_raw_feature_csv, index=False, encoding="utf-8-sig")

    scaled_df = fit_and_save_scaler(feature_df=feature_df, output_scaler_path=output_scaler_pkl)

    scaled_df.to_csv(output_feature_csv, index=False, encoding="utf-8-sig")
    print(f"特征提取完成: {output_feature_csv}")
    print(f"原始特征已保存: {output_raw_feature_csv}")
    print(f"Scaler 已保存: {output_scaler_pkl}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="批量提取并标准化 PDF 融合特征")
    parser.add_argument("--input-csv", type=Path, required=True, help="包含 file_path,label 的CSV")
    parser.add_argument("--output-feature-csv", type=Path, default=FEATURE_DIR / "features_scaled.csv")
    parser.add_argument("--output-raw-feature-csv", type=Path, default=FEATURE_DIR / "features_raw.csv")
    parser.add_argument("--output-scaler-pkl", type=Path, default=FEATURE_DIR / "scaler.pkl")
    parser.add_argument("--dpi", type=int, default=150)
    parser.add_argument("--max-pages", type=int, default=5)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(
        input_csv=args.input_csv,
        output_feature_csv=args.output_feature_csv,
        output_raw_feature_csv=args.output_raw_feature_csv,
        output_scaler_pkl=args.output_scaler_pkl,
        dpi=args.dpi,
        max_pages=args.max_pages,
    )
