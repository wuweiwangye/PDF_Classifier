from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.feature_extraction.fusion import extract_fused_features


def run(
    input_csv: Path,
    output_csv: Path,
    output_raw_csv: Path,
    output_scaler: Path,
    dpi: int,
    max_pages: int,
) -> None:
    records = pd.read_csv(input_csv)
    rows: list[dict[str, object]] = []

    for idx, row in enumerate(records.itertuples(index=False), start=1):
        pdf_path = Path(getattr(row, "file_path"))
        features = extract_fused_features(pdf_path=pdf_path, dpi=dpi, max_pages=max_pages)
        base = row._asdict()
        base.update(features)
        rows.append(base)

        if idx % 25 == 0:
            print(f"processed: {idx}/{len(records)}")

    feature_df = pd.DataFrame(rows)
    exclude_columns = {"file_path", "label", "split", "source", "notes"}
    feature_columns = [col for col in feature_df.columns if col not in exclude_columns]

    fit_df = feature_df
    if "split" in feature_df.columns:
        train_df = feature_df[feature_df["split"] == "train"]
        if not train_df.empty:
            fit_df = train_df

    scaler = StandardScaler()
    scaler.fit(fit_df[feature_columns])
    feature_df.loc[:, feature_columns] = scaler.transform(feature_df[feature_columns])

    output_raw_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output_raw_csv, index=False, encoding="utf-8-sig")
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    feature_df.to_csv(output_csv, index=False, encoding="utf-8-sig")
    joblib.dump(scaler, output_scaler)

    print(f"DONE rows={len(feature_df)}")
    print(f"raw_feature_csv={output_raw_csv}")
    print(f"feature_csv={output_csv}")
    print(f"scaler={output_scaler}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="静默模式全量特征提取")
    parser.add_argument("--input-csv", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--output-raw-csv", type=Path, required=True)
    parser.add_argument("--output-scaler", type=Path, required=True)
    parser.add_argument("--dpi", type=int, default=72)
    parser.add_argument("--max-pages", type=int, default=1)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(
        input_csv=args.input_csv,
        output_csv=args.output_csv,
        output_raw_csv=args.output_raw_csv,
        output_scaler=args.output_scaler,
        dpi=args.dpi,
        max_pages=args.max_pages,
    )
