from __future__ import annotations

import argparse
import pandas as pd
from pathlib import Path
from sklearn.model_selection import StratifiedShuffleSplit

from src.utils.paths import DATASET_SPLIT_CSV, LABELS_CSV


def split_dataset(labels_csv: Path, output_csv: Path, seed: int = 42) -> None:
    data = pd.read_csv(labels_csv)
    if "label" not in data.columns:
        raise ValueError("labels.csv 缺少 label 列")

    splitter_1 = StratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=seed)
    train_idx, temp_idx = next(splitter_1.split(data, data["label"]))

    train_data = data.iloc[train_idx].copy()
    temp_data = data.iloc[temp_idx].copy()

    splitter_2 = StratifiedShuffleSplit(n_splits=1, test_size=0.50, random_state=seed)
    val_idx, test_idx = next(splitter_2.split(temp_data, temp_data["label"]))

    val_data = temp_data.iloc[val_idx].copy()
    test_data = temp_data.iloc[test_idx].copy()

    train_data["split"] = "train"
    val_data["split"] = "val"
    test_data["split"] = "test"

    merged = pd.concat([train_data, val_data, test_data], axis=0).sample(frac=1.0, random_state=seed)
    merged.to_csv(output_csv, index=False, encoding="utf-8-sig")

    print(f"已生成数据划分文件: {output_csv}")
    print(merged.groupby(["split", "label"]).size())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="按类别分层划分 train/val/test")
    parser.add_argument("--labels-csv", type=Path, default=LABELS_CSV)
    parser.add_argument("--output-csv", type=Path, default=DATASET_SPLIT_CSV)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    split_dataset(labels_csv=args.labels_csv, output_csv=args.output_csv, seed=args.seed)
