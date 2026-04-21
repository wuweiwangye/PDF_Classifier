from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path

from src.utils.paths import LABELS_CSV


def audit(labels_csv: Path) -> int:
    if not labels_csv.exists():
        print(f"未找到标注文件: {labels_csv}")
        return 1

    counter: Counter[str] = Counter()
    missing_files = 0

    with open(labels_csv, "r", encoding="utf-8-sig", newline="") as file_obj:
        reader = csv.DictReader(file_obj)
        rows = list(reader)

    for row in rows:
        label = (row.get("label") or "").strip()
        file_path = Path((row.get("file_path") or "").strip())
        if label:
            counter[label] += 1
        if not file_path.exists():
            missing_files += 1

    total = sum(counter.values())
    print("=== 数据审计结果 ===")
    print(f"总样本: {total}")
    for label in sorted(counter):
        print(f"{label}: {counter[label]}")
    print(f"缺失文件: {missing_files}")

    min_per_class = min(counter.values()) if counter else 0
    if min_per_class < 200:
        print("警告: 存在类别样本数不足 200，建议继续补充数据。")

    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="审计 labels.csv 数据分布")
    parser.add_argument("--labels-csv", type=Path, default=LABELS_CSV)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    raise SystemExit(audit(args.labels_csv))
