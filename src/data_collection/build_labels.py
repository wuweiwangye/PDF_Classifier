from __future__ import annotations

import argparse
import csv
from pathlib import Path

from src.utils.paths import (
    COMPLEX_SCAN_DIR,
    LABELS_CSV,
    SIMPLE_SCAN_DIR,
    TEXT_PDF_DIR,
    ensure_core_dirs,
)


def iter_files_with_label() -> list[tuple[Path, str]]:
    pairs: list[tuple[Path, str]] = []
    mapping = {
        "text_pdf": TEXT_PDF_DIR,
        "simple_scan": SIMPLE_SCAN_DIR,
        "complex_scan": COMPLEX_SCAN_DIR,
    }

    for label, folder in mapping.items():
        for file_path in folder.glob("*.pdf"):
            pairs.append((file_path, label))

    return sorted(pairs, key=lambda item: str(item[0]).lower())


def build_labels(source: str = "manual", overwrite: bool = False) -> None:
    ensure_core_dirs()
    if LABELS_CSV.exists() and not overwrite:
        print(f"{LABELS_CSV} 已存在。若要重建请添加 --overwrite")
        return

    rows = iter_files_with_label()
    with open(LABELS_CSV, "w", encoding="utf-8", newline="") as file_obj:
        writer = csv.DictWriter(file_obj, fieldnames=["file_path", "label", "source", "notes"])
        writer.writeheader()
        for file_path, label in rows:
            writer.writerow(
                {
                    "file_path": str(file_path.resolve()),
                    "label": label,
                    "source": source,
                    "notes": "",
                }
            )

    print(f"已生成标注文件: {LABELS_CSV}, 样本数: {len(rows)}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="根据目录结构自动生成 labels.csv")
    parser.add_argument("--source", type=str, default="manual", help="source 字段默认值")
    parser.add_argument("--overwrite", action="store_true", help="覆盖已有 labels.csv")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    build_labels(source=args.source, overwrite=args.overwrite)
