from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from tqdm import tqdm

from src.data_collection.config import sanitize_filename, with_pdf_suffix
from src.utils.paths import COMPLEX_SCAN_DIR, SIMPLE_SCAN_DIR, TEXT_PDF_DIR, ensure_core_dirs

LABEL_TO_DIR = {
    "text_pdf": TEXT_PDF_DIR,
    "simple_scan": SIMPLE_SCAN_DIR,
    "complex_scan": COMPLEX_SCAN_DIR,
}


def import_local_folder(input_dir: Path, label: str, recursive: bool = False) -> None:
    ensure_core_dirs()
    if label not in LABEL_TO_DIR:
        raise ValueError(f"label 必须是 {list(LABEL_TO_DIR)} 之一")

    pattern = "**/*.pdf" if recursive else "*.pdf"
    source_files = list(input_dir.glob(pattern))
    target_dir = LABEL_TO_DIR[label]

    copied = 0
    for source_file in tqdm(source_files, desc=f"Importing to {label}"):
        safe_name = sanitize_filename(source_file.stem) + ".pdf"
        target_path = with_pdf_suffix(target_dir / safe_name)
        if target_path.exists():
            stem = target_path.stem
            target_path = target_dir / f"{stem}_{copied + 1}.pdf"

        shutil.copy2(source_file, target_path)
        copied += 1

    print(f"导入完成: label={label}, copied={copied}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="从本地文件夹导入 PDF 到指定类别")
    parser.add_argument("--input-dir", type=Path, required=True, help="待导入PDF目录")
    parser.add_argument("--label", type=str, required=True, choices=["text_pdf", "simple_scan", "complex_scan"])
    parser.add_argument("--recursive", action="store_true", help="递归查找子目录")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    import_local_folder(input_dir=args.input_dir, label=args.label, recursive=args.recursive)
