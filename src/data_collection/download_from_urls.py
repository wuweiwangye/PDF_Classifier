from __future__ import annotations

import argparse
import csv
from pathlib import Path

import requests
from tqdm import tqdm

from src.data_collection.config import sanitize_filename, with_pdf_suffix
from src.utils.paths import COMPLEX_SCAN_DIR, SIMPLE_SCAN_DIR, TEXT_PDF_DIR, ensure_core_dirs

LABEL_TO_DIR = {
    "text_pdf": TEXT_PDF_DIR,
    "simple_scan": SIMPLE_SCAN_DIR,
    "complex_scan": COMPLEX_SCAN_DIR,
}


def download_pdf(url: str, output_path: Path, timeout: int = 30) -> bool:
    try:
        with requests.get(url, timeout=timeout, stream=True) as response:
            response.raise_for_status()
            with open(output_path, "wb") as file_obj:
                for chunk in response.iter_content(chunk_size=8192):
                    if chunk:
                        file_obj.write(chunk)
        return True
    except requests.RequestException:
        return False


def run(url_csv: Path, skip_existing: bool = True) -> None:
    ensure_core_dirs()
    with open(url_csv, "r", encoding="utf-8-sig", newline="") as file_obj:
        rows = list(csv.DictReader(file_obj))

    downloaded = 0
    failed = 0
    for row in tqdm(rows, desc="Downloading from URL list"):
        label = (row.get("label") or "").strip()
        url = (row.get("url") or "").strip()
        custom_name = (row.get("filename") or "").strip()

        if label not in LABEL_TO_DIR or not url:
            failed += 1
            continue

        file_name = custom_name or sanitize_filename(url.split("/")[-1] or "document")
        file_path = with_pdf_suffix(LABEL_TO_DIR[label] / file_name)

        if skip_existing and file_path.exists():
            continue

        if download_pdf(url, file_path):
            downloaded += 1
        else:
            failed += 1

    print(f"下载完成: success={downloaded}, failed={failed}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="按 CSV URL 列表下载 PDF")
    parser.add_argument("--url-csv", type=Path, required=True, help="包含 label,url,filename 的CSV")
    parser.add_argument("--no-skip-existing", action="store_true", help="不跳过已存在文件")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(url_csv=args.url_csv, skip_existing=not args.no_skip_existing)
