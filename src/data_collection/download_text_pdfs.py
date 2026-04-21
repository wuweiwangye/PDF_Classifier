from __future__ import annotations

import argparse
from pathlib import Path

import arxiv
import requests
from tqdm import tqdm

from src.data_collection.config import CollectionConfig, sanitize_filename, with_pdf_suffix
from src.utils.paths import TEXT_PDF_DIR, ensure_core_dirs


def download_file(url: str, output_path: Path, timeout: int) -> bool:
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


def collect_arxiv_pdfs(max_results: int | None = None) -> None:
    ensure_core_dirs()
    config = CollectionConfig()
    target_count = max_results or config.targets[0].expected_max

    client = arxiv.Client(page_size=100, delay_seconds=3.0, num_retries=3)
    search = arxiv.Search(
        query=config.arxiv_query,
        max_results=min(config.arxiv_max_results, target_count * 2),
        sort_by=arxiv.SortCriterion.SubmittedDate,
    )

    existing_files = len(list(TEXT_PDF_DIR.glob("*.pdf")))
    needed = max(0, target_count - existing_files)
    if needed == 0:
        print(f"text_pdf 已有 {existing_files} 份，无需新增。")
        return

    downloaded = 0
    for result in tqdm(client.results(search), desc="Downloading arXiv PDFs"):
        if downloaded >= needed:
            break

        safe_title = sanitize_filename(result.title)
        file_name = f"arxiv_{result.entry_id.split('/')[-1]}_{safe_title}.pdf"
        file_path = with_pdf_suffix(TEXT_PDF_DIR / file_name)
        if file_path.exists():
            continue

        ok = download_file(result.pdf_url, file_path, timeout=config.request_timeout)
        if ok:
            downloaded += 1

    final_count = len(list(TEXT_PDF_DIR.glob("*.pdf")))
    print(f"完成。当前 text_pdf 数量: {final_count}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="下载纯文本 PDF（arXiv 来源）")
    parser.add_argument(
        "--max-results",
        type=int,
        default=None,
        help="目标下载数量（默认按配置上限）",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    collect_arxiv_pdfs(max_results=args.max_results)
