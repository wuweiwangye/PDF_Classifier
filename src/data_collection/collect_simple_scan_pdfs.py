from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path

from tqdm import tqdm

from src.utils.paths import SIMPLE_SCAN_DIR, ensure_core_dirs


DEFAULT_EXCLUDE_DIRS = {"pdf_classifier", "PubLayNet"}


def sanitize_filename(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._")
    return cleaned or "document"


def is_in_excluded_dir(path: Path, root: Path, exclude_dirs: set[str]) -> bool:
    try:
        rel = path.relative_to(root)
    except ValueError:
        return True
    return any(part in exclude_dirs for part in rel.parts)


def collect_pdfs(root: Path, exclude_dirs: set[str]) -> list[Path]:
    pdf_files: list[Path] = []
    for file_path in root.rglob("*.pdf"):
        if is_in_excluded_dir(file_path, root, exclude_dirs):
            continue
        pdf_files.append(file_path)
    return sorted(pdf_files)


def clear_target_dir(target_dir: Path) -> int:
    removed = 0
    for existing_pdf in target_dir.glob("*.pdf"):
        existing_pdf.unlink(missing_ok=True)
        removed += 1
    return removed


def copy_to_simple_scan(source_files: list[Path], target_dir: Path) -> int:
    copied = 0
    for src in tqdm(source_files, desc="Copying to simple_scan"):
        safe_base = sanitize_filename(src.stem)
        dst = target_dir / f"{safe_base}.pdf"
        suffix = 1
        while dst.exists():
            dst = target_dir / f"{safe_base}_{suffix}.pdf"
            suffix += 1

        shutil.copy2(src, dst)
        copied += 1
    return copied


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collect PDF files into data/raw/simple_scan")
    parser.add_argument(
        "--workspace-root",
        type=Path,
        required=True,
        help="Workspace root to scan (e.g. D:/毕业论文)",
    )
    parser.add_argument(
        "--exclude-dir",
        action="append",
        default=[],
        help="Directory name to exclude; can be passed multiple times",
    )
    parser.add_argument(
        "--no-clear-target",
        action="store_true",
        help="Do not remove existing PDFs in target directory before copy",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ensure_core_dirs()

    workspace_root = args.workspace_root.resolve()
    exclude_dirs = set(DEFAULT_EXCLUDE_DIRS)
    exclude_dirs.update(args.exclude_dir)

    if not workspace_root.exists() or not workspace_root.is_dir():
        raise FileNotFoundError(f"Invalid workspace root: {workspace_root}")

    removed = 0
    if not args.no_clear_target:
        removed = clear_target_dir(SIMPLE_SCAN_DIR)

    source_files = collect_pdfs(workspace_root, exclude_dirs=exclude_dirs)
    copied = copy_to_simple_scan(source_files, SIMPLE_SCAN_DIR)

    print("=== simple_scan collection summary ===")
    print(f"workspace_root: {workspace_root}")
    print(f"excluded_dirs: {sorted(exclude_dirs)}")
    print(f"removed_existing_in_target: {removed}")
    print(f"found_source_pdfs: {len(source_files)}")
    print(f"copied_to_target: {copied}")
    print(f"target_dir: {SIMPLE_SCAN_DIR}")


if __name__ == "__main__":
    main()
