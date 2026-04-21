from __future__ import annotations

import argparse
import random
import shutil
import subprocess
from pathlib import Path

import cv2
import fitz
import numpy as np
import pandas as pd
from huggingface_hub import HfApi
from tqdm import tqdm

from src.utils.paths import COMPLEX_SCAN_DIR, ensure_core_dirs


def choose_hf_cli() -> str:
    for cli in ("hf", "huggingface-cli"):
        if shutil.which(cli):
            return cli
    raise RuntimeError("Neither 'hf' nor 'huggingface-cli' was found in PATH")


def download_parquet_shard(repo_id: str, shard_file: str, local_dir: Path) -> Path:
    local_dir.mkdir(parents=True, exist_ok=True)
    cli = choose_hf_cli()
    cmd = [
        cli,
        "download",
        "--repo-type",
        "dataset",
        repo_id,
        shard_file,
        "--local-dir",
        str(local_dir),
    ]
    subprocess.run(cmd, check=True)
    return local_dir / shard_file


def collect_shard_files(repo_id: str) -> list[str]:
    files = HfApi().list_repo_files(repo_id=repo_id, repo_type="dataset")
    shards = [f for f in files if f.startswith("data/train-") and f.endswith(".parquet")]
    return sorted(shards)


def collect_local_shards(local_dir: Path) -> list[Path]:
    data_dir = local_dir / "data"
    if not data_dir.exists():
        return []
    return sorted(data_dir.glob("train-*.parquet"))


def clear_target_dir(target_dir: Path) -> int:
    removed = 0
    for pdf_file in target_dir.glob("*.pdf"):
        pdf_file.unlink(missing_ok=True)
        removed += 1
    return removed


def extract_image_annotations(row: pd.Series) -> tuple[bytes | None, np.ndarray | list]:
    image = row.get("image")
    if not isinstance(image, dict):
        return None, []
    image_bytes = image.get("bytes")
    annotations = row.get("annotations", [])
    return image_bytes, annotations


def annotation_stats(annotations: np.ndarray | list) -> tuple[int, int]:
    if annotations is None:
        return 0, 0

    count = len(annotations)
    categories: set[int] = set()
    for ann in annotations:
        if isinstance(ann, dict) and "category_id" in ann:
            categories.add(int(ann["category_id"]))
    return count, len(categories)


def decode_image(image_bytes: bytes) -> np.ndarray | None:
    buffer = np.frombuffer(image_bytes, dtype=np.uint8)
    return cv2.imdecode(buffer, cv2.IMREAD_COLOR)


def mild_scan_degradation(img_bgr: np.ndarray, rng: random.Random) -> np.ndarray:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    sigma = rng.uniform(2.0, 7.0)
    noise = np.random.normal(0.0, sigma, gray.shape).astype(np.float32)
    degraded = np.clip(gray.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    angle = rng.uniform(-1.5, 1.5)
    h, w = degraded.shape
    matrix = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
    degraded = cv2.warpAffine(
        degraded,
        matrix,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=255,
    )

    quality = rng.randint(50, 82)
    ok, jpeg = cv2.imencode(".jpg", degraded, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("Failed to encode degraded image")
    decoded = cv2.imdecode(jpeg, cv2.IMREAD_GRAYSCALE)
    if decoded is None:
        raise RuntimeError("Failed to decode degraded JPEG")
    return decoded


def image_to_single_page_pdf(gray_img: np.ndarray, out_pdf: Path, rng: random.Random) -> None:
    dpi = rng.randint(170, 280)
    h, w = gray_img.shape
    width_pts = w * 72.0 / dpi
    height_pts = h * 72.0 / dpi

    quality = rng.randint(52, 86)
    ok, jpg = cv2.imencode(".jpg", gray_img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("Failed to encode page as JPEG")

    doc = fitz.open()
    page = doc.new_page(width=width_pts, height=height_pts)
    page.insert_image(fitz.Rect(0, 0, width_pts, height_pts), stream=jpg.tobytes())
    doc.save(out_pdf, garbage=4, deflate=True)
    doc.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build complex_scan dataset from PubLayNet shards")
    parser.add_argument("--repo-id", type=str, default="jordanparker6/publaynet")
    parser.add_argument("--local-dir", type=Path, default=Path("D:/毕业论文/PubLayNet_hf_subset"))
    parser.add_argument("--target-dir", type=Path, default=COMPLEX_SCAN_DIR)
    parser.add_argument("--target-count", type=int, default=280)
    parser.add_argument("--max-shards", type=int, default=3)
    parser.add_argument("--min-regions", type=int, default=8)
    parser.add_argument("--min-categories", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20260319)
    parser.add_argument("--no-clear-target", action="store_true")
    parser.add_argument(
        "--use-local-only",
        action="store_true",
        help="Only use parquet shards that already exist in --local-dir",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ensure_core_dirs()

    target_dir = args.target_dir.resolve()
    target_dir.mkdir(parents=True, exist_ok=True)

    removed = 0
    if not args.no_clear_target:
        removed = clear_target_dir(target_dir)

    rng = random.Random(args.seed)
    local_shards = collect_local_shards(args.local_dir)

    selected_sources: list[tuple[str, Path | str]] = []
    for local_shard in local_shards:
        selected_sources.append(("local", local_shard))

    if not args.use_local_only:
        shard_files = collect_shard_files(args.repo_id)
        rng.shuffle(shard_files)
        for shard_file in shard_files:
            if len(selected_sources) >= args.max_shards:
                break
            if any(src[0] == "local" and Path(src[1]).name == Path(shard_file).name for src in selected_sources):
                continue
            selected_sources.append(("remote", shard_file))

    selected_sources = selected_sources[: args.max_shards]

    generated = 0
    scanned_rows = 0
    used_shards = 0

    for source_type, source_value in selected_sources:
        if generated >= args.target_count:
            break

        if source_type == "local":
            parquet_path = Path(source_value)
        else:
            parquet_path = download_parquet_shard(args.repo_id, str(source_value), args.local_dir)

        if not parquet_path.exists():
            continue

        used_shards += 1
        df = pd.read_parquet(parquet_path)
        row_indices = list(range(len(df)))
        rng.shuffle(row_indices)

        for idx in tqdm(row_indices, desc=f"Processing {parquet_path.name}"):
            if generated >= args.target_count:
                break

            row = df.iloc[idx]
            image_bytes, annotations = extract_image_annotations(row)
            if image_bytes is None:
                continue

            region_count, category_count = annotation_stats(annotations)
            scanned_rows += 1
            if region_count < args.min_regions or category_count < args.min_categories:
                continue

            img = decode_image(image_bytes)
            if img is None:
                continue

            degraded = mild_scan_degradation(img, rng)
            out_name = f"publaynet_complex_{generated + 1:03d}.pdf"
            out_path = target_dir / out_name
            image_to_single_page_pdf(degraded, out_path, rng)
            generated += 1

    print("=== complex_scan build summary ===")
    print(f"repo_id: {args.repo_id}")
    print(f"target_count: {args.target_count}")
    print(f"generated_count: {generated}")
    print(f"removed_existing_in_target: {removed}")
    print(f"used_shards: {used_shards}")
    print(f"max_shards: {args.max_shards}")
    print(f"rows_checked: {scanned_rows}")
    print(f"target_dir: {target_dir}")

    if generated < args.target_count:
        print(
            "warning: generated_count < target_count; try increasing --max-shards or lowering complexity thresholds"
        )


if __name__ == "__main__":
    main()
