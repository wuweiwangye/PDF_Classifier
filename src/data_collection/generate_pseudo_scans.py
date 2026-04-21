from __future__ import annotations

import argparse
import random
from pathlib import Path

import cv2
import fitz
import numpy as np
from tqdm import tqdm

from src.utils.paths import SIMPLE_SCAN_DIR, TEXT_PDF_DIR, ensure_core_dirs


def list_source_pdfs(source_dir: Path) -> list[Path]:
    return sorted(source_dir.glob("*.pdf"))


def choose_sources(source_files: list[Path], count: int, rng: random.Random) -> list[Path]:
    if not source_files:
        raise ValueError("No source PDFs found in text_pdf directory")
    if len(source_files) >= count:
        return rng.sample(source_files, count)
    return [rng.choice(source_files) for _ in range(count)]


def add_gaussian_noise(gray: np.ndarray, rng: random.Random) -> np.ndarray:
    sigma = rng.uniform(2.0, 8.0)
    noise = np.random.normal(0.0, sigma, gray.shape).astype(np.float32)
    noisy = gray.astype(np.float32) + noise
    return np.clip(noisy, 0, 255).astype(np.uint8)


def add_shadow(gray: np.ndarray, rng: random.Random) -> np.ndarray:
    h, w = gray.shape
    axis = rng.choice(["x", "y"])
    strength = rng.uniform(0.05, 0.2)

    if axis == "x":
        grad = np.tile(np.linspace(1.0 - strength, 1.0, w, dtype=np.float32), (h, 1))
    else:
        grad = np.tile(np.linspace(1.0 - strength, 1.0, h, dtype=np.float32)[:, None], (1, w))

    shaded = gray.astype(np.float32) * grad
    return np.clip(shaded, 0, 255).astype(np.uint8)


def add_compression_artifacts(gray: np.ndarray, rng: random.Random) -> np.ndarray:
    quality = rng.randint(40, 80)
    ok, encoded = cv2.imencode(".jpg", gray, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return gray
    decoded = cv2.imdecode(encoded, cv2.IMREAD_GRAYSCALE)
    return decoded if decoded is not None else gray


def apply_skew(gray: np.ndarray, rng: random.Random) -> np.ndarray:
    angle = rng.uniform(-2.0, 2.0)
    h, w = gray.shape
    center = (w / 2.0, h / 2.0)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    skewed = cv2.warpAffine(
        gray,
        matrix,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=255,
    )
    return skewed


def rasterize_and_degrade_page(page: fitz.Page, rng: random.Random) -> tuple[bytes, float, float]:
    dpi = rng.randint(150, 300)
    scale = dpi / 72.0
    matrix = fitz.Matrix(scale, scale)
    pix = page.get_pixmap(matrix=matrix, alpha=False)

    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) if pix.n >= 3 else img[:, :, 0]

    degraded = add_gaussian_noise(gray, rng)
    degraded = apply_skew(degraded, rng)
    degraded = add_shadow(degraded, rng)
    degraded = add_compression_artifacts(degraded, rng)

    final_quality = rng.randint(45, 85)
    ok, jpg = cv2.imencode(".jpg", degraded, [int(cv2.IMWRITE_JPEG_QUALITY), final_quality])
    if not ok:
        raise RuntimeError("Failed to encode degraded page as JPEG")

    page_width_pts = degraded.shape[1] * 72.0 / dpi
    page_height_pts = degraded.shape[0] * 72.0 / dpi
    return jpg.tobytes(), page_width_pts, page_height_pts


def make_image_only_pdf(source_pdf: Path, output_pdf: Path, rng: random.Random) -> None:
    with fitz.open(source_pdf) as src_doc:
        out_doc = fitz.open()
        for page in src_doc:
            jpg_bytes, w_pts, h_pts = rasterize_and_degrade_page(page, rng)
            out_page = out_doc.new_page(width=w_pts, height=h_pts)
            out_page.insert_image(fitz.Rect(0, 0, w_pts, h_pts), stream=jpg_bytes)

        out_doc.save(output_pdf, garbage=4, deflate=True)
        out_doc.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate pseudo-scanned PDFs from text PDFs")
    parser.add_argument("--source-dir", type=Path, default=TEXT_PDF_DIR, help="Directory with text PDFs")
    parser.add_argument("--output-dir", type=Path, default=SIMPLE_SCAN_DIR, help="Directory for pseudo scans")
    parser.add_argument("--count", type=int, default=100, help="Number of pseudo scans to generate")
    parser.add_argument("--seed", type=int, default=20260319, help="Random seed")
    parser.add_argument(
        "--prefix",
        type=str,
        default="pseudo_scan",
        help="Output file prefix",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ensure_core_dirs()

    source_dir = args.source_dir.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    source_files = list_source_pdfs(source_dir)
    rng = random.Random(args.seed)
    selected = choose_sources(source_files, args.count, rng)

    generated = 0
    for i, source_pdf in enumerate(tqdm(selected, desc="Generating pseudo scans"), start=1):
        out_name = f"{args.prefix}_{i:03d}.pdf"
        out_path = output_dir / out_name
        while out_path.exists():
            i += 1
            out_name = f"{args.prefix}_{i:03d}.pdf"
            out_path = output_dir / out_name

        make_image_only_pdf(source_pdf=source_pdf, output_pdf=out_path, rng=rng)
        generated += 1

    print("=== pseudo scan generation summary ===")
    print(f"source_dir: {source_dir}")
    print(f"source_pdfs_available: {len(source_files)}")
    print(f"requested_count: {args.count}")
    print(f"generated_count: {generated}")
    print(f"output_dir: {output_dir}")


if __name__ == "__main__":
    main()
