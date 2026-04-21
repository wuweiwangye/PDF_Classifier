from __future__ import annotations

from pathlib import Path

import cv2
import fitz
import numpy as np


def _pixmap_to_gray(pix: fitz.Pixmap) -> np.ndarray:
    channels = pix.n
    array = np.frombuffer(pix.samples, dtype=np.uint8)
    array = array.reshape((pix.height, pix.width, channels))

    if channels >= 3:
        rgb = array[:, :, :3]
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    else:
        gray = array[:, :, 0]
    return gray


def _extract_page_metrics(gray: np.ndarray) -> dict[str, float]:
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    black_ratio = float(np.mean(binary == 0))

    edges = cv2.Canny(gray, 80, 180)
    edge_density = float(np.mean(edges > 0))

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(255 - binary, connectivity=8)
    if num_labels > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        cc_count = float(len(areas))
        cc_area_mean = float(np.mean(areas))
        cc_area_std = float(np.std(areas))
    else:
        cc_count = 0.0
        cc_area_mean = 0.0
        cc_area_std = 0.0

    horizontal_proj = np.sum(255 - binary, axis=1)
    vertical_proj = np.sum(255 - binary, axis=0)
    h_proj_var = float(np.var(horizontal_proj))
    v_proj_var = float(np.var(vertical_proj))

    contours, _ = cv2.findContours(255 - binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    region_count = float(len(contours))

    return {
        "black_ratio": black_ratio,
        "edge_density": edge_density,
        "cc_count": cc_count,
        "cc_area_mean": cc_area_mean,
        "cc_area_std": cc_area_std,
        "h_proj_var": h_proj_var,
        "v_proj_var": v_proj_var,
        "region_count": region_count,
    }


def extract_image_features(pdf_path: Path, dpi: int = 150, max_pages: int = 5) -> dict[str, float]:
    doc = fitz.open(pdf_path)
    matrix = fitz.Matrix(dpi / 72.0, dpi / 72.0)

    metrics: list[dict[str, float]] = []
    for page_idx in range(min(len(doc), max_pages)):
        page = doc[page_idx]
        pix = page.get_pixmap(matrix=matrix, alpha=False)
        gray = _pixmap_to_gray(pix)
        metrics.append(_extract_page_metrics(gray))

    doc.close()

    if not metrics:
        return {
            "black_ratio": 0.0,
            "edge_density": 0.0,
            "cc_count": 0.0,
            "cc_area_mean": 0.0,
            "cc_area_std": 0.0,
            "h_proj_var": 0.0,
            "v_proj_var": 0.0,
            "region_count": 0.0,
        }

    keys = metrics[0].keys()
    aggregated: dict[str, float] = {}
    for key in keys:
        values = [row[key] for row in metrics]
        aggregated[key] = float(np.mean(values))

    return aggregated


def extract_image_features_safe(pdf_path: Path, dpi: int = 150, max_pages: int = 5) -> dict[str, float]:
    try:
        return extract_image_features(pdf_path=pdf_path, dpi=dpi, max_pages=max_pages)
    except Exception:
        return {
            "black_ratio": 0.0,
            "edge_density": 0.0,
            "cc_count": 0.0,
            "cc_area_mean": 0.0,
            "cc_area_std": 0.0,
            "h_proj_var": 0.0,
            "v_proj_var": 0.0,
            "region_count": 0.0,
        }
