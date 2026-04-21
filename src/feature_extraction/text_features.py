from __future__ import annotations

from pathlib import Path

import fitz
import numpy as np


def extract_text_features(pdf_path: Path) -> dict[str, float]:
    doc = fitz.open(pdf_path)
    page_count = len(doc)

    total_chars = 0
    total_blocks = 0
    total_images = 0
    total_drawings = 0
    total_area = 0.0
    text_area = 0.0
    fonts: set[str] = set()

    for page in doc:
        rect = page.rect
        total_area += float(rect.width * rect.height)

        text = page.get_text("text") or ""
        total_chars += len(text.strip())

        blocks = page.get_text("blocks") or []
        total_blocks += len(blocks)

        for block in blocks:
            if len(block) >= 5:
                x0, y0, x1, y1 = block[:4]
                block_text = str(block[4]) if len(block) > 4 else ""
                if block_text.strip():
                    text_area += max(0.0, (x1 - x0) * (y1 - y0))

        total_images += len(page.get_images(full=True))
        total_drawings += len(page.get_drawings())

        page_dict = page.get_text("dict")
        for block in page_dict.get("blocks", []):
            for line in block.get("lines", []):
                for span in line.get("spans", []):
                    font = span.get("font")
                    if font:
                        fonts.add(font)

    doc.close()

    page_count_safe = max(page_count, 1)
    total_area_safe = max(total_area, 1.0)

    has_text_layer = 1.0 if total_chars > 30 else 0.0

    return {
        "page_count": float(page_count),
        "char_count": float(total_chars),
        "char_per_page": float(total_chars / page_count_safe),
        "text_density": float(total_chars / total_area_safe),
        "text_area_ratio": float(text_area / total_area_safe),
        "block_per_page": float(total_blocks / page_count_safe),
        "image_per_page": float(total_images / page_count_safe),
        "drawing_per_page": float(total_drawings / page_count_safe),
        "font_variety": float(len(fonts)),
        "has_text_layer": has_text_layer,
    }


def extract_text_features_safe(pdf_path: Path) -> dict[str, float]:
    try:
        return extract_text_features(pdf_path)
    except Exception:
        return {
            "page_count": 0.0,
            "char_count": 0.0,
            "char_per_page": 0.0,
            "text_density": 0.0,
            "text_area_ratio": 0.0,
            "block_per_page": 0.0,
            "image_per_page": 0.0,
            "drawing_per_page": 0.0,
            "font_variety": 0.0,
            "has_text_layer": 0.0,
        }
