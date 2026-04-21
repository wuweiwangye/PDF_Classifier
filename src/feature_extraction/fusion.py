from __future__ import annotations

from pathlib import Path

import numpy as np

from src.feature_extraction.image_features import extract_image_features_safe
from src.feature_extraction.text_features import extract_text_features_safe


def extract_fused_features(pdf_path: Path, dpi: int = 150, max_pages: int = 5) -> dict[str, float]:
    text_features = extract_text_features_safe(pdf_path)
    image_features = extract_image_features_safe(pdf_path, dpi=dpi, max_pages=max_pages)

    fused: dict[str, float] = {}
    for key, value in text_features.items():
        fused[f"txt_{key}"] = float(value)
    for key, value in image_features.items():
        fused[f"img_{key}"] = float(value)
    return fused


def to_feature_vector(feature_dict: dict[str, float], feature_order: list[str] | None = None) -> tuple[np.ndarray, list[str]]:
    if feature_order is None:
        feature_order = sorted(feature_dict.keys())
    vector = np.array([feature_dict.get(name, 0.0) for name in feature_order], dtype=np.float32)
    return vector, feature_order
