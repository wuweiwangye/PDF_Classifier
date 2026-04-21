from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np

from src.feature_extraction.fusion import extract_fused_features
from src.report_generator import build_processing_suggestion


class PDFClassifierEngine:
    def __init__(self, model_path: Path, scaler_path: Path | None = None):
        self.bundle = joblib.load(model_path)
        self.model = self.bundle["model"]
        self.feature_columns = self.bundle["feature_columns"]
        self.scaler = joblib.load(scaler_path) if scaler_path and scaler_path.exists() else None

    def predict(self, pdf_path: Path) -> dict[str, object]:
        features = extract_fused_features(pdf_path)
        vector = np.array([features.get(col, 0.0) for col in self.feature_columns], dtype=np.float32).reshape(1, -1)
        if self.scaler is not None:
            vector = self.scaler.transform(vector)

        label = str(self.model.predict(vector)[0])
        if hasattr(self.model, "predict_proba"):
            proba = self.model.predict_proba(vector)[0]
            confidence = float(np.max(proba))
        else:
            confidence = 0.0

        important_keys = ["txt_has_text_layer", "txt_char_per_page", "img_edge_density", "img_region_count"]
        feature_summary = {key: float(features.get(key, 0.0)) for key in important_keys}

        return {
            "label": label,
            "confidence": confidence,
            "processing_suggestion": build_processing_suggestion(label),
            "feature_summary": feature_summary,
        }
