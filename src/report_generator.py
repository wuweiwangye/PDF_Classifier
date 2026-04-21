from __future__ import annotations

import json
from pathlib import Path


def build_processing_suggestion(label: str) -> str:
    if label == "text_pdf":
        return "检测为纯文本PDF，建议直接进行文本解析与NLP处理，无需OCR。"
    if label == "simple_scan":
        return "检测为简单扫描件，建议使用OCR（如PaddleOCR）做全文识别。"
    return "检测为复杂布局扫描件，建议使用版面分析+OCR（如PP-Structure）按区域解析。"


def generate_report(
    pdf_path: Path,
    label: str,
    confidence: float,
    feature_summary: dict[str, float],
    output_path: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "file_path": str(pdf_path),
        "predicted_label": label,
        "confidence": round(float(confidence), 6),
        "processing_suggestion": build_processing_suggestion(label),
        "feature_summary": feature_summary,
    }
    with open(output_path, "w", encoding="utf-8") as file_obj:
        json.dump(payload, file_obj, ensure_ascii=False, indent=2)
