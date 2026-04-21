from __future__ import annotations

import argparse
from pathlib import Path

import fitz
import joblib
import pandas as pd
from sklearn.preprocessing import StandardScaler


def _fast_features(pdf_path: Path) -> dict[str, float]:
    file_size = float(pdf_path.stat().st_size)
    page_count = 0.0
    first_page_chars = 0.0
    has_text_layer = 0.0
    image_count = 0.0

    try:
        doc = fitz.open(pdf_path)
        page_count = float(len(doc))
        if len(doc) > 0:
            page = doc[0]
            text = page.get_text("text") or ""
            first_page_chars = float(len(text.strip()))
            has_text_layer = 1.0 if first_page_chars > 30 else 0.0
            image_count = float(len(page.get_images(full=True)))
        doc.close()
    except Exception:
        pass

    return {
        "lw_file_size": file_size,
        "lw_page_count": page_count,
        "lw_first_page_chars": first_page_chars,
        "lw_has_text_layer": has_text_layer,
        "lw_first_page_image_count": image_count,
    }


def run(input_csv: Path, output_csv: Path, output_scaler: Path) -> None:
    df = pd.read_csv(input_csv)
    rows: list[dict[str, object]] = []

    for idx, row in enumerate(df.itertuples(index=False), start=1):
        pdf_path = Path(getattr(row, "file_path"))
        base = row._asdict()
        base.update(_fast_features(pdf_path))
        rows.append(base)
        if idx % 50 == 0:
            print(f"processed: {idx}/{len(df)}")

    out = pd.DataFrame(rows)
    exclude = {"file_path", "label", "split", "source", "notes"}
    feature_cols = [col for col in out.columns if col not in exclude]

    scaler = StandardScaler()
    out.loc[:, feature_cols] = scaler.fit_transform(out[feature_cols])

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output_csv, index=False, encoding="utf-8-sig")
    joblib.dump(scaler, output_scaler)
    print(f"DONE rows={len(out)}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="快速全量特征提取（轻量版）")
    parser.add_argument("--input-csv", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--output-scaler", type=Path, required=True)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(args.input_csv, args.output_csv, args.output_scaler)
