from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.svm import SVC


def _feature_groups(columns: list[str]) -> dict[str, list[str]]:
    txt = [c for c in columns if c.startswith("txt_")]
    img = [c for c in columns if c.startswith("img_")]
    fused = txt + img
    return {"text_only": txt, "image_only": img, "fused": fused}


def run_ablation(feature_csv: Path, output_csv: Path) -> None:
    df = pd.read_csv(feature_csv)
    all_cols = [c for c in df.columns if c not in {"file_path", "label", "split", "source", "notes"}]
    groups = _feature_groups(all_cols)

    rows = []
    y = df["label"].values
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    for name, cols in groups.items():
        if not cols:
            continue
        x = df[cols].values
        model = SVC(C=2.0, gamma="scale", kernel="rbf")
        scores = cross_val_score(model, x, y, cv=cv, scoring="f1_macro", n_jobs=-1)
        rows.append({"setting": name, "f1_macro_mean": float(scores.mean()), "f1_macro_std": float(scores.std())})

    result = pd.DataFrame(rows).sort_values("f1_macro_mean", ascending=False)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_csv, index=False, encoding="utf-8-sig")
    print(result)
    print(f"消融实验结果已保存: {output_csv}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="多模态特征消融实验")
    parser.add_argument("--feature-csv", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, default=Path("reports") / "ablation_results.csv")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_ablation(feature_csv=args.feature_csv, output_csv=args.output_csv)
