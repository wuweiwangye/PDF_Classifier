from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
ANNOTATION_DIR = DATA_DIR / "annotations"
FEATURE_DIR = DATA_DIR / "features"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

TEXT_PDF_DIR = RAW_DIR / "text_pdf"
SIMPLE_SCAN_DIR = RAW_DIR / "simple_scan"
COMPLEX_SCAN_DIR = RAW_DIR / "complex_scan"

LABELS_CSV = ANNOTATION_DIR / "labels.csv"
DATASET_SPLIT_CSV = ANNOTATION_DIR / "dataset_split.csv"


def ensure_core_dirs() -> None:
    for path in [
        TEXT_PDF_DIR,
        SIMPLE_SCAN_DIR,
        COMPLEX_SCAN_DIR,
        ANNOTATION_DIR,
        FEATURE_DIR,
        MODELS_DIR,
        REPORTS_DIR,
    ]:
        path.mkdir(parents=True, exist_ok=True)
