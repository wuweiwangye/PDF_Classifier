from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class CollectionTarget:
    label: str
    expected_min: int
    expected_max: int
    directory: str


@dataclass(frozen=True)
class CollectionConfig:
    arxiv_query: str = "cat:cs.CL OR cat:cs.CV"
    arxiv_max_results: int = 400
    request_timeout: int = 30
    random_seed: int = 42
    targets: list[CollectionTarget] = field(
        default_factory=lambda: [
            CollectionTarget("text_pdf", 200, 300, "text_pdf"),
            CollectionTarget("simple_scan", 200, 300, "simple_scan"),
            CollectionTarget("complex_scan", 200, 300, "complex_scan"),
        ]
    )


def sanitize_filename(raw_name: str) -> str:
    keep_chars = [c if c.isalnum() or c in ("-", "_", ".") else "_" for c in raw_name]
    compact = "".join(keep_chars)
    return compact[:120].strip("_") or "document"


def with_pdf_suffix(path: Path) -> Path:
    if path.suffix.lower() == ".pdf":
        return path
    return path.with_suffix(".pdf")
