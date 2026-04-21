from __future__ import annotations

import csv
import json
import time
import zipfile
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import gradio as gr
import gradio_client.utils as gradio_client_utils

from src.classifier_engine import PDFClassifierEngine
from src.report_generator import generate_report
from src.utils.paths import COMPLEX_SCAN_DIR, FEATURE_DIR, MODELS_DIR, REPORTS_DIR, SIMPLE_SCAN_DIR, TEXT_PDF_DIR

MODEL_PATH = MODELS_DIR / "svm_classifier.pkl"
SCALER_PATH = FEATURE_DIR / "scaler.pkl"


def _patch_gradio_schema_parser() -> None:
    original = gradio_client_utils._json_schema_to_python_type

    def _safe_json_schema_to_python_type(schema, defs=None):
        if isinstance(schema, bool):
            return "Any"
        return original(schema, defs)

    gradio_client_utils._json_schema_to_python_type = _safe_json_schema_to_python_type


_patch_gradio_schema_parser()


@lru_cache(maxsize=1)
def _load_engine() -> PDFClassifierEngine:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"未找到模型文件: {MODEL_PATH}")
    return PDFClassifierEngine(model_path=MODEL_PATH, scaler_path=SCALER_PATH)


def _label_pretty_name(label: str) -> str:
    mapping = {
        "text_pdf": "纯文本 PDF",
        "simple_scan": "简单扫描件",
        "complex_scan": "复杂布局扫描件",
    }
    return mapping.get(label, label)


def _confidence_level(confidence: float) -> tuple[str, str]:
    if confidence >= 0.85:
        return "高", "conf-high"
    if confidence >= 0.60:
        return "中", "conf-mid"
    return "低", "conf-low"


def _confidence_card(confidence: float) -> str:
    pct = max(0.0, min(1.0, confidence)) * 100.0
    level, level_cls = _confidence_level(confidence)
    return f"""
    <div class='metric-card'>
            <div class='metric-title'>置信度</div>
      <div class='metric-value'>{pct:.2f}%</div>
            <div class='metric-chip {level_cls}'>可信等级: {level}</div>
      <div class='progress-track'>
        <div class='progress-fill' style='width:{pct:.2f}%'></div>
      </div>
    </div>
    """


def _label_chip(label: str) -> str:
    cls = {
        "text_pdf": "chip-text",
        "simple_scan": "chip-scan",
        "complex_scan": "chip-complex",
    }.get(label, "chip-default")
    return f"<span class='label-chip {cls}'>{_label_pretty_name(label)}</span>"


def _result_card(label: str, elapsed_ms: float) -> str:
    return f"""
    <div class='metric-card'>
            <div class='metric-title'>分类结果</div>
      <div class='metric-value'>{_label_chip(label)}</div>
            <div class='metric-chip conf-neutral'>推理耗时: {elapsed_ms:.1f} ms</div>
    </div>
    """


def _list_examples(max_per_class: int = 2) -> list[list[str]]:
    roots = [TEXT_PDF_DIR, SIMPLE_SCAN_DIR, COMPLEX_SCAN_DIR]
    examples: list[list[str]] = []
    for root in roots:
        if not root.exists():
            continue
        for pdf in sorted(root.glob("*.pdf"))[:max_per_class]:
            examples.append([str(pdf)])
    return examples


def _build_single_result(pdf_path: Path, result: dict[str, object], elapsed_ms: float, report_path: Path) -> tuple[str, str, str, list[list[str]], str, str, str]:
    feature_rows = [
        ["文本层可用性", f"{result['feature_summary'].get('txt_has_text_layer', 0.0):.4f}"],
        ["页均字符数", f"{result['feature_summary'].get('txt_char_per_page', 0.0):.4f}"],
        ["边缘密度", f"{result['feature_summary'].get('img_edge_density', 0.0):.6f}"],
        ["区域数量", f"{result['feature_summary'].get('img_region_count', 0.0):.4f}"],
    ]

    report_payload = {
        "file_path": str(pdf_path),
        "predicted_label": result["label"],
        "predicted_label_pretty": _label_pretty_name(str(result["label"])),
        "confidence": float(result["confidence"]),
        "processing_suggestion": str(result["processing_suggestion"]),
        "feature_summary": result["feature_summary"],
        "elapsed_ms": round(elapsed_ms, 3),
        "report_path": str(report_path),
    }

    status = (
        f"已完成分类: {pdf_path.name} | "
        f"标签: {_label_pretty_name(str(result['label']))} | "
        f"置信度: {float(result['confidence']):.4f}"
    )

    return (
        _result_card(str(result["label"]), elapsed_ms),
        _confidence_card(float(result["confidence"])),
        str(result["processing_suggestion"]),
        feature_rows,
        json.dumps(report_payload, ensure_ascii=False, indent=2),
        str(report_path),
        status,
    )


def classify_pdf(pdf_file: str | None, history_state: list[dict[str, object]] | None):
    if not pdf_file:
        raise gr.Error("请先上传一个 PDF 文件。")

    engine = _load_engine()
    pdf_path = Path(pdf_file)
    if not pdf_path.exists() or pdf_path.suffix.lower() != ".pdf":
        raise gr.Error("仅支持 .pdf 文件，请重新选择。")

    start = time.perf_counter()
    result = engine.predict(pdf_path)
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    report_path = REPORTS_DIR / f"{pdf_path.stem}_report.json"
    generate_report(
        pdf_path=pdf_path,
        label=str(result["label"]),
        confidence=float(result["confidence"]),
        feature_summary=result["feature_summary"],
        output_path=report_path,
    )

    outputs = _build_single_result(pdf_path, result, elapsed_ms, report_path)

    current_history = history_state or []
    current_history.insert(
        0,
        {
            "time": datetime.now().strftime("%H:%M:%S"),
            "file": pdf_path.name,
            "label": _label_pretty_name(str(result["label"])),
            "confidence": round(float(result["confidence"]), 4),
            "elapsed_ms": round(elapsed_ms, 1),
        },
    )
    current_history = current_history[:5]
    history_rows = [
        [h["time"], h["file"], h["label"], f"{h['confidence']:.4f}", f"{h['elapsed_ms']:.1f}"]
        for h in current_history
    ]

    return (*outputs, history_rows, current_history)


def process_pdf_queue(pdf_files: list[str] | None, progress=gr.Progress(track_tqdm=False)):
    if not pdf_files:
        raise gr.Error("请至少上传一个 PDF 文件。")

    engine = _load_engine()
    valid_files = [Path(f) for f in pdf_files if f and str(f).lower().endswith(".pdf")]
    if not valid_files:
        raise gr.Error("上传文件中没有可处理的 PDF。")

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    batch_csv_path = REPORTS_DIR / f"batch_queue_{ts}.csv"
    batch_zip_path = REPORTS_DIR / f"batch_reports_{ts}.zip"

    rows: list[list[str]] = []
    summary_records: list[dict[str, object]] = []

    total = len(valid_files)
    for idx, pdf_path in enumerate(valid_files, start=1):
        progress((idx - 1) / total, desc=f"队列处理中 ({idx}/{total}): {pdf_path.name}")
        start = time.perf_counter()
        result = engine.predict(pdf_path)
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        report_path = REPORTS_DIR / f"{pdf_path.stem}_report_{ts}_{idx:03d}.json"
        generate_report(
            pdf_path=pdf_path,
            label=str(result["label"]),
            confidence=float(result["confidence"]),
            feature_summary=result["feature_summary"],
            output_path=report_path,
        )

        row = [
            str(idx),
            pdf_path.name,
            _label_pretty_name(str(result["label"])),
            f"{float(result['confidence']):.4f}",
            f"{elapsed_ms:.1f}",
            str(report_path),
        ]
        rows.append(row)
        summary_records.append(
            {
                "index": idx,
                "file": pdf_path.name,
                "label": _label_pretty_name(str(result["label"])),
                "confidence": round(float(result["confidence"]), 6),
                "elapsed_ms": round(elapsed_ms, 3),
                "report": str(report_path),
            }
        )

    progress(1.0, desc="队列处理完成")

    with open(batch_csv_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["index", "file", "label", "confidence", "elapsed_ms", "report_path"])
        writer.writerows(rows)

    summary_json_path = REPORTS_DIR / f"batch_summary_{ts}.json"
    with open(summary_json_path, "w", encoding="utf-8") as f:
        json.dump(summary_records, f, ensure_ascii=False, indent=2)

    with zipfile.ZipFile(batch_zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(batch_csv_path, arcname=batch_csv_path.name)
        zf.write(summary_json_path, arcname=summary_json_path.name)
        for record in summary_records:
            report = Path(str(record["report"]))
            if report.exists():
                zf.write(report, arcname=f"reports/{report.name}")

    avg_conf = sum(float(r[3]) for r in rows) / len(rows)
    avg_ms = sum(float(r[4]) for r in rows) / len(rows)
    summary_md = (
        "### 批量队列处理完成\n"
        f"- 处理文档数: {len(rows)}\n"
        f"- 平均置信度: {avg_conf:.4f}\n"
        f"- 平均耗时: {avg_ms:.1f} ms\n"
        f"- 打包报告: {batch_zip_path.name}"
    )
    status = f"队列已完成，共处理 {len(rows)} 个 PDF 文件。"

    return summary_md, rows, str(batch_zip_path), status


def reset_single_outputs():
    return (
        "<div class='metric-card'><div class='metric-title'>分类结果</div><div class='metric-value'>等待上传</div></div>",
        "<div class='metric-card'><div class='metric-title'>置信度</div><div class='metric-value'>--</div></div>",
        "",
        [],
        "",
        None,
        "已重置，请上传新的 PDF 文件。",
        [],
        [],
    )


def reset_batch_outputs():
    return "", [], None, "批量队列已重置。"


CUSTOM_CSS = """
:root {
  --bg-1: #f7fbff;
  --bg-2: #eef7f1;
  --ink: #1f2937;
  --soft-ink: #52606d;
  --brand: #0f766e;
  --brand-2: #1d4ed8;
  --card: #ffffff;
  --line: #d9e2ec;
}

.gradio-container {
  background:
    radial-gradient(1200px 520px at -10% -10%, rgba(37, 99, 235, 0.10), transparent 55%),
    radial-gradient(900px 400px at 110% 0%, rgba(15, 118, 110, 0.12), transparent 50%),
    linear-gradient(135deg, var(--bg-1), var(--bg-2));
  color: var(--ink);
  font-family: "Segoe UI", "Microsoft YaHei", sans-serif;
}

#hero {
  border: 1px solid var(--line);
  background: linear-gradient(120deg, #ffffff, #f5fbff);
  border-radius: 16px;
  padding: 14px 18px;
  box-shadow: 0 14px 40px rgba(16, 24, 40, 0.08);
}

.metric-grid {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 12px;
}

.metric-card {
  border: 1px solid var(--line);
  border-radius: 14px;
  padding: 12px 14px;
  background: var(--card);
  box-shadow: 0 8px 22px rgba(16, 24, 40, 0.06);
  animation: rise 260ms ease-out;
}

.metric-title {
  font-size: 13px;
  color: var(--soft-ink);
  margin-bottom: 4px;
}

.metric-value {
  font-size: 22px;
  font-weight: 700;
  color: var(--ink);
  line-height: 1.2;
}

.metric-chip {
  margin-top: 8px;
  display: inline-block;
  font-size: 12px;
  padding: 3px 10px;
  border-radius: 999px;
  border: 1px solid transparent;
}

.label-chip {
  display: inline-block;
  font-size: 16px;
  font-weight: 700;
  border-radius: 10px;
  padding: 4px 10px;
}

.chip-text { background: #dcfce7; color: #14532d; }
.chip-scan { background: #fef3c7; color: #92400e; }
.chip-complex { background: #fee2e2; color: #991b1b; }
.chip-default { background: #e5e7eb; color: #374151; }

.conf-high { background: #dcfce7; color: #14532d; border-color: #86efac; }
.conf-mid { background: #fef3c7; color: #854d0e; border-color: #fcd34d; }
.conf-low { background: #fee2e2; color: #7f1d1d; border-color: #fca5a5; }
.conf-neutral { background: #e0f2fe; color: #0c4a6e; border-color: #7dd3fc; }

.progress-track {
  margin-top: 10px;
  height: 8px;
  background: #e5edf5;
  border-radius: 999px;
  overflow: hidden;
}

.progress-fill {
  height: 100%;
  border-radius: 999px;
  background: linear-gradient(90deg, var(--brand), var(--brand-2));
}

.queue-note {
  border: 1px dashed #93c5fd;
  background: #eff6ff;
  border-radius: 10px;
  padding: 10px 12px;
  color: #1e3a8a;
}

@keyframes rise {
  from { transform: translateY(4px); opacity: 0.7; }
  to { transform: translateY(0); opacity: 1; }
}

@media (max-width: 900px) {
  .metric-grid { grid-template-columns: 1fr; }
}
"""


with gr.Blocks(
    css=CUSTOM_CSS,
    theme=gr.themes.Soft(primary_hue="emerald", secondary_hue="blue", neutral_hue="slate"),
    title="PDF 文档智能分类引擎",
) as demo:
    history_state = gr.State([])

    gr.Markdown(
        """
<div id='hero'>
  <h1 style='margin:0 0 6px 0;'>PDF 文档智能分类引擎</h1>
  <p style='margin:0;color:#52606d;'>
    支持单文档处理与多文档队列处理，输出分类结果、关键特征、路径建议与可下载报告。
  </p>
</div>
        """
    )

    with gr.Tabs():
        with gr.TabItem("单文档处理"):
            with gr.Row(equal_height=True):
                with gr.Column(scale=1, min_width=320):
                    pdf_input = gr.File(label="上传 PDF", file_types=[".pdf"], type="filepath")

                    with gr.Row():
                        run_btn = gr.Button("开始分类", variant="primary")
                        reset_btn = gr.Button("重置", variant="secondary")

                    status_box = gr.Textbox(label="运行状态", value="等待上传 PDF。", interactive=False)

                    gr.Markdown("### 示例文档")
                    gr.Examples(
                        examples=_list_examples(),
                        inputs=pdf_input,
                        label="点击示例可自动填充输入",
                    )

                with gr.Column(scale=2):
                    with gr.Row(elem_classes=["metric-grid"]):
                        result_html = gr.HTML("<div class='metric-card'><div class='metric-title'>分类结果</div><div class='metric-value'>等待上传</div></div>")
                        confidence_html = gr.HTML("<div class='metric-card'><div class='metric-title'>置信度</div><div class='metric-value'>--</div></div>")

                    suggestion_box = gr.Textbox(label="处理建议", lines=2, interactive=False)
                    feature_table = gr.Dataframe(
                        headers=["特征", "值"],
                        datatype=["str", "str"],
                        row_count=(4, "fixed"),
                        col_count=(2, "fixed"),
                        label="关键特征摘要",
                        interactive=False,
                    )

                    report_file = gr.File(label="下载报告(JSON)")
                    raw_json = gr.Code(label="结果详情(JSON)", language="json", interactive=False)

            history_table = gr.Dataframe(
                headers=["时间", "文件", "类别", "置信度", "耗时(ms)"],
                datatype=["str", "str", "str", "str", "str"],
                label="最近 5 次处理记录",
                interactive=False,
            )

        with gr.TabItem("批量队列处理"):
            gr.Markdown("<div class='queue-note'>上传多个 PDF 后将按顺序排队处理，并自动打包所有报告供下载。</div>")

            batch_input = gr.File(
                label="上传多个 PDF",
                file_types=[".pdf"],
                file_count="multiple",
                type="filepath",
            )

            with gr.Row():
                batch_run_btn = gr.Button("开始队列处理", variant="primary")
                batch_reset_btn = gr.Button("重置批量结果", variant="secondary")

            batch_status = gr.Textbox(label="队列状态", value="等待上传多个 PDF。", interactive=False)
            batch_summary = gr.Markdown()
            batch_table = gr.Dataframe(
                headers=["序号", "文件", "类别", "置信度", "耗时(ms)", "报告路径"],
                datatype=["str", "str", "str", "str", "str", "str"],
                label="队列处理结果",
                interactive=False,
            )
            batch_zip = gr.File(label="下载批量报告压缩包")

    run_btn.click(
        fn=classify_pdf,
        inputs=[pdf_input, history_state],
        outputs=[
            result_html,
            confidence_html,
            suggestion_box,
            feature_table,
            raw_json,
            report_file,
            status_box,
            history_table,
            history_state,
        ],
    )

    reset_btn.click(
        fn=reset_single_outputs,
        inputs=[],
        outputs=[
            result_html,
            confidence_html,
            suggestion_box,
            feature_table,
            raw_json,
            report_file,
            status_box,
            history_table,
            history_state,
        ],
    )

    batch_run_btn.click(
        fn=process_pdf_queue,
        inputs=[batch_input],
        outputs=[batch_summary, batch_table, batch_zip, batch_status],
    )

    batch_reset_btn.click(
        fn=reset_batch_outputs,
        inputs=[],
        outputs=[batch_summary, batch_table, batch_zip, batch_status],
    )


if __name__ == "__main__":
    demo.queue(api_open=False, default_concurrency_limit=2, max_size=64).launch(
        server_name="127.0.0.1",
        server_port=7860,
        show_api=False,
    )
