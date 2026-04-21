# PDF文档智能分类引擎（本科毕业论文）

## 1. 当前实现进度
已完成：
- 项目目录骨架
- 数据收集脚本（arXiv 自动下载、URL 批量下载、本地导入）
- 标注与数据审计脚本（生成 `labels.csv`、样本分布检查、分层划分）

## 2. 环境准备
```bash
cd d:\毕业论文\pdf_classifier
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## 3. 数据收集与标注

### 3.1 下载纯文本PDF（arXiv）
```bash
python -m src.data_collection.download_text_pdfs --max-results 250
```

### 3.2 从URL列表批量下载（适用于 simple_scan/complex_scan）
先编辑 `data/annotations/url_sources_template.csv`，再执行：
```bash
python -m src.data_collection.download_from_urls --url-csv data/annotations/url_sources_template.csv
```

### 3.3 从本地文件夹导入（手动收集/自行扫描）
```bash
python -m src.data_collection.import_local_pdfs --input-dir D:\your_scan_folder --label simple_scan --recursive
python -m src.data_collection.import_local_pdfs --input-dir D:\your_layout_folder --label complex_scan --recursive
```

### 3.4 使用 PubLayNet 构建 complex_scan（仅下载少量分片）
该脚本会从 Hugging Face 的 `jordanparker6/publaynet` 只下载少量 parquet 分片，
按版面复杂度筛选样本，并转换为 image-only PDF 写入 `data/raw/complex_scan`。
```bash
python -m src.data_collection.build_complex_scan_from_publaynet --target-count 280 --max-shards 3
```

### 3.5 生成标注文件
```bash
python -m src.data_collection.build_labels --source mixed --overwrite
```

### 3.6 数据审计
```bash
python -m src.data_collection.audit_dataset --labels-csv data/annotations/labels.csv
```

### 3.7 划分训练/验证/测试集
```bash
python -m src.data_collection.split_dataset --labels-csv data/annotations/labels.csv --output-csv data/annotations/dataset_split.csv
```

## 4. 已补充以下模块：
- `src/feature_extraction/`：PyMuPDF + OpenCV 多模态特征提取
- `src/model/`：SVM 训练、评估、消融实验
- `web/`：Gradio 推理与报告界面

## 5. 特征提取与模型训练

### 5.1 批量提取并标准化融合特征
```bash
python -m src.feature_extraction.pipeline --input-csv data/annotations/dataset_split.csv
```

### 5.2 训练SVM模型
```bash
python -m src.model.train --feature-csv data/features/features_scaled.csv
```

### 5.3 生成评估报告
```bash
python -m src.model.evaluate --model-pkl models/svm_classifier.pkl --feature-csv data/features/features_scaled.csv
```

### 5.4 运行消融实验
```bash
python -m src.model.ablation --feature-csv data/features/features_scaled.csv
```

## 6. 启动Web演示
```bash
python -m web.app
```
