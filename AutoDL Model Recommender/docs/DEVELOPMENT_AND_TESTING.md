# Development and Testing Guide — AutoDL Intelligent Model Recommender

This guide documents local environment setup, automated tests, surrogate/benchmark/XAI scripts, debugging practices, and extension points for contributors.

---

## 1. Development Environment Setup

- **Python**: 3.10+ (verified on **Python 3.11.9**, Windows 10/11 x64).
- **Virtual Environment**: `.venv` inside `AutoDL Model Recommender/` (gitignored).

```powershell
cd "AutoDL Model Recommender"
python -m venv .venv
.\.venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
pip install pytest
```

Optional packages used only by OpenML research scripts (`scripts/benchmark_paper.py`, `scripts/xai_analysis.py`):
```powershell
pip install openml
```

---

## 2. Running the Application

```powershell
cd "AutoDL Model Recommender"
.\.venv\Scripts\streamlit.exe run app.py
```

By default, `app.py` reads `config.yaml`; if absent, it falls back cleanly to `config.example.yaml`.

---

## 3. Running Tests

### 3.1 Full Pipeline & Integration Test Suite (`pytest`)

`tests/test_pipeline.py` exercises data ingestion/validation, invalid input rejection, task detection (tabular, image, text), PyMFE + structural meta-feature extraction, LCBench surrogate inference, embedded surrogate training (`build_from_embedded`), Optuna DL training (ANN & ResNet), FLAML baseline training, SHAP/LIME generation, LLM fallback reporting/Q&A/config suggestion, and tabular regression.

```powershell
cd "AutoDL Model Recommender"
.\.venv\Scripts\python.exe -m pytest tests\test_pipeline.py -v
```

### 3.2 Surrogate Verification Suite

```powershell
cd "AutoDL Model Recommender"
.\.venv\Scripts\python.exe scripts\test_surrogate.py
```

Validates:
1. `data/lcbench_meta.pkl` and `data/lcbench_surrogate.pkl` exist.
2. Artifacts load (`34` datasets in `meta_store`).
3. `knn_candidates(..., k=3)` returns 3 valid configs.
4. `score_configs(...)` returns descending predicted validation accuracies.
5. `recommend_ann_config(...)` returns valid `hidden_dims`, `learning_rate`, `dropout`, `batch_size`, and `source="lcbench_surrogate"`.
6. `_formula_fallback(...)` returns valid heuristic sizing (`source="formula_fallback"`).

---

## 4. Research, Benchmark & XAI Scripts

### 4.1 Statistical Significance Analysis

Recomputes Friedman chi-square and pairwise Wilcoxon signed-rank tests from `benchmark_paper_results.csv`:

```powershell
cd "AutoDL Model Recommender"
.\.venv\Scripts\python.exe -c "from scripts.statistical_tests import run_statistical_analysis; run_statistical_analysis('benchmark_paper_results.csv', 'tmp_stat_report.md')"
```

### 4.2 Benchmark Metrics & Plots

- Regenerate summary means (`metrics.json`):
  ```powershell
  .\.venv\Scripts\python.exe get_metrics.py
  ```
- Regenerate benchmark plots into `plots/`:
  ```powershell
  .\.venv\Scripts\python.exe generate_plots.py
  ```

### 4.3 Surrogate Model Training (Offline vs Online)

> **Warning**: Running `scripts/train_surrogate.py` overwrites `data/lcbench_meta.pkl` and `data/lcbench_surrogate.pkl`. Only run this if you intentionally want to rebuild those artifacts.

```powershell
# Offline bootstrap from embedded 34-dataset table:
.\.venv\Scripts\python.exe scripts\train_surrogate.py --offline

# Online mode (downloads ~200 MB LCBench data_2k.zip):
.\.venv\Scripts\python.exe scripts\train_surrogate.py
```

### 4.4 Full OpenML CC18 Benchmark & 3-Dataset XAI Scripts

- **OpenML CC18 Benchmark** (`scripts/benchmark_paper.py`, requires `openml`, 72 datasets × 60s × 2 timed baselines ≈ 2.4+ hours):
  ```powershell
  .\.venv\Scripts\python.exe scripts\benchmark_paper.py
  ```
  Supports resume from existing `benchmark_paper_results.csv` by skipping already-processed `Dataset_ID` rows.
- **3-Dataset XAI Analysis** (`scripts/xai_analysis.py`, requires `openml`, runs OpenML datasets `3`, `11`, `15`):
  ```powershell
  .\.venv\Scripts\python.exe scripts\xai_analysis.py
  ```

---

## 5. Logging, Debugging & Common Issues

- **Logging**: Configured in `src/utils.py` via `setup_logging(log_level="INFO")` with format `%(asctime)s | %(levelname)s | %(name)s | %(message)s`.
- **Common Errors**:
  - `ValueError: Dataset marked preprocessed but non-numeric feature columns found`: Set `preprocessing.tabular.assume_preprocessed: false` in `config.yaml` when loading raw CSVs with strings or missing values.
  - `InconsistentVersionWarning` when unpickling `lcbench_surrogate.pkl`: Expected when running `scikit-learn 1.9.x` against artifacts pickled in `1.8.0`. Inference works normally; regenerate with `train_surrogate.py --offline` only if you wish to re-serialize under your local scikit-learn version.
  - `LLM unavailable — check your API key in config.yaml`: Expected when using placeholder keys from `config.example.yaml`; deterministic fallback responses remain active.
  - `PermissionError` on `~/.streamlit/credentials.toml` in restricted environments: Run with `USERPROFILE` / `HOME` pointed to a writable directory containing `.streamlit/credentials.toml`.

---

## 6. Extension Points

### How to Add a New Tabular Model Architecture
1. Define a PyTorch `nn.Module` in `src/model_selector.py` (handle single-sample batches safely if using `BatchNorm1d`, as shown in `TabularResNetBlock`).
2. Add an architecture branch in `build_tabular_model(task_info, config)` and update `recommend_model()` / `generate_configs()`.
3. Update `model_name` resolution in `src/trainer.py`.
4. Add a unit test in `tests/test_pipeline.py` verifying forward pass, checkpoint save/load, and `evaluate_model()`.

### How to Add a Dataset Format
1. Add format detection and parsing in `load_data()` in `src/data_handler.py`.
2. Add validation summary fields in `validate_data()` and preprocessing logic in `preprocess_data()`.
3. Update `detect_data_type()` and `get_task_info()` in `src/task_detector.py` and the file uploader extensions in `app.py`.

### How to Add Evaluation Metrics
1. Compute the metric in `evaluate_model()` in `src/trainer.py` (using `sklearn.metrics`) and add it to the returned dictionary.
2. Update `app.py` Step 5 if any non-scalar metric artifact (like a plot or array) should be excluded from the `st.json` display.

### How to Extend Explainability
1. Add new explanation functions (e.g., regression SHAP or permutation importance) in `src/explainer.py` and expose them via `generate_xai_results()`.
2. Gate or enable them in `app.py` Step 6 (currently restricted to tabular classification) and update `src/llm_generator.py`'s `_build_prompt()` if new summary fields should feed the LLM report.
