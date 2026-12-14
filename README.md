# AutoDL Intelligent Model Recommender

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Web%20UI-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Optuna](https://img.shields.io/badge/Optuna-Bayesian%20HPO-0077B5)](https://optuna.org/)
[![FLAML](https://img.shields.io/badge/FLAML-AutoML%20Baseline-00A4EF)](https://microsoft.github.io/FLAML/)

**AutoDL Intelligent Model Recommender** is a research-oriented, end-to-end AutoML and deep learning model recommendation system. Built around a 7-step interactive Streamlit interface (`AutoDL Model Recommender/app.py`), it combines **PyMFE meta-feature extraction**, an **LCBench k-NN + Random Forest surrogate recommender**, **Optuna hyperparameter optimization** (`TabularANN` and `TabularResNet`), a **FLAML AutoML comparison baseline**, **SHAP & LIME Explainable AI**, and **optional LLM-generated narrative reports** (Groq, Gemini, or Claude with deterministic offline fallback).

---

## 1. Problem Statement, Motivation & Research Objectives

### Problem Statement & Motivation
Selecting an effective neural network architecture and hyperparameter configuration for an unfamiliar dataset typically requires iterative trial-and-error across depth, width, learning rate, batch size, optimizer, and regularization. Meanwhile, tree-based AutoML frameworks (like FLAML) are fast on flat tabular problems, whereas deep neural networks offer smooth non-linear representations but suffer from sensitivity to hyperparameters and lack out-of-the-box interpretability.

### Research Objectives
1. **Meta-Learned Warm-Starting**: Use dataset meta-features and historical learning-curve benchmarks (LCBench) to recommend initial neural architectures and hyperparameters rather than starting search blindly.
2. **Automated End-to-End Pipeline**: Unify ingestion, validation, task inference, preprocessing, Optuna tuning, early stopping, and held-out evaluation in one reproducible workflow.
3. **Empirical Benchmarking vs. AutoML**: Rigorously compare time-budgeted Optuna Deep Learning against FLAML AutoML and Random Forest across the 72-dataset OpenML-CC18 suite with non-parametric statistical tests.
4. **Transparent Neural Decisions**: Pair neural models with game-theoretic SHAP and perturbation-based LIME explanations plus human-readable summaries.

### Proposed Solution
AutoDL bridges meta-learning, Bayesian/Optuna optimization, AutoML benchmarking, and XAI in a modular Python package (`src/`). For tabular datasets, structural and PyMFE meta-features drive a two-stage LCBench surrogate to seed 5 candidate `TabularANN` and `TabularResNet` configurations, which are tuned via Optuna, compared against FLAML, and explained via SHAP and LIME.

---

## 2. Key Capabilities

- **Dataset Validation & Adaptive Preprocessing**: Loads `.csv`, image `.zip`/folders, `.txt`, and `.jsonl`; validates shapes, types, and missingness; supports label or one-hot encoding, median/mode imputation, IQR outlier filtering, and stratified 70/15/15 train/val/test splits (`src/data_handler.py`).
- **Automatic Task Detection**: Infers `tabular`, `image`, or `text` modalities and predicts `binary_classification`, `multiclass_classification`, `regression`, `image_classification`, `object_detection`, `text_classification`, or `sentiment_analysis` (`src/task_detector.py`).
- **PyMFE + Structural Meta-Feature Extraction**: Computes normalized statistical and information-theoretic PyMFE features alongside raw structural meta-features (`num_samples`, `num_features`, `num_classes`, `imbalance_ratio`, `missing_ratio`) (`src/meta_extractor.py`).
- **LCBench Surrogate Recommendation**: Performs cosine-similarity k-NN lookup (`k=3`) over 34 LCBench datasets (`data/lcbench_meta.pkl`) followed by Random Forest validation-accuracy scoring (`data/lcbench_surrogate.pkl`), with a Heaton/log2 formula fallback when artifacts are absent (`src/surrogate_selector.py`).
- **Multi-Architecture PyTorch Training & Optuna HPO**: Tunes `TabularANN` and `TabularResNet` with Optuna, early stopping, adaptive layer-deepening retry, and optional LLM cross-config warm-starting (`src/trainer.py`, `src/model_selector.py`).
- **FLAML AutoML Comparison**: Trains a holdout FLAML baseline (`lgbm`, `xgboost`, `rf`, `extra_tree`, `xgb_limitdepth`, `sgd`, `lrl1`) on the exact same train/validation splits (`src/flaml_trainer.py`).
- **Explainable AI (SHAP & LIME)**: Produces global SHAP feature importance bar plots, local SHAP waterfall plots, and interactive LIME HTML explanations (`src/explainer.py`).
- **LLM Insights & Q&A**: Generates structured analysis reports, PDF exports, and interactive chat Q&A via Groq (`llama-3.3-70b-versatile`), Gemini (`gemini-1.5-flash`), or Claude (`claude-3-5-sonnet-latest`), falling back deterministically when no API key is configured (`src/llm_generator.py`).

---

## 3. System Architecture & AutoML Workflow

```mermaid
flowchart LR
    A["1. Upload & Validate\n(data_handler.py)"] --> B["2. Task & Meta-Features\n(task_detector.py + meta_extractor.py)"]
    B --> C["3. Surrogate Recommendation\n(surrogate_selector.py + model_selector.py)"]
    C --> D["4. Optuna DL + FLAML Training\n(trainer.py + flaml_trainer.py)"]
    D --> E["5. Test Evaluation & Plots\n(evaluate_model + utils.py)"]
    E --> F["6. SHAP & LIME XAI\n(explainer.py)"]
    F --> G["7. LLM Insights & PDF\n(llm_generator.py)"]
```

### Methodology Summary
1. **Task & Meta-Features**: `get_task_info()` classifies modality and target task; for tabular datasets, `extract_meta_features()` extracts PyMFE statistical/info-theory descriptors plus raw structural counts/ratios.
2. **Model Recommendation**: `recommend_ann_config()` queries `lcbench_meta.pkl` via k-NN cosine similarity (`k=3`) and ranks candidates with `lcbench_surrogate.pkl` (`RandomForestRegressor`); `generate_configs()` creates 5 alternating `TabularANN` / `TabularResNet` candidate configurations.
3. **Training & Optimization**: `train_models()` runs an Optuna study per selected config (`learning_rate`, `batch_size`, `optimizer`, `dropout`, `hidden_profile`), retrains the winning trial up to `max_epochs` with early stopping, triggers adaptive depth retry if validation accuracy drops across configs, and trains a FLAML baseline in parallel for comparison.
4. **Explainability & Narrative**: `generate_xai_results()` computes model-agnostic SHAP `KernelExplainer` values and `LimeTabularExplainer` weights for tabular classifiers, feeding top features and metrics into `generate_explanation()` / `ask_llm_question()`.

> Full architectural diagrams (9 Mermaid flows) are available in [ARCHITECTURE.md](AutoDL%20Model%20Recommender/docs/ARCHITECTURE.md).

---

## 4. Technology Stack

| Category | Technologies |
|---|---|
| **Language & Runtime** | Python 3.10+ (verified on Python 3.11.9, CPU execution) |
| **Deep Learning** | PyTorch (`torch`, `torchvision`), HuggingFace `transformers`, `ultralytics` |
| **AutoML & Meta-Learning** | `optuna`, `flaml[automl]` (`lightgbm`, `xgboost`), `pymfe`, `scikit-learn` |
| **Explainable AI** | `shap` (`KernelExplainer`), `lime` (`LimeTabularExplainer`) |
| **Data & Visualization** | `pandas`, `numpy`, `scipy`, `matplotlib`, `seaborn`, `plotly`, `opencv-python`, `pillow` |
| **Web UI & Config** | `streamlit`, `pyyaml`, `joblib` |
| **LLM Clients (Optional)** | `groq`, `google-genai` / `google-generativeai`, `anthropic` |

---

## 5. Repository Directory Structure

```text
AutoDL-Intelligent-Model-Recommneder/
├── README.md                                  # Primary GitHub documentation (this file)
├── .gitignore
└── AutoDL Model Recommender/
    ├── app.py                                 # Streamlit 7-step application entry point
    ├── config.example.yaml                    # Sample configuration (copied to config.yaml if needed)
    ├── requirements.txt                       # Python dependencies
    ├── generate_plots.py                      # Generates benchmark figures into plots/
    ├── get_metrics.py                         # Aggregates benchmark CSV means into metrics.json
    ├── benchmark_paper_results.csv            # 72-dataset OpenML CC18 benchmark results
    ├── metrics.json / results.json / tmp_metrics.json
    ├── data/
    │   ├── lcbench_meta.pkl                   # 34-dataset LCBench meta-feature & best-config store
    │   └── lcbench_surrogate.pkl              # Pre-trained RandomForestRegressor surrogate
    ├── docs/
    │   ├── ARCHITECTURE.md                    # System design & 9 Mermaid diagrams
    │   ├── USER_GUIDE.md                      # End-to-end UI walkthrough & screenshots
    │   ├── TECHNICAL_REFERENCE.md             # Module APIs, schemas, configs & limitations
    │   ├── DEVELOPMENT_AND_TESTING.md         # Setup, pytest, scripts & extension guides
    │   ├── EXPERIMENTS_AND_RESULTS.md         # 72-dataset OpenML benchmark & Friedman/Wilcoxon tests
    │   └── EXPLAINABLE_AI.md                  # SHAP/LIME methodology & 3-dataset XAI analysis
    ├── plots/                                 # Committed benchmark plots (boxplot, scatter, metrics)
    ├── screenshots/                           # Captured application & analytical screenshots
    │   ├── application/
    │   ├── dataset-analysis/
    │   ├── task-detection/
    │   ├── recommendations/
    │   ├── model-training/
    │   ├── evaluation/
    │   ├── explainable-ai/
    │   ├── benchmarks/
    │   └── experiments/
    ├── scripts/
    │   ├── train_surrogate.py                 # Builds LCBench meta-store & RF surrogate
    │   ├── test_surrogate.py                  # Verifies LCBench surrogate & formula fallback
    │   ├── benchmark_paper.py                 # OpenML-CC18 RF vs FLAML vs Optuna DL benchmark
    │   ├── statistical_tests.py               # Friedman & Wilcoxon significance tests
    │   └── xai_analysis.py                    # 3-dataset OpenML SHAP + LIME experiment
    ├── src/
    │   ├── data_handler.py
    │   ├── task_detector.py
    │   ├── meta_extractor.py
    │   ├── surrogate_selector.py
    │   ├── model_selector.py
    │   ├── trainer.py
    │   ├── flaml_trainer.py
    │   ├── explainer.py
    │   ├── llm_generator.py
    │   └── utils.py
    ├── tests/
    │   └── test_pipeline.py                   # Automated pytest integration & edge-case suite
    └── xai_results_3ds/                       # Saved SHAP/LIME outputs for OpenML IDs 3, 11, 15
```

---

## 6. Visual Overview (Live Application & Analytical Outputs)

| Application Workflow (Step 1–3) | Training & Comparative Evaluation (Step 4–5) |
|---|---|
| ![Application Overview](AutoDL%20Model%20Recommender/screenshots/application/application-overview.png) | ![Training Results](AutoDL%20Model%20Recommender/screenshots/model-training/training-results.png) |
| *Main Streamlit UI with 7-step pipeline and sidebar controls.* | *Completed Optuna DL tuning and Training Summary table.* |

| Optuna DL vs. FLAML & Test Metrics | Global & Local Explainable AI (Step 6) |
|---|---|
| ![FLAML Comparison](AutoDL%20Model%20Recommender/screenshots/evaluation/flaml-comparison.png) | ![SHAP Summary](AutoDL%20Model%20Recommender/screenshots/explainable-ai/shap-summary.png) |
| *Comparative bar chart (`lgbm` FLAML vs `TabularANN`) and held-out test metrics.* | *Global SHAP bar chart identifying top predictors on Breast Cancer.* |

| 72-Dataset Benchmark Robustness | AI Insights & Interactive Q&A (Step 7) |
|---|---|
| ![Benchmark Boxplot](AutoDL%20Model%20Recommender/screenshots/benchmarks/benchmark-accuracy-boxplot.png) | ![AI Insights](AutoDL%20Model%20Recommender/screenshots/application/ai-insights-report.png) |
| *Test accuracy distribution across 72 OpenML CC18 datasets.* | *Structured insights report, PDF download, and chat Q&A.* |

> See [USER_GUIDE.md](AutoDL%20Model%20Recommender/docs/USER_GUIDE.md) for the complete step-by-step screenshot walkthrough.

---

## 7. Quickstart & Setup

### Prerequisites
- Python **3.10+** (tested on **3.11.9**)
- `pip` and `venv` (Docker is not required)

### Environment Setup & Installation

```powershell
git clone https://github.com/AnushkaSomawanshi/AutoDL-Intelligent-Model-Recommneder.git
cd "AutoDL-Intelligent-Model-Recommneder/AutoDL Model Recommender"

python -m venv .venv
.\.venv\Scripts\activate        # macOS/Linux: source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### Configuration (Optional)
`app.py` automatically falls back to `config.example.yaml` if `config.yaml` does not exist. To supply LLM API keys or tune defaults:

```powershell
copy config.example.yaml config.yaml
```

Key fields in `config.yaml`:
- `api.use_llm`: `"groq"` (default), `"gemini"`, or `"claude"` (leave placeholder keys to use deterministic fallback reports).
- `training.max_epochs` (`10`), `early_stopping_patience` (`3`), `num_optuna_trials` (`5`).
- `preprocessing.tabular.assume_preprocessed` (`true` by default; set to `false` for raw CSVs containing string categories or missing values).

### Running the Application

```powershell
streamlit run app.py
```

Open `http://localhost:8501` in your browser, upload a `.csv` dataset (or `.zip`/`.txt`/`.jsonl` for detection & recommendation), select the target column, click **Start Training**, then run **Generate SHAP & LIME** and **Generate AI Report**.

---

## 8. Commands for Testing, Evaluation & Benchmarks

Run from inside `AutoDL Model Recommender/`:

```powershell
# 1. Verify LCBench surrogate artifacts and recommendation logic
.\.venv\Scripts\python.exe scripts\test_surrogate.py

# 2. Run the end-to-end pytest suite (install pytest first if needed: pip install pytest)
.\.venv\Scripts\python.exe -m pytest tests\test_pipeline.py -v

# 3. Recompute Friedman & Wilcoxon statistical tests from benchmark_paper_results.csv
.\.venv\Scripts\python.exe -c "from scripts.statistical_tests import run_statistical_analysis; run_statistical_analysis('benchmark_paper_results.csv', 'tmp_stat_report.md')"

# 4. Regenerate benchmark summary JSON and plots
.\.venv\Scripts\python.exe get_metrics.py
.\.venv\Scripts\python.exe generate_plots.py

# 5. (Optional / Long-running, requires `pip install openml`) Full OpenML CC18 benchmark & 3-dataset XAI
.\.venv\Scripts\python.exe scripts\benchmark_paper.py
.\.venv\Scripts\python.exe scripts\xai_analysis.py
```

---

## 9. Existing Experimental Findings (72 OpenML CC18 Datasets)

Evaluated on 72 datasets from OpenML-CC18 (`suite_id=99`) under a strict 60-second wall-clock limit per dataset (`scripts/benchmark_paper.py`, `benchmark_paper_results.csv`):

| Algorithm | Mean Test Accuracy | Median Test Accuracy | Mean Weighted F1 | Mean Time (s) |
|---|---|---|---|---|
| **FLAML AutoML** | **85.87%** | **92.00%** | **85.22%** | 61.93 |
| **Random Forest (Baseline)** | 85.04% | 89.67% | 84.54% | **0.88** |
| **Optuna Deep Learning (MLP)** | 84.87% | 90.81% | 84.27% | 60.07 |

- **Statistical Significance (`scripts/statistical_tests.py`)**: Friedman tests across all 72 datasets showed no statistically significant global difference at `α = 0.05` (`p = 0.0672` for Accuracy, `p = 0.0910` for F1-score, `p = 0.1174` for Precision, `p = 0.0672` for Recall). Exploratory pairwise Wilcoxon tests found FLAML ahead of Optuna DL and RF on Accuracy (`p = 0.0449` and `p = 0.0297`), while F1-score showed statistical ties across all pairs.
- **Win Counts**: Optuna DL outperformed or tied Random Forest on **38 / 72** datasets and beat FLAML on **26 / 72** datasets (5 ties).

---

## 10. Important Limitations

1. **Tabular-Focused Training & XAI**: Live Optuna/FLAML training and SHAP/LIME explainability in `app.py` currently execute on **tabular** datasets (XAI targets tabular classification). Image and text inputs stop at validation, task detection, and architecture recommendations.
2. **Committed Surrogate Scope**: `data/lcbench_surrogate.pkl` is built from the 34-dataset `EMBEDDED_LCBENCH` summary table (`scikit-learn 1.8.0`) unless `scripts/train_surrogate.py` is executed online to download the ~200 MB full LCBench dataset.
3. **Benchmark vs. App Pipeline**: `scripts/benchmark_paper.py` benchmarks a standalone `SimpleMLP` with Optuna `timeout=60` rather than the LCBench-warm-started `TabularANN`/`TabularResNet` loop in `app.py`.
4. **LLM Features Require External Keys**: Without a valid `groq_api_key`, `gemini_api_key`, or `claude_api_key` in `config.yaml`, `src/llm_generator.py` gracefully serves deterministic offline fallback summaries.

---

## 11. Documentation Index

- [System Architecture](AutoDL%20Model%20Recommender/docs/ARCHITECTURE.md) — Layer design and 9 Mermaid architecture/dataflow diagrams.
- [User Guide](AutoDL%20Model%20Recommender/docs/USER_GUIDE.md) — Complete setup and 7-step UI walkthrough with screenshots.
- [Technical Reference](AutoDL%20Model%20Recommender/docs/TECHNICAL_REFERENCE.md) — Exact modules, classes, signatures, schemas, and configs.
- [Development & Testing](AutoDL%20Model%20Recommender/docs/DEVELOPMENT_AND_TESTING.md) — `pytest` suite, surrogate checks, scripts, troubleshooting, and extension guides.
- [Experiments & Results](AutoDL%20Model%20Recommender/docs/EXPERIMENTS_AND_RESULTS.md) — Consolidated 72-dataset OpenML benchmark and Friedman/Wilcoxon analysis.
- [Explainable AI (XAI)](AutoDL%20Model%20Recommender/docs/EXPLAINABLE_AI.md) — SHAP, LIME, and 3-dataset XAI analysis (`xai_results_3ds/`).
