# User Guide — AutoDL Intelligent Model Recommender

This guide covers environment setup, configuration, launching the Streamlit web application, and completing every step of the AutoDL workflow from dataset upload to explainable AI and report export.

---

## 1. Environment Setup

### 1.1 Prerequisites
- **Python**: 3.10 or higher (verified on **Python 3.11.9**, Windows 10/11 64-bit).
- **Hardware**: CPU execution is supported out of the box (PyTorch runs on CPU when no CUDA GPU is present).
- **No Docker required**: Run directly in a Python virtual environment.

### 1.2 Virtual Environment & Dependencies

```powershell
cd "AutoDL Model Recommender"
python -m venv .venv
.\.venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

On macOS/Linux:
```bash
cd "AutoDL Model Recommender"
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### 1.3 Configuration (`config.yaml`)

`app.py` loads `config.yaml` if present; otherwise it automatically falls back to `config.example.yaml`. To configure API keys or customize training budgets, copy `config.example.yaml` to `config.yaml` (which is gitignored):

```powershell
copy config.example.yaml config.yaml
```

Key settings in `config.example.yaml`:
- `api.use_llm`: `"groq"` (default), `"gemini"`, or `"claude"`.
- `api.groq_api_key` / `api.gemini_api_key` / `api.claude_api_key`: External API key (leave placeholder `"YOUR_..."` to use deterministic offline fallback reports).
- `training.max_epochs`: Maximum training epochs for final model retraining (default `10`).
- `training.early_stopping_patience`: Early stopping patience (default `3`).
- `training.num_optuna_trials`: Number of Optuna trials per selected configuration (default `5`).
- `preprocessing.tabular.assume_preprocessed`: When `true`, expects clean numeric features and skips imputation/scaling/encoding. Set to `false` for raw CSVs containing missing values or string categorical columns.
- `preprocessing.tabular.encoding_strategy`: `"label"` or `"onehot"`.
- `preprocessing.tabular.remove_outliers`: `true` or `false` (IQR filtering with `outlier_iqr_k: 1.5`).

### 1.4 Supported Input Formats
- **Tabular**: `.csv` files with a header row and a target column (minimum 4 valid rows and at least 1 feature column).
- **Image**: `.zip` archive of images organized into class folders (or image folder/file path via Python API).
- **Text**: `.txt` (one sample per line) or `.jsonl` (with `"text"` field per JSON line).

> **Note**: In the current release, end-to-end training, evaluation, and SHAP/LIME explainability in `app.py` are implemented for **tabular** datasets. Image and text uploads support validation, task detection, and architecture recommendations.

---

## 2. Launching the Application

From inside `AutoDL Model Recommender/`:

```bash
streamlit run app.py
```

The Streamlit UI opens at `http://localhost:8501`.

![Application Overview](../screenshots/application/application-overview.png)
*Initial Streamlit interface displaying the sidebar controls (`Clear session`) and the 7-step AutoDL pipeline.*

---

## 3. Step-by-Step UI Workflow

### Step 1: Data Upload & Preview
- **Purpose**: Upload a dataset and inspect its structure and missingness before modeling.
- **User Actions**: Click **Upload** (or drag and drop a `.csv`, `.zip`, `.txt`, or `.jsonl` file) and select the target column from the **Select target column** dropdown (defaults to the last column).
- **Outputs**: Confirmation banner (`Loaded <filename> as tabular data`), 5-row data preview table, dataset shape, per-column missing-value counts, and active preprocessing rules caption.

![Dataset Upload](../screenshots/dataset-analysis/dataset-upload.png)
*Uploading a CSV dataset triggers automatic validation and tabular preview.*

![Dataset Analysis](../screenshots/dataset-analysis/dataset-analysis.png)
*Dataset preview showing row samples, shape `(569, 31)`, missing value counts, and preprocessing configuration.*

- **Common Errors**:
  - *"Dataset marked preprocessed but non-numeric feature columns found"* — set `assume_preprocessed: false` in `config.yaml` when uploading raw CSVs with text/categorical columns.
  - *"Unsupported file format"* — ensure the file is `.csv`, `.zip`, `.txt`, or `.jsonl` (Excel `.xlsx` is not supported).

---

### Step 2: Task Detection & Meta-Feature Extraction
- **Purpose**: Automatically infer whether the dataset is binary classification, multiclass classification, or regression (or image/text tasks) and extract dataset meta-features.
- **Outputs**:
  - Task summary banner: `Data Type`, `Task`, `Classes`, and `Features`.
  - **Meta-features** JSON panel displaying the first 25 extracted PyMFE statistical/information-theoretic and structural meta-features.

![Task Detection](../screenshots/task-detection/task-detection.png)
*Automatic detection of `binary_classification` with 2 classes and 30 features, alongside extracted PyMFE meta-features.*

![Meta-Feature Extraction](../screenshots/task-detection/metadata-extraction.png)
*Extracted meta-features view used to condition the LCBench surrogate recommender.*

---

### Step 3: Model Recommendation
- **Purpose**: Recommend suitable deep learning architectures and generate 5 candidate hyperparameter configurations.
- **How it works**: For tabular data, `recommend_model()` and `generate_configs()` query the LCBench surrogate (`data/lcbench_meta.pkl` + `data/lcbench_surrogate.pkl`) using cosine-similarity k-NN warm-start (`k=3`) and Random Forest scoring, falling back to a heuristic formula if `.pkl` artifacts are absent.
- **User Actions**:
  - Inspect recommended architectures (`TabularANNClassifier` / `TabularResNetClassifier`, or Regressor variants).
  - Use **Select configs to train** (`1`–`5`) to choose which configurations to optimize.
  - Expand **Hyperparameter configurations** to inspect learning rates, batch sizes, optimizers, dropout rates, and hidden layer dimensions.

![Model Recommendations](../screenshots/recommendations/model-recommendations.png)
*Recommended `TabularANNClassifier` and `TabularResNetClassifier` architectures derived from the LCBench surrogate.*

![Candidate Configurations](../screenshots/recommendations/model-ranking.png)
*Configuration multiselect (`1`–`5`) and expanded hyperparameter JSON details.*

---

### Step 4: Training (Optuna DL + FLAML Baseline)
- **Purpose**: Tune selected deep learning configurations with Optuna, retrain with early stopping, and train a FLAML AutoML baseline for comparison.
- **User Actions**: Click **Start Training**.
- **Outputs**:
  - Expandable **Preview cleaned data** table with a **Download cleaned data (CSV)** button.
  - Real-time progress bar and live epoch metrics (`stage`, `epoch`, `train_loss`, `val_loss`, `val_metric`).
  - Sidebar **Model Comparison** table and **Download best model** button (`.pth`).
  - Automatic adaptive retry (adding one hidden layer and extending epochs by 1.5x) if a classification config's validation accuracy drops below the previous config.

![Training Configuration](../screenshots/model-training/training-configuration.png)
*Step 4 before launching Optuna deep learning optimization and FLAML baseline training.*

![Training Results](../screenshots/model-training/training-results.png)
*Completed training progress indicator, status banner, and Step 5 Training Summary table.*

---

### Step 5: Results & Comparative Evaluation
- **Purpose**: Compare all trained DL configurations, evaluate the best PyTorch model on the 15% held-out test split, and benchmark against FLAML.
- **Outputs**:
  - **Training Summary** table (`Config`, `Architecture`, `Best Trial Objective`, `Mapped Val Accuracy`, `Final Retrain Val Accuracy`, `Adaptive Retry Used`).
  - **Best Model** JSON summary.
  - **Training Curves** (`training_curves.png` — Loss and Accuracy/Fitness curves).
  - **Confusion Matrix** (`confusion_matrix.png`, classification only).
  - **Comparative Dashboard: Optuna DL vs FLAML Baseline** bar chart plus best FLAML estimator and config.
  - **Test Metrics** JSON (`accuracy`, `precision`, `recall`, `f1` for classification; `mse`, `rmse` for regression).

![Best Model Evaluation](../screenshots/evaluation/evaluation-metrics.png)
*Best Model summary showing `TabularANN` configuration and validation metrics (`val_metric: 0.9529`).*

![Training Curves](../screenshots/evaluation/training-curves.png)
*Generated training and validation loss/accuracy curves saved to `data/models/plots/training_curves.png`.*

![Confusion Matrix](../screenshots/evaluation/confusion-matrix.png)
*Held-out test set confusion matrix for binary classification (`24` TN, `8` FP, `4` FN, `50` TP).*

![FLAML Comparison & Test Metrics](../screenshots/evaluation/flaml-comparison.png)
*Comparative dashboard between the best Optuna DL model and FLAML AutoML (`lgbm`), plus held-out test metrics.*

---

### Step 6: Explainability (SHAP & LIME)
- **Purpose**: Explain how the best trained PyTorch model makes predictions globally (SHAP) and locally on a single test instance (SHAP Waterfall + LIME).
- **User Actions**: Click **Generate SHAP & LIME** (supported for tabular classification).
- **Outputs**:
  - **SHAP Summary** bar chart (`shap_summary.png`) + download button.
  - **SHAP Waterfall** plot (`shap_waterfall.png`) + download button.
  - **Download LIME HTML** button (`lime_explanation.html`).
  - **Best Config Found** summary panel.

![SHAP Summary in UI](../screenshots/explainable-ai/shap-summary-ui.png)
*Global SHAP feature importance bar chart rendered inside Step 6.*

![SHAP Waterfall & Best Config in UI](../screenshots/explainable-ai/shap-waterfall-ui.png)
*Local SHAP waterfall explanation, artifact download buttons, and the Best Config Found panel.*

![LIME Explanation](../screenshots/explainable-ai/lime-explanation.png)
*Interactive LIME local explanation HTML rendered in Chrome showing feature threshold contributions for class `0` vs `1`.*

---

### Step 7: AI-Generated Insights & Interactive Q&A
- **Purpose**: Synthesize performance metrics and XAI results into a structured narrative report, export it as PDF, and ask follow-up questions.
- **User Actions**:
  1. Click **Generate AI Report**. (If no external API key is configured, the system generates a deterministic fallback Markdown report without failing.)
  2. Click **Download report as PDF** to export `model_insights_report.pdf`.
  3. Type questions in the chat box (**Ask the AI About Your Model**), e.g., *"Which feature is most important?"*.

![AI Insights Report](../screenshots/application/ai-insights-report.png)
*Step 7 report output, PDF export button, and interactive human-in-the-loop Q&A chat.*
