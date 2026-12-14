# System Architecture — AutoDL Intelligent Model Recommender

This document describes the end-to-end architecture, module boundaries, data flows, surrogate meta-learning design, AutoML training orchestration, explainability pipeline, and artifact persistence of **AutoDL Intelligent Model Recommender** (`AutoDL Model Recommender/app.py`).

---

## 1. High-Level System Architecture

The application is structured as a modular Streamlit web application (`app.py`) backed by domain modules in `src/` and offline/benchmark scripts in `scripts/`.

```mermaid
flowchart TD
    User["User (Browser / Streamlit UI)"] --> App["app.py (7-Step Orchestrator & Session State)"]

    subgraph Core["Core Intelligence & Data Layer (src/)"]
        DH["data_handler.py\nLoad, Validate, Preprocess, Split"]
        TD["task_detector.py\nData Type & Task Inference"]
        ME["meta_extractor.py\nPyMFE + Structural Meta-Features"]
        SS["surrogate_selector.py\nLCBench k-NN + RF Surrogate"]
        MS["model_selector.py\nTabularANN, TabularResNet, Configs"]
    end

    subgraph Training["Learning & AutoML Layer (src/)"]
        TR["trainer.py\nOptuna TPE, Early Stopping, Adaptive Retry"]
        FL["flaml_trainer.py\nFLAML Holdout AutoML Baseline"]
    end

    subgraph XAI_LLM["Explainability & Narrative Layer (src/)"]
        EX["explainer.py\nSHAP KernelExplainer + LIME Tabular"]
        LLM["llm_generator.py\nGroq / Gemini / Claude + Deterministic Fallback"]
        UT["utils.py\nLogging, Config, Plots, PDF Export"]
    end

    subgraph Storage["Persisted Artifacts & Data"]
        PKL["data/lcbench_meta.pkl & lcbench_surrogate.pkl"]
        UP["data/uploads/"]
        MOD["data/models/*.pth, *.json, *.joblib"]
        PL["data/models/plots/*.png, lime_explanation.html"]
    end

    App --> DH --> UP
    App --> TD
    App --> ME --> SS --> PKL
    SS --> MS --> App
    App --> TR --> MOD
    App --> FL --> MOD
    TR --> LLM
    App --> EX --> PL
    App --> LLM
    App --> UT --> PL
```

---

## 2. Application Layers & Entry Point

| Layer | File(s) | Responsibility |
|---|---|---|
| **Presentation & Orchestration** | `app.py` | Renders the 7-step Streamlit workflow, manages `st.session_state`, resolves `config.yaml` (with fallback to `config.example.yaml`), drives progress bars, plots, downloads, and chat Q&A. |
| **Data Ingestion & Prep** | `src/data_handler.py` | Auto-detects file formats (`.csv`, `.zip`, image directories/files, `.txt`, `.jsonl`), validates schemas/counts, handles missing values/outliers/encoding, and splits into 70/15/15 train/val/test. |
| **Task & Meta-Learning** | `src/task_detector.py`, `src/meta_extractor.py`, `src/surrogate_selector.py`, `src/model_selector.py` | Infers `TaskInfo`, extracts PyMFE + structural meta-features, runs 2-stage LCBench surrogate recommendation, constructs `TabularANN` / `TabularResNet` / candidate configs. |
| **Training & AutoML** | `src/trainer.py`, `src/flaml_trainer.py` | Runs per-config Optuna optimization with optional LLM warm-start and adaptive retry, retrains winning configs, runs FLAML holdout baseline, and evaluates on the test split. |
| **Explainability & Insights** | `src/explainer.py`, `src/llm_generator.py` | Computes model-agnostic SHAP (`KernelExplainer`) and LIME (`LimeTabularExplainer`) explanations, generates LLM/fallback natural-language reports, PDF exports, and interactive Q&A. |
| **Utilities** | `src/utils.py` | Configures logging, loads YAML configs, renders `training_curves.png`, `confusion_matrix.png`, and basic matplotlib PDF reports. |
| **Offline & Research Scripts** | `scripts/*.py`, `generate_plots.py`, `get_metrics.py` | Builds/tests the LCBench surrogate, runs 72-dataset OpenML CC18 benchmarks, performs Friedman/Wilcoxon significance tests, and executes 3-dataset XAI analysis. |

---

## 3. Dataset-to-Recommendation Workflow

```mermaid
flowchart LR
    File["Uploaded File\n(.csv / .zip / .txt / .jsonl)"] --> Load["load_data()"]
    Load --> Validate["validate_data()\nshape, dtypes, missing_values"]
    Validate --> Preview["UI Preview & Target Column Selection"]
    Preview --> Task["get_task_info()\nTaskInfo(data_type, task_type, num_classes, num_features)"]
    Task -->|tabular + target| Meta["extract_meta_features()\nPyMFE + raw structural meta-features"]
    Task -->|image or text| RecNonTab["recommend_model()\nResNet50 / EfficientNetB0 / YOLOv8 / RoBERTa / DistilBERT / BERT"]
    Meta --> RecTab["recommend_model() + generate_configs()\nLCBench Surrogate -> 5 Candidate Configs"]
```

---

## 4. Task Detection Flow (`src/task_detector.py`)

```mermaid
flowchart TD
    In["Input Data + Optional Target Column"] --> DT{"detect_data_type()"}
    DT -->|"pd.DataFrame or .csv"| Tab["data_type = 'tabular'"]
    DT -->|"dict with 'images' or image/.zip"| Img["data_type = 'image'"]
    DT -->|"list[str] or .txt/.jsonl"| Txt["data_type = 'text'"]

    Img --> BB{"bounding_boxes != None?"}
    BB -->|Yes| OD["task_type = 'object_detection'"]
    BB -->|No| IC["task_type = 'image_classification'"]

    Txt --> Sent{"Sample contains sentiment keywords?"}
    Sent -->|Yes| SA["task_type = 'sentiment_analysis'"]
    Sent -->|No| TC["task_type = 'text_classification'"]

    Tab --> HasTarget{"target in df.columns?"}
    HasTarget -->|No| BC_def["task_type = 'binary_classification'"]
    HasTarget -->|Yes| IsNum{"pd.api.types.is_numeric_dtype(y)?"}
    IsNum -->|No| StrUniq{"nunique > 2?"}
    StrUniq -->|Yes| MC1["multiclass_classification"]
    StrUniq -->|No| BC1["binary_classification"]
    IsNum -->|Yes| NumUniq{"nunique <= 2?"}
    NumUniq -->|Yes| BC2["binary_classification"]
    NumUniq -->|No| Thresh{"nunique <= max(20, int(0.05 * len(y)))?"}
    Thresh -->|Yes| MC2["multiclass_classification"]
    Thresh -->|No| Reg["regression"]
```

---

## 5. Meta-Feature Extraction Flow (`src/meta_extractor.py`)

```mermaid
flowchart TD
    DF["DataFrame + target"] --> DropNaY["Filter rows where target is not NaN"]
    DropNaY --> Miss["Compute raw missing_ratio = X.isna().sum().sum() / X.size"]
    Miss --> Enc["Factorize non-numeric X columns;\nimpute numeric NaNs with column median"]
    Enc --> TargetEnc["Encode target & compute imbalance_ratio, class_balance"]
    TargetEnc --> MFE["PyMFE MFE(groups=['statistical', 'info-theory'])\nmean, sd, skewness, kurtosis, entropy, eigenvalues, etc."]
    MFE --> Scale["MinMaxScaler across extracted PyMFE vector"]
    Scale --> Merge["Merge scaled PyMFE features with raw structural features:\nnum_features, num_samples, num_classes, imbalance_ratio, missing_ratio, class_balance"]
```

---

## 6. Model Recommendation & Surrogate Flow (`src/model_selector.py`, `src/surrogate_selector.py`)

### 6.1 Surrogate Training & Inference Flow

```mermaid
flowchart TD
    subgraph Offline["Offline Build (scripts/train_surrogate.py)"]
        Source{"Mode?"} -->|Online| DL["Download LCBench data_2k.zip (~200 MB)\nRead 35 datasets x 2,000 configs"]
        Source -->|"--offline / Fallback"| Emb["EMBEDDED_LCBENCH table\n(34 datasets, Zimmer et al. 2021)"]
        DL --> Store["Build lcbench_meta.pkl (best config per dataset)"]
        Emb --> Store
        DL --> RFTrain["Fit RandomForestRegressor\n(10 inputs -> val_accuracy)"]
        Emb --> RFTrain
        RFTrain --> SaveSurr["Save lcbench_surrogate.pkl"]
    end

    subgraph Runtime["Runtime Inference (src/surrogate_selector.py)"]
        Q["Query Meta-Vector\n[num_samples, num_features, num_classes, imbalance_ratio, missing_ratio]"] --> CheckPKL{"pkl files exist?"}
        CheckPKL -->|No| Formula["_formula_fallback()\nHeaton width + log2 depth"]
        CheckPKL -->|Yes| KNN["Stage 1: knn_candidates(k=3)\nCosine similarity over lcbench_meta.pkl"]
        KNN --> Score["Stage 2: score_configs()\nPredict val_accuracy via lcbench_surrogate.pkl"]
        Score --> BestCfg["Top-scored config -> hidden_dims, lr, dropout, batch_size"]
    end
```

### 6.2 Candidate Configuration Generation

`recommend_model()` produces two tabular recommendations (`TabularANNClassifier`/`TabularANNRegressor` and `TabularResNetClassifier`/`TabularResNetRegressor`), while `generate_configs()` derives 5 candidate configs alternating `"ANN"` and `"ResNet"` architectures and `"Adam"` / `"SGD"` optimizers around the surrogate's `base_lr`, `base_bs`, `base_dropout`, and `hidden_dims`.

---

## 7. AutoML & Training Workflow (`src/trainer.py`, `src/flaml_trainer.py`)

```mermaid
flowchart TD
    Start["train_models(configs, train_data, val_data)"] --> Loop["For each selected config (1..N)"]
    Loop --> Study["Create Optuna study (direction='minimize')"]
    Study --> Enq{"LLM warm-start available\nfrom prior config?"}
    Enq -->|Yes| Enqueue["study.enqueue_trial(clamped LLM params)"]
    Enq -->|No| Optimize
    Enqueue --> Optimize["study.optimize(objective, n_trials=num_optuna_trials)\nSearch: lr, batch_size, optimizer, dropout, hidden_profile"]
    Optimize --> Retrain["_train_final_pass()\nFull budget up to max_epochs with early stopping"]
    Retrain --> Adapt{"Classification & val_metric < previous_val_metric?"}
    Adapt -->|Yes| Deepen["Deepen hidden_dims (+1 layer), extend epochs 1.5x, retrain once"]
    Adapt -->|No| Save
    Deepen --> Save["Save .pth weights, .json metadata, .joblib preprocessors"]
    Save --> NextLLM["Call suggest_config_with_llm() for next config's Trial 0"]
    NextLLM --> Loop

    Start --> FLAML["train_flaml_baseline()\nFLAML holdout AutoML on train/val (time_budget=60s)"]
    Loop --> Select["select_best_model() -> evaluate_model(test_data)"]
```

---

## 8. Explainability & Narrative Workflow (`src/explainer.py`, `src/llm_generator.py`)

```mermaid
flowchart LR
    Best["Best Trained PyTorch Model\n+ X_train, X_test, feature_names"] --> SHAP["generate_shap_explanation()\nshap.KernelExplainer (<=200 bg, <=100 test, nsamples=100)"]
    Best --> LIME["generate_lime_explanation()\nLimeTabularExplainer on single instance"]
    SHAP --> Plots["shap_summary.png + shap_waterfall.png + top_features"]
    LIME --> HTML["lime_explanation.html + feature weights"]
    Plots --> LLM["generate_explanation() / ask_llm_question()"]
    HTML --> LLM
    LLM --> Provider{"API key configured\n(Groq / Gemini / Claude)?"}
    Provider -->|Yes| API["Cloud LLM API Report + Interactive Chat"]
    Provider -->|No / Error| Fallback["Deterministic Markdown Fallback Report"]
```

---

## 9. Benchmarking & Statistical Evaluation Workflow (`scripts/`)

```mermaid
flowchart LR
    OpenML["OpenML-CC18 Suite (ID 99)\n72 Classification Datasets"] --> Prep["60/20/20 Split\nOne-hot + Mean Impute + StandardScaler"]
    Prep --> M1["Random Forest\nUntuned Baseline"]
    Prep --> M2["FLAML AutoML\n60s Budget"]
    Prep --> M3["Optuna DL (SimpleMLP)\n60s Budget"]
    M1 --> CSV["benchmark_paper_results.csv"]
    M2 --> CSV
    M3 --> CSV
    CSV --> Stats["scripts/statistical_tests.py\nFriedman Chi-Square + Pairwise Wilcoxon"]
    CSV --> Plots["generate_plots.py -> plots/*.png"]
    CSV --> JSON["get_metrics.py -> metrics.json"]
```

---

## 10. Visual Evidence from Live Execution

![Application Overview](../screenshots/application/application-overview.png)
*Main Streamlit application entry point (`app.py`) showing the 7-step AutoDL pipeline.*

![Comparative Evaluation](../screenshots/evaluation/flaml-comparison.png)
*Step 5 evaluation dashboard comparing the Optuna-tuned PyTorch model against the FLAML AutoML baseline (`lgbm`) alongside test metrics.*
