# Technical Reference — AutoDL Intelligent Model Recommender

This reference documents every module, class, function signature, schema, configuration parameter, and known technical limitation in `AutoDL Model Recommender/`. All names and behaviors are verified directly against the source code.

---

## 1. Module Inventory

| Module | Path | Primary Responsibility |
|---|---|---|
| Streamlit App | `app.py` | UI state machine, config resolution, pipeline orchestration |
| Data Handler | `src/data_handler.py` | Loading, validation, preprocessing, 70/15/15 splitting |
| Task Detector | `src/task_detector.py` | `TaskInfo` dataclass, data type & task inference |
| Meta-Feature Extractor | `src/meta_extractor.py` | PyMFE statistical/info-theory + structural meta-features |
| Surrogate Selector | `src/surrogate_selector.py` | LCBench k-NN warm-start + RF surrogate scoring + fallback |
| Model Selector | `src/model_selector.py` | `TabularANN`, `TabularResNet`, `LSTMTimeSeries`, config generation |
| Trainer | `src/trainer.py` | Optuna tuning, early stopping, adaptive retry, test evaluation |
| FLAML Trainer | `src/flaml_trainer.py` | Tabular AutoML holdout baseline via FLAML |
| Explainer | `src/explainer.py` | SHAP `KernelExplainer` + `LimeTabularExplainer` |
| LLM Generator | `src/llm_generator.py` | Groq / Gemini / Claude reports, chat Q&A, config suggestion |
| Utilities | `src/utils.py` | Logging, YAML config, training/CM plots, PDF export |

---

## 2. `src/data_handler.py`

### Functions
- **`load_data(file_path: str | Path) -> tuple[Any, str]`**
  - `.csv` → `(pd.DataFrame, "tabular")`
  - `.zip` → extracts to `<stem>_unzipped/` and calls `_load_image_folder()` → `(dict, "image")`
  - directory or image file (`.jpg`, `.jpeg`, `.png`, `.bmp`, `.gif`) → `_load_image_folder()` → `(dict, "image")`
  - `.txt` → non-empty stripped lines → `(list[str], "text")`
  - `.jsonl` → parses non-empty lines and reads `"text"` key → `(list[str], "text")`
  - Raises `FileNotFoundError` if path does not exist, `ValueError` for unsupported formats.
- **`validate_data(data: Any) -> Dict[str, Any]`**
  - Returns `{"shape", "dtypes", "missing_values", "describe"}` for `pd.DataFrame`; `{"num_images", "num_classes", "sample_paths"}` for image dicts; `{"num_records", "avg_text_length", "sample_texts"}` for text lists.
- **`preprocess_data(data, data_type, target=None, *, tabular_encoding="label", remove_outliers=True, outlier_iqr_k=1.5, assume_preprocessed=False) -> Dict[str, Any]`**
  - **Tabular**:
    - Drops rows with missing `target`; requires at least one feature column (`shape[1] >= 2`).
    - When `assume_preprocessed=True` (`_prepare_preprocessed_tabular`): validates no missing values in `X` or `y`, requires all features to be numeric (`float32`), and `LabelEncoder`-encodes `y` when `y.dtype == "object"` or `nunique <= max(20, int(0.05 * len(y)))`.
    - When `assume_preprocessed=False`: optionally filters rows outside `[Q1 - k*IQR, Q3 + k*IQR]` (`remove_outliers=True`, preserving NaNs during mask check); then applies either `ColumnTransformer` (`SimpleImputer("median")` + `StandardScaler()` for numeric, `SimpleImputer("most_frequent")` + `OneHotEncoder(handle_unknown="ignore")` for categorical) when `tabular_encoding="onehot"`, or median/mode imputation + `LabelEncoder` + `StandardScaler()` when `"label"`.
    - Returns `{"X", "y", "preprocessor", "target_encoder", "feature_names", "cleaned_features_df", "cleaned_data_df", "processing_mode"}`.
  - **Image**: resizes images via OpenCV to `224x224`, scales to `[0, 1]` `float32`, label-encodes folder-derived labels.
  - **Text**: tokenizes via `AutoTokenizer.from_pretrained("distilbert-base-uncased")` (`max_length=128`, `padding="max_length"`, `truncation=True`). Note: labels are initialized to zeros (`np.zeros(len(texts), dtype=np.int64)`).
- **`split_data(processed_data, stratify=True, random_state=42) -> Tuple[Dict, Dict, Dict]`**
  - Requires `len(y) >= 4` (raises `ValueError` otherwise).
  - Splits **70% train / 15% validation / 15% test** (`test_size=0.30` then `0.50` of temp).
  - Automatically disables stratification if `y` is non-integer (e.g., regression floats) or any class has `< 2` samples.

---

## 3. `src/task_detector.py`

### Dataclass
```python
@dataclass
class TaskInfo:
    data_type: str        # "tabular" | "image" | "text"
    task_type: str        # "binary_classification" | "multiclass_classification" | "regression"
                          # | "image_classification" | "object_detection"
                          # | "text_classification" | "sentiment_analysis"
    num_classes: int
    num_features: int
    target_column: Optional[str] = None
```

### Detection Rules
- **Image**: `object_detection` if `bounding_boxes is not None`, else `image_classification` (`num_features = 224 * 224 * 3`).
- **Text**: `sentiment_analysis` if the first sample contains any of `{"happy", "sad", "good", "bad", "love", "hate"}`, else `text_classification` (`num_features` = average word count).
- **Tabular**:
  - If `target` is missing or not in columns → defaults to `binary_classification`.
  - If `y` is numeric:
    - `nunique <= 2` → `binary_classification`
    - `nunique <= max(20, int(0.05 * len(y)))` → `multiclass_classification`
    - otherwise → `regression` (`num_classes = 1`)
  - If `y` is non-numeric: `multiclass_classification` if `nunique > 2` else `binary_classification`.

**Limitation**: A numeric regression target with fewer than `max(20, 5% of rows)` unique values (e.g., integer rating 1–5) is classified as `multiclass_classification`.

---

## 4. `src/meta_extractor.py`

- **`extract_meta_features(df: pd.DataFrame, target: str) -> Dict[str, float]`**
  1. Drops rows with missing `target`.
  2. Computes raw `missing_ratio` across `X` before imputation.
  3. Factorizes non-numeric feature columns and imputes numeric NaNs with column median (`0.0` if all-NaN) on a working copy so PyMFE extractors do not fail on missing values.
  4. Extracts `MFE(groups=["statistical", "info-theory"])`, reduces vector-valued meta-features via finite mean, and normalizes the PyMFE subset via `MinMaxScaler`.
  5. Preserves raw-scale structural keys (`num_features`, `num_samples`, `num_classes`, `imbalance_ratio`, `missing_ratio`, `class_balance`) so `surrogate_selector.py` receives unscaled quantities matching `lcbench_meta.pkl`.

---

## 5. `src/surrogate_selector.py` & `src/model_selector.py`

### Surrogate Schema (`data/lcbench_meta.pkl`, `data/lcbench_surrogate.pkl`)
- `_META_FEATURE_KEYS`: `["num_samples", "num_features", "num_classes", "imbalance_ratio", "missing_ratio"]`
- `_CONFIG_KEYS`: `["num_layers", "max_units", "learning_rate", "dropout", "batch_size"]`
- `lcbench_meta.pkl`: dict of 34 LCBench datasets (`EMBEDDED_LCBENCH` in `scripts/train_surrogate.py`), each storing `meta_features`, `best_config`, and `best_val_accuracy`.
- `lcbench_surrogate.pkl`: `sklearn.ensemble.RandomForestRegressor` (`n_estimators=300`, `n_features_in_=10` from 5 meta-features + 5 config parameters), persisted with `scikit-learn 1.8.0` (emits `InconsistentVersionWarning` on `1.9.1`, loads and predicts normally).
- **Two-Stage Inference (`recommend_ann_config`)**:
  1. `knn_candidates(meta_features, k=3)`: cosine similarity over `_META_FEATURE_KEYS`.
  2. `score_configs(candidates, meta_features)`: predicts `val_accuracy` with the RF surrogate and selects the highest-scoring config.
  3. Converts `(num_layers, max_units)` via halving (`max(8, units // 2**i)`).
  4. `_formula_fallback(meta_features)` activates automatically if `.pkl` files are missing (`first_dim = min(512, max(16, int(sqrt(n_feat * n_cls)) * 4))`, `n_layers = clamp(int(log2(n_samp / n_feat)), 1, 4)`).

### Neural Architectures (`src/model_selector.py`)
- **`TabularANN(input_dim, output_dim, hidden_dims, dropout=0.3, regression=False)`**: Sequential `Linear -> ReLU -> Dropout` blocks followed by linear output layer.
- **`TabularResNet(input_dim, output_dim, hidden_dims, dropout=0.3, regression=False)`**: Input projection (`Linear -> ReLU`), `max(2, len(hidden_dims))` `TabularResNetBlock` modules (`Linear -> BatchNorm1d -> ReLU -> Dropout -> Linear -> BatchNorm1d` with residual skip), and linear output layer. Guarded with `if x.size(0) > 1` to avoid `BatchNorm1d` failures on single-sample inference (e.g., LIME/SHAP).
- **`LSTMTimeSeries`**: Custom PyTorch LSTM/BiLSTM class (`input_dim=128`, `hidden_dim=128`, `num_layers=1`, `output_dim=2`). Not wired into `app.py` training in this release.
- **`generate_configs(task_info, meta_features=None)`**: For tabular tasks, produces 5 configs alternating `architecture` (`"ANN"`, `"ResNet"`) and `optimizer` (`"Adam"`, `"SGD"`), perturbing `learning_rate` (`[1, 0.1, 10, 0.3, 3] * base_lr`), `batch_size`, and `dropout` around the surrogate recommendation.

---

## 6. `src/trainer.py` & `src/flaml_trainer.py`

### `TrainedModelResult` Dataclass
```python
@dataclass
class TrainedModelResult:
    config: Dict[str, Any]
    model_path: str
    history: TrainingHistory
    val_metric: float
    val_loss: float
    model_name: str
```

### Optuna Search & Training (`train_models`)
- **Per-Config Path (used by `app.py`)**: For each selected config:
  - Runs an Optuna study (`direction="minimize"`, default `5` trials from `config.example.yaml`) optimizing:
    - `learning_rate` ∈ `{1e-2, 1e-3, 1e-4}`
    - `batch_size` ∈ `{32, 64, 128}`
    - `optimizer` ∈ `{"Adam", "SGD"}` (SGD uses `momentum=0.9`)
    - `dropout` ∈ `[0.1, 0.5]`
    - `hidden_profile` ∈ deduplicated `{"small", "base", "large", "shallow", "deep"}` around `base_config["hidden_dims"]`
  - Objective value: `best_val` (MSE) for regression; `1.0 - best_val_accuracy` for classification.
  - Retrains the winning trial config via `_train_final_pass()` up to `max_epochs` with `early_stopping_patience`.
  - **Adaptive Retry**: On classification, if `best_metric < previous_val_metric`, deepens `hidden_dims` by 1 layer (`_deepen_hidden_dims`) and increases epochs up to `min(max_epochs, max(base + 2, int(base * 1.5)))`; keeps the retry model only if it improves validation accuracy.
  - **LLM Cross-Config Warm-Start**: After config `i`, calls `suggest_config_with_llm()` and enqueues the clamped suggestion as Trial 0 of config `i + 1`.
  - Saves `best_model_cfg{i}_{ts}.pth`, `best_model_cfg{i}_{ts}.json`, and `preprocessor_cfg{i}_{ts}.joblib` / `target_encoder_cfg{i}_{ts}.joblib`.
- **Single-Study TPE Path (`_train_tabular_tpe`)**: Available when `warm_start_config` is passed explicitly and `len(configs) <= 1`; uses `TPESampler(seed=42, n_startup_trials=1)` + `MedianPruner`.
- **Best Selection (`select_best_model`)**: Filters to persisted checkpoints if present; minimizes `val_loss` for regression and maximizes `val_metric` for classification.
- **Test Evaluation (`evaluate_model`)**: Returns `{"mse", "rmse", "predictions", "actual", "confusion_matrix"}` for regression; `{"accuracy", "precision", "recall", "f1", "confusion_matrix", "labels", "predictions", "actual"}` (weighted averages) for classification.

### FLAML Baseline (`train_flaml_baseline`)
- Uses `flaml.AutoML` with `eval_method="holdout"` (`X_val`, `y_val`), `metric="accuracy"` (classification) or `"rmse"` (regression), default `time_budget=60` seconds.
- Saves `flaml_baseline.joblib` and `flaml.log` inside `models_dir`.

---

## 7. `src/explainer.py` & `src/llm_generator.py`

### Explainability (`src/explainer.py`)
- `_predict_proba(model, x_np)`: Runs `model.eval()` forward pass and applies `torch.softmax(logits, dim=1)`.
- `generate_shap_explanation()`: Uses `shap.KernelExplainer` on up to `200` training background samples and `100` test samples (`nsamples=100`); generates `shap_summary.png` (bar plot) and `shap_waterfall.png` (for test sample `0`), returning top 5 features by mean `|SHAP|`.
- `generate_lime_explanation()`: Uses `lime.lime_tabular.LimeTabularExplainer(..., mode="classification", discretize_continuous=True)` for `instance_idx=0` (`num_features=min(10, d)`), saving `lime_explanation.html`.

### LLM Integration (`src/llm_generator.py`)
- Supported providers (`llm_provider`):
  - `"groq"`: `groq.Groq` with model `llama-3.3-70b-versatile`, `temperature=0.2`
  - `"gemini"`: `google.genai.Client` (or legacy `google.generativeai`) with model `gemini-1.5-flash`
  - `"claude"`: `anthropic.Anthropic` with model `claude-3-5-sonnet-latest`, `temperature=0.2`
- **External Payload**: Only aggregated summary metadata (model type, task type, train/test accuracy/RMSE, top 5 SHAP feature names, top 5 LIME feature weights/conditions, and hyperparameter config / top 10 meta-features) are formatted into prompts — raw dataset rows are never transmitted.
- **Deterministic Offline Fallbacks**:
  - `generate_explanation()` → `_fallback_report()` Markdown summary.
  - `ask_llm_question()` → structured context summary string noting unavailable API key.
  - `suggest_config_with_llm()` → shallow copy of the highest-`val_metric` observed config with `"reason"`.

---

## 8. Configuration Reference (`config.example.yaml`)

```yaml
api:
  claude_api_key: "YOUR_CLAUDE_API_KEY"
  gemini_api_key: "YOUR_GEMINI_API_KEY"
  groq_api_key: "YOUR_GROQ_API_KEY"
  use_llm: "groq"                  # groq | gemini | claude

training:
  max_epochs: 10
  early_stopping_patience: 3
  num_optuna_trials: 5
  # flaml_time_budget: 60          # optional; defaults to 60 in app.py

preprocessing:
  tabular:
    assume_preprocessed: true      # set false for raw CSVs with strings/NaNs
    encoding_strategy: "label"     # label | onehot
    remove_outliers: true
    outlier_iqr_k: 1.5

paths:
  upload_dir: "data/uploads"
  models_dir: "data/models"
  plots_dir: "data/models/plots"
```

---

## 9. Known Technical Limitations

1. **Image & Text Training**: `app.py` Step 4 restricts live PyTorch training to `data_type == "tabular"`. Image and text workflows stop at validation, task detection, and architecture recommendation.
2. **Regression XAI**: `app.py` Step 6 and `src/explainer.py` (`_predict_proba` with `softmax` and `LimeTabularExplainer(mode="classification")`) target tabular classification; regression XAI is disabled in the UI.
3. **Committed Surrogate Scope**: `data/lcbench_surrogate.pkl` is trained on the 34-dataset `EMBEDDED_LCBENCH` summary table (34 × 10 matrix, `scikit-learn 1.8.0`) rather than the ~200 MB full 35 × 2,000 LCBench JSON unless `scripts/train_surrogate.py` is re-run online.
4. **Optuna Search Overrides Base LR/BS**: In the per-config `train_models()` loop, each trial samples `learning_rate` from `{1e-2, 1e-3, 1e-4}` and `batch_size` from `{32, 64, 128}`; the surrogate's `hidden_dims` and `architecture` are carried forward via `hidden_profiles`, while `learning_rate` and `batch_size` from `generate_configs()` are re-searched by Optuna.
5. **PyTorch Determinism**: `DataLoader(..., shuffle=True)` and model weight initialization in `src/trainer.py` do not fix a global `torch.manual_seed`, so repeated runs can vary slightly in exact test accuracy.
