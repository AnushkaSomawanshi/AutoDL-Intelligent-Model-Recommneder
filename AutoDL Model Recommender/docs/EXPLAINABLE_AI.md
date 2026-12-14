# Explainable AI (XAI) — AutoDL Intelligent Model Recommender

This document explains the Explainable AI architecture in `src/explainer.py`, the 3-dataset XAI benchmark (`scripts/xai_analysis.py`, `xai_results_3ds/`), and how global and local explanations are generated, visualized, and interpreted.

---

## 1. Scope: Downstream Model Explainability vs. Recommender Explainability

It is important to distinguish the two explanation layers in this project:
1. **Downstream Trained Model Explainability (`src/explainer.py`, Step 6 in `app.py`)**: Uses **SHAP** and **LIME** to explain how the **trained PyTorch neural network** (`TabularANN` or `TabularResNet`) maps input dataset features to class predictions.
2. **Recommender Rationale (`src/model_selector.py`, `src/surrogate_selector.py`)**: Explains *which* architecture (`TabularANN` vs `TabularResNet`) and hyperparameters were selected via source tags (`[lcbench_surrogate]` or `[formula_fallback]`) and extracted PyMFE/structural meta-features rather than SHAP/LIME.

---

## 2. XAI Methodology (`src/explainer.py`)

Both SHAP and LIME wrap the PyTorch model via `_predict_proba(model, x_np)`, which runs `model.eval()` inside `torch.no_grad()` and applies `torch.softmax(logits, dim=1)`.

### 2.1 Global & Local Explanations via SHAP (`generate_shap_explanation`)
- **Algorithm**: `shap.KernelExplainer` (model-agnostic Shapley value approximation).
- **Sampling Budget**:
  - Background reference set: up to `200` training samples (`X_train[:200]`).
  - Evaluation set: up to `100` test samples (`X_test[:100]`), `nsamples=100` perturbations per sample.
- **Outputs**:
  1. **SHAP Summary Bar Plot (`shap_summary.png`)**: Ranks features globally by mean absolute SHAP value across test samples and classes, revealing which domain attributes exert the strongest influence on model output magnitude.
  2. **Top-5 Important Features (`top_features`)**: Sorted descending by mean `|SHAP|` across samples (and classes for multi-class/multi-output 3D arrays).
  3. **SHAP Waterfall Plot (`shap_waterfall.png`)**: Explains a single test instance (`X_test_sample[0]`) starting from the expected baseline value `E[f(X)]` and showing additive positive (red) and negative (blue) feature contributions leading to the final prediction `f(x)`.

### 2.2 Local Instance Explanations via LIME (`generate_lime_explanation`)
- **Algorithm**: `lime.lime_tabular.LimeTabularExplainer(..., mode="classification", discretize_continuous=True)`.
- **Behavior**: Perturbs samples around `X_test[instance_idx]` (default `instance_idx=0`) and fits a sparse local linear surrogate over `min(10, num_features)` discretized feature conditions.
- **Outputs**:
  - Interactive HTML report (`lime_explanation.html`) displaying class probabilities, positive/negative rule thresholds, and raw feature values.
  - `(condition, weight)` tuples stored in `summary` and forwarded to `src/llm_generator.py`.

---

## 3. Live Application XAI Outputs (`breast_cancer` Validation Run)

Running Step 6 in `app.py` on the `breast_cancer` dataset (569 rows × 30 features) produced the following verified artifacts:

![SHAP Summary Plot](../screenshots/explainable-ai/shap-summary.png)
*Global SHAP summary bar chart (`shap_summary.png`) identifying `worst area`, `mean area`, `area error`, `mean perimeter`, and `worst perimeter` as the dominant predictors.*

![SHAP Waterfall Plot](../screenshots/explainable-ai/shap-waterfall.png)
*Local SHAP waterfall plot (`shap_waterfall.png`) tracing feature-by-feature contributions from `E[f(X)]` to `f(x) = 0.038` for test instance `0`.*

![LIME Local Explanation](../screenshots/explainable-ai/lime-explanation.png)
*Interactive LIME explanation (`lime_explanation.html` rendered in Chrome) showing predicted probabilities (`0.47` vs `0.53`) and discretized feature threshold weights.*

---

## 4. Multi-Dataset XAI Benchmark (`scripts/xai_analysis.py`, `xai_results_3ds/`)

Previously executed across three OpenML datasets (`15`-epoch `SimpleMLP` with `hidden_dim=64`, `num_layers=2`, `dropout=0.2`, `lr=0.005`), preserved in `xai_results_3ds/`:

| OpenML ID | Dataset | Test Accuracy | Top 5 SHAP Features | Preserved Artifacts |
|---|---|---|---|---|
| `3` | `kr-vs-kp` | `99.38%` (`0.99375`) | `wknck_f`, `rimmx_f`, `bxqsq_f`, `wkpos_f`, `bkxbq_f` | `krvskp_shap_summary.png`, `krvskp_shap_waterfall.png`, `lime_explanation.html` |
| `11` | `balance-scale` | `96.00%` (`0.9600`) | `left-distance`, `left-weight`, `right-distance`, `right-weight` | `balance_scale_shap_summary.png`, `balance_scale_shap_waterfall.png`, `lime_explanation.html` |
| `15` | `breast-w` | `97.14%` (`0.9714`) | `Bare_Nuclei`, `Clump_Thickness`, `Normal_Nucleoli`, `Bland_Chromatin`, `Cell_Shape_Uniformity` | `breastw_shap_summary.png`, `breastw_shap_waterfall.png`, `lime_explanation.html` |

![kr-vs-kp SHAP Summary](../screenshots/experiments/xai-krvskp-shap-summary.png)
*Committed SHAP summary for OpenML dataset 3 (`kr-vs-kp`, `99.38%` test accuracy).*

![balance-scale SHAP Waterfall](../screenshots/experiments/xai-balance-scale-shap-waterfall.png)
*Committed SHAP waterfall for OpenML dataset 11 (`balance-scale`, `96.00%` test accuracy), showing physical balance features driving the decision.*

![breast-w SHAP Summary](../screenshots/experiments/xai-breastw-shap-summary.png)
*Committed SHAP summary for OpenML dataset 15 (`breast-w`, `97.14%` test accuracy), highlighting clinically established cytology predictors (`Bare_Nuclei`, `Clump_Thickness`).*

![breast-w LIME Explanation](../screenshots/experiments/xai-breastw-lime.png)
*Committed LIME local explanation HTML for `breast-w` rendered in browser.*

---

## 5. Compatibility, Configuration & Limitations

- **Supported Tasks**: Tabular **binary and multiclass classification** (`app.py` Step 6 explicitly warns and skips XAI for non-tabular or regression tasks).
- **Why `TabularResNet` Works with Single-Sample Perturbations**: `TabularResNetBlock` guards `BatchNorm1d` with `if x.size(0) > 1:` so single-instance SHAP/LIME probes do not trigger BatchNorm errors.
- **Computational Cost**: `shap.KernelExplainer` scales with background size (`<=200`), test sample count (`<=100`), `nsamples=100`, and feature dimensionality. High-dimensional datasets (`>500` features) take noticeably longer on CPU.
- **LIME Variance**: LIME fits a local stochastic perturbation proxy around one instance (`instance_idx=0` in the UI); feature intervals reflect standardized values when `assume_preprocessed=false`.
- **LLM Narrative Coupling**: `src/llm_generator.py` reads `xai_results["shap"]["top_features"]` and `xai_results["lime"]["summary"]` to populate natural-language insights (with deterministic fallback when no API key is configured). Note: in the historical `xai_aggregate_report.json`, the LLM fallback showed `Test Accuracy/Fitness: N/A` because `scripts/xai_analysis.py` originally passed `"test_accuracy"` instead of `"accuracy"` (fixed in `scripts/xai_analysis.py`).

---

## 6. Reproduction Commands

```powershell
# Run XAI unit/integration check via pytest
cd "AutoDL Model Recommender"
.\.venv\Scripts\python.exe -m pytest tests\test_pipeline.py -k "xai" -v

# Re-run the 3-dataset OpenML XAI analysis (requires openml + internet)
.\.venv\Scripts\python.exe scripts\xai_analysis.py
```
