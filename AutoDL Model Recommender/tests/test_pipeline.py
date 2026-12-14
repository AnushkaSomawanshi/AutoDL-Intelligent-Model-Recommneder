from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.datasets import load_breast_cancer, load_iris, make_regression

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.train_surrogate import build_from_embedded
from src.data_handler import load_data, preprocess_data, split_data, validate_data
from src.explainer import generate_xai_results
from src.flaml_trainer import train_flaml_baseline
from src.llm_generator import ask_llm_question, generate_explanation, suggest_config_with_llm
from src.meta_extractor import extract_meta_features
from src.model_selector import build_tabular_model, generate_configs, recommend_model
from src.surrogate_selector import _formula_fallback, knn_candidates, recommend_ann_config, score_configs
from src.task_detector import get_task_info
from src.trainer import evaluate_model, select_best_model, train_models


def test_data_validation_and_preprocessing_variants(tmp_path: Path) -> None:
    df = pd.DataFrame(
        {
            "num": [1.0, 2.0, np.nan, 4.0, 5.0, 6.0, 7.0, 8.0],
            "cat": ["a", "b", "a", np.nan, "b", "a", "b", "a"],
            "target": [0, 1, 0, 1, 0, 1, 0, 1],
        }
    )
    csv_path = tmp_path / "sample.csv"
    df.to_csv(csv_path, index=False)

    loaded, dtype = load_data(csv_path)
    assert dtype == "tabular"
    summary = validate_data(loaded)
    assert summary["shape"] == (8, 3)

    proc_label = preprocess_data(loaded, "tabular", "target", tabular_encoding="label", remove_outliers=False)
    assert proc_label["X"].shape == (8, 2)

    proc_onehot = preprocess_data(loaded, "tabular", "target", tabular_encoding="onehot", remove_outliers=False)
    assert proc_onehot["X"].shape == (8, 3)

    tr, va, te = split_data(proc_label, stratify=True)
    assert len(tr["y"]) + len(va["y"]) + len(te["y"]) == 8


def test_invalid_inputs_raise_cleanly(tmp_path: Path) -> None:
    bad_file = tmp_path / "invalid.xlsx"
    bad_file.write_text("x", encoding="utf-8")
    with pytest.raises(ValueError):
        load_data(bad_file)

    small_df = pd.DataFrame({"a": [1.0, 2.0, 3.0], "target": [0, 1, 0]})
    proc = preprocess_data(small_df, "tabular", "target", remove_outliers=False)
    with pytest.raises(ValueError):
        split_data(proc)


def test_task_detection_and_meta_features() -> None:
    iris = load_iris(as_frame=True).frame
    ti = get_task_info(iris, "target")
    assert ti.data_type == "tabular"
    assert ti.task_type == "multiclass_classification"
    assert ti.num_classes == 3
    assert ti.num_features == 4

    mf = extract_meta_features(iris, "target")
    assert mf["num_samples"] == 150.0
    assert mf["num_features"] == 4.0
    assert mf["num_classes"] == 3.0
    assert mf["missing_ratio"] == 0.0

    ti_img = get_task_info({"images": [np.zeros((16, 16, 3), dtype=np.uint8)], "labels": ["a", "b"], "bounding_boxes": None})
    assert ti_img.data_type == "image"
    assert ti_img.task_type == "image_classification"

    ti_txt = get_task_info(["I love this model", "This is good"])
    assert ti_txt.data_type == "text"
    assert ti_txt.task_type == "sentiment_analysis"


def test_surrogate_and_model_recommendation() -> None:
    meta = {"num_samples": 5000.0, "num_features": 20.0, "num_classes": 3.0, "imbalance_ratio": 2.0, "missing_ratio": 0.0}
    cands = knn_candidates(meta, k=3)
    assert len(cands) == 3
    scored = score_configs(cands, meta)
    assert len(scored) == 3
    assert scored[0][0] >= scored[1][0] >= scored[2][0]

    ann_cfg = recommend_ann_config(meta)
    assert len(ann_cfg["hidden_dims"]) >= 1
    assert _formula_fallback(meta)["source"] == "formula_fallback"

    meta_store, rf = build_from_embedded()
    assert len(meta_store) == 34
    assert rf.n_features_in_ == 10

    ti = get_task_info(load_iris(as_frame=True).frame, "target")
    recs = recommend_model(ti, meta)
    assert len(recs) == 2
    assert len(generate_configs(ti, meta)) == 5


def test_training_evaluation_xai_flaml_and_llm_fallback(tmp_path: Path) -> None:
    df = load_breast_cancer(as_frame=True).frame
    ti = get_task_info(df, "target")
    mf = extract_meta_features(df, "target")
    proc = preprocess_data(df, "tabular", "target", remove_outliers=False)
    tr, va, te = split_data(proc, stratify=True)
    cfgs = generate_configs(ti, mf)[:2]

    trained = train_models(
        ti,
        cfgs,
        tr,
        va,
        tmp_path / "models",
        num_optuna_trials=1,
        early_stopping_patience=2,
        max_epochs=4,
    )
    assert len(trained) == 2
    best = select_best_model(trained, ti)
    model = build_tabular_model(ti, best.config)
    model.load_state_dict(torch.load(best.model_path, map_location="cpu", weights_only=True))
    metrics = evaluate_model(model, te, ti)
    assert 0.0 <= metrics["accuracy"] <= 1.0

    _, flaml_metrics = train_flaml_baseline(ti, tr, va, tmp_path / "models", time_budget=3)
    assert "val_metric" in flaml_metrics

    xai = generate_xai_results(model, tr["X"], te["X"], tr["feature_names"], tmp_path / "plots")
    assert Path(xai["shap"]["plot_paths"]["summary"]).exists()
    assert Path(xai["lime"]["html_path"]).exists()

    report = generate_explanation(xai, {"model_type": best.model_name, "task_type": ti.task_type, "train_acc": 0.9}, metrics, "groq", {})
    assert "Model Performance Summary" in report
    qa = ask_llm_question("Top feature?", {"model_info": {"model_type": best.model_name}, "test_metrics": metrics, "xai_results": xai, "best_config": best.config}, "groq", {})
    assert "LLM unavailable" in qa
    sugg = suggest_config_with_llm([{"config": best.config, "val_metric": best.val_metric}], mf, "groq", {})
    assert "reason" in sugg


def test_regression_pipeline(tmp_path: Path) -> None:
    X_r, y_r = make_regression(n_samples=80, n_features=5, noise=0.1, random_state=42)
    df = pd.DataFrame(X_r, columns=[f"f{i}" for i in range(5)])
    df["target"] = y_r
    ti = get_task_info(df, "target")
    assert ti.task_type == "regression"
    proc = preprocess_data(df, "tabular", "target", remove_outliers=False)
    tr, va, te = split_data(proc, stratify=False)
    cfgs = generate_configs(ti)[:1]
    trained = train_models(ti, cfgs, tr, va, tmp_path / "reg_models", num_optuna_trials=1, early_stopping_patience=2, max_epochs=3)
    best = select_best_model(trained, ti)
    model = build_tabular_model(ti, best.config)
    model.load_state_dict(torch.load(best.model_path, map_location="cpu", weights_only=True))
    metrics = evaluate_model(model, te, ti)
    assert "rmse" in metrics and metrics["rmse"] >= 0.0
