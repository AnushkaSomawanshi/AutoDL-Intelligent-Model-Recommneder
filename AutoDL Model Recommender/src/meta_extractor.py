from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd
from pymfe.mfe import MFE
from sklearn.preprocessing import MinMaxScaler

from .utils import get_logger


LOGGER = get_logger(__name__)


def extract_meta_features(df: pd.DataFrame, target: str) -> Dict[str, float]:
    """Extract normalized PyMFE meta-features and raw structural meta-features for tabular data."""
    if target not in df.columns:
        raise ValueError(f"Target column '{target}' not found in dataframe")

    valid_mask = ~df[target].isna()
    df_valid = df.loc[valid_mask].copy()
    if df_valid.empty:
        raise ValueError(f"Target column '{target}' contains only missing values")

    X = df_valid.drop(columns=[target])
    y = df_valid[target]

    missing_ratio = float(X.isna().sum().sum() / max(1, X.size))

    X_numeric = X.copy()
    for col in X_numeric.columns:
        if not pd.api.types.is_numeric_dtype(X_numeric[col]):
            X_numeric[col] = pd.factorize(X_numeric[col].astype(str))[0]
        else:
            median_val = X_numeric[col].median()
            fill_val = 0.0 if pd.isna(median_val) else float(median_val)
            X_numeric[col] = X_numeric[col].fillna(fill_val)

    y_is_numeric = pd.api.types.is_numeric_dtype(y)
    if not y_is_numeric:
        y_encoded = pd.factorize(y.astype(str))[0]
    else:
        y_encoded = y.to_numpy()

    y_series = pd.Series(y_encoded)
    unique_classes = int(y_series.nunique())
    if (not y_is_numeric or unique_classes <= max(20, int(len(y_series) * 0.05))) and unique_classes >= 2:
        counts = y_series.value_counts()
        imbalance_ratio = float(counts.max() / max(1, counts.min()))
        class_balance = float(y_series.value_counts(normalize=True).max())
    else:
        imbalance_ratio = 1.0
        class_balance = 1.0

    features: Dict[str, float] = {}
    try:
        mfe = MFE(groups=["statistical", "info-theory"])  # mean, std, skewness, kurtosis, entropy
        mfe.fit(X_numeric.to_numpy(dtype=float), np.array(y_encoded))
        names, values = mfe.extract()
        for k, v in zip(names, values):
            if isinstance(v, (list, tuple, np.ndarray)):
                arr = np.asarray(v, dtype=float)
                finite = arr[np.isfinite(arr)]
                val = float(np.mean(finite)) if finite.size > 0 else float("nan")
            else:
                val = float(v)
            if np.isfinite(val):
                features[k] = val
    except Exception as exc:  # pylint: disable=broad-except
        LOGGER.warning("PyMFE extraction partially fell back to structural features: %s", exc)

    normalized: Dict[str, float] = {}
    if features:
        clean_keys = list(features.keys())
        clean_values = np.array([features[k] for k in clean_keys], dtype=float).reshape(-1, 1)
        scaler = MinMaxScaler()
        scaled = scaler.fit_transform(clean_values).reshape(-1)
        normalized = {k: float(v) for k, v in zip(clean_keys, scaled)}

    # Keep structural meta-features in their raw scales so the LCBench surrogate
    # (which expects raw counts/ratios) receives properly scaled inputs.
    normalized.update(
        {
            "num_features": float(X.shape[1]),
            "num_samples": float(X.shape[0]),
            "num_classes": float(unique_classes),
            "imbalance_ratio": imbalance_ratio,
            "missing_ratio": missing_ratio,
            "class_balance": class_balance,
        }
    )

    LOGGER.info("Extracted %d meta-features", len(normalized))
    return normalized
