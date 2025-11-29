from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.base import RegressorMixin


def _build_model(model_type: str, model_params: Dict[str, Any]) -> RegressorMixin:
    if model_type == "random_forest":
        return RandomForestRegressor(
            n_estimators=model_params.get("n_estimators", 200),
            max_depth=model_params.get("max_depth"),
            n_jobs=-1,
            random_state=model_params.get("random_state", 42),
        )
    elif model_type == "linear_regression":
        return LinearRegression()
    else:
        raise ValueError(f"Unsupported model_type: {model_type}")


def train_forecasting_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    model_type: str,
    model_params: Dict[str, Any],
) -> RegressorMixin:
    model = _build_model(model_type, model_params)
    model.fit(X_train, y_train)
    return model


def predict_forecasting(model: RegressorMixin, X: np.ndarray) -> np.ndarray:
    return model.predict(X)


def save_model(model: RegressorMixin, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)


def load_model(path: str | Path) -> RegressorMixin:
    path = Path(path)
    return joblib.load(path)
