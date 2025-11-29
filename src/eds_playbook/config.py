from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict

import yaml


@dataclass
class ForecastingConfig:
    n_samples: int
    n_stores: int
    n_items: int
    random_state: int
    test_size: float
    model_type: str
    model_params: Dict[str, Any]


@dataclass
class PipelineConfig:
    forecasting: ForecastingConfig


def load_config(path: str | Path) -> PipelineConfig:
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    fc = raw["forecasting"]
    forecasting = ForecastingConfig(
        n_samples=int(fc.get("n_samples", 20000)),
        n_stores=int(fc.get("n_stores", 10)),
        n_items=int(fc.get("n_items", 100)),
        random_state=int(fc.get("random_state", 42)),
        test_size=float(fc.get("test_size", 0.2)),
        model_type=str(fc.get("model_type", "random_forest")),
        model_params=dict(fc.get("model_params", {})),
    )

    return PipelineConfig(forecasting=forecasting)
