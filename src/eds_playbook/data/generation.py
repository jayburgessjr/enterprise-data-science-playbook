from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
import pandas as pd


@dataclass
class RetailDataParams:
    n_samples: int = 20000
    n_stores: int = 10
    n_items: int = 100
    random_state: int = 42


def generate_retail_sales_data(params: RetailDataParams) -> pd.DataFrame:
    rng = np.random.default_rng(params.random_state)

    store_ids = rng.integers(0, params.n_stores, size=params.n_samples)
    item_ids = rng.integers(0, params.n_items, size=params.n_samples)

    base_date = np.datetime64("2023-01-01")
    day_offsets = rng.integers(0, 365, size=params.n_samples)
    dates = base_date + day_offsets.astype("timedelta64[D]")

    # Features
    price = rng.uniform(5.0, 50.0, size=params.n_samples)
    promo = rng.integers(0, 2, size=params.n_samples)
    seasonality = np.sin(2 * np.pi * (day_offsets / 365.0))

    # Demand function (log-linear-ish)
    log_demand = (
        3.0
        - 0.03 * price
        + 0.6 * promo
        + 0.8 * seasonality
        + 0.1 * (store_ids % 3)
        + 0.05 * (item_ids % 5)
    )
    noise = rng.normal(0, 0.4, size=params.n_samples)
    demand = np.exp(log_demand + noise)

    df = pd.DataFrame(
        {
            "date": dates,
            "store_id": store_ids,
            "item_id": item_ids,
            "price": price,
            "promo": promo,
            "seasonality": seasonality,
            "demand": demand,
        }
    )

    df.sort_values("date", inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df


def train_test_split_time_series(
    df: pd.DataFrame, test_size: float
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    df_sorted = df.sort_values("date").reset_index(drop=True)
    n = len(df_sorted)
    n_test = int(n * test_size)
    n_train = n - n_test
    train = df_sorted.iloc[:n_train].copy()
    test = df_sorted.iloc[n_train:].copy()
    return train, test
