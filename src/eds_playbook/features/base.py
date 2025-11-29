from __future__ import annotations

from dataclasses import dataclass
from typing import List

import pandas as pd


@dataclass
class RetailFeatureBuilder:
    target_col: str = "demand"

    def build_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()

        df["date"] = pd.to_datetime(df["date"])
        df["day_of_week"] = df["date"].dt.dayofweek
        df["week_of_year"] = df["date"].dt.isocalendar().week.astype(int)
        df["month"] = df["date"].dt.month

        # Lag features (per item/store combination)
        df = df.sort_values(["store_id", "item_id", "date"])
        df["lag_1"] = df.groupby(["store_id", "item_id"])[self.target_col].shift(1)
        df["lag_7"] = df.groupby(["store_id", "item_id"])[self.target_col].shift(7)

        # Rolling stats
        df["roll_mean_7"] = (
            df.groupby(["store_id", "item_id"])[self.target_col]
            .shift(1)
            .rolling(window=7, min_periods=3)
            .mean()
        )

        # Basic cleanup
        df = df.dropna().reset_index(drop=True)
        return df

    @staticmethod
    def get_feature_columns(df: pd.DataFrame, target_col: str) -> List[str]:
        exclude = {target_col, "date"}
        return [c for c in df.columns if c not in exclude]
