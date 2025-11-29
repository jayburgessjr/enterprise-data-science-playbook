from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from eds_playbook.config import load_config
from eds_playbook.data.generation import RetailDataParams, generate_retail_sales_data, train_test_split_time_series
from eds_playbook.evaluation.metrics import summarize_regression_metrics
from eds_playbook.features.base import RetailFeatureBuilder
from eds_playbook.models.forecasting import (
    load_model,
    predict_forecasting,
    save_model,
    train_forecasting_model,
)
from eds_playbook.utils.logging import get_logger


def run_pipeline(config_path: str | Path, output_dir: str | Path) -> None:
    logger = get_logger(log_file=Path(output_dir) / "run.log")
    logger.info("Loading config from %s", config_path)
    cfg = load_config(config_path)
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    # 1) Generate synthetic data
    logger.info("Generating synthetic retail sales data...")
    params = RetailDataParams(
        n_samples=cfg.forecasting.n_samples,
        n_stores=cfg.forecasting.n_stores,
        n_items=cfg.forecasting.n_items,
        random_state=cfg.forecasting.random_state,
    )
    df = generate_retail_sales_data(params)

    # 2) Train/test split
    logger.info("Splitting train/test with test_size=%.2f", cfg.forecasting.test_size)
    train_df, test_df = train_test_split_time_series(df, cfg.forecasting.test_size)

    # 3) Feature engineering
    logger.info("Building features...")
    fb = RetailFeatureBuilder(target_col="demand")
    train_feat = fb.build_features(train_df)
    test_feat = fb.build_features(test_df)

    features = fb.get_feature_columns(train_feat, target_col="demand")
    logger.info("Using %d features: %s", len(features), features)

    X_train = train_feat[features].to_numpy()
    y_train = train_feat["demand"].to_numpy()
    X_test = test_feat[features].to_numpy()
    y_test = test_feat["demand"].to_numpy()

    # 4) Train model
    logger.info("Training model type=%s", cfg.forecasting.model_type)
    model = train_forecasting_model(
        X_train,
        y_train,
        model_type=cfg.forecasting.model_type,
        model_params=cfg.forecasting.model_params,
    )

    # 5) Evaluate
    logger.info("Evaluating model...")
    y_pred = predict_forecasting(model, X_test)
    metrics = summarize_regression_metrics(y_test, y_pred)
    logger.info("Evaluation metrics: %s", metrics.to_dict())

    # 6) Persist artifacts
    model_path = Path(output_dir) / "model.joblib"
    metrics_path = Path(output_dir) / "metrics.json"
    preds_path = Path(output_dir) / "predictions.parquet"

    save_model(model, model_path)
    metrics.to_json(metrics_path)
    preds_df = pd.DataFrame({"y_true": y_test, "y_pred": y_pred})
    preds_df.to_parquet(preds_path)

    logger.info("Saved model to %s", model_path)
    logger.info("Saved metrics to %s", metrics_path)
    logger.info("Saved predictions to %s", preds_path)
    logger.info("Pipeline run completed successfully.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run retail demand forecasting pipeline.")
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to YAML config file.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        required=True,
        help="Directory to write model artifacts and logs.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_pipeline(args.config, args.output_dir)


if __name__ == "__main__":
    main()
