from pathlib import Path

from eds_playbook.config import load_config
from eds_playbook.pipelines.run_forecasting import run_pipeline


def test_run_forecasting_pipeline_tmp(tmp_path: Path):
    config_path = Path("configs/forecasting_retail.yml")
    output_dir = tmp_path / "run"
    run_pipeline(config_path, output_dir)

    assert (output_dir / "model.joblib").exists()
    assert (output_dir / "metrics.json").exists()
    assert (output_dir / "predictions.parquet").exists()
