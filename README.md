# Enterprise Data Science Playbook

This repository is a production-grade, senior-level data science portfolio and template.

It focuses on how enterprise data science should be done in practice:
- Clear mapping from models to business decisions
- Reproducible, configuration-driven pipelines
- Separation of data, features, models, and evaluation
- Testable, production-ready Python package layout

## Structure

- `pyproject.toml` – Project metadata and dependencies
- `src/eds_playbook/` – Python package with pipelines and utilities
- `configs/` – YAML configuration for pipelines
- `00_foundations/` – Conceptual foundations and playbooks
- `30_mlops/model_cards/` – Model documentation templates
- `examples/` – End-to-end scenarios

The reference implementation included here is a **retail demand forecasting pipeline** built on:
- Synthetic but realistic transactional data
- Sklearn-based regression model
- Feature engineering layer
- Config-driven training CLI
- Simple evaluation with MAPE and MAE

## Quickstart

```bash
# Create a virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# Install the package in editable mode
pip install -e .

# Run the sample forecasting pipeline
python -m eds_playbook.pipelines.run_forecasting \
    --config configs/forecasting_retail.yml \
    --output-dir outputs/retail_forecasting_run
```

Model metrics and artifacts will be written into `outputs/retail_forecasting_run`.

## Testing

```bash
pytest
```

## Intended Audience

- Senior / Staff / Principal Data Scientists
- ML Engineers bridging product and data science
- Engineering leaders who want repeatable decision systems

Use this as a base to add more domains: risk, pricing, marketing, operations, etc.
