# Model Card: Retail Demand Forecasting

## 1. Overview

- **Model type:** Regression (e.g. Random Forest)
- **Business use case:** Daily demand forecasting for store-item combinations.
- **Downstream decisions:** Inventory planning, replenishment, labor planning.

## 2. Data

- **Data source:** Synthetic transactional dataset (for portfolio/demo).
- **Key fields:** date, store_id, item_id, price, promo, demand.
- **Time range:** 12 months of daily data.

## 3. Performance

- **Primary metric:** MAPE (Mean Absolute Percentage Error).
- **Secondary metric:** MAE (Mean Absolute Error).
- **Benchmark:** Compare against naive last-observation and moving-average baselines.

## 4. Risks & Limitations

- Synthetic data does not capture all real-world noise, seasonality, or structural breaks.
- In production, the model must be retrained regularly and monitored for drift.

## 5. Maintenance

- **Owner:** <Your Name or Team>
- **Retrain cadence:** e.g. weekly or monthly.
- **Monitoring:** Track MAPE, MAE and error distribution by store and item.
