# Changelog

## [0.1.0](https://github.com/seanreed1111/customer-churn/pull/1) - 2026-03-06

### Added
- Add multi-classifier training pipeline that trains LogisticRegression, RandomForest, and XGBoost models using a shared preprocessing pipeline with median imputation, ordinal encoding, one-hot encoding, and standard scaling ([`a888b22`](https://github.com/seanreed1111/customer-churn/commit/a888b22))
- Add GridSearchCV hyperparameter tuning (controlled by `RUN_TUNING` flag) with stratified 5-fold cross-validation for all three classifiers ([`a888b22`](https://github.com/seanreed1111/customer-churn/commit/a888b22))
- Add automatic model persistence — best baseline model saved unconditionally to `results/models/`; tuned model overwrites it when tuning runs ([`a888b22`](https://github.com/seanreed1111/customer-churn/commit/a888b22))
- Add standalone scoring script (`src/score_new_data.py`) that loads the saved pipeline and scores unlabeled CSVs, writing `results/predictions.csv` with customer ID, churn probability, and binary prediction ([`a888b22`](https://github.com/seanreed1111/customer-churn/commit/a888b22))
- Add pytest test suite with 9 tests covering data shape, null handling, target encoding, class imbalance ratio, preprocessor output correctness, pipeline clone independence, ROC-AUC threshold, and scorer smoke test ([`a888b22`](https://github.com/seanreed1111/customer-churn/commit/a888b22))
- Add EDA visualizations (10 plots) covering target distribution, numeric distributions, churn rates by category, correlation heatmaps, and service adoption patterns ([`a888b22`](https://github.com/seanreed1111/customer-churn/commit/a888b22))
