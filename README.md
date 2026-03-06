# Customer Churn Prediction

Binary classification project predicting telecom customer churn using the [Telco Customer Churn dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn).

## Dataset

- **Source:** Kaggle — Telco Customer Churn
- **Path:** `data/telco-customer-churn.csv`
- **Size:** 7,043 rows × 21 columns
- **Target:** `Churn` (Yes/No) — ~73% No / ~27% Yes (class imbalanced)

## Project Structure

```
customer-churn/
├── data/
│   └── telco-customer-churn.csv
├── docs/
│   ├── eda_visualizations.md
│   └── preprocessing_plan*.md
├── plots/                        # EDA visualizations (generated)
├── results/
│   ├── models/                   # Saved model pipelines (.pkl)
│   ├── results.csv               # Baseline model metrics
│   ├── results_tuned.csv         # Tuned model metrics
│   └── predictions.csv           # Output from score_new_data.py
├── src/
│   ├── train_models.py           # Train and evaluate models
│   └── score_new_data.py         # Score new customers
├── tests/
│   └── test_pipeline.py
├── generate_plots.py             # EDA visualizations
└── pyproject.toml
```

## Setup

```bash
uv sync
```

## Usage

### 1. Generate EDA plots

```bash
uv run python generate_plots.py
```

Saves 10 plots to `plots/`.

### 2. Train models

```bash
uv run python src/train_models.py
```

Trains Logistic Regression, Random Forest, and XGBoost with a shared sklearn preprocessing pipeline. Runs 5-fold GridSearchCV hyperparameter tuning by default. Saves the best model to `results/models/`.

### 3. Score new data

```bash
uv run python src/score_new_data.py <path-to-new-csv>
```

Input CSV must have the same schema as the training data (with a `customerID` column). Outputs `results/predictions.csv` with churn probability and binary prediction per customer.

### 4. Run tests

```bash
uv run pytest
```

## Model Results

### Tuned (after GridSearchCV)

| Model               | ROC-AUC | Precision | Recall | F1   |
|---------------------|---------|-----------|--------|------|
| Logistic Regression | 0.8407  | 0.504     | 0.783  | 0.614 |
| Random Forest       | 0.8448  | 0.536     | 0.778  | 0.635 |
| XGBoost             | **0.8462**  | 0.511     | 0.818  | 0.629 |

XGBoost achieved the best ROC-AUC (0.846) and is saved as the default model.

## Preprocessing Pipeline

All feature engineering is done inside a single `ColumnTransformer` (no data leakage):

| Feature Group | Columns | Treatment |
|---|---|---|
| Numeric | `tenure`, `MonthlyCharges`, `TotalCharges` | Median impute + StandardScaler |
| Binary | `gender`, `Partner`, `Dependents`, `PhoneService`, `PaperlessBilling` | OrdinalEncoder |
| Service | `MultipleLines`, `OnlineSecurity`, etc. | OneHotEncoder (drop first) |
| Nominal | `InternetService`, `Contract`, `PaymentMethod` | OneHotEncoder (drop first) |
| Passthrough | `SeniorCitizen` | As-is (already 0/1) |

Class imbalance is handled via `class_weight="balanced"` (LR, RF) and `scale_pos_weight` (XGBoost).

## Dependencies

- Python 3.12
- polars, pandas, scikit-learn, xgboost, matplotlib, seaborn
