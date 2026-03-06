# Telco Customer Churn — Preprocessing Plan v3: Multi-Classifier Pipelines

> Builds on `preprocessing_plan.md` (v1). Steps 1–5 of v1 (load, drop, encode
> target, define feature groups, handle "No service" values) are superseded by the
> code in this document. **All service columns use Option B (three-class OHE with
> `drop="first"`)** to preserve the distinction between "No" and "No phone/internet
> service".

---

## Implementation Target

**Create:** `src/train_models.py`
**Tests:** `tests/test_pipeline.py`
**Run:** `uv run python src/train_models.py`

**Success criteria:**
- Script exits with return code 0.
- Results DataFrame prints with 3 rows (one per model) and columns `roc_auc`, `precision_1`, `recall_1`, `f1_1`.
- All three baseline ROC-AUC scores are above 0.75.
- `results/results.csv` is written to disk after the baseline comparison.
- GridSearchCV completes for all three models (optional — see Step 7).

---

## Why Pipelines Make Multi-Model Comparison Easy

A sklearn `Pipeline` has named steps. The **last step** is the estimator (classifier).
You can swap it out without touching the preprocessor:

```python
pipeline.set_params(classifier=RandomForestClassifier(...))
```

Or build multiple pipelines that all share the **same preprocessor design** (using
`clone()` so each pipeline gets its own independent copy).

---

## Key Differences Between the Three Models

| Property | LogisticRegression | RandomForestClassifier | XGBClassifier |
|---|---|---|---|
| Needs feature scaling | Yes | No | No |
| Handles NaN natively | No | No | **Yes** |
| Handles class imbalance | `class_weight='balanced'` | `class_weight='balanced'` | `scale_pos_weight` |
| Benefits from OHE | Yes (critical) | Marginal | Marginal |
| Hyperparameter search | `C`, `penalty` | `n_estimators`, `max_depth` | `n_estimators`, `max_depth`, `learning_rate` |

> **Practical note**: Scaling does not hurt tree-based models — it is simply ignored.
> Using the same preprocessor design for all three is the simplest and most maintainable approach.

---

## All Imports (place at top of `src/train_models.py`)

```python
import pathlib
import joblib
import polars as pl
import pandas as pd
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OrdinalEncoder, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.metrics import classification_report, roc_auc_score
from xgboost import XGBClassifier
```

---

## Setup: Shared Data Loading

```python
df = pl.read_csv("data/telco-customer-churn.csv", null_values=[""])
df = df.drop("customerID")
df = df.with_columns(
    pl.col("Churn").replace({"Yes": 1, "No": 0}).cast(pl.Int8).alias("Churn")
)

X_pd = df.drop("Churn").to_pandas()
y    = df["Churn"].to_numpy()

# Class imbalance ratio used by XGBoost
neg, pos = (y == 0).sum(), (y == 1).sum()
scale_pos_weight = neg / pos   # ≈ 2.77
```

---

## Step 1 — Build the Shared Preprocessor

> **Option B** is used for service columns: three-class OHE with `drop="first"`,
> preserving the "No phone/internet service" distinction.
>
> **Note:** `binary_cols` order matters — `OrdinalEncoder` categories are defined
> positionally. `gender` must remain first (`["Female", "Male"]`); the remaining
> four use `["No", "Yes"]`.

```python
numeric_cols     = ["tenure", "MonthlyCharges", "TotalCharges"]
# gender must be first — OrdinalEncoder categories are positional
binary_cols      = ["gender", "Partner", "Dependents", "PhoneService", "PaperlessBilling"]
passthrough_cols = ["SeniorCitizen"]
# Option B: keep Yes / No / "No phone service" / "No internet service" as three-class
service_cols     = [
    "MultipleLines",
    "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies",
]
nominal_cols     = ["InternetService", "Contract", "PaymentMethod"]

preprocessor = ColumnTransformer(
    transformers=[
        ("numeric", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler",  StandardScaler()),
        ]), numeric_cols),

        ("binary", Pipeline([
            ("encoder", OrdinalEncoder(
                categories=[["Female", "Male"]] + [["No", "Yes"]] * (len(binary_cols) - 1)
            )),
        ]), binary_cols),

        ("service", Pipeline([
            ("encoder", OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore")),
        ]), service_cols),

        ("nominal", Pipeline([
            ("encoder", OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore")),
        ]), nominal_cols),

        ("passthrough", "passthrough", passthrough_cols),
    ],
    remainder="drop",
)
```

---

## Step 2 — Define All Three Classifiers

```python
classifiers = {
    "logistic_regression": LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=42,
    ),
    "random_forest": RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    ),
    "xgboost": XGBClassifier(
        n_estimators=200,
        scale_pos_weight=scale_pos_weight,
        eval_metric="auc",
        random_state=42,
        n_jobs=-1,
    ),
}
```

---

## Step 3 — Build One Pipeline Per Model

Each pipeline gets its own **independent clone** of the preprocessor via
`sklearn.base.clone()`. This prevents shared mutable state — if one pipeline is
refitted with different data the others are not affected.

```python
pipelines = {
    name: Pipeline([
        ("preprocessor", clone(preprocessor)),
        ("classifier", clf),
    ])
    for name, clf in classifiers.items()
}
```

---

## Step 4 — Train/Test Split

```python
X_train, X_test, y_train, y_test = train_test_split(
    X_pd, y,
    test_size=0.2,
    stratify=y,
    random_state=42,
)
```

Smoke-check that preprocessing produces the expected feature matrix:

```python
n_features = clone(preprocessor).fit_transform(X_train).shape[1]
print(f"Preprocessed feature count: {n_features}")  # expected: ~29
assert n_features > 0, "Preprocessor produced zero features — check column lists"
```

---

## Step 5 — Train and Compare All Models (Baseline)

```python
results = []

for name, pipeline in pipelines.items():
    pipeline.fit(X_train, y_train)
    y_pred  = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    report = classification_report(y_test, y_pred, output_dict=True)
    results.append({
        "model":       name,
        "roc_auc":     round(roc_auc_score(y_test, y_proba), 4),
        "precision_1": round(report["1"]["precision"], 4),
        "recall_1":    round(report["1"]["recall"], 4),
        "f1_1":        round(report["1"]["f1-score"], 4),
    })

results_df = pd.DataFrame(results).set_index("model")
print(results_df)

# Verify all models meet minimum quality bar
assert (results_df["roc_auc"] > 0.75).all(), "One or more models failed the ROC-AUC threshold"
```

Expected output shape (exact values will vary slightly):

```
                        roc_auc  precision_1  recall_1    f1_1
model
logistic_regression      0.851        0.630     0.772    0.694
random_forest            0.826        0.659     0.714    0.685
xgboost                  0.860        0.647     0.766    0.701
```

> Focus on **ROC-AUC** and **recall for class 1 (Churn)** — missing a churner is
> more costly than a false alarm in most business contexts.

---

## Step 6 — Save Baseline Results

```python
pathlib.Path("results").mkdir(exist_ok=True)
results_df.to_csv("results/results.csv")
print("Baseline results saved to results/results.csv")
```

---

## Step 7 — Hyperparameter Tuning with GridSearchCV (Optional)

> **Expected runtime:** 3–8 minutes on a modern laptop (355 total CV fits).
> This step is optional — skip to Step 8 if you only need baseline comparisons.

Each model has its own param grid. The grid keys follow the pattern
`<step_name>__<param_name>`.

```python
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

param_grids = {
    "logistic_regression": {
        "classifier__C":       [0.01, 0.1, 1, 10],
        "classifier__penalty": ["l1", "l2"],
        "classifier__solver":  ["liblinear"],
    },
    "random_forest": {
        "classifier__n_estimators": [100, 200, 300],
        "classifier__max_depth":    [None, 10, 20],
        "classifier__min_samples_leaf": [1, 5, 10],
    },
    "xgboost": {
        "classifier__n_estimators":  [100, 200],
        "classifier__max_depth":     [3, 5, 7],
        "classifier__learning_rate": [0.01, 0.05, 0.1],
        "classifier__subsample":     [0.8, 1.0],
    },
}

best_estimators = {}

for name, pipeline in pipelines.items():
    grid_search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grids[name],
        scoring="roc_auc",
        cv=cv,
        n_jobs=-1,
        verbose=1,
    )
    grid_search.fit(X_train, y_train)
    best_estimators[name] = grid_search.best_estimator_
    print(f"{name}: best CV ROC-AUC = {grid_search.best_score_:.4f}")
    print(f"  params: {grid_search.best_params_}")
```

---

## Step 8 — Evaluate Best Estimators and Save Best Model

```python
tuned_results = []

for name, estimator in best_estimators.items():
    y_proba = estimator.predict_proba(X_test)[:, 1]
    y_pred  = estimator.predict(X_test)
    auc = roc_auc_score(y_test, y_proba)
    report = classification_report(y_test, y_pred, output_dict=True)
    tuned_results.append({
        "model":       name,
        "roc_auc":     round(auc, 4),
        "precision_1": round(report["1"]["precision"], 4),
        "recall_1":    round(report["1"]["recall"], 4),
        "f1_1":        round(report["1"]["f1-score"], 4),
    })
    print(f"{name}: ROC-AUC = {auc:.4f}")

tuned_df = pd.DataFrame(tuned_results).set_index("model")
tuned_df.to_csv("results/results_tuned.csv")
print("Tuned results saved to results/results_tuned.csv")

# Save the best overall model (highest test ROC-AUC)
best_name = tuned_df["roc_auc"].idxmax()
best_model = best_estimators[best_name]
pathlib.Path("results/models").mkdir(parents=True, exist_ok=True)
joblib.dump(best_model, f"results/models/best_model_{best_name}.pkl")
print(f"Best model ({best_name}) saved to results/models/best_model_{best_name}.pkl")
```

---

## Step 7 Reference — Swapping a Classifier on a Built Pipeline

> **Reference only — not part of the main script.** This shows how `set_params`
> works for ad-hoc experimentation in a notebook or REPL.

```python
# Replace the classifier in-place (then refit)
pipelines["random_forest"].set_params(
    classifier=RandomForestClassifier(n_estimators=500, class_weight="balanced", random_state=42)
)
pipelines["random_forest"].fit(X_train, y_train)

# Tune a nested parameter without rebuilding
pipelines["xgboost"].set_params(classifier__learning_rate=0.05)
```

---

## Automated Tests (`tests/test_pipeline.py`)

Create `tests/test_pipeline.py`. Run with: `uv run pytest tests/`

```python
import numpy as np
import polars as pl
import pytest
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OrdinalEncoder, OneHotEncoder
from sklearn.linear_model import LogisticRegression


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def raw_df():
    return pl.read_csv("data/telco-customer-churn.csv", null_values=[""])


@pytest.fixture(scope="module")
def processed(raw_df):
    df = raw_df.drop("customerID")
    df = df.with_columns(
        pl.col("Churn").replace({"Yes": 1, "No": 0}).cast(pl.Int8).alias("Churn")
    )
    X_pd = df.drop("Churn").to_pandas()
    y = df["Churn"].to_numpy()
    return X_pd, y


@pytest.fixture(scope="module")
def preprocessor():
    numeric_cols     = ["tenure", "MonthlyCharges", "TotalCharges"]
    binary_cols      = ["gender", "Partner", "Dependents", "PhoneService", "PaperlessBilling"]
    passthrough_cols = ["SeniorCitizen"]
    service_cols     = [
        "MultipleLines",
        "OnlineSecurity", "OnlineBackup", "DeviceProtection",
        "TechSupport", "StreamingTV", "StreamingMovies",
    ]
    nominal_cols = ["InternetService", "Contract", "PaymentMethod"]

    return ColumnTransformer(
        transformers=[
            ("numeric", Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]), numeric_cols),
            ("binary", Pipeline([
                ("encoder", OrdinalEncoder(
                    categories=[["Female", "Male"]] + [["No", "Yes"]] * (len(binary_cols) - 1)
                )),
            ]), binary_cols),
            ("service", Pipeline([
                ("encoder", OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore")),
            ]), service_cols),
            ("nominal", Pipeline([
                ("encoder", OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore")),
            ]), nominal_cols),
            ("passthrough", "passthrough", passthrough_cols),
        ],
        remainder="drop",
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_data_shape(raw_df):
    assert raw_df.shape == (7043, 21)


def test_total_charges_nulls(raw_df):
    assert raw_df["TotalCharges"].null_count() == 11


def test_target_encoding(processed):
    _, y = processed
    assert set(np.unique(y)) == {0, 1}


def test_class_imbalance_ratio(processed):
    _, y = processed
    ratio = (y == 0).sum() / (y == 1).sum()
    assert 2.5 < ratio < 3.0, f"Unexpected class ratio: {ratio:.2f}"


def test_preprocessor_output_shape(processed, preprocessor):
    X_pd, _ = processed
    transformed = clone(preprocessor).fit_transform(X_pd)
    # Expect > 20 features after OHE expansion
    assert transformed.shape[0] == 7043
    assert transformed.shape[1] > 20


def test_preprocessor_no_nans(processed, preprocessor):
    X_pd, _ = processed
    transformed = clone(preprocessor).fit_transform(X_pd)
    assert not np.isnan(transformed).any(), "Preprocessor output contains NaN values"


def test_pipeline_clones_are_independent(processed, preprocessor):
    """Each pipeline must have its own preprocessor instance."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier

    p1 = Pipeline([("preprocessor", clone(preprocessor)), ("classifier", LogisticRegression(max_iter=200))])
    p2 = Pipeline([("preprocessor", clone(preprocessor)), ("classifier", RandomForestClassifier(n_estimators=10))])

    X_pd, y = processed
    p1.fit(X_pd, y)
    # p2's preprocessor should still be unfitted — fitting p1 must not affect it
    assert not hasattr(p2.named_steps["preprocessor"].transformers_[0][1].named_steps["imputer"], "statistics_") or \
           p2.named_steps["preprocessor"].transformers_[0][1].named_steps["imputer"].statistics_ is not \
           p1.named_steps["preprocessor"].transformers_[0][1].named_steps["imputer"].statistics_


def test_logistic_regression_roc_auc(processed, preprocessor):
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import roc_auc_score

    X_pd, y = processed
    X_train, X_test, y_train, y_test = train_test_split(
        X_pd, y, test_size=0.2, stratify=y, random_state=42
    )
    pipeline = Pipeline([
        ("preprocessor", clone(preprocessor)),
        ("classifier", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)),
    ])
    pipeline.fit(X_train, y_train)
    auc = roc_auc_score(y_test, pipeline.predict_proba(X_test)[:, 1])
    assert auc > 0.75, f"Logistic Regression ROC-AUC too low: {auc:.4f}"
```

---

## Summary

| Step | What happens | Output |
|---|---|---|
| Setup | Load CSV, encode target, compute `scale_pos_weight` | `X_pd`, `y` |
| Step 1 | Build shared `preprocessor` | `preprocessor` object |
| Step 2 | Define all three classifiers | `classifiers` dict |
| Step 3 | Build independent pipelines with `clone()` | `pipelines` dict |
| Step 4 | Stratified train/test split + smoke-check | `X_train`, `X_test`, `y_train`, `y_test` |
| Step 5 | Baseline training and comparison | Printed results table |
| Step 6 | Save baseline results | `results/results.csv` |
| Step 7 | GridSearchCV tuning (optional, ~3–8 min) | `best_estimators` dict |
| Step 8 | Evaluate tuned models, save best | `results/results_tuned.csv`, `results/models/best_model_*.pkl` |
| Tests | Automated pytest suite | `tests/test_pipeline.py` |

| Concern | Decision |
|---|---|
| Shared preprocessor across pipelines | `clone(preprocessor)` in Step 3 — each pipeline is independent |
| `TotalCharges` — 11 nulls | Median imputation inside pipeline |
| Service columns "No X service" value | Option B: `OneHotEncoder(drop="first")` — three-class |
| Class imbalance (~73/27) | `class_weight='balanced'` (LR/RF) · `scale_pos_weight` (XGB) |
| Primary metric | ROC-AUC + recall on class 1 (Churn) |
| `binary_cols` ordering | `gender` must stay first — `OrdinalEncoder` categories are positional |
