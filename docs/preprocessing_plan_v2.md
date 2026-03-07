# Telco Customer Churn — Preprocessing Plan v2: Multi-Classifier Pipelines

> Builds on `preprocessing_plan.md` (v1). Steps 1–5 (load, drop, encode target,
> define feature groups, handle "No service" values) are unchanged. This document
> focuses on how to cleanly swap between Logistic Regression, Random Forest, and
> XGBoost using a single pipeline.

---

## Why Pipelines Make Multi-Model Comparison Easy

A sklearn `Pipeline` has named steps. The **last step** is the estimator (classifier).
You can swap it out without touching the preprocessor:

```python
pipeline.set_params(classifier=RandomForestClassifier(...))
```

Or build multiple pipelines that all share the **same fitted preprocessor object**.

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
> Using the same preprocessor for all three is the simplest and most maintainable approach.

---

## Setup: Shared Data Loading (same as v1)

```python
import polars as pl
import pandas as pd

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

Identical to v1. Scaling included — it is a no-op for trees but keeps one
preprocessor for all models.

```python
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OrdinalEncoder, OneHotEncoder

numeric_cols     = ["tenure", "MonthlyCharges", "TotalCharges"]
binary_cols      = ["gender", "Partner", "Dependents", "PhoneService", "PaperlessBilling"]
passthrough_cols = ["SeniorCitizen"]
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
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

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
        scale_pos_weight=scale_pos_weight,  # handles 73/27 imbalance
        eval_metric="auc",
        random_state=42,
        n_jobs=-1,
    ),
}
```

---

## Step 3 — Build One Pipeline Per Model

The cleanest pattern: one shared `preprocessor`, three pipelines.

```python
pipelines = {
    name: Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", clf),
    ])
    for name, clf in classifiers.items()
}
```

---

## Step 4 — Train/Test Split

```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X_pd, y,
    test_size=0.2,
    stratify=y,
    random_state=42,
)
```

---

## Step 5 — Train and Compare All Models

```python
from sklearn.metrics import classification_report, roc_auc_score
import pandas as pd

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
```

Sample output shape:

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

## Step 6 — Swapping a Classifier on a Built Pipeline

If you already have a pipeline and want to try a different classifier
without rebuilding from scratch:

```python
# Replace the classifier in-place
pipelines["random_forest"].set_params(
    classifier=RandomForestClassifier(n_estimators=500, class_weight="balanced", random_state=42)
)
pipelines["random_forest"].fit(X_train, y_train)
```

`set_params` uses the step name (`classifier`) followed by `__` for nested params:

```python
# Tune a nested parameter without rebuilding
pipelines["xgboost"].set_params(classifier__learning_rate=0.05)
```

---

## Step 7 — Hyperparameter Tuning with GridSearchCV

Each model has its own param grid. The grid keys follow the pattern
`<step_name>__<param_name>`.

```python
from sklearn.model_selection import GridSearchCV, StratifiedKFold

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
    print(f"{name}: best ROC-AUC = {grid_search.best_score_:.4f}")
    print(f"  params: {grid_search.best_params_}")
```

---

## Step 8 — Evaluate Best Estimators

```python
for name, estimator in best_estimators.items():
    y_proba = estimator.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, y_proba)
    print(f"{name}: ROC-AUC = {auc:.4f}")
```

---

## Summary

| Step | What happens |
|---|---|
| Shared `preprocessor` | Built once, reused in all pipelines |
| Classifier dict | Define all models in one place |
| Pipeline dict | One pipeline per model, trivially extended |
| `set_params()` | Swap or tune any step without rebuilding |
| `GridSearchCV` | Per-model param grid, `scoring='roc_auc'` |
| Imbalance handling | `class_weight='balanced'` (LR/RF) · `scale_pos_weight` (XGB) |
| Primary metric | ROC-AUC, with attention to recall on class 1 (Churn) |
