# Telco Customer Churn — Preprocessing Plan v5: Multi-Classifier Pipelines + Unseen Data Scoring

> Builds on v4. Adds two things: (1) the best trained pipeline is **always saved to
> disk** after training (regardless of `RUN_TUNING`), and (2) a new
> `src/score_new_data.py` script loads that pipeline and scores an unlabeled CSV,
> writing a `results/predictions.csv`.

---

## Implementation Target

**Create / modify:**
- `src/train_models.py` — same as v4, plus Step 6.5 (save best baseline model)
- `src/score_new_data.py` — **new** scoring script
- `tests/test_pipeline.py` — same as v4, plus one scorer smoke test

**File structure note:** All `train_models.py` code blocks concatenate into a single
file. Execution code lives inside `if __name__ == "__main__":`. The `RUN_TUNING`
flag controls whether Steps 7–8 run. After either path a model file is always saved.

**Working directory:** Run all commands from the project root (`customer-churn/`).
All file paths (`data/`, `results/`, `tests/`) are relative to that root.

**Run training:** `uv run python src/train_models.py`
**Run scoring:** `uv run python src/score_new_data.py data/new_test_data.csv`

**Success criteria:**
- `src/train_models.py` exits with return code 0.
- `results/results.csv` is written (baseline metrics, 3 rows).
- `results/models/best_model_<name>.pkl` exists after training.
- If `RUN_TUNING = True`: `results/results_tuned.csv` and updated `results/models/best_model_<name>.pkl` are written.
- `src/score_new_data.py` exits with return code 0.
- `results/predictions.csv` is written with columns `customerID`, `churn_probability`, `churn_prediction`.
- Row count in `results/predictions.csv` equals row count of the input CSV.

---

## How the Two Scripts Relate

```
src/train_models.py
  └─ trains on data/telco-customer-churn.csv
  └─ saves results/models/best_model_<name>.pkl   ← canonical model file

src/score_new_data.py  <path-to-new-csv>
  └─ loads results/models/best_model_<name>.pkl
  └─ scores new CSV (no Churn column required)
  └─ writes results/predictions.csv
```

The scorer never touches training data or the train/test split. The pipeline object
already contains the fitted preprocessor, so no separate preprocessing step is needed.

---

## Key Differences Between the Three Models

| Property | LogisticRegression | RandomForestClassifier | XGBClassifier |
|---|---|---|---|
| Needs feature scaling | Yes | No | No |
| Handles NaN natively | No | No | **Yes** |
| Handles class imbalance | `class_weight='balanced'` | `class_weight='balanced'` | `scale_pos_weight` |
| Benefits from OHE | Yes (critical) | Marginal | Marginal |
| Hyperparameter search | `C`, `penalty` | `n_estimators`, `max_depth` | `n_estimators`, `max_depth`, `learning_rate` |

---

## `src/train_models.py`

### All Imports

> **Note on `joblib`:** ships as a dependency of scikit-learn — no separate
> `pyproject.toml` entry needed.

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

### Configuration Flag

```python
RUN_TUNING = True
```

### `if __name__ == "__main__":` Guard

All code from Setup through Step 8 is indented inside this guard.

```python
if __name__ == "__main__":
```

### Setup: Shared Data Loading

```python
    df = pl.read_csv("data/telco-customer-churn.csv", null_values=[""])
    df = df.drop("customerID")
    df = df.with_columns(
        pl.col("Churn").replace({"Yes": 1, "No": 0}).cast(pl.Int8).alias("Churn")
    )

    X_pd = df.drop("Churn").to_pandas()
    y    = df["Churn"].to_numpy()

    neg, pos = (y == 0).sum(), (y == 1).sum()
    scale_pos_weight = neg / pos   # ≈ 2.77
```

### Step 1 — Build the Shared Preprocessor

> `binary_cols` order matters — `gender` must be first (OrdinalEncoder categories
> are positional). The remaining four use `["No", "Yes"]`.

```python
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

### Step 2 — Define All Three Classifiers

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

### Step 3 — Build One Pipeline Per Model

```python
    pipelines = {
        name: Pipeline([
            ("preprocessor", clone(preprocessor)),
            ("classifier", clf),
        ])
        for name, clf in classifiers.items()
    }
```

### Step 4 — Train/Test Split

```python
    X_train, X_test, y_train, y_test = train_test_split(
        X_pd, y,
        test_size=0.2,
        stratify=y,
        random_state=42,
    )

    n_features = clone(preprocessor).fit_transform(X_train).shape[1]
    print(f"Preprocessed feature count: {n_features}")  # expected: 30
    assert n_features > 0, "Preprocessor produced zero features — check column lists"
```

### Step 5 — Train and Compare All Models (Baseline)

> `classification_report` keys are strings: `"0"`, `"1"`, `"macro avg"`, etc.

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

    assert (results_df["roc_auc"] > 0.75).all(), "One or more models failed the ROC-AUC threshold"
```

### Step 6 — Save Baseline Results

```python
    pathlib.Path("results").mkdir(exist_ok=True)
    results_df.to_csv("results/results.csv")
    print("Baseline results saved to results/results.csv")
```

### Step 6.5 — Save Best Baseline Model *(new in v5)*

This step runs **unconditionally** so a model file always exists before the scorer
is called. If `RUN_TUNING = True`, Step 8 will overwrite this file with the tuned
best model.

```python
    best_baseline_name = results_df["roc_auc"].idxmax()
    pathlib.Path("results/models").mkdir(parents=True, exist_ok=True)
    joblib.dump(
        pipelines[best_baseline_name],
        f"results/models/best_model_{best_baseline_name}.pkl",
    )
    print(f"Best baseline model ({best_baseline_name}) saved to "
          f"results/models/best_model_{best_baseline_name}.pkl")
```

### Step 7 — Hyperparameter Tuning with GridSearchCV (`if RUN_TUNING`)

> **Expected runtime:** 3–8 minutes on a modern laptop (355 total CV fits).
> `GridSearchCV` internally clones the pipeline so the already-fitted `pipelines`
> dict is safe to reuse.

```python
    if RUN_TUNING:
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

### Step 8 — Evaluate Best Estimators and Save Best Model (`if RUN_TUNING`)

Step 8 continues inside the same `if RUN_TUNING:` block. The saved file uses the
same path pattern as Step 6.5, so the scorer always loads from a consistent location.

```python
        # Step 8 continues inside if RUN_TUNING:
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

        # Overwrite baseline save with the best tuned model
        best_name = tuned_df["roc_auc"].idxmax()
        best_model = best_estimators[best_name]
        joblib.dump(best_model, f"results/models/best_model_{best_name}.pkl")
        print(f"Best tuned model ({best_name}) saved to "
              f"results/models/best_model_{best_name}.pkl")
```

### Complete `src/train_models.py` Structure

```
[imports]
RUN_TUNING = True

if __name__ == "__main__":
    [Setup: data loading]
    [Step 1: preprocessor]
    [Step 2: classifiers]
    [Step 3: pipelines]
    [Step 4: train/test split + smoke-check]
    [Step 5: baseline training and comparison]
    [Step 6: save baseline results CSV]
    [Step 6.5: save best baseline model .pkl]  ← new
    if RUN_TUNING:
        [Step 7: GridSearchCV]
        [Step 8: evaluate and overwrite best model .pkl]
```

---

## `src/score_new_data.py` *(new in v5)*

This is a standalone script. It does **not** import from `train_models.py`. Run it
after `train_models.py` has written a `.pkl` file.

**Usage:**
```bash
uv run python src/score_new_data.py data/new_test_data.csv
```

**How it finds the saved model:**
It reads `results/results_tuned.csv` if present (tuned run), otherwise falls back
to `results/results.csv` (baseline run), and loads the model whose name matches the
highest ROC-AUC row.

**How it handles the new CSV:**
- Loads with Polars using `null_values=[""]` (same as training)
- Preserves `customerID` for the output
- Drops `customerID` before scoring (not a feature)
- Drops `Churn` if present (handles both labeled and unlabeled files gracefully)
- Passes remaining columns directly to `pipeline.predict` — the fitted preprocessor
  inside the pipeline applies all transformations

**Output:** `results/predictions.csv` with three columns:

| customerID | churn_probability | churn_prediction |
|---|---|---|
| 7590-VHVEG | 0.1832 | 0 |
| 5575-GNVDE | 0.7411 | 1 |

```python
import sys
import pathlib
import joblib
import polars as pl
import pandas as pd


def find_best_model_path() -> pathlib.Path:
    """
    Read the saved results CSV to determine which model had the best ROC-AUC,
    then return the path to its .pkl file. Prefers tuned results over baseline.
    """
    results_dir = pathlib.Path("results")
    tuned_csv   = results_dir / "results_tuned.csv"
    baseline_csv = results_dir / "results.csv"

    if tuned_csv.exists():
        df = pd.read_csv(tuned_csv, index_col="model")
        source = "tuned"
    elif baseline_csv.exists():
        df = pd.read_csv(baseline_csv, index_col="model")
        source = "baseline"
    else:
        raise FileNotFoundError(
            "No results CSV found in results/. Run src/train_models.py first."
        )

    best_name = df["roc_auc"].idxmax()
    model_path = results_dir / "models" / f"best_model_{best_name}.pkl"

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file not found: {model_path}\n"
            "Run src/train_models.py to generate it."
        )

    print(f"Using {source} model: {best_name} (ROC-AUC = {df.loc[best_name, 'roc_auc']:.4f})")
    return model_path


def load_new_data(csv_path: str) -> tuple[list, pd.DataFrame]:
    """
    Load the new CSV, return (customer_ids, feature_dataframe).
    Drops customerID and Churn (if present) before returning features.
    """
    df = pl.read_csv(csv_path, null_values=[""])

    if "customerID" not in df.columns:
        raise ValueError("Input CSV must contain a 'customerID' column.")

    customer_ids = df["customerID"].to_list()
    df = df.drop("customerID")

    # Gracefully handle both labeled and unlabeled files
    if "Churn" in df.columns:
        df = df.drop("Churn")

    return customer_ids, df.to_pandas()


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: uv run python src/score_new_data.py <path-to-new-csv>")
        sys.exit(1)

    csv_path = sys.argv[1]

    if not pathlib.Path(csv_path).exists():
        print(f"Error: file not found: {csv_path}")
        sys.exit(1)

    # Load model
    model_path = find_best_model_path()
    pipeline = joblib.load(model_path)

    # Load data
    customer_ids, X_new = load_new_data(csv_path)
    print(f"Loaded {len(customer_ids)} rows from {csv_path}")

    # Score
    y_proba = pipeline.predict_proba(X_new)[:, 1]
    y_pred  = pipeline.predict(X_new)

    # Build output
    predictions = pd.DataFrame({
        "customerID":        customer_ids,
        "churn_probability": y_proba.round(4),
        "churn_prediction":  y_pred,
    })

    pathlib.Path("results").mkdir(exist_ok=True)
    predictions.to_csv("results/predictions.csv", index=False)

    n_churners = int(y_pred.sum())
    print(f"Predictions saved to results/predictions.csv")
    print(f"Predicted churners: {n_churners} / {len(y_pred)} "
          f"({n_churners / len(y_pred) * 100:.1f}%)")
```

---

## `tests/test_pipeline.py`

**Before creating the file, create the `tests/` directory:**

```bash
mkdir -p tests
```

Run with: `uv run pytest tests/`

The existing 8 tests from v4 are unchanged. Add the following scorer smoke test at
the end of the file.

**Additional imports needed at top of test file:**
```python
import subprocess
import sys
```

**New test:**

```python
def test_scorer_smoke(tmp_path):
    """
    Smoke test: score_new_data.py runs without error on a small synthetic CSV
    that matches the schema of the training data (no Churn column).
    Requires results/models/best_model_*.pkl to exist (run train_models.py first).
    """
    import glob

    model_files = glob.glob("results/models/best_model_*.pkl")
    if not model_files:
        pytest.skip("No saved model found — run src/train_models.py first")

    # Build a minimal 3-row CSV matching the training schema
    rows = [
        "customerID,gender,SeniorCitizen,Partner,Dependents,tenure,"
        "PhoneService,MultipleLines,InternetService,OnlineSecurity,"
        "OnlineBackup,DeviceProtection,TechSupport,StreamingTV,"
        "StreamingMovies,Contract,PaperlessBilling,PaymentMethod,"
        "MonthlyCharges,TotalCharges",

        "0001-TEST,Female,0,Yes,No,12,Yes,No,DSL,Yes,No,Yes,No,No,No,"
        "Month-to-month,Yes,Electronic check,50.00,600.00",

        "0002-TEST,Male,1,No,No,1,Yes,No internet service,Fiber optic,No,"
        "No,No,No,No,No,Month-to-month,No,Mailed check,70.00,70.00",

        "0003-TEST,Female,0,Yes,Yes,60,Yes,Yes,DSL,Yes,Yes,Yes,Yes,Yes,Yes,"
        "Two year,No,Bank transfer (automatic),90.00,5400.00",
    ]
    csv_path = tmp_path / "test_new.csv"
    csv_path.write_text("\n".join(rows))

    result = subprocess.run(
        [sys.executable, "src/score_new_data.py", str(csv_path)],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, f"scorer failed:\n{result.stderr}"

    predictions = pd.read_csv("results/predictions.csv")
    assert len(predictions) == 3
    assert list(predictions.columns) == ["customerID", "churn_probability", "churn_prediction"]
    assert predictions["churn_probability"].between(0, 1).all()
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
| Step 6 | Save baseline results CSV | `results/results.csv` |
| Step 6.5 | Save best baseline model *(new)* | `results/models/best_model_<name>.pkl` |
| Step 7 | GridSearchCV tuning (`if RUN_TUNING`) | `best_estimators` dict |
| Step 8 | Evaluate tuned models, overwrite best model (`if RUN_TUNING`) | `results/results_tuned.csv`, updated `.pkl` |
| Scorer | Score unlabeled CSV using saved pipeline *(new)* | `results/predictions.csv` |
| Tests | 8 existing tests + scorer smoke test *(new)* | `tests/test_pipeline.py` |

| Concern | Decision |
|---|---|
| Model always available for scoring | Step 6.5 saves unconditionally; Step 8 overwrites if tuning runs |
| Model selection for scorer | Prefers `results_tuned.csv`; falls back to `results.csv` |
| New CSV may or may not have `Churn` column | Scorer drops it if present, proceeds if absent |
| `customerID` in output | Preserved from raw CSV before dropping from features |
| Scorer does not depend on training code | `score_new_data.py` is standalone; imports nothing from `train_models.py` |
| Shared preprocessor across pipelines | `clone(preprocessor)` in Step 3 |
| `TotalCharges` — 11 nulls | Median imputation inside pipeline |
| Service columns "No X service" value | Option B: `OneHotEncoder(drop="first")` — three-class |
| Class imbalance (~73/27) | `class_weight='balanced'` (LR/RF) · `scale_pos_weight` (XGB) |
| Primary metric | ROC-AUC + recall on class 1 (Churn) |
| `binary_cols` ordering | `gender` must stay first — `OrdinalEncoder` categories are positional |
| Step 7/8 conditionality | `RUN_TUNING` flag — Steps 7 and 8 share one `if RUN_TUNING:` block |
| Script import safety | `if __name__ == "__main__":` guard wraps all execution code |

---

## Appendix A: Swapping a Classifier on a Built Pipeline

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
