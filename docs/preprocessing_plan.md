# Telco Customer Churn — Data Cleaning & Preprocessing Plan

## Dataset Overview

| Property | Value |
|---|---|
| Rows | 7,043 |
| Columns | 21 |
| Target | `Churn` (No: 5,174 / Yes: 1,869 — ~73/27 split) |
| Missing values | 11 nulls in `TotalCharges` (blank strings in CSV) |

---

## Column Inventory

### Drop
| Column | Reason |
|---|---|
| `customerID` | Arbitrary identifier, no predictive value |

### Numeric Features
| Column | dtype | Notes |
|---|---|---|
| `tenure` | Int64 | Months with company |
| `MonthlyCharges` | Float64 | No nulls |
| `TotalCharges` | Float64 | 11 nulls (blank strings → null on load) |

### Binary Features (Yes / No)
`gender`, `Partner`, `Dependents`, `PhoneService`, `PaperlessBilling`

> `SeniorCitizen` is already 0/1 — pass through as-is.

### Multi-class Categorical Features
| Column | Unique Values |
|---|---|
| `MultipleLines` | Yes / No / **No phone service** |
| `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies` | Yes / No / **No internet service** |
| `InternetService` | DSL / Fiber optic / No |
| `Contract` | Month-to-month / One year / Two year |
| `PaymentMethod` | Electronic check / Mailed check / Bank transfer (automatic) / Credit card (automatic) |

### Target
`Churn` → encode as 0 / 1

---

## Step-by-Step Preprocessing

### Step 1 — Load Data with Polars

Use `null_values=['']` so blank `TotalCharges` entries become proper nulls.

```python
import polars as pl

df = pl.read_csv("data/telco-customer-churn.csv", null_values=[""])

# Sanity checks
print(df.shape)           # (7043, 21)
print(df.null_count())    # TotalCharges: 11
```

---

### Step 2 — Drop Irrelevant Columns & Encode Target

```python
df = df.drop("customerID")

# Encode target before handing off to sklearn
df = df.with_columns(
    pl.col("Churn").replace({"Yes": 1, "No": 0}).cast(pl.Int8).alias("Churn")
)

# Separate features and target
X = df.drop("Churn")
y = df["Churn"].to_numpy()
```

---

### Step 3 — Convert to Pandas for sklearn

sklearn operates on numpy arrays / pandas DataFrames.

```python
X_pd = X.to_pandas()
```

---

### Step 4 — Define Feature Groups

```python
numeric_cols     = ["tenure", "MonthlyCharges", "TotalCharges"]
binary_cols      = ["gender", "Partner", "Dependents", "PhoneService", "PaperlessBilling"]
passthrough_cols = ["SeniorCitizen"]   # already 0/1

# Multi-class categoricals — two sub-groups (see Step 5 note)
service_cols = [
    "MultipleLines",
    "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies",
]
nominal_cols = ["InternetService", "Contract", "PaymentMethod"]
```

---

### Step 5 — Handling "No phone/internet service" Values

Columns like `MultipleLines` have three states: `Yes`, `No`, and `No phone service`.
`No phone service` is redundant with `PhoneService == No`; the same applies to `No internet service`.

**Option A — Consolidate to binary** (reduces dimensionality):
```python
# Collapse the redundant third value to "No" before encoding
X_pd[service_cols] = X_pd[service_cols].replace(
    {"No phone service": "No", "No internet service": "No"}
)
# Now these columns are binary (Yes/No) and can join binary_cols
binary_cols += service_cols
service_cols = []
```

**Option B — Keep as three-class** (preserves explicit group):
Use `OneHotEncoder` with `drop="first"` so each column becomes 2 dummies.
This option is used in the pipeline below to avoid information loss.

---

### Step 6 — Build the sklearn Pipeline

```python
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import (
    StandardScaler,
    OrdinalEncoder,
    OneHotEncoder,
)

# --- Sub-pipelines ---

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),   # fills 11 TotalCharges nulls
    ("scaler",  StandardScaler()),
])

binary_pipeline = Pipeline([
    # Female/Male → 0/1, No/Yes → 0/1
    ("encoder", OrdinalEncoder(
        categories=[["Female", "Male"]] +           # gender
                   [["No", "Yes"]] * (len(binary_cols) - 1)
    )),
])

service_pipeline = Pipeline([
    # 3-class: Yes / No / No phone|internet service
    ("encoder", OneHotEncoder(
        drop="first",          # avoids perfect multicollinearity
        sparse_output=False,
        handle_unknown="ignore",
    )),
])

nominal_pipeline = Pipeline([
    ("encoder", OneHotEncoder(
        drop="first",
        sparse_output=False,
        handle_unknown="ignore",
    )),
])

# --- Column Transformer ---

preprocessor = ColumnTransformer(
    transformers=[
        ("numeric",      numeric_pipeline,     numeric_cols),
        ("binary",       binary_pipeline,      binary_cols),
        ("service",      service_pipeline,     service_cols),
        ("nominal",      nominal_pipeline,     nominal_cols),
        ("passthrough",  "passthrough",         passthrough_cols),
    ],
    remainder="drop",   # drops any unlisted columns
)

# --- Full pipeline (swap in your chosen estimator) ---

from sklearn.linear_model import LogisticRegression

full_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier",   LogisticRegression(
        class_weight="balanced",   # accounts for 73/27 imbalance
        max_iter=1000,
        random_state=42,
    )),
])
```

---

### Step 7 — Train / Test Split

```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X_pd, y,
    test_size=0.2,
    stratify=y,        # preserves class ratio in both splits
    random_state=42,
)
```

---

### Step 8 — Fit & Evaluate

```python
from sklearn.metrics import classification_report, roc_auc_score

full_pipeline.fit(X_train, y_train)

y_pred  = full_pipeline.predict(X_test)
y_proba = full_pipeline.predict_proba(X_test)[:, 1]

print(classification_report(y_test, y_pred, target_names=["No Churn", "Churn"]))
print(f"ROC-AUC: {roc_auc_score(y_test, y_proba):.4f}")
```

---

## Summary of Issues & Decisions

| Issue | Decision |
|---|---|
| `TotalCharges` — 11 blanks | Median imputation inside pipeline |
| `customerID` — identifier | Dropped before pipeline |
| Binary Yes/No columns | `OrdinalEncoder` → 0/1 |
| `SeniorCitizen` (0/1 int) | `passthrough` |
| Service columns with 3rd "No X service" value | `OneHotEncoder(drop='first')` **or** consolidate to binary |
| Nominal categoricals | `OneHotEncoder(drop='first')` |
| Class imbalance (~73/27) | `class_weight='balanced'` in classifier |
| Evaluation metric | ROC-AUC preferred over accuracy given imbalance |
