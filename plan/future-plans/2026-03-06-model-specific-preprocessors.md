# Model-Specific Preprocessors Implementation Plan

> **Status:** DRAFT

## Table of Contents

- [Overview](#overview)
- [Current State Analysis](#current-state-analysis)
- [Desired End State](#desired-end-state)
- [What We're NOT Doing](#what-were-not-doing)
- [File Inventory](#file-inventory)
- [Implementation Approach](#implementation-approach)
- [Dependencies](#dependencies)
- [Phase 1: Refactor Preprocessor in train_models.py](#phase-1-refactor-preprocessor-in-train_modelspy)
- [Phase 2: Back Up Old Results and Retrain](#phase-2-back-up-old-results-and-retrain)
- [Phase 3: Compare Results](#phase-3-compare-results)
- [Testing Strategy](#testing-strategy)
- [References](#references)

---

## Overview

Currently `src/train_models.py` uses a single `ColumnTransformer` with `OneHotEncoder(drop='first')` shared across all three classifiers (Logistic Regression, Random Forest, XGBoost). This is suboptimal: `drop='first'` is necessary for Logistic Regression to avoid the dummy variable trap, but it discards a column of information for tree-based models that have no multicollinearity problem.

This plan replaces the shared preprocessor with a factory function `make_preprocessor(drop)` and a per-model mapping, giving LR `drop='first'` and both tree models `drop=None`. After retraining with full hyperparameter tuning, results are compared against the previously saved tuned CSV to quantify any improvement in the tree models.

---

## Current State Analysis

- **File:** `src/train_models.py`
- **Lines 41–65:** Single `preprocessor = ColumnTransformer(...)` with `OneHotEncoder(drop="first", ...)` hardcoded for both `service_cols` and `nominal_cols`.
- **Line 5:** `from sklearn.base import clone` — used only to clone the shared preprocessor when building `pipelines`.
- **Lines 88–94:** `pipelines` dict uses `clone(preprocessor)` for every model.
- **Lines 103–105:** Feature-count sanity check hardcoded to a single preprocessor; prints `# expected: 30`.
- **`src/score_new_data.py`:** Loads a complete sklearn `Pipeline` from disk via `joblib`. Requires no changes — the preprocessor is embedded in the saved pipeline.

### Feature Count Derivation

| Group | Columns | `drop='first'` | `drop=None` |
|---|---|---|---|
| numeric (scaled) | 3 | 3 | 3 |
| binary (ordinal) | 5 | 5 | 5 |
| passthrough | 1 | 1 | 1 |
| service (OHE) | 7 cols × 3 cats | 7 × 2 = 14 | 7 × 3 = 21 |
| nominal (OHE) | InternetService(3) + Contract(3) + PaymentMethod(4) | 2+2+3 = 7 | 3+3+4 = 10 |
| **Total** | | **30** | **40** |

---

## Desired End State

`src/train_models.py` uses a `make_preprocessor(drop)` factory. Each pipeline receives the correct preprocessor for its model family. Old tuned results are backed up before retraining; a printed comparison table shows per-model ROC-AUC before and after.

**Success Criteria:**
- [ ] LR preprocessor produces exactly 30 features; tree preprocessor produces exactly 40
- [ ] All three pipelines train and evaluate without error
- [ ] `results/results_tuned_v5.csv` contains the previous results (backup)
- [ ] `results/results_tuned.csv` contains new results
- [ ] Comparison table printed to stdout shows old vs. new ROC-AUC per model

**How to Verify:**
```
uv run python src/train_models.py
```
Look for lines:
```
Preprocessed feature counts — LR: 30 (expected 30), trees: 40 (expected 40)
```
and the comparison table at the end.

---

## What We're NOT Doing

- Not changing `src/score_new_data.py` — the scorer loads a complete pipeline from disk and is unaffected.
- Not changing the grid search parameter grids.
- Not changing column definitions (`numeric_cols`, `binary_cols`, etc.).
- Not creating a new script — all changes are in `src/train_models.py`.
- Not changing how the best model is selected or saved.

---

## File Inventory

| File | Action | Phase | Purpose |
|---|---|---|---|
| `src/train_models.py` | MODIFY | 1 | Add factory, remove clone, update pipelines + sanity check |
| `results/results_tuned.csv` | RENAME → `results/results_tuned_v5.csv` | 2 | Preserve previous tuned results for comparison |
| `results/results_tuned.csv` | CREATE (by script) | 2 | New tuned results with model-specific preprocessors |

---

## Implementation Approach

Replace the monolithic `preprocessor` variable with a `make_preprocessor(drop)` closure defined inside `if __name__ == "__main__":`. It closes over the already-defined column lists (`numeric_cols`, `binary_cols`, etc.), so no restructuring of column definitions is needed. A `PREPROCESSOR_DROP` dict maps each classifier name to its drop strategy.

### Execution Flow

```mermaid
graph TD
    P1["Phase 1: Modify train_models.py"]
    P2["Phase 2: Backup old results & retrain"]
    P3["Phase 3: Compare results"]

    P1 --> P2
    P2 --> P3
```

### Decision Log

| Decision | Options Considered | Chosen | Rationale |
|---|---|---|---|
| Where to define factory | Module-level function vs. local closure | Local closure inside `if __name__` | Column lists are already defined in that scope; avoids moving them or passing 5 args |
| `drop` for service_cols | `'first'` / `None` / `'if_binary'` | Per-model via mapping | `'if_binary'` only helps true binary cols; these are 3-value cols |
| `drop` for nominal_cols | Same | Per-model via mapping | Same reasoning |
| Feature count assertions | Single assert vs. separate LR/tree asserts | Separate, with exact expected values (30 / 40) | Catches regressions in column lists precisely |
| Keeping `clone` import | Keep / remove | Remove | `make_preprocessor()` returns a fresh instance each call; `clone` is no longer used |

---

## Dependencies

**Execution Order:**

1. Phase 1 (no dependencies)
2. Phase 2 (depends on Phase 1)
3. Phase 3 (depends on Phase 2)

**Dependency Graph:**

```mermaid
graph TD
    P1["Phase 1: Modify train_models.py"]
    P2["Phase 2: Backup & Retrain"]
    P3["Phase 3: Compare"]

    P1 --> P2
    P2 --> P3
```

**Parallelization:** None — phases are strictly sequential.

---

## Phase 1: Refactor Preprocessor in train_models.py

### Overview

Four targeted edits to `src/train_models.py`:
1. Remove `clone` from the import line
2. Replace the `preprocessor` variable with a `make_preprocessor(drop)` factory + `PREPROCESSOR_DROP` mapping
3. Update `pipelines` dict to call `make_preprocessor(PREPROCESSOR_DROP[name])`
4. Update the feature-count sanity check to test both preprocessor variants

### Context

Before starting, read this file completely:
- `src/train_models.py` — the only file being modified

### Dependencies

**Depends on:** None
**Required by:** Phase 2

### Changes Required

#### 1.1: Remove `clone` from sklearn.base import

**File:** `src/train_models.py`
**Action:** MODIFY

**What this does:** `clone` is no longer needed once the factory function creates fresh instances per call.

**Before:**
```python
from sklearn.base import clone
```

**After:** *(delete this line entirely — the import block becomes:)*
```python
import pathlib
import joblib
import polars as pl
import pandas as pd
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

#### 1.2: Replace `preprocessor` variable with factory + mapping

**File:** `src/train_models.py`
**Action:** MODIFY

**What this does:** `make_preprocessor(drop)` is a closure over the column lists already in scope. `PREPROCESSOR_DROP` maps each classifier name to its appropriate OHE drop strategy.

**Before** (lines 41–65):
```python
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

**After:**
```python
    def make_preprocessor(drop):
        return ColumnTransformer(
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
                    ("encoder", OneHotEncoder(drop=drop, sparse_output=False, handle_unknown="ignore")),
                ]), service_cols),

                ("nominal", Pipeline([
                    ("encoder", OneHotEncoder(drop=drop, sparse_output=False, handle_unknown="ignore")),
                ]), nominal_cols),

                ("passthrough", "passthrough", passthrough_cols),
            ],
            remainder="drop",
        )

    PREPROCESSOR_DROP = {
        "logistic_regression": "first",
        "random_forest":       None,
        "xgboost":             None,
    }
```

---

#### 1.3: Update `pipelines` dict to use the factory

**File:** `src/train_models.py`
**Action:** MODIFY

**What this does:** Each model now gets a fresh preprocessor configured for its model family.

**Before** (lines 88–94):
```python
    pipelines = {
        name: Pipeline([
            ("preprocessor", clone(preprocessor)),
            ("classifier", clf),
        ])
        for name, clf in classifiers.items()
    }
```

**After:**
```python
    pipelines = {
        name: Pipeline([
            ("preprocessor", make_preprocessor(PREPROCESSOR_DROP[name])),
            ("classifier", clf),
        ])
        for name, clf in classifiers.items()
    }
```

---

#### 1.4: Update feature-count sanity check

**File:** `src/train_models.py`
**Action:** MODIFY

**What this does:** Validates both preprocessor variants independently with exact expected counts (30 for LR, 40 for trees).

**Before** (lines 103–105):
```python
    n_features = clone(preprocessor).fit_transform(X_train).shape[1]
    print(f"Preprocessed feature count: {n_features}")  # expected: 30
    assert n_features > 0, "Preprocessor produced zero features — check column lists"
```

**After:**
```python
    n_features_lr   = make_preprocessor("first").fit_transform(X_train).shape[1]
    n_features_tree = make_preprocessor(None).fit_transform(X_train).shape[1]
    print(f"Preprocessed feature counts — LR: {n_features_lr} (expected 30), trees: {n_features_tree} (expected 40)")
    assert n_features_lr   == 30, f"LR preprocessor: expected 30 features, got {n_features_lr}"
    assert n_features_tree == 40, f"Tree preprocessor: expected 40 features, got {n_features_tree}"
```

### Success Criteria

#### Automated Verification:
- [ ] File parses without syntax error: `uv run python -c "import ast; ast.parse(open('src/train_models.py').read()); print('OK')"`
- [ ] `clone` no longer appears in the file: `grep -n "clone" src/train_models.py` returns no output
- [ ] `make_preprocessor` appears in the file: `grep -n "make_preprocessor" src/train_models.py` returns 4+ hits

#### Manual Verification:
- [ ] Read through the modified file and confirm `PREPROCESSOR_DROP` maps LR to `"first"` and both tree models to `None`

---

## Phase 2: Back Up Old Results and Retrain

### Overview

Rename the existing tuned results CSV so it is preserved, then run the full training + tuning pipeline.

### Context

Before starting, verify:
- `results/results_tuned.csv` exists (the results from the v5 branch run)
- `src/train_models.py` has been modified per Phase 1

### Dependencies

**Depends on:** Phase 1
**Required by:** Phase 3

### Changes Required

#### 2.1: Back up old tuned results

**Action:** Run this command from the project root:
```bash
cp results/results_tuned.csv results/results_tuned_v5.csv
```

If `results/results_tuned.csv` does not exist (training was never run on this branch), skip this step and note that no baseline comparison will be available.

#### 2.2: Run training and tuning

**Action:** Run from the project root:
```bash
uv run python src/train_models.py
```

Expected output includes:
```
Preprocessed feature counts — LR: 30 (expected 30), trees: 40 (expected 40)
```
followed by baseline results table, grid search progress, tuned results table, and model save confirmation.

`RUN_TUNING = True` is already set at line 16 of `src/train_models.py`, so full grid search runs automatically.

### Success Criteria

#### Automated Verification:
- [ ] `results/results_tuned_v5.csv` exists (the backup)
- [ ] `results/results_tuned.csv` exists and is newer than the backup
- [ ] Script exits with code 0
- [ ] Both feature-count assertions pass (visible in stdout)
- [ ] ROC-AUC assertion passes: `(results_df["roc_auc"] > 0.75).all()`

#### Manual Verification:
- [ ] No assertion errors or tracebacks in stdout

---

## Phase 3: Compare Results

### Overview

Print a side-by-side comparison of old vs. new tuned ROC-AUC to determine whether the tree models improved.

### Context

Before starting, verify both CSVs exist:
- `results/results_tuned_v5.csv` — previous results
- `results/results_tuned.csv` — new results

### Dependencies

**Depends on:** Phase 2
**Required by:** Nothing

### Changes Required

#### 3.1: Run comparison one-liner

**Action:** Run from the project root:
```bash
uv run python -c "
import pandas as pd
old = pd.read_csv('results/results_tuned_v5.csv', index_col='model')
new = pd.read_csv('results/results_tuned.csv', index_col='model')
cmp = pd.DataFrame({'roc_auc_v5': old['roc_auc'], 'roc_auc_new': new['roc_auc']})
cmp['delta'] = (cmp['roc_auc_new'] - cmp['roc_auc_v5']).round(4)
print(cmp.to_string())
"
```

Expected output format:
```
                      roc_auc_v5  roc_auc_new   delta
model
logistic_regression       0.XXXX       0.XXXX  +0.000
random_forest             0.XXXX       0.XXXX  +0.00X
xgboost                   0.XXXX       0.XXXX  +0.00X
```

A positive `delta` for `random_forest` and `xgboost` confirms the preprocessor change improved tree model performance. LR delta should be ~0.000 (same preprocessor as before).

### Success Criteria

#### Automated Verification:
- [ ] One-liner runs without error
- [ ] Table prints three rows (one per model)

#### Manual Verification:
- [ ] Inspect `delta` column — tree model deltas should be >= 0 (neutral or improvement)
- [ ] If either tree model shows a negative delta, investigate: re-run with `RUN_TUNING = False` to check baseline-only effect, ruling out grid search variance

---

## Testing Strategy

### Automated:
- Syntax check after edit (`ast.parse`)
- Feature-count assertions in the script itself (30 / 40)
- ROC-AUC threshold assertion (`> 0.75` for all models)

### Manual:
- Read diff of modified `src/train_models.py` before running to catch typos
- Confirm `clone` is fully removed (no residual references)
- Inspect comparison table delta column after retraining

---

## References

- Current implementation: `src/train_models.py`
- Scorer (unaffected): `src/score_new_data.py`
- Previous tuned results (after backup): `results/results_tuned_v5.csv`
