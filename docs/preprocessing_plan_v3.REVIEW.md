# Plan Review: Telco Customer Churn -- Preprocessing Plan v3: Multi-Classifier Pipelines

**Review Date:** 2026-03-06
**Reviewer:** Claude Code Review Agent
**Plan Location:** `docs/preprocessing_plan_v3.md`

---

## Executive Summary

**Executability Score:** 87/100 - Good

**Overall Assessment:**
This is a well-structured, detailed plan. The technical approach is sound, code snippets are copy-pasteable, and dependencies are correctly identified. The main issues are: (1) Step 7 is labeled "optional" but Step 8 unconditionally depends on its output, creating a runtime crash path; (2) no `if __name__ == "__main__":` guard shown; (3) missing `tests/` directory creation instruction; and (4) the plan uses relative file paths which may break depending on the working directory.

All code was verified against the actual dataset and installed packages. The Polars `replace` API, sklearn `classification_report` dict key format (string `"1"` not int), and preprocessor output shape (30 features) were all tested.

**Recommendation:**
- [ ] Ready for execution
- [x] Ready with minor clarifications
- [ ] Requires improvements before execution
- [ ] Requires major revisions

---

## Detailed Analysis

### 1. Accuracy (18/20)

**Score Breakdown:**
- Technical correctness: 5/5
- File path validity: 4/5
- Codebase understanding: 5/5
- Dependency accuracy: 4/5

**Findings:**
- Technical correctness: sklearn Pipeline/ColumnTransformer usage is correct. OrdinalEncoder categories list is properly ordered. OHE `drop="first"` is appropriate. Class imbalance handling is correct for all three models.
- File path validity: Dataset at `data/telco-customer-churn.csv` exists. `src/` exists (empty). `tests/` does not exist yet -- needs `mkdir`. `results/` is created in Step 6 via `pathlib.Path("results").mkdir(exist_ok=True)`. However, all paths are relative, which requires the script to be run from the project root.
- Codebase understanding: Correctly references preprocessing_plan.md v1, correctly identifies column types, null handling, and class imbalance ratio.
- Dependency accuracy: All imports are available (polars, pandas, sklearn, xgboost, joblib, pytest). `joblib` is not in `pyproject.toml` but is installed as a transitive dependency of scikit-learn. This works but is fragile. The plan says "~29" features but the actual count is 30.

**Suggestions:**
1. Add `tests/` directory creation instruction
2. Fix feature count comment from "~29" to 30
3. Note that `joblib` is a transitive dependency of scikit-learn

### 2. Consistency (14/15)

**Score Breakdown:**
- Internal consistency: 4/5
- Naming conventions: 5/5
- Pattern adherence: 5/5

**Findings:**
- Internal consistency: Step 7 is labeled "Optional" but Step 8 references `best_estimators` which only exists if Step 7 runs. The "Step 7 Reference" section at the end reuses the number "Step 7" for a different purpose (ad-hoc classifier swapping), which is confusing.
- Naming conventions: Variable names (`X_pd`, `y`, `pipelines`, `classifiers`, `results_df`, etc.) are consistent throughout. Column group names match between the preprocessor fixture in tests and the main script.
- Pattern adherence: Follows the existing preprocessing_plan.md patterns (Polars load, pandas conversion, sklearn pipeline). Extends naturally to multi-model comparison.

**Suggestions:**
1. Resolve Step 7/8 dependency: either make Step 7 mandatory or guard Step 8
2. Rename "Step 7 Reference" to "Appendix: Swapping Classifiers"

### 3. Clarity (22/25)

**Score Breakdown:**
- Instruction clarity: 6/7
- Success criteria clarity: 7/7
- Minimal ambiguity: 9/11

**Findings:**
- Instruction clarity: Steps are well-ordered and code blocks are complete. However, the plan does not explicitly state that the agent should create the `src/` and `tests/` directories before writing files. It also does not mention creating `__init__.py` files.
- Success criteria clarity: Success criteria are specific and measurable: exit code 0, DataFrame shape, ROC-AUC > 0.75, file on disk, GridSearchCV completion.
- Minimal ambiguity: The "optional" nature of Step 7 creates ambiguity about what the final script should contain. The plan does not specify whether all code blocks should be concatenated into a single script or structured with functions/`if __name__ == "__main__"` guard.

**Suggestions:**
1. Specify that all code blocks concatenate into a single `src/train_models.py` file
2. Add `if __name__ == "__main__":` guard or explicitly state script structure
3. Note that script must be run from project root

### 4. Completeness (20/25)

**Score Breakdown:**
- All steps present: 9/11
- Context adequate: 5/6
- Edge cases covered: 4/6
- Testing comprehensive: 2/2

**Findings:**
- Missing steps: (1) Directory creation for `tests/`. (2) No `if __name__ == "__main__":` guard shown. (3) No instruction to add `joblib` or `xgboost` to `pyproject.toml` (xgboost is already there; joblib is a transitive dep). (4) No handling of the Step 7/8 dependency.
- Context: The comparison table for models is helpful. The "Why Pipelines" section is good context. Missing: explicit mention that the script must be run from the project root directory.
- Edge cases: NaN handling is covered (median imputation). Class imbalance is covered. Missing: (1) What happens if the ROC-AUC assertion in Step 5 fails -- should the script continue? (2) No error handling for file I/O.
- Testing: 8 tests covering data shape, nulls, target encoding, class ratio, preprocessor shape, NaN-free output, clone independence, and end-to-end ROC-AUC. Good coverage.

**Suggestions:**
1. Add explicit directory creation instructions
2. Add `if __name__ == "__main__":` guard
3. Document Step 7/8 as conditional or mandatory

### 5. Executability (13/15)

**Score Breakdown:**
- Agent-executable: 5/8
- Dependencies ordered: 6/6
- Success criteria verifiable: 6/6

**Findings:**
- Agent-executable: The code blocks can be concatenated to form the script, but the agent must infer: (1) all blocks go into one file; (2) the "Step 7 Reference" block should NOT be included; (3) Steps 7-8 need conditional handling or both must be included; (4) a `__main__` guard is needed for testability.
- Dependencies ordered: Steps are properly ordered: data loading -> preprocessor -> classifiers -> pipelines -> split -> train -> save.
- Success criteria verifiable: All criteria are automatically verifiable: exit code, print output, file existence, assertion passing.

---

## Identified Pain Points

### Critical Blockers
1. **Step 7 "Optional" but Step 8 depends on it** -- Step 7 produces `best_estimators`, which Step 8 iterates over. If an agent skips Step 7, Step 8 crashes with `NameError`. Fix: make Step 7 non-optional, or wrap Steps 7-8 in a conditional block with a flag.

### Major Concerns
1. **No `if __name__ == "__main__":` guard** -- All training code executes at import time. The test file duplicates preprocessor logic via fixtures rather than importing from `src/train_models.py`, which means any change must be made in two places.
2. **`tests/` directory does not exist** -- The plan says "Create `tests/test_pipeline.py`" but does not mention creating the directory first.
3. **Relative file paths throughout** -- All paths are relative and require the script to be run from the project root.

### Minor Issues
1. Feature count stated as "~29" but actual is 30 (Step 4 comment)
2. `joblib` imported directly but not in `pyproject.toml` (transitive dep of sklearn)
3. Duplicate "Step 7" numbering (main Step 7 vs "Step 7 Reference")
4. `classification_report` key type assumption (`report["1"]` -- keys are strings) not documented

---

## Specific Recommendations

### High Priority
1. **Resolve Step 7/8 dependency**
   - Location: Steps 7-8
   - Issue: Step 8 crashes if Step 7 is skipped
   - Suggestion: Make Step 7 non-optional, OR wrap Steps 7-8 in `if RUN_TUNING:` block
   - Impact: Runtime crash for agents following the "skip Step 7" path

2. **Add directory creation instruction**
   - Location: Implementation Target section
   - Issue: `tests/` directory does not exist
   - Suggestion: Add explicit step: "Create `tests/` directory before writing test file"
   - Impact: File write will fail without the directory

3. **Clarify script structure**
   - Location: All code blocks
   - Issue: Ambiguous how code blocks compose into final file
   - Suggestion: State that all code blocks concatenate into one file with `if __name__ == "__main__":` guard
   - Impact: Agent may produce incorrect file structure

### Medium Priority
4. **Add working directory note**
   - Location: Implementation Target
   - Issue: Relative paths require project root as CWD
   - Suggestion: Add note: "Run from the project root directory (`customer-churn/`)"

5. **Rename duplicate Step 7 Reference**
   - Location: "Step 7 Reference" section
   - Issue: Confusing reuse of "Step 7" label
   - Suggestion: Rename to "Appendix: Swapping Classifiers"

### Low Priority
6. **Fix feature count comment**
   - Location: Step 4 smoke-check
   - Issue: Says "~29" but actual is 30
   - Suggestion: Change to `# expected: 30`

7. **Note joblib dependency status**
   - Location: Imports section
   - Issue: `joblib` is transitive dependency, not explicit
   - Suggestion: Add note or use `uv add joblib`

---

## Phase-by-Phase Analysis

### Setup (Data Loading)
- **Readiness:** Ready
- **Key Issues:** None -- Polars API verified, `replace` + `cast` works correctly, `null_values=[""]` is correct
- **Dependencies:** Dataset file must exist at `data/telco-customer-churn.csv`

### Step 1 (Build Preprocessor)
- **Readiness:** Ready
- **Key Issues:** None -- Column lists are correct and complete, OrdinalEncoder categories properly ordered
- **Dependencies:** None beyond imports

### Step 2 (Define Classifiers)
- **Readiness:** Ready
- **Key Issues:** None -- All three classifiers correctly configured, `scale_pos_weight` computation correct
- **Dependencies:** `scale_pos_weight` from Setup

### Step 3 (Build Pipelines)
- **Readiness:** Ready
- **Key Issues:** None -- `clone(preprocessor)` correctly ensures independence
- **Dependencies:** Steps 1-2

### Step 4 (Train/Test Split)
- **Readiness:** Ready
- **Key Issues:** Minor -- feature count comment says "~29", actual is 30
- **Dependencies:** Setup (X_pd, y)

### Step 5 (Baseline Training)
- **Readiness:** Ready
- **Key Issues:** None -- Metrics collection is correct, `report["1"]` is the right key format
- **Dependencies:** Steps 3-4

### Step 6 (Save Results)
- **Readiness:** Ready
- **Key Issues:** None -- Directory creation with `exist_ok=True`
- **Dependencies:** Step 5

### Step 7 (GridSearchCV Tuning)
- **Readiness:** Needs Work
- **Key Issues:** Labeled "optional" but Step 8 depends on it. The `pipelines` dict is reused after Step 5 already fitted them -- this is fine because GridSearchCV clones internally.
- **Dependencies:** Steps 3-4

### Step 8 (Evaluate Best Models)
- **Readiness:** Blocked
- **Key Issues:** Crashes if Step 7 is skipped. Otherwise correct.
- **Dependencies:** Step 7 (hard dependency)

### Tests
- **Readiness:** Ready
- **Key Issues:** `tests/` directory must be created first. Fixtures duplicate preprocessor logic rather than importing from main script.
- **Dependencies:** Dataset file, all packages installed

---

## Testing Strategy Assessment

**Coverage:** Good (8 tests)

| Test | What it covers | Assessment |
|---|---|---|
| `test_data_shape` | Data integrity | Good |
| `test_total_charges_nulls` | Null handling | Good |
| `test_target_encoding` | Target encoding | Good |
| `test_class_imbalance_ratio` | Data distribution | Good |
| `test_preprocessor_output_shape` | Feature engineering | Good -- asserts > 20, could be == 30 |
| `test_preprocessor_no_nans` | Imputation | Good |
| `test_pipeline_clones_are_independent` | Architecture | Good -- verifies clone isolation |
| `test_logistic_regression_roc_auc` | End-to-end model quality | Good -- same split as main script |

**Gaps:**
- No tests for RandomForest or XGBoost pipelines (only LogisticRegression tested end-to-end)
- No test that `results/results.csv` is written correctly
- No test for the tuning step (Steps 7-8)
- The independence test logic is somewhat fragile (checking attribute identity with `is not`)

---

## Dependency Graph Validation

**Graph Correctness:** Has Issues

```
Data file (exists) -> Setup -> Step 1 -> Step 2 -> Step 3 -> Step 4 -> Step 5 -> Step 6
                                                                                      |
                                                                              Step 7 (optional?) -> Step 8
```

**Analysis:**
- Execution order is: clear for Steps 1-6
- Blocking dependencies are: properly documented for Steps 1-6
- **Issue:** The `optional` branch creates a broken dependency. Step 8 has a hard dependency on Step 7's `best_estimators` variable. The graph is otherwise correct and well-ordered.

---

## Summary of Changes Needed

**Before execution, address:**

1. **Critical (Must Fix):**
   - [ ] Resolve Step 7/8 dependency -- either make Step 7 mandatory or guard Step 8 with a conditional

2. **Important (Should Fix):**
   - [ ] Add instruction to create `tests/` directory
   - [ ] Add `if __name__ == "__main__":` guard or explicitly state script structure
   - [ ] Clarify that all code blocks concatenate into one file
   - [ ] Add note that script must be run from project root

3. **Optional (Nice to Have):**
   - [ ] Fix feature count comment from "~29" to 30
   - [ ] Rename duplicate "Step 7 Reference" section to "Appendix"
   - [ ] Note `joblib` transitive dependency status

---

## Reviewer Notes

- All code was verified against the actual dataset and installed packages. The Polars `replace` API, sklearn `classification_report` dict key format (string `"1"` not int), and preprocessor output shape (30 features) were all tested.
- The `pyproject.toml` already includes `xgboost>=3.2.0` and `pytest>=9.0.2` (dev), so no package installation steps are needed.
- `joblib` is available as a transitive dependency (version 1.5.3) via scikit-learn, so the import will work.
- The plan is of high quality overall. The critical blocker (Step 7/8 dependency) is the only issue that would cause a runtime failure if the agent follows the "skip Step 7" path. If Steps 7-8 are both included unconditionally, the plan is fully executable as-is.

---

**Note:** This review is advisory only. No changes have been made to the original plan. All suggestions require explicit approval before implementation.
