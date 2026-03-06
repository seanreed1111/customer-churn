# Plan Review: Telco Customer Churn -- Preprocessing Plan v2: Multi-Classifier Pipelines

**Review Date:** 2026-03-06
**Reviewer:** Claude Code Review Agent
**Plan Location:** `docs/preprocessing_plan_v2.md`

---

## Executive Summary

**Executability Score:** 72/100 - Fair

**Overall Assessment:**
The plan is a well-structured, technically sound document that extends the v1 preprocessing plan to support multi-model comparison using sklearn pipelines. The code snippets are largely correct and demonstrate solid understanding of sklearn's `Pipeline`, `ColumnTransformer`, and `GridSearchCV` APIs. The model comparison table and imbalance-handling strategy are appropriate.

However, the plan has significant executability gaps. It is written as an educational reference document rather than an actionable implementation plan. It does not specify what file(s) an executing agent should create, what the final deliverable looks like, or how to run the result. There is no mention of `uv run python` (the project's package manager), no output file path, no testing strategy, and no success criteria. Steps 6 and 7 (hyperparameter tuning) will take substantial compute time with no guidance on expected duration or how to verify completion. The plan also contains a subtle but important technical issue: the shared `preprocessor` object is reused across all pipelines by reference, which means fitting one pipeline mutates the preprocessor for all others.

**Recommendation:**
- [ ] Ready for execution
- [ ] Ready with minor clarifications
- [x] Requires improvements before execution
- [ ] Requires major revisions

---

## Detailed Analysis

### 1. Accuracy (15/20)

**Score Breakdown:**
- Technical correctness: 3/5
- File path validity: 4/5
- Codebase understanding: 4/5
- Dependency accuracy: 4/5

**Findings:**
- ✅ Strength: Data loading code with `null_values=[""]` matches the CSV format and v1 plan (Setup section).
- ✅ Strength: Column groupings (`numeric_cols`, `binary_cols`, `service_cols`, `nominal_cols`, `passthrough_cols`) are accurate and match the 21-column CSV header exactly (Step 1).
- ✅ Strength: All three classifiers and their imbalance-handling parameters are correctly specified (Step 2).
- ❌ Critical: In Step 3, all three pipelines share the **same `preprocessor` Python object by reference**. When `pipelines["logistic_regression"].fit(X_train, y_train)` runs, it fits the preprocessor in-place. Subsequent pipelines reuse that same already-fitted object. While sklearn `Pipeline.fit()` refits all steps, the shared reference means concurrent or out-of-order access could cause subtle bugs. More importantly, if the loop in Step 5 is ever changed to skip refitting or if `predict` is called on a pipeline that was never fitted, the shared preprocessor could silently use stale state. The plan should either use `clone()` from `sklearn.base` or explicitly note this coupling.
- ⚠️ Issue: The `OrdinalEncoder` categories for `binary_cols` in Step 1 use `[["Female", "Male"]] + [["No", "Yes"]] * (len(binary_cols) - 1)`. This hard-codes the assumption that `gender` is always first in `binary_cols`. If the list order changes, encoding breaks silently.
- ⚠️ Issue: The `classification_report` in Step 5 uses `output_dict=True` and accesses `report["1"]`, but the target `y` is a numpy int8 array. The dictionary keys from `classification_report` will be the string `"1"` only if the labels are integers. This works, but is fragile -- if the target encoding changes, this breaks silently.

**Suggestions:**
1. Use `sklearn.base.clone(preprocessor)` inside the pipeline dict comprehension in Step 3 to avoid shared mutable state.
2. Add a comment in Step 1 noting the ordering dependency between `binary_cols` and the `OrdinalEncoder` categories list.

### 2. Consistency (12/15)

**Score Breakdown:**
- Internal consistency: 4/5
- Naming conventions: 4/5
- Pattern adherence: 4/5

**Findings:**
- ✅ Strength: Naming is consistent throughout -- `preprocessor`, `classifiers`, `pipelines`, `best_estimators` follow a clear convention.
- ✅ Strength: The plan correctly notes it builds on v1 and that Steps 1-5 of v1 are unchanged.
- ⚠️ Issue: V1's Step 5 presents two options for handling "No phone/internet service" values: Option A (consolidate to binary) and Option B (keep three-class with OHE). V1 says "Option B is used in the pipeline below." V2 silently uses Option B as well, but does not explicitly state this choice. An executing agent unfamiliar with v1 might be confused.
- ⚠️ Issue: The step numbering in v2 (Steps 1-8) does not align with v1 (Steps 1-8 as well, but different content). V2 says "Steps 1-5 are unchanged" in the header, but then starts its own Step 1. This creates ambiguity about whether v2's "Step 1" replaces v1's "Step 6" or is independent.

**Suggestions:**
1. Explicitly state that v2's steps replace v1 from Step 6 onward, or use a different numbering scheme (e.g., "Phase A", "Phase B").
2. Add a one-line note in Step 1 confirming Option B is used for service columns.

### 3. Clarity (16/25)

**Score Breakdown:**
- Instruction clarity: 4/7
- Success criteria clarity: 2/7
- Minimal ambiguity: 10/11

**Findings:**
- ✅ Strength: Code snippets are clean, well-commented, and copy-pasteable.
- ✅ Strength: The comparison table ("Key Differences Between the Three Models") is excellent for understanding design choices.
- ❌ Critical: The plan never specifies **what file to create**. Should this be a single `.py` script? A Jupyter notebook? Multiple modules? An executing agent has no target output path.
- ❌ Critical: There are **no success criteria**. How does an agent know execution succeeded? Expected ROC-AUC ranges? Expected output shape? The "sample output" table in Step 5 is labeled as illustrative, not as a pass/fail threshold.
- ⚠️ Issue: The plan never mentions how to run the code. The project uses `uv` as its package manager, so the command should be `uv run python <script>.py`. This is absent.
- ⚠️ Issue: Step 6 ("Swapping a Classifier on a Built Pipeline") is informational/educational rather than a concrete action step. It is unclear whether an executing agent should implement this or skip it.
- ⚠️ Issue: Step 7 (GridSearchCV) has a large search space. For XGBoost alone: 2 * 3 * 3 * 2 = 36 combinations * 5 folds = 180 fits. Total across all models is (8 + 27 + 36) * 5 = 355 fits. The plan does not mention expected runtime or whether this is mandatory vs. optional.

**Suggestions:**
1. Add a "Deliverables" section specifying the output file path (e.g., `src/train.py` or `train_models.py`).
2. Add explicit success criteria: minimum ROC-AUC threshold, expected console output, or a verification step.
3. Add a "How to Run" section: `uv run python train_models.py`.
4. Mark Step 6 as "Reference Only -- do not implement" or integrate it into the main flow.
5. Add expected runtime estimate for Step 7 and mark it as optional or required.

### 4. Completeness (16/25)

**Score Breakdown:**
- All steps present: 8/11
- Context adequate: 4/6
- Edge cases covered: 3/6
- Testing comprehensive: 1/2

**Findings:**
- ✅ Strength: The core ML pipeline from data loading through evaluation is fully specified.
- ✅ Strength: Class imbalance handling is addressed for all three models.
- ❌ Critical: No mention of **saving results or models**. After training and tuning, should the best model be persisted with `joblib`? Should results be written to a CSV? An executing agent has no guidance.
- ⚠️ Issue: No error handling or edge case discussion. What if GridSearchCV fails for one model? What if XGBoost raises a warning about `eval_metric`?
- ⚠️ Issue: No mention of **feature importance extraction** or any post-training analysis, which is a common next step and was likely expected.
- ⚠️ Issue: No validation that the preprocessor produces the expected number of output features. A quick `preprocessor.fit_transform(X_train).shape` check would catch column mismatches.
- ⚠️ Issue: The plan does not discuss the relationship with `generate_plots.py`. That script may use Option A (consolidate service cols to binary). V2 uses Option B (OHE). This inconsistency between the EDA and the modeling pipeline is not acknowledged.
- Minor: No mention of reproducibility concerns beyond `random_state=42`. No discussion of whether to log results or use any experiment tracking.

**Suggestions:**
1. Add a Step 9 for saving results (CSV) and optionally the best model (`joblib.dump`).
2. Add a validation check after preprocessing: print transformed shape and sample.
3. Note the Option A vs. Option B discrepancy with `generate_plots.py`.
4. Add basic error handling guidance for the GridSearchCV loop.

### 5. Executability (13/20)

**Score Breakdown:**
- Agent-executable: 4/8
- Dependencies ordered: 5/6
- Success criteria verifiable: 4/6

**Findings:**
- ✅ Strength: Step ordering is logically correct -- data loading before preprocessing, preprocessing before training, training before evaluation.
- ✅ Strength: All required packages are already in `pyproject.toml` (polars, pandas, scikit-learn, xgboost).
- ❌ Critical: The plan is a reference document, not an implementation spec. An executing agent must make numerous judgment calls: what file to create, whether to include Steps 6-7 or stop at Step 5, whether to save outputs, how to structure imports. This reduces the "zero questions needed" executability significantly.
- ⚠️ Issue: The plan does not specify whether all code blocks should be concatenated into one file or kept separate. The imports are scattered across steps (e.g., `train_test_split` appears in Step 4, `GridSearchCV` in Step 7).

**Suggestions:**
1. Add a preamble section: "Implementation Target: Create `train_models.py` in the project root containing all code from Steps Setup through Step 8."
2. Consolidate all imports at the top of the plan in a single block.
3. Add a "Verification" section with explicit commands to run.

---

## Identified Pain Points

### Critical Blockers
1. **No output file specified** (entire plan): An executing agent does not know what file to create, what to name it, or where to put it.
2. **No success criteria** (Steps 5, 8): No way to verify the plan was executed correctly. No minimum thresholds, no expected output format.
3. **Shared preprocessor object** (Step 3): All pipelines share the same `preprocessor` by reference. While this works in the sequential loop of Step 5, it is a latent bug. Using `clone()` is safer.

### Major Concerns
1. **No "how to run" instructions** (entire plan): Missing `uv run python` command.
2. **No model/result persistence** (after Step 8): Training results and best models are computed but never saved.
3. **Step 6 is ambiguous** -- educational reference vs. implementation step.
4. **GridSearchCV runtime not estimated** (Step 7): Could take many minutes; no guidance on whether this step is mandatory.
5. **Inconsistency with generate_plots.py**: EDA may use Option A for service columns; this plan uses Option B.

### Minor Issues
1. `OrdinalEncoder` categories depend on `binary_cols` list order (Step 1).
2. `classification_report` dict key `"1"` is fragile (Step 5).
3. Sample output table in Step 5 may set misleading expectations about exact values.
4. No consolidated import block -- imports scattered across 8 steps.

---

## Specific Recommendations

### High Priority
1. **Add a Deliverables / Output section**
   - Location: Add before Step 1 or as a new "Step 0"
   - Issue: No target file path specified
   - Suggestion: "Create `train_models.py` in the project root. Run with `uv run python train_models.py`."
   - Impact: Without this, an agent cannot begin implementation.

2. **Add explicit success criteria**
   - Location: After Step 8
   - Issue: No way to verify correct execution
   - Suggestion: "Execution is successful when: (a) all three models print ROC-AUC scores above 0.75, (b) the results DataFrame prints without error, (c) GridSearchCV completes for all three models."
   - Impact: Without this, an agent cannot confirm the plan is done.

3. **Fix shared preprocessor reference**
   - Location: Step 3
   - Issue: Shared mutable object across pipelines
   - Suggestion: `from sklearn.base import clone; pipelines = {name: Pipeline([("preprocessor", clone(preprocessor)), ("classifier", clf)]) for name, clf in classifiers.items()}`
   - Impact: Prevents subtle bugs in any non-sequential usage pattern.

### Medium Priority
4. **Add model persistence step**
   - Location: New Step 9
   - Issue: Results are computed but lost when script exits
   - Suggestion: Save `results_df` to CSV and best model with `joblib.dump`.
   - Impact: Makes the training run reproducible and useful downstream.

5. **Clarify Step 6 intent**
   - Location: Step 6
   - Issue: Reads as documentation, not an action step
   - Suggestion: Either mark it as "Reference: not part of the main script" or remove it.
   - Impact: Reduces agent confusion about what to implement.

6. **Add runtime estimate for GridSearchCV**
   - Location: Step 7
   - Issue: No expectation setting for compute time
   - Suggestion: "Expected runtime: 2-5 minutes on a modern laptop."
   - Impact: Prevents agents from assuming the script is stuck.

### Low Priority
7. **Consolidate imports at the top**
   - Location: All steps
   - Issue: Imports scattered across steps
   - Suggestion: Provide a single import block at the start.
   - Impact: Cleaner implementation.

8. **Note Option B choice explicitly**
   - Location: Step 1
   - Issue: Silent assumption about service column handling
   - Suggestion: Add one line: "Using Option B from v1 (three-class OHE for service columns)."
   - Impact: Clarity for agents unfamiliar with v1.

---

## Phase-by-Phase Analysis

### Setup: Shared Data Loading
- **Readiness:** Ready
- **Key Issues:** None. Code is correct and matches v1.
- **Dependencies:** Requires `data/telco-customer-churn.csv` (confirmed present).

### Step 1: Build Shared Preprocessor
- **Readiness:** Needs Work
- **Key Issues:**
  - OrdinalEncoder categories list is order-dependent on `binary_cols` (fragile).
  - No validation step to confirm transformer output shape.
- **Dependencies:** Depends on Setup. Properly ordered.

### Step 2: Define Classifiers
- **Readiness:** Ready
- **Key Issues:** None. All classifiers and parameters are correct.
- **Dependencies:** Depends on `scale_pos_weight` from Setup. Properly ordered.

### Step 3: Build Pipelines
- **Readiness:** Needs Work
- **Key Issues:**
  - Shared `preprocessor` object passed by reference to all pipelines.
- **Dependencies:** Depends on Steps 1 and 2. Properly ordered.

### Step 4: Train/Test Split
- **Readiness:** Ready
- **Key Issues:** None. Standard stratified split.
- **Dependencies:** Depends on Setup (`X_pd`, `y`). Properly ordered.

### Step 5: Train and Compare
- **Readiness:** Ready
- **Key Issues:**
  - `report["1"]` key is fragile but functional.
  - Sample output may mislead about exact values.
- **Dependencies:** Depends on Steps 3 and 4. Properly ordered.

### Step 6: Swapping Classifiers
- **Readiness:** Blocked (ambiguous intent)
- **Key Issues:** Not clear if this is an action step or documentation.
- **Dependencies:** N/A.

### Step 7: Hyperparameter Tuning
- **Readiness:** Needs Work
- **Key Issues:**
  - No runtime estimate.
  - Large search space (355 total fits).
- **Dependencies:** Depends on Steps 3 and 4. Properly ordered.

### Step 8: Evaluate Best Estimators
- **Readiness:** Ready
- **Key Issues:** Minimal -- just prints AUC scores. No persistence.
- **Dependencies:** Depends on Step 7. Properly ordered.

---

## Testing Strategy Assessment

**Coverage:** Poor

**Unit Testing:**
- No unit tests are specified or suggested.

**Integration Testing:**
- No integration testing plan. The entire pipeline is tested only by running end-to-end.

**Manual Testing:**
- The plan implies manual verification via `print(results_df)` in Step 5 and print statements in Step 8, but provides no expected output ranges or assertions.

**Gaps:**
- No `assert` statements to validate intermediate results (e.g., transformed data shape, no NaNs after preprocessing).
- No smoke test for individual pipeline components.
- No guidance on what to do if a model underperforms expectations.

---

## Dependency Graph Validation

**Graph Correctness:** Valid

**Analysis:**
- Execution order is clear: Setup -> Step 1 -> Step 2 -> Step 3 -> Step 4 -> Step 5 -> Step 7 -> Step 8.
- Step 6 is a standalone reference and has no downstream dependents.
- All data dependencies flow correctly: `X_pd` and `y` from Setup feed into Steps 3-5; `scale_pos_weight` from Setup feeds into Step 2.
- No circular dependencies.
- No parallelization opportunities (sequential by nature).

**Issues:**
- Step 6 is orphaned in the dependency graph -- it neither depends on nor feeds into other steps in the main flow.

---

## Summary of Changes Needed

**Before execution, address:**

1. **Critical (Must Fix):**
   - [ ] Add output file specification (target filename and location)
   - [ ] Add success criteria with verifiable conditions
   - [ ] Add "how to run" instruction using `uv run python`
   - [ ] Use `clone(preprocessor)` in Step 3 pipeline dict comprehension

2. **Important (Should Fix):**
   - [ ] Add model/result saving step (Step 9)
   - [ ] Clarify Step 6 as reference-only or remove it
   - [ ] Add runtime estimate for Step 7 GridSearchCV
   - [ ] Note Option B choice for service columns explicitly
   - [ ] Acknowledge inconsistency with `generate_plots.py` approach

3. **Optional (Nice to Have):**
   - [ ] Consolidate all imports into a single block
   - [ ] Add shape validation after preprocessing
   - [ ] Add basic assertions as smoke tests
   - [ ] Add feature importance extraction as a follow-up step

---

## Reviewer Notes

This plan reads as a high-quality educational document or technical reference. The code is well-written and the explanations are clear. However, it falls short as an *implementation specification* that an autonomous agent could execute without asking questions. The three critical gaps -- no target file, no run command, no success criteria -- are the primary reasons the score lands at 72 rather than in the 85+ range.

The shared preprocessor issue (Step 3) is technically not a bug in the exact sequential flow presented, because `Pipeline.fit()` refits all steps. However, it represents a design smell that would cause real bugs if the code were refactored (e.g., fitting only one pipeline and predicting with another). Using `clone()` is a one-line fix with no downsides.

The plan would benefit from a brief "Implementation Checklist" at the top that specifies: (1) create file X, (2) paste all code blocks in order, (3) run with `uv run python X`, (4) verify output matches criteria Y. This would transform it from a reference document into an executable specification.

---

**Note:** This review is advisory only. No changes have been made to the original plan. All suggestions require explicit approval before implementation.
