# Plan Review: Model-Specific Preprocessors

**Review Date:** 2026-03-06
**Reviewer:** Claude Code Review Agent
**Plan Location:** `plan/future-plans/2026-03-06-model-specific-preprocessors.md`

---

## Executive Summary

**Executability Score:** 81/100 - Good

**Overall Assessment:**
This is a well-structured, narrowly scoped plan that makes four targeted edits to a single file. The plan demonstrates strong understanding of the codebase and provides exact before/after code blocks with verified line numbers. The feature count derivation table is a standout — it independently verifies the expected 30 vs 40 feature counts.

However, there is one **critical blocker**: the plan assumes `results/results_tuned.csv` exists for backup in Phase 2, but this file does NOT currently exist on disk. The plan includes a conditional ("skip if not exists") but Phase 3's comparison script has no corresponding fallback and will crash with `FileNotFoundError`.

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
- ✅ OHE `drop='first'` vs `drop=None` rationale is technically correct
- ✅ Feature count math (30 vs 40) verified against actual column definitions
- ✅ Line number references (5, 41-65, 88-94, 103-105) all match actual source
- ✅ Correctly identifies `clone` as removable and `score_new_data.py` as unaffected
- ⚠️ `results/results_tuned.csv` is referenced as existing but does not exist on disk
- ⚠️ No mention of grid search runtime (XGBoost alone: 36 combos × 5 folds = 180 fits)

**Suggestions:**
1. Add a pre-edit step to generate baseline results, or reorder phases (see Recommendations R1/R4)
2. Add runtime estimate note to Phase 2.2

### 2. Consistency (14/15)

**Score Breakdown:**
- Internal consistency: 4/5
- Naming conventions: 5/5
- Pattern adherence: 5/5

**Findings:**
- ✅ `make_preprocessor`, `PREPROCESSOR_DROP`, `results_tuned_v5.csv` naming is clear and consistent
- ✅ Code style matches existing conventions (indentation, dict comprehension, assertion pattern)
- ⚠️ Phase 2 says "skip if not exists" but Phase 3 has no corresponding fallback — inconsistent error handling

### 3. Clarity (23/25)

**Score Breakdown:**
- Instruction clarity: 7/7
- Success criteria clarity: 6/7
- Minimal ambiguity: 10/11

**Findings:**
- ✅ Each change has exact before/after code blocks with line references — mechanically applicable
- ✅ "What We're NOT Doing" section eliminates scope ambiguity
- ✅ Decision Log explains rationale for each design choice
- ⚠️ Phase 3 success criteria say tree model deltas "should be >= 0" but grid search variance could produce small negatives even with correct changes
- ⚠️ Minor: doesn't specify whether blank line should remain after removing `clone` import

### 4. Completeness (21/25)

**Score Breakdown:**
- All steps present: 9/11
- Context adequate: 5/6
- Edge cases covered: 5/6
- Testing comprehensive: 2/2

**Findings:**
- ✅ Feature count derivation table independently verifies expected values
- ✅ Testing strategy includes syntax check, in-script assertions, and grep verification
- ❌ Missing: handling for Phase 3 when `results_tuned_v5.csv` doesn't exist
- ⚠️ Missing: no git commit / branch management step after changes
- ⚠️ Missing: no approximate runtime estimate for full grid search

### 5. Executability (17/20)

**Score Breakdown:**
- Agent-executable: 6/8
- Dependencies ordered: 6/6
- Success criteria verifiable: 5/6

**Findings:**
- ✅ Phase 1 edits are precise and mechanical — any agent can apply them
- ✅ Dependencies are strictly sequential, clearly documented
- ✅ Success criteria are programmatically verifiable (syntax check, grep, assertions)
- ❌ Phase 2 `cp` command will error if file doesn't exist (exit code 1)
- ❌ Phase 3 comparison script will crash with `FileNotFoundError`
- ⚠️ "Investigate if negative delta" guidance is subjective, not automatable

---

## Identified Pain Points

### Critical Blockers
1. **`results/results_tuned.csv` does not exist on disk.** Phase 2 step 2.1 (`cp results/results_tuned.csv results/results_tuned_v5.csv`) will fail. Phase 3 comparison script will crash with `FileNotFoundError`. The entire comparison workflow is broken without this file. **Fix:** Either generate baseline before editing (see R1/R4), or make Phase 3 conditional (see R2).

### Major Concerns
1. **No fallback path in Phase 3.** If Phase 2.1 is skipped (no old results to back up), Phase 3 will fail. The plan needs an explicit conditional block or alternative comparison approach.

### Minor Issues
1. **No runtime estimate.** Grid search across 3 models could take 10-30 minutes. An agent should know this is expected behavior, not a hang.
2. **Phase 3 delta interpretation.** Small negative deltas (< 0.005) should be explicitly called out as acceptable due to grid search variance.
3. **No git commit step.** The plan doesn't mention committing changes on the `feat/multi-classifier-pipelines-v5` branch.
4. **Blank line after `clone` import removal.** Trivial cosmetic issue.

---

## Specific Recommendations

### High Priority

1. **R1: Add a pre-edit baseline generation step**
   - Location: Before Phase 1 (new Phase 0)
   - Issue: `results/results_tuned.csv` doesn't exist; no baseline to compare against
   - Suggestion: Add step to run unmodified `train_models.py` first:
     ```bash
     if [ ! -f results/results_tuned.csv ]; then
         echo "Generating baseline results before modification..."
         uv run python src/train_models.py
     fi
     cp results/results_tuned.csv results/results_tuned_v5.csv
     ```
   - Impact: Enables the entire Phase 3 comparison workflow

2. **R2: Make Phase 3 conditional**
   - Location: Phase 3, step 3.1
   - Issue: Comparison crashes if backup file is missing
   - Suggestion: Add existence check in the comparison script:
     ```python
     import os
     if not os.path.exists('results/results_tuned_v5.csv'):
         print('No previous results to compare - skipping')
     else:
         # existing comparison code
     ```
   - Impact: Prevents agent from hitting unrecoverable error

### Medium Priority

3. **R3: Add runtime expectation**
   - Location: Phase 2, step 2.2
   - Issue: No mention of how long grid search takes
   - Suggestion: Add note: "Full grid search may take 10-30 minutes. This is expected."
   - Impact: Prevents agent from interpreting long runtime as a problem

### Low Priority

4. **R4: Alternative — Reorder phases entirely**
   - Location: Plan structure
   - Issue: Same as R1
   - Suggestion: Phase 0 (run baseline) → Phase 1 (backup) → Phase 2 (edit) → Phase 3 (retrain) → Phase 4 (compare)
   - Impact: Cleaner flow but larger structural change to the plan

5. **R5: Soften delta success criteria**
   - Location: Phase 3 success criteria
   - Issue: "should be >= 0" is not guaranteed due to grid search variance
   - Suggestion: Change to "small negative deltas (< 0.005) are acceptable"
   - Impact: More realistic expectations

---

## Phase-by-Phase Analysis

### Phase 1: Refactor Preprocessor in train_models.py
- **Score:** 23/25
- **Readiness:** Ready
- **Key Issues:**
  - All four edits are precise with exact before/after blocks
  - Line references verified against actual source — all correct
  - Factory pattern and PREPROCESSOR_DROP mapping are clean
  - Minor: blank line after clone import removal unspecified
- **Dependencies:** None (correct)
- **Success Criteria:** Clear and verifiable (syntax check, grep checks)

### Phase 2: Back Up Old Results and Retrain
- **Score:** 17/25
- **Readiness:** Needs Work
- **Key Issues:**
  - `cp` command will fail because source file doesn't exist (Critical)
  - "Skip if not exists" is prose-only — no concrete conditional command provided
  - Retraining step itself is straightforward
  - No runtime estimate for grid search
- **Dependencies:** Phase 1 (correct)
- **Success Criteria:** First criterion ("backup exists") cannot be met without fix

### Phase 3: Compare Results
- **Score:** 16/25
- **Readiness:** Blocked (depends on broken Phase 2)
- **Key Issues:**
  - Comparison one-liner is clean and correct Python
  - No error handling for missing `results_tuned_v5.csv`
  - Will crash with FileNotFoundError if Phase 2.1 was skipped
  - Delta interpretation could be more nuanced
- **Dependencies:** Phase 2 (correct, but Phase 2 output may not exist)
- **Success Criteria:** "Tree model deltas >= 0" is not guaranteed

---

## Testing Strategy Assessment

**Coverage:** Good

**Unit Testing:**
- Syntax check via `ast.parse` — good smoke test
- In-script feature count assertions (30/40) — runtime validation
- ROC-AUC threshold assertion (> 0.75) — quality gate

**Integration Testing:**
- `grep` checks for `clone` removal — concrete verification
- Full script execution as integration test

**Manual Testing:**
- Diff review before running — catches typos
- Comparison table inspection — validates improvement

**Gaps:**
- No test that `PREPROCESSOR_DROP` keys match `classifiers` keys (typo would cause `KeyError`)
- No integration test that saved model can be loaded by `score_new_data.py`
- No test for the case where baseline results don't exist

---

## Dependency Graph Validation

**Graph Correctness:** Valid (with caveat)

**Analysis:**
- Execution order is: clear and strictly sequential
- Parallelization opportunities are: correctly identified as none
- Blocking dependencies are: properly documented

**Issues:**
- Implicit dependency: Phase 3 depends on Phase 2.1 actually producing `results_tuned_v5.csv`, which may not happen if the source file doesn't exist. This creates a "soft" broken dependency.

---

## Summary of Changes Needed

**Before execution, address:**

1. **Critical (Must Fix):**
   - [ ] Add baseline generation step before editing code (R1), OR make Phase 3 conditional (R2)
   - [ ] Provide concrete conditional command for Phase 2.1 (not just prose "skip if not exists")

2. **Important (Should Fix):**
   - [ ] Add runtime estimate for grid search in Phase 2.2 (R3)
   - [ ] Soften Phase 3 delta success criteria to allow small negatives (R5)

3. **Optional (Nice to Have):**
   - [ ] Add git commit step after Phase 2
   - [ ] Specify blank line handling after clone import removal

---

## Reviewer Notes

This is a high-quality plan for a simple, well-scoped change. The technical content is accurate, the code diffs are exact and verified against the actual source, and the feature-count derivation table is a model of thoroughness. The Decision Log is particularly valuable — it documents not just what was chosen but what was considered and why.

The single critical issue — assuming a file exists that doesn't — is easily fixable. The simplest approach is to add a "Phase 0" that runs the unmodified script to generate baseline results before any edits are applied. With that fix applied, this plan would score in the 90+ range and be immediately ready for execution.

---

**Note:** This review is advisory only. No changes have been made to the original plan. All suggestions require explicit approval before implementation.
