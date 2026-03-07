import subprocess
import sys
import numpy as np
import polars as pl
import pandas as pd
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
    assert transformed.shape[0] == 7043
    assert transformed.shape[1] == 30  # 3 numeric + 5 binary + 14 service OHE + 7 nominal OHE + 1 passthrough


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
    # p1's preprocessor should be fitted, p2's should still be unfitted
    assert hasattr(p2.named_steps["preprocessor"], "transformers_") is False, \
        "p2's preprocessor should not be fitted after fitting p1 only"
    assert hasattr(p1.named_steps["preprocessor"], "transformers_"), \
        "p1's preprocessor should be fitted after calling fit"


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
