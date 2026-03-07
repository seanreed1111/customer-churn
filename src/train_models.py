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

RUN_TUNING = True

if __name__ == "__main__":
    df = pl.read_csv("data/telco-customer-churn.csv", null_values=[""])
    df = df.drop("customerID")
    df = df.with_columns(
        pl.col("Churn").replace({"Yes": 1, "No": 0}).cast(pl.Int8).alias("Churn")
    )

    X_pd = df.drop("Churn").to_pandas()
    y    = df["Churn"].to_numpy()

    neg, pos = (y == 0).sum(), (y == 1).sum()
    scale_pos_weight = neg / pos   # ≈ 2.77

    numeric_cols     = ["tenure", "MonthlyCharges", "TotalCharges"]
    binary_cols      = ["gender", "Partner", "Dependents", "PhoneService", "PaperlessBilling"]
    passthrough_cols = ["SeniorCitizen"]
    service_cols     = [
        "MultipleLines",
        "OnlineSecurity", "OnlineBackup", "DeviceProtection",
        "TechSupport", "StreamingTV", "StreamingMovies",
    ]
    nominal_cols     = ["InternetService", "Contract", "PaymentMethod"]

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

    pipelines = {
        name: Pipeline([
            ("preprocessor", make_preprocessor(PREPROCESSOR_DROP[name])),
            ("classifier", clf),
        ])
        for name, clf in classifiers.items()
    }

    X_train, X_test, y_train, y_test = train_test_split(
        X_pd, y,
        test_size=0.2,
        stratify=y,
        random_state=42,
    )

    n_features_lr   = make_preprocessor("first").fit_transform(X_train).shape[1]
    n_features_tree = make_preprocessor(None).fit_transform(X_train).shape[1]
    print(f"Preprocessed feature counts — LR: {n_features_lr} (expected 30), trees: {n_features_tree} (expected 40)")
    assert n_features_lr   == 30, f"LR preprocessor: expected 30 features, got {n_features_lr}"
    assert n_features_tree == 40, f"Tree preprocessor: expected 40 features, got {n_features_tree}"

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

    pathlib.Path("results").mkdir(exist_ok=True)
    results_df.to_csv("results/results.csv")
    print("Baseline results saved to results/results.csv")

    best_baseline_name = results_df["roc_auc"].idxmax()
    pathlib.Path("results/models").mkdir(parents=True, exist_ok=True)
    joblib.dump(
        pipelines[best_baseline_name],
        f"results/models/best_model_{best_baseline_name}.pkl",
    )
    print(f"Best baseline model ({best_baseline_name}) saved to "
          f"results/models/best_model_{best_baseline_name}.pkl")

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
