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
