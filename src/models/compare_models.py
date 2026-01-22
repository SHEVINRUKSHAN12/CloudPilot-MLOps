from pathlib import Path
from time import perf_counter
import json
import platform

import joblib
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.models.evaluate import evaluate_model
from src.models.trainer import train_model
from src.tracking.mlflow_tracker import (
    initialize_experiment,
    log_model_run,
)


PROCESSED_DATA_DIR = Path("data/processed")
MODELS_DIR = Path("models")
METRICS_DIR = Path("reports/metrics")

SELECTION_METRIC = "f1_score"


def load_processed_data():
    """Load the processed training and testing datasets."""

    required_files = {
        "X_train": PROCESSED_DATA_DIR / "X_train.csv",
        "X_test": PROCESSED_DATA_DIR / "X_test.csv",
        "y_train": PROCESSED_DATA_DIR / "y_train.csv",
        "y_test": PROCESSED_DATA_DIR / "y_test.csv",
    }

    for name, path in required_files.items():
        if not path.exists():
            raise FileNotFoundError(
                f"{name} file was not found at {path}. "
                "Run python src/features/preprocess.py first."
            )

    X_train = pd.read_csv(required_files["X_train"])
    X_test = pd.read_csv(required_files["X_test"])
    y_train = pd.read_csv(required_files["y_train"]).squeeze("columns")
    y_test = pd.read_csv(required_files["y_test"]).squeeze("columns")

    return X_train, X_test, y_train, y_test


def get_models() -> dict:
    """Return the machine-learning models used for comparison."""

    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            random_state=42,
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=8,
            min_samples_split=10,
            random_state=42,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            min_samples_split=5,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
        "Support Vector Machine": SVC(
            kernel="rbf",
            probability=True,
            class_weight="balanced",
            random_state=42,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=250,
            learning_rate=0.05,
            max_depth=5,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1,
        ),
    }


def display_metrics(model_name: str, metrics: dict) -> None:
    """Print one model's evaluation results."""

    print("\n" + "-" * 58)
    print(model_name)
    print("-" * 58)
    print(f"Accuracy     : {metrics['accuracy']:.4f}")
    print(f"Precision    : {metrics['precision']:.4f}")
    print(f"Recall       : {metrics['recall']:.4f}")
    print(f"F1-score     : {metrics['f1_score']:.4f}")
    print(f"ROC-AUC      : {metrics['roc_auc']:.4f}")
    print(
        f"Training time: "
        f"{metrics['training_time_seconds']:.2f} seconds"
    )


def save_results(results: list[dict]) -> pd.DataFrame:
    """Save model-comparison metrics as a CSV file."""

    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by=SELECTION_METRIC,
        ascending=False,
    ).reset_index(drop=True)

    output_path = METRICS_DIR / "model_comparison.csv"
    results_df.to_csv(output_path, index=False)

    print(f"\nComparison report saved to: {output_path}")

    return results_df


def save_best_model(
    trained_models: dict,
    results_df: pd.DataFrame,
) -> None:
    """Save the best model and its metadata."""

    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    best_model_name = results_df.iloc[0]["model"]
    best_model = trained_models[best_model_name]

    model_path = MODELS_DIR / "best_model.joblib"
    joblib.dump(best_model, model_path)

    best_result = results_df.iloc[0].to_dict()

    metadata = {
        "best_model": best_model_name,
        "selection_metric": SELECTION_METRIC,
        "python_version": platform.python_version(),
        "scikit_learn_version": sklearn.__version__,
        "metrics": {
            key: float(value)
            for key, value in best_result.items()
            if key != "model"
        },
    }

    metadata_path = MODELS_DIR / "best_model_metadata.json"

    with metadata_path.open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4)

    print("\n" + "=" * 58)
    print("BEST MODEL")
    print("=" * 58)
    print(f"Model            : {best_model_name}")
    print(
        f"Selection metric : {SELECTION_METRIC} "
        f"({best_result[SELECTION_METRIC]:.4f})"
    )
    print(f"Model saved to   : {model_path}")
    print(f"Metadata saved to: {metadata_path}")


def main() -> None:
    """Run the complete multi-model training workflow."""

    initialize_experiment()

    print("=" * 58)
    print("CLOUDPILOT MLOPS - MULTI-MODEL COMPARISON")
    print("=" * 58)

    X_train, X_test, y_train, y_test = load_processed_data()

    print(f"\nTraining rows: {len(X_train)}")
    print(f"Testing rows : {len(X_test)}")

    models = get_models()
    trained_models = {}
    results = []

    for model_name, model in models.items():
        print(f"\nTraining {model_name}...")

        start_time = perf_counter()

        trained_pipeline = train_model(
            model=model,
            X_train=X_train,
            y_train=y_train,
        )

        training_time = perf_counter() - start_time

        metrics = evaluate_model(
            model=trained_pipeline,
            X_test=X_test,
            y_test=y_test,
        )

        metrics["training_time_seconds"] = training_time

        log_model_run(
            model_name=model_name,
            model=trained_pipeline,
            metrics=metrics,
            training_time=training_time,
        )

        display_metrics(model_name, metrics)

        trained_models[model_name] = trained_pipeline

        results.append(
            {
                "model": model_name,
                **metrics,
            }
        )

    results_df = save_results(results)

    print("\n" + "=" * 58)
    print("MODEL RANKING")
    print("=" * 58)

    print(
        results_df[
            [
                "model",
                "accuracy",
                "precision",
                "recall",
                "f1_score",
                "roc_auc",
                "training_time_seconds",
            ]
        ].to_string(index=False)
    )

    save_best_model(
        trained_models=trained_models,
        results_df=results_df,
    )


if __name__ == "__main__":
    main()