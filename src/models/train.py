from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


PROCESSED_DIR = Path("data/processed")
MODEL_DIR = Path("models")


def load_processed_data():
    """Load the processed training and testing datasets."""

    required_files = [
        PROCESSED_DIR / "X_train.csv",
        PROCESSED_DIR / "X_test.csv",
        PROCESSED_DIR / "y_train.csv",
        PROCESSED_DIR / "y_test.csv",
    ]

    for file_path in required_files:
        if not file_path.exists():
            raise FileNotFoundError(
                f"Required file not found: {file_path}\n"
                "Run python src/features/preprocess.py first."
            )

    X_train = pd.read_csv(PROCESSED_DIR / "X_train.csv")
    X_test = pd.read_csv(PROCESSED_DIR / "X_test.csv")
    y_train = pd.read_csv(PROCESSED_DIR / "y_train.csv").squeeze()
    y_test = pd.read_csv(PROCESSED_DIR / "y_test.csv").squeeze()

    return X_train, X_test, y_train, y_test


def build_pipeline(X_train: pd.DataFrame) -> Pipeline:
    """Create the preprocessing and logistic regression pipeline."""

    categorical_columns = X_train.select_dtypes(
        include=["object"]
    ).columns.tolist()

    numerical_columns = X_train.select_dtypes(
        exclude=["object"]
    ).columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_columns,
            ),
            (
                "numerical",
                StandardScaler(),
                numerical_columns,
            ),
        ]
    )

    model_pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000,
                    random_state=42,
                ),
            ),
        ]
    )

    return model_pipeline


def evaluate_model(model, X_test, y_test):
    """Evaluate the trained model and return its metrics."""

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions),
        "recall": recall_score(y_test, predictions),
        "f1_score": f1_score(y_test, predictions),
        "roc_auc": roc_auc_score(y_test, probabilities),
    }

    print("\n=== Logistic Regression Results ===")
    print(f"Accuracy : {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall   : {metrics['recall']:.4f}")
    print(f"F1-score : {metrics['f1_score']:.4f}")
    print(f"ROC-AUC  : {metrics['roc_auc']:.4f}")

    print("\n=== Classification Report ===")
    print(classification_report(y_test, predictions))

    return metrics


def save_model(model) -> None:
    """Save the trained model pipeline."""

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    model_path = MODEL_DIR / "logistic_regression.joblib"
    joblib.dump(model, model_path)

    print(f"\nModel saved successfully to: {model_path}")


def main() -> None:
    print("Loading processed datasets...")

    X_train, X_test, y_train, y_test = load_processed_data()

    print(f"Training rows: {len(X_train)}")
    print(f"Testing rows : {len(X_test)}")

    print("\nTraining Logistic Regression model...")

    model = build_pipeline(X_train)
    model.fit(X_train, y_train)

    evaluate_model(model, X_test, y_test)
    save_model(model)


if __name__ == "__main__":
    main()