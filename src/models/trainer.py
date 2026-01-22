from typing import Any

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def build_pipeline(
    model: Any,
    X_train: pd.DataFrame,
) -> Pipeline:
    """
    Build a complete preprocessing and machine-learning pipeline.
    """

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
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
                categorical_columns,
            ),
            (
                "numerical",
                StandardScaler(),
                numerical_columns,
            ),
        ],
        remainder="drop",
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model),
        ]
    )

    return pipeline


def train_model(
    model: Any,
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> Pipeline:
    """
    Build and train a complete machine-learning pipeline.
    """

    pipeline = build_pipeline(
        model=model,
        X_train=X_train,
    )

    pipeline.fit(
        X_train,
        y_train,
    )

    return pipeline