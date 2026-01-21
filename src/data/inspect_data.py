from pathlib import Path

import pandas as pd


DATA_PATH = Path("data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv")


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at {DATA_PATH}. "
            "Place the CSV file inside data/raw."
        )

    df = pd.read_csv(DATA_PATH)

    print("\n=== Dataset Shape ===")
    print(df.shape)

    print("\n=== Column Names ===")
    print(df.columns.tolist())

    print("\n=== First 5 Rows ===")
    print(df.head())

    print("\n=== Data Types ===")
    print(df.dtypes)

    print("\n=== Missing Values ===")
    print(df.isnull().sum())

    print("\n=== Target Distribution ===")
    if "Churn" in df.columns:
        print(df["Churn"].value_counts())
        print(df["Churn"].value_counts(normalize=True) * 100)


if __name__ == "__main__":
    main()