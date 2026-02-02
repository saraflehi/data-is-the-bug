from __future__ import annotations

import pandas as pd
from typing import List


def load_data_file(filepath: str) -> pd.DataFrame:
    """Load dataset from CSV file."""
    return pd.read_csv(filepath)


def numeric_statistics(
    dataset: pd.DataFrame, feature_names: List[str]
) -> pd.DataFrame:
    """
    Calculate summary statistics for numeric features.
    Returns mean and standard deviation.
    """
    return dataset[feature_names].describe().loc[["mean", "std"]]


def categorical_frequencies(
    dataset: pd.DataFrame, feature_name: str
) -> pd.Series:
    """Calculate normalized frequency distribution for categorical feature."""
    return dataset[feature_name].value_counts(normalize=True)


def analyze_numeric_drift(
    baseline: pd.DataFrame, production: pd.DataFrame
) -> None:
    """Analyze and report drift in numeric features."""
    numeric_features = ["age", "income", "tenure_months"]

    print("=== Numeric Feature Drift Analysis ===")

    baseline_stats = numeric_statistics(baseline, numeric_features)
    production_stats = numeric_statistics(production, numeric_features)

    for feature in numeric_features:
        baseline_mean = baseline_stats.loc["mean", feature]
        production_mean = production_stats.loc["mean", feature]
        diff = production_mean - baseline_mean

        print(
            f"{feature}: "
            f"baseline_mean={baseline_mean:.2f}, "
            f"production_mean={production_mean:.2f}, "
            f"drift={diff:.2f}"
        )


def analyze_categorical_drift(
    baseline: pd.DataFrame, production: pd.DataFrame
) -> None:
    """Analyze and report drift in categorical features."""
    categorical_features = ["region", "plan"]

    print("\n=== Categorical Distribution Drift Analysis ===")

    for feature in categorical_features:
        print(f"\nFeature: {feature}")

        baseline_dist = categorical_frequencies(baseline, feature)
        production_dist = categorical_frequencies(production, feature)

        comparison = pd.concat(
            [baseline_dist, production_dist],
            axis=1,
            keys=["baseline", "production"],
        ).fillna(0)

        print(comparison)


def main() -> None:
    baseline_data = load_data_file("../data/clean.csv")
    production_data = load_data_file("../data/drifted.csv")


    analyze_numeric_drift(baseline_data, production_data)
    analyze_categorical_drift(baseline_data, production_data)


if __name__ == "__main__":
    main()
