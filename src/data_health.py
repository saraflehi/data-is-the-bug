from __future__ import annotations

import pandas as pd


def load_data_file(filepath: str) -> pd.DataFrame:
    """Load dataset from CSV file."""
    return pd.read_csv(filepath)


def compute_numeric_statistics(
    dataset: pd.DataFrame, feature_names: list[str]
) -> pd.DataFrame:
    """Calculate mean and standard deviation for numeric features."""
    return dataset[feature_names].agg(["mean", "std"])


def compute_categorical_frequencies(
    dataset: pd.DataFrame, feature_name: str
) -> pd.Series:
    """Calculate normalized frequency distribution for a categorical feature."""
    return dataset[feature_name].value_counts(normalize=True)


def analyze_numeric_drift(
    baseline: pd.DataFrame, production: pd.DataFrame
) -> None:
    """Analyze and report drift in numeric features."""
    numeric_features = {
        "age": "years",
        "income": "monthly income",
        "tenure_months": "months",
    }

    print("=== Numeric Feature Drift Analysis ===")

    baseline_stats = compute_numeric_statistics(
        baseline, list(numeric_features.keys())
    )
    production_stats = compute_numeric_statistics(
        production, list(numeric_features.keys())
    )

    for feature, unit in numeric_features.items():
        baseline_mean = baseline_stats.loc["mean", feature]
        production_mean = production_stats.loc["mean", feature]
        drift = production_mean - baseline_mean

        print(
            f"{feature}: baseline_mean={baseline_mean:.2f}, "
            f"production_mean={production_mean:.2f}, "
            f"drift={drift:.2f} {unit}"
        )


def analyze_categorical_drift(
    baseline: pd.DataFrame, production: pd.DataFrame
) -> None:
    """Analyze and report drift in categorical feature distributions."""
    categorical_features = ["region", "plan"]

    print("\n=== Categorical Distribution Drift Analysis ===")

    for feature in categorical_features:
        print(f"\nFeature: {feature}")

        baseline_dist = compute_categorical_frequencies(baseline, feature)
        production_dist = compute_categorical_frequencies(production, feature)

        comparison_table = pd.concat(
            [baseline_dist, production_dist],
            axis=1,
            keys=["baseline", "production"],
        ).fillna(0)

        print(comparison_table)


def main() -> None:
    """Main execution function for data health checks."""
    baseline_data = load_data_file("../data/clean.csv")
    production_data = load_data_file("../data/drifted.csv")

    analyze_numeric_drift(baseline_data, production_data)
    analyze_categorical_drift(baseline_data, production_data)


if __name__ == "__main__":
    main()
