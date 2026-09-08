from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler
)

INPUT_PATH = Path(
    "standard_feature_vector_dataset_500users.csv"
)
RESULTS_PATH = Path(
    "feature_vector_reduced_test_results.csv"
)

PREDICTIONS_PATH = Path(
    "feature_vector_reduced_test_predictions.csv"
)

SPLIT_PATH = Path(
    "feature_vector_reduced_user_split.csv"
)

THRESHOLD_SEARCH_PATH = Path(
    "feature_vector_reduced_threshold_search.csv"
)

RANDOM_SEED = 42

THRESHOLDS = np.arange(
    0.05,
    0.951,
    0.01
)


# Kategorik feature'lar one-hot encoding'e girecek.
CATEGORICAL_FEATURES = [
    "candidate_first_category",
]


# Sayısal feature'lar standardize edilecek.

NUMERICAL_FEATURES = [
    # Candidate video
    "candidate_duration_seconds",

    # General user behavior
    "history_click_rate",
    "history_long_view_rate",
    "recent_5_click_rate",
    "recent_5_long_view_rate",

    # Candidate–history relationship
    "same_first_category_count",
    "same_first_category_click_rate",
    "same_first_category_long_view_rate"
]

def calculate_metrics(
    actual: pd.Series,
    predicted: np.ndarray
) -> dict:
    return {
        "accuracy": accuracy_score(
            actual,
            predicted
        ),
        "balanced_accuracy": (
            balanced_accuracy_score(
                actual,
                predicted
            )
        ),
        "precision": precision_score(
            actual,
            predicted,
            zero_division=0
        ),
        "recall": recall_score(
            actual,
            predicted,
            zero_division=0
        ),
        "f1": f1_score(
            actual,
            predicted,
            zero_division=0
        )
    }


def build_model() -> Pipeline:
    """
    Create a fresh preprocessing and
    Logistic Regression pipeline.
    """

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(
                    handle_unknown="ignore"
                ),
                CATEGORICAL_FEATURES
            ),
            (
                "numerical",
                StandardScaler(),
                NUMERICAL_FEATURES
            )
        ],
        remainder="drop"
    )

    model = Pipeline(
        steps=[
            (
                "preprocessor",
                preprocessor
            ),
            (
                "classifier",
                LogisticRegression(
                    max_iter=2000,
                    random_state=RANDOM_SEED
                )
            )
        ]
    )

    return model


def find_best_threshold(
    actual: pd.Series,
    probabilities: np.ndarray,
    target_name: str
) -> tuple[float, pd.DataFrame]:
    """
    Select the threshold using validation data.

    Primary criterion:
    balanced accuracy

    Tie-breakers:
    F1 and accuracy
    """

    rows = []

    for threshold in THRESHOLDS:
        predicted = (
            probabilities >= threshold
        ).astype(int)

        metrics = calculate_metrics(
            actual=actual,
            predicted=predicted
        )

        rows.append({
            "target": target_name,
            "threshold": float(threshold),
            **metrics
        })

    search_df = pd.DataFrame(rows)

    best_row = (
        search_df
        .sort_values(
            by=[
                "balanced_accuracy",
                "f1",
                "accuracy"
            ],
            ascending=[
                False,
                False,
                False
            ]
        )
        .iloc[0]
    )

    return (
        float(best_row["threshold"]),
        search_df
    )


def evaluate_test_set(
    actual: pd.Series,
    probabilities: np.ndarray,
    threshold: float,
    target_name: str
) -> tuple[dict, np.ndarray]:
    predicted = (
        probabilities >= threshold
    ).astype(int)

    metrics = calculate_metrics(
        actual=actual,
        predicted=predicted
    )

    tn, fp, fn, tp = confusion_matrix(
        actual,
        predicted,
        labels=[0, 1]
    ).ravel()

    result = {
        "target": target_name,
        "threshold": threshold,
        **metrics,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp)
    }

    return result, predicted


def print_distribution(
    name: str,
    subset_df: pd.DataFrame
) -> None:
    print(
        f"\n{name} rows:",
        len(subset_df)
    )

    print(
        f"{name} click positive rate:",
        round(
            subset_df["actual_click"].mean(),
            4
        )
    )

    print(
        f"{name} long-view positive rate:",
        round(
            subset_df[
                "actual_long_view"
            ].mean(),
            4
        )
    )


def main():
    df = pd.read_csv(INPUT_PATH)

    required_columns = (
        [
            "user_id",
            "actual_click",
            "actual_long_view"
        ]
        + CATEGORICAL_FEATURES
        + NUMERICAL_FEATURES
    )

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    if not df["user_id"].is_unique:
        raise ValueError(
            "Each user must have exactly one row "
            "in this experiment."
        )

    df = df.dropna(
        subset=required_columns
    ).copy()

    print(
        "Total usable rows:",
        len(df)
    )

    # -----------------------------------------
    # Train: 60% = 300 users
    # Validation: 20% = 100 users
    # Test: 20% = 100 users
    #
    # Stratification is based on click so that
    # click class proportions remain similar.
    # Long-view is strongly related to click in
    # this dataset, so its distribution is also
    # expected to remain reasonably stable.
    # -----------------------------------------

    train_df, temporary_df = train_test_split(
        df,
        test_size=0.40,
        random_state=RANDOM_SEED,
        stratify=df["actual_click"]
    )

    validation_df, test_df = train_test_split(
        temporary_df,
        test_size=0.50,
        random_state=RANDOM_SEED,
        stratify=temporary_df[
            "actual_click"
        ]
    )

    print_distribution(
        "Training",
        train_df
    )

    print_distribution(
        "Validation",
        validation_df
    )

    print_distribution(
        "Test",
        test_df
    )

    split_df = pd.concat(
        [
            train_df[
                ["user_id"]
            ].assign(split="train"),

            validation_df[
                ["user_id"]
            ].assign(split="validation"),

            test_df[
                ["user_id"]
            ].assign(split="test")
        ],
        ignore_index=True
    )

    split_df.to_csv(
        SPLIT_PATH,
        index=False
    )

    feature_columns = (
        CATEGORICAL_FEATURES
        + NUMERICAL_FEATURES
    )

    X_train = train_df[
        feature_columns
    ]

    X_validation = validation_df[
        feature_columns
    ]

    X_test = test_df[
        feature_columns
    ]

    final_results = []
    threshold_searches = []

    prediction_output = test_df[
        [
            "user_id",
            "candidate_video_id",
            "actual_click",
            "actual_long_view"
        ]
    ].copy()

    targets = {
        "click": "actual_click",
        "long_view": "actual_long_view"
    }

    for target_name, target_column in targets.items():
        print(
            f"\n========== {target_name.upper()} =========="
        )

        y_train = train_df[
            target_column
        ].astype(int)

        y_validation = validation_df[
            target_column
        ].astype(int)

        y_test = test_df[
            target_column
        ].astype(int)

        model = build_model()

        model.fit(
            X_train,
            y_train
        )

        validation_probabilities = (
            model.predict_proba(
                X_validation
            )[:, 1]
        )

        (
            best_threshold,
            threshold_search
        ) = find_best_threshold(
            actual=y_validation,
            probabilities=(
                validation_probabilities
            ),
            target_name=target_name
        )

        print(
            "Best validation threshold:",
            round(best_threshold, 4)
        )

        threshold_searches.append(
            threshold_search
        )

        test_probabilities = (
            model.predict_proba(
                X_test
            )[:, 1]
        )

        (
            test_result,
            test_predictions
        ) = evaluate_test_set(
            actual=y_test,
            probabilities=test_probabilities,
            threshold=best_threshold,
            target_name=target_name
        )

        final_results.append(
            test_result
        )

        prediction_output[
            f"{target_name}_probability"
        ] = test_probabilities

        prediction_output[
            f"predicted_{target_name}"
        ] = test_predictions

        model_path = Path(
            f"feature_vector_{target_name}_model.joblib"
        )

        joblib.dump(
            model,
            model_path
        )

        print(
            "Test accuracy:",
            round(
                test_result["accuracy"],
                4
            )
        )

        print(
            "Test balanced accuracy:",
            round(
                test_result[
                    "balanced_accuracy"
                ],
                4
            )
        )

        print(
            "Test precision:",
            round(
                test_result["precision"],
                4
            )
        )

        print(
            "Test recall:",
            round(
                test_result["recall"],
                4
            )
        )

        print(
            "Test F1:",
            round(
                test_result["f1"],
                4
            )
        )

        print(
            "Confusion matrix:"
        )

        print([
            [
                test_result["tn"],
                test_result["fp"]
            ],
            [
                test_result["fn"],
                test_result["tp"]
            ]
        ])

    results_df = pd.DataFrame(
        final_results
    )

    results_df.to_csv(
        RESULTS_PATH,
        index=False
    )

    prediction_output.to_csv(
        PREDICTIONS_PATH,
        index=False
    )

    threshold_search_df = pd.concat(
        threshold_searches,
        ignore_index=True
    )

    threshold_search_df.to_csv(
        THRESHOLD_SEARCH_PATH,
        index=False
    )

    print(
        "\nFinal test results:"
    )

    print(
        results_df.to_string(
            index=False
        )
    )

    print(
        "\nSaved results to:",
        RESULTS_PATH
    )

    print(
        "Saved predictions to:",
        PREDICTIONS_PATH
    )

    print(
        "Saved split to:",
        SPLIT_PATH
    )

    print(
        "Saved threshold search to:",
        THRESHOLD_SEARCH_PATH
    )


if __name__ == "__main__":
    main()
