from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


INPUT_PATH = Path(
    "standard_history20_smoothed_category_baseline_500users.csv"
)

OUTPUT_PATH = Path(
    "smoothed_category_threshold500_results.csv"
)

RANDOM_SEED = 42
VALIDATION_RATIO = 0.30

THRESHOLDS = np.arange(
    0.05,
    0.951,
    0.01
)


def calculate_metrics(
    actual: pd.Series,
    predicted: pd.Series
) -> dict:
    return {
        "accuracy": accuracy_score(
            actual,
            predicted
        ),
        "balanced_accuracy": balanced_accuracy_score(
            actual,
            predicted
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


def find_best_threshold(
    validation_df: pd.DataFrame,
    probability_column: str,
    actual_column: str,
    target_name: str
) -> tuple[float, pd.DataFrame]:
    rows = []

    for threshold in THRESHOLDS:
        predictions = (
            validation_df[
                probability_column
            ] >= threshold
        ).astype(int)

        metrics = calculate_metrics(
            actual=validation_df[
                actual_column
            ],
            predicted=predictions
        )

        rows.append({
            "target": target_name,
            "threshold": float(threshold),
            **metrics
        })

    threshold_results = pd.DataFrame(rows)

    # Threshold seçerken balanced accuracy kullanıyoruz.
    # Eşitlik varsa F1 daha yüksek olan seçiliyor.
    best_row = (
        threshold_results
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
        threshold_results
    )


def evaluate_test_set(
    test_df: pd.DataFrame,
    probability_column: str,
    actual_column: str,
    threshold: float,
    target_name: str
) -> dict:
    predictions = (
        test_df[
            probability_column
        ] >= threshold
    ).astype(int)

    metrics = calculate_metrics(
        actual=test_df[actual_column],
        predicted=predictions
    )

    tn, fp, fn, tp = confusion_matrix(
        test_df[actual_column],
        predictions,
        labels=[0, 1]
    ).ravel()

    return {
        "target": target_name,
        "threshold": threshold,
        **metrics,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp)
    }


def main():
    df = pd.read_csv(INPUT_PATH)
    required_columns = [
        "user_id",
        "actual_click",
        "actual_long_view",
        "baseline_click_probability",
        "baseline_long_view_probability"
    ]
    baseline_df = df.dropna(
    subset=[
        "actual_click",
        "actual_long_view",
        "baseline_click_probability",
        "baseline_long_view_probability"
    ]
    ).copy()
    
    print(
        "Total CSV rows:",
        len(df)
    )
    
    print(
        "Valid baseline rows:",
        len(baseline_df)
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

    unique_users = (
        baseline_df["user_id"]
        .drop_duplicates()
        .to_numpy()
    )

    rng = np.random.default_rng(
        RANDOM_SEED
    )

    rng.shuffle(unique_users)

    validation_user_count = int(
        len(unique_users)
        * VALIDATION_RATIO
    )

    validation_users = set(
        unique_users[
            :validation_user_count
        ]
    )

    test_users = set(
        unique_users[
            validation_user_count:
        ]
    )

    validation_df = baseline_df[
    baseline_df["user_id"].isin(
        validation_users
    )
    ].copy()
    
    test_df = baseline_df[
        baseline_df["user_id"].isin(
            test_users
        )
    ].copy()

    print(
        "Total users:",
        len(unique_users)
    )

    print(
        "Validation users:",
        len(validation_users)
    )

    print(
        "Test users:",
        len(test_users)
    )

    print(
        "Validation rows:",
        len(validation_df)
    )

    print(
        "Test rows:",
        len(test_df)
    )

    click_threshold, click_search = (
        find_best_threshold(
            validation_df=validation_df,
            probability_column=(
                "baseline_click_probability"
            ),
            actual_column="actual_click",
            target_name="click"
        )
    )

    long_view_threshold, long_view_search = (
        find_best_threshold(
            validation_df=validation_df,
            probability_column=(
                "baseline_long_view_probability"
            ),
            actual_column="actual_long_view",
            target_name="long_view"
        )
    )

    print(
        "\nBest validation click threshold:",
        click_threshold
    )

    print(
        "Best validation long-view threshold:",
        long_view_threshold
    )

    click_test_result = evaluate_test_set(
        test_df=test_df,
        probability_column=(
            "baseline_click_probability"
        ),
        actual_column="actual_click",
        threshold=click_threshold,
        target_name="click"
    )

    long_view_test_result = evaluate_test_set(
        test_df=test_df,
        probability_column=(
            "baseline_long_view_probability"
        ),
        actual_column="actual_long_view",
        threshold=long_view_threshold,
        target_name="long_view"
    )

    final_results = pd.DataFrame([
        click_test_result,
        long_view_test_result
    ])

    print(
        "\nFinal test results:"
    )

    print(
        final_results.to_string(
            index=False
        )
    )

    threshold_search_results = pd.concat(
        [
            click_search,
            long_view_search
        ],
        ignore_index=True
    )

    threshold_search_results.to_csv(
        OUTPUT_PATH,
        index=False
    )

    test_output_path = Path(
        "smoothed_category_test500_results.csv"
    )

    final_results.to_csv(
        test_output_path,
        index=False
    )

    split_output_path = Path(
        "smoothed_category_user500_split.csv"
    )

    split_df = pd.DataFrame({
        "user_id": unique_users,
        "split": [
            (
                "validation"
                if user_id
                in validation_users
                else "test"
            )
            for user_id
            in unique_users
        ]
    })

    split_df.to_csv(
        split_output_path,
        index=False
    )

    print(
        "\nSaved threshold search to:",
        OUTPUT_PATH
    )

    print(
        "Saved test results to:",
        test_output_path
    )

    print(
        "Saved user split to:",
        split_output_path
    )


if __name__ == "__main__":
    main()