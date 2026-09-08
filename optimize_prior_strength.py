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
    "standard_history20_category_prior_tuning_500users.csv"
)

SPLIT_PATH = Path(
    "smoothed_category_user500_split.csv"
)

VALIDATION_OUTPUT_PATH = Path(
    "prior_strength_validation_results.csv"
)

TEST_OUTPUT_PATH = Path(
    "prior_strength_test_results.csv"
)


# 0 kullanmıyoruz çünkü same-category interaction
# sayısı 0 olduğunda C_uk / N_uk tanımsız olur.
PRIOR_STRENGTHS = [
    0.5,
    1.0,
    2.0,
    3.0,
    5.0,
    10.0
]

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


def calculate_smoothed_probability(
    positive_count: pd.Series,
    interaction_count: pd.Series,
    prior_rate: pd.Series,
    prior_strength: float
) -> pd.Series:
    alpha = (
        prior_strength
        * prior_rate
    )

    beta = (
        prior_strength
        * (1.0 - prior_rate)
    )

    probability = (
        positive_count + alpha
    ) / (
        interaction_count
        + alpha
        + beta
    )

    return probability


def search_thresholds(
    validation_df: pd.DataFrame,
    probability_column: str,
    actual_column: str,
    target_name: str,
    prior_strength: float
) -> pd.DataFrame:
    rows = []

    for threshold in THRESHOLDS:
        predicted = (
            validation_df[
                probability_column
            ] >= threshold
        ).astype(int)

        metrics = calculate_metrics(
            actual=validation_df[
                actual_column
            ].astype(int),
            predicted=predicted
        )

        rows.append({
            "target": target_name,
            "prior_strength": (
                prior_strength
            ),
            "threshold": float(
                threshold
            ),
            **metrics
        })

    return pd.DataFrame(rows)


def select_best_setting(
    search_results: pd.DataFrame
) -> pd.Series:
    return (
        search_results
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


def evaluate_test(
    test_df: pd.DataFrame,
    probability_column: str,
    actual_column: str,
    target_name: str,
    prior_strength: float,
    threshold: float
) -> dict:
    predicted = (
        test_df[
            probability_column
        ] >= threshold
    ).astype(int)

    actual = test_df[
        actual_column
    ].astype(int)

    metrics = calculate_metrics(
        actual=actual,
        predicted=predicted
    )

    tn, fp, fn, tp = confusion_matrix(
        actual,
        predicted,
        labels=[0, 1]
    ).ravel()

    return {
        "target": target_name,
        "prior_strength": prior_strength,
        "threshold": threshold,
        **metrics,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp)
    }


def main():
    df = pd.read_csv(INPUT_PATH)
    split_df = pd.read_csv(SPLIT_PATH)

    required_columns = [
        "user_id",
        "actual_click",
        "actual_long_view",
        "baseline_category_interaction_count",
        "baseline_click_positive_count",
        "baseline_long_view_positive_count",
        "baseline_prior_click_rate",
        "baseline_prior_long_view_rate"
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    if (
        "user_id" not in split_df.columns
        or "split" not in split_df.columns
    ):
        raise ValueError(
            "Split file must contain "
            "'user_id' and 'split' columns."
        )

    # Önceden oluşturduğumuz aynı
    # validation/test ayrımını kullan.
    df = df.merge(
        split_df[
            ["user_id", "split"]
        ],
        on="user_id",
        how="inner"
    )

    validation_df = df[
        df["split"] == "validation"
    ].copy()

    test_df = df[
        df["split"] == "test"
    ].copy()

    print(
        "Validation rows:",
        len(validation_df)
    )

    print(
        "Test rows:",
        len(test_df)
    )

    if validation_df.empty:
        raise ValueError(
            "Validation dataframe is empty."
        )

    if test_df.empty:
        raise ValueError(
            "Test dataframe is empty."
        )

    all_validation_results = []

    # Her prior strength için probability'leri
    # baştan hesaplıyoruz.
    for prior_strength in PRIOR_STRENGTHS:
        click_probability_column = (
            f"click_probability_"
            f"m_{prior_strength}"
        )

        long_probability_column = (
            f"long_probability_"
            f"m_{prior_strength}"
        )

        validation_df[
            click_probability_column
        ] = calculate_smoothed_probability(
            positive_count=validation_df[
                "baseline_click_positive_count"
            ],
            interaction_count=validation_df[
                "baseline_category_interaction_count"
            ],
            prior_rate=validation_df[
                "baseline_prior_click_rate"
            ],
            prior_strength=prior_strength
        )

        validation_df[
            long_probability_column
        ] = calculate_smoothed_probability(
            positive_count=validation_df[
                "baseline_long_view_positive_count"
            ],
            interaction_count=validation_df[
                "baseline_category_interaction_count"
            ],
            prior_rate=validation_df[
                "baseline_prior_long_view_rate"
            ],
            prior_strength=prior_strength
        )

        click_results = search_thresholds(
            validation_df=validation_df,
            probability_column=(
                click_probability_column
            ),
            actual_column="actual_click",
            target_name="click",
            prior_strength=prior_strength
        )

        long_results = search_thresholds(
            validation_df=validation_df,
            probability_column=(
                long_probability_column
            ),
            actual_column="actual_long_view",
            target_name="long_view",
            prior_strength=prior_strength
        )

        all_validation_results.extend([
            click_results,
            long_results
        ])

    validation_results = pd.concat(
        all_validation_results,
        ignore_index=True
    )

    validation_results.to_csv(
        VALIDATION_OUTPUT_PATH,
        index=False
    )

    click_validation_results = (
        validation_results[
            validation_results["target"]
            == "click"
        ]
    )

    long_validation_results = (
        validation_results[
            validation_results["target"]
            == "long_view"
        ]
    )

    best_click = select_best_setting(
        click_validation_results
    )

    best_long = select_best_setting(
        long_validation_results
    )

    best_click_strength = float(
        best_click["prior_strength"]
    )

    best_click_threshold = float(
        best_click["threshold"]
    )

    best_long_strength = float(
        best_long["prior_strength"]
    )

    best_long_threshold = float(
        best_long["threshold"]
    )

    print(
        "\nBest click prior strength:",
        best_click_strength
    )

    print(
        "Best click threshold:",
        best_click_threshold
    )

    print(
        "Validation click balanced accuracy:",
        round(
            float(
                best_click[
                    "balanced_accuracy"
                ]
            ),
            4
        )
    )

    print(
        "\nBest long-view prior strength:",
        best_long_strength
    )

    print(
        "Best long-view threshold:",
        best_long_threshold
    )

    print(
        "Validation long-view "
        "balanced accuracy:",
        round(
            float(
                best_long[
                    "balanced_accuracy"
                ]
            ),
            4
        )
    )

    # Validation'da seçilen strength ve
    # threshold'ları test kullanıcılarında uygula.
    test_df[
        "selected_click_probability"
    ] = calculate_smoothed_probability(
        positive_count=test_df[
            "baseline_click_positive_count"
        ],
        interaction_count=test_df[
            "baseline_category_interaction_count"
        ],
        prior_rate=test_df[
            "baseline_prior_click_rate"
        ],
        prior_strength=best_click_strength
    )

    test_df[
        "selected_long_probability"
    ] = calculate_smoothed_probability(
        positive_count=test_df[
            "baseline_long_view_positive_count"
        ],
        interaction_count=test_df[
            "baseline_category_interaction_count"
        ],
        prior_rate=test_df[
            "baseline_prior_long_view_rate"
        ],
        prior_strength=best_long_strength
    )

    click_test_result = evaluate_test(
        test_df=test_df,
        probability_column=(
            "selected_click_probability"
        ),
        actual_column="actual_click",
        target_name="click",
        prior_strength=best_click_strength,
        threshold=best_click_threshold
    )

    long_test_result = evaluate_test(
        test_df=test_df,
        probability_column=(
            "selected_long_probability"
        ),
        actual_column="actual_long_view",
        target_name="long_view",
        prior_strength=best_long_strength,
        threshold=best_long_threshold
    )

    test_results = pd.DataFrame([
        click_test_result,
        long_test_result
    ])

    test_results.to_csv(
        TEST_OUTPUT_PATH,
        index=False
    )

    print(
        "\nFinal test results:"
    )

    print(
        test_results.to_string(
            index=False
        )
    )

    print(
        "\nSaved validation search to:",
        VALIDATION_OUTPUT_PATH
    )

    print(
        "Saved test results to:",
        TEST_OUTPUT_PATH
    )


if __name__ == "__main__":
    main()