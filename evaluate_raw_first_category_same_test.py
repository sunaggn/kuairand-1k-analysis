from pathlib import Path

import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


FEATURE_DATA_PATH = Path(
    "standard_feature_vector_dataset_500users.csv"
)

SPLIT_PATH = Path(
    "feature_vector_linear_regression_user_split.csv"
)

OUTPUT_PATH = Path(
    "raw_first_category_same_test_results.csv"
)


def calculate_metrics(
    actual,
    predicted
):
    return {
        "accuracy": accuracy_score(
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


def main():

    feature_df = pd.read_csv(
        FEATURE_DATA_PATH
    )

    split_df = pd.read_csv(
        SPLIT_PATH
    )

    test_users = split_df[
        split_df["split"] == "test"
    ]["user_id"]

    test_df = feature_df[
        feature_df["user_id"].isin(
            test_users
        )
    ].copy()

    print(
        "Test users:",
        len(test_df)
    )

    # ----------------------------------
    # RAW FIRST-LEVEL CATEGORY BASELINE
    #
    # Use same-category rates directly.
    # If no matching category exists,
    # fall back to overall history rates.
    # ----------------------------------

    test_df[
        "raw_click_probability"
    ] = test_df[
        "same_first_category_click_rate"
    ]

    test_df[
        "raw_long_view_probability"
    ] = test_df[
        "same_first_category_long_view_rate"
    ]

    no_same_category = (
        test_df[
            "same_first_category_count"
        ] == 0
    )

    test_df.loc[
        no_same_category,
        "raw_click_probability"
    ] = test_df.loc[
        no_same_category,
        "history_click_rate"
    ]

    test_df.loc[
        no_same_category,
        "raw_long_view_probability"
    ] = test_df.loc[
        no_same_category,
        "history_long_view_rate"
    ]

    test_df[
        "predicted_click"
    ] = (
        test_df[
            "raw_click_probability"
        ] >= 0.5
    ).astype(int)

    test_df[
        "predicted_long_view"
    ] = (
        test_df[
            "raw_long_view_probability"
        ] >= 0.5
    ).astype(int)

    # ----------------------------------
    # CLICK
    # ----------------------------------

    click_metrics = calculate_metrics(
        actual=test_df[
            "actual_click"
        ],
        predicted=test_df[
            "predicted_click"
        ]
    )

    click_cm = confusion_matrix(
        test_df["actual_click"],
        test_df["predicted_click"],
        labels=[0, 1]
    )

    # ----------------------------------
    # LONG VIEW
    # ----------------------------------

    long_metrics = calculate_metrics(
        actual=test_df[
            "actual_long_view"
        ],
        predicted=test_df[
            "predicted_long_view"
        ]
    )

    long_cm = confusion_matrix(
        test_df["actual_long_view"],
        test_df["predicted_long_view"],
        labels=[0, 1]
    )

    print(
        "\n===== RAW FIRST-CATEGORY BASELINE ====="
    )

    print(
        "\nCLICK"
    )

    for key, value in (
        click_metrics.items()
    ):
        print(
            f"{key}: {value:.4f}"
        )

    print(
        "Confusion matrix:"
    )

    print(
        click_cm
    )

    print(
        "\nLONG VIEW"
    )

    for key, value in (
        long_metrics.items()
    ):
        print(
            f"{key}: {value:.4f}"
        )

    print(
        "Confusion matrix:"
    )

    print(
        long_cm
    )

    output_rows = [
        {
            "target": "click",
            **click_metrics,
            "tn": int(
                click_cm[0, 0]
            ),
            "fp": int(
                click_cm[0, 1]
            ),
            "fn": int(
                click_cm[1, 0]
            ),
            "tp": int(
                click_cm[1, 1]
            )
        },
        {
            "target": "long_view",
            **long_metrics,
            "tn": int(
                long_cm[0, 0]
            ),
            "fp": int(
                long_cm[0, 1]
            ),
            "fn": int(
                long_cm[1, 0]
            ),
            "tp": int(
                long_cm[1, 1]
            )
        }
    ]

    results_df = pd.DataFrame(
        output_rows
    )

    results_df.to_csv(
        OUTPUT_PATH,
        index=False
    )

    print(
        "\nSaved to:",
        OUTPUT_PATH
    )


if __name__ == "__main__":
    main()
