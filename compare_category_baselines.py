from pathlib import Path
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


# Hierarchical baseline sonuçlarının bulunduğu mevcut CSV.
RESULT_PATH = Path(
    "standard_qwen3_14b_history_20_explanations_100_users.csv"
)

OUTPUT_PATH = Path(
    "standard_category_baseline_comparison_100_users.csv"
)

STANDARD_PATH_1 = Path(
    "/home/datasets/KuaiRand/KuaiRand-1K/data/"
    "log_standard_4_08_to_4_21_1k.csv"
)

STANDARD_PATH_2 = Path(
    "/home/datasets/KuaiRand/KuaiRand-1K/data/"
    "log_standard_4_22_to_5_08_1k.csv"
)

CAPTION_PATH = Path(
    "/home/datasets/KuaiRand/"
    "kuairand_video_captions.csv"
)

CATEGORY_PATH = Path(
    "/home/datasets/KuaiRand/"
    "kuairand_video_categories.csv"
)


def load_standard_log() -> pd.DataFrame:
    first_df = pd.read_csv(STANDARD_PATH_1)
    second_df = pd.read_csv(STANDARD_PATH_2)

    return pd.concat(
        [first_df, second_df],
        ignore_index=True
    )


def load_captions(
    video_ids: set
) -> pd.DataFrame:
    columns = [
        "final_video_id",
        "caption"
    ]

    parts = []

    for chunk in pd.read_csv(
        CAPTION_PATH,
        usecols=columns,
        chunksize=500_000
    ):
        matched = chunk[
            chunk["final_video_id"].isin(video_ids)
        ]

        if not matched.empty:
            parts.append(matched)

    if not parts:
        return pd.DataFrame(columns=columns)

    return (
        pd.concat(parts, ignore_index=True)
        .drop_duplicates(subset="final_video_id")
    )


def load_categories(
    video_ids: set
) -> pd.DataFrame:
    columns = [
        "final_video_id",
        "first_level_category_name",
        "second_level_category_name"
    ]

    parts = []

    for chunk in pd.read_csv(
        CATEGORY_PATH,
        usecols=columns,
        chunksize=500_000
    ):
        matched = chunk[
            chunk["final_video_id"].isin(video_ids)
        ]

        if not matched.empty:
            parts.append(matched)

    if not parts:
        return pd.DataFrame(columns=columns)

    return (
        pd.concat(parts, ignore_index=True)
        .drop_duplicates(subset="final_video_id")
    )


def first_level_category_baseline(
    history_df: pd.DataFrame,
    candidate_first_category
) -> dict:
    same_first_level_history = history_df[
        history_df["first_level_category_name"]
        == candidate_first_category
    ].copy()

    if same_first_level_history.empty:
        reference_df = history_df
        evidence_type = "overall_history"
    else:
        reference_df = same_first_level_history
        evidence_type = "same_first_level_category"

    if reference_df.empty:
        click_probability = 0.5
        long_view_probability = 0.5

        predicted_click = 1
        predicted_long_view = 1
        evidence_count = 0

    else:
        click_probability = float(
            reference_df["is_click"].mean()
        )

        long_view_probability = float(
            reference_df["long_view"].mean()
        )

        predicted_click = int(
            click_probability >= 0.5
        )

        predicted_long_view = int(
            long_view_probability >= 0.5
        )

        evidence_count = len(reference_df)

    return {
        "first_level_predicted_click": predicted_click,
        "first_level_predicted_long_view": (
            predicted_long_view
        ),
        "first_level_click_probability": (
            click_probability
        ),
        "first_level_long_view_probability": (
            long_view_probability
        ),
        "first_level_evidence_type": evidence_type,
        "first_level_evidence_count": evidence_count
    }


def calculate_metrics(
    actual: pd.Series,
    predicted: pd.Series
) -> dict:
    actual = actual.astype(int)
    predicted = predicted.astype(int)

    matrix = confusion_matrix(
        actual,
        predicted,
        labels=[0, 1]
    )

    tn, fp, fn, tp = matrix.ravel()

    return {
        "accuracy": accuracy_score(actual, predicted),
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
        ),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp)
    }


def main() -> None:
    results_df = pd.read_csv(RESULT_PATH)

    required_columns = [
        "user_id",
        "candidate_video_id",
        "candidate_time_ms",
        "history_length",
        "first_level_category",
        "actual_click",
        "actual_long_view",
        "baseline_predicted_click",
        "baseline_predicted_long_view"
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in results_df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    selected_users = set(
        results_df["user_id"].astype(int)
    )

    standard_df = load_standard_log()

    standard_df = standard_df[
        standard_df["user_id"].isin(selected_users)
    ].copy()

    video_ids = set(
        standard_df["video_id"]
        .dropna()
        .unique()
    )

    captions_df = load_captions(video_ids)
    categories_df = load_categories(video_ids)

    merged_df = standard_df.merge(
        captions_df,
        left_on="video_id",
        right_on="final_video_id",
        how="left"
    ).drop(
        columns="final_video_id"
    )

    merged_df = merged_df.merge(
        categories_df,
        left_on="video_id",
        right_on="final_video_id",
        how="left"
    ).drop(
        columns="final_video_id"
    )

    usable_df = merged_df.dropna(
        subset=[
            "caption",
            "first_level_category_name"
        ]
    ).copy()

    usable_df["caption"] = (
        usable_df["caption"]
        .astype(str)
        .str.strip()
    )

    usable_df = usable_df[
        usable_df["caption"] != ""
    ].copy()

    first_level_rows = []

    for _, result_row in results_df.iterrows():
        user_id = int(result_row["user_id"])

        candidate_time = int(
            result_row["candidate_time_ms"]
        )

        history_length = int(
            result_row["history_length"]
        )

        candidate_first_category = result_row[
            "first_level_category"
        ]

        user_df = (
            usable_df[
                usable_df["user_id"] == user_id
            ]
            .sort_values(
                ["time_ms", "video_id"]
            )
            .reset_index(drop=True)
        )

        eligible_history_df = user_df[
            user_df["time_ms"] < candidate_time
        ].copy()

        eligible_history_df = (
            eligible_history_df
            .sort_values(
                ["time_ms", "video_id"]
            )
            .reset_index(drop=True)
        )

        if history_length == 0:
            history_df = (
                eligible_history_df
                .iloc[0:0]
                .copy()
            )
        else:
            history_df = (
                eligible_history_df
                .tail(history_length)
                .copy()
            )

        baseline_result = (
            first_level_category_baseline(
                history_df=history_df,
                candidate_first_category=(
                    candidate_first_category
                )
            )
        )

        first_level_rows.append(
            baseline_result
        )

    first_level_df = pd.DataFrame(
        first_level_rows
    )

    comparison_df = pd.concat(
        [
            results_df.reset_index(drop=True),
            first_level_df.reset_index(drop=True)
        ],
        axis=1
    )

    comparison_df.to_csv(
        OUTPUT_PATH,
        index=False
    )

    hierarchical_click = calculate_metrics(
        comparison_df["actual_click"],
        comparison_df[
            "baseline_predicted_click"
        ]
    )

    hierarchical_long_view = calculate_metrics(
        comparison_df["actual_long_view"],
        comparison_df[
            "baseline_predicted_long_view"
        ]
    )

    first_level_click = calculate_metrics(
        comparison_df["actual_click"],
        comparison_df[
            "first_level_predicted_click"
        ]
    )

    first_level_long_view = calculate_metrics(
        comparison_df["actual_long_view"],
        comparison_df[
            "first_level_predicted_long_view"
        ]
    )

    summary_df = pd.DataFrame(
        [
            {
                "baseline": "Hierarchical",
                "target": "Click",
                **hierarchical_click
            },
            {
                "baseline": "First-level",
                "target": "Click",
                **first_level_click
            },
            {
                "baseline": "Hierarchical",
                "target": "Long-view",
                **hierarchical_long_view
            },
            {
                "baseline": "First-level",
                "target": "Long-view",
                **first_level_long_view
            }
        ]
    )

    print(
        "\n========== BASELINE COMPARISON =========="
    )

    print(
        summary_df[
            [
                "baseline",
                "target",
                "accuracy",
                "precision",
                "recall",
                "f1",
                "tn",
                "fp",
                "fn",
                "tp"
            ]
        ].to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}"
        )
    )

    print(
        "\nFirst-level evidence types:"
    )

    print(
        comparison_df[
            "first_level_evidence_type"
        ].value_counts(
            dropna=False
        )
    )

    print(
        "\nHierarchical evidence types:"
    )

    print(
        comparison_df[
            "baseline_evidence_type"
        ].value_counts(
            dropna=False
        )
    )

    print(
        f"\nComparison file saved to: "
        f"{OUTPUT_PATH.resolve()}"
    )


if __name__ == "__main__":
    main()