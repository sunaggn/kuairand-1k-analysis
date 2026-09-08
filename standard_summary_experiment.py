from pathlib import Path
import json
import pandas as pd
import time
from ollama_client import query_model
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

SHUFFLE_HISTORY = True
RANDOM_SEED = 42
CANDIDATE_CUTOFF = 50
HISTORY_LENGTH = 20
NUMBER_OF_USERS = 100
CANDIDATES_PER_USER = 1
TEMPERATURE = 0.0
print("HISTORY_LENGTH:", HISTORY_LENGTH)
print("CANDIDATE_CUTOFF:", CANDIDATE_CUTOFF)
OUTPUT_PATH = Path(
    "standard_qwen3_14b_history_20_explanations_100_users.csv"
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
    "/home/datasets/KuaiRand/kuairand_video_captions.csv"
)

CATEGORY_PATH = Path(
    "/home/datasets/KuaiRand/kuairand_video_categories.csv"
)


def load_standard_log(
    first_path: Path,
    second_path: Path
) -> pd.DataFrame:
    first_df = pd.read_csv(first_path)
    second_df = pd.read_csv(second_path)

    return pd.concat(
        [first_df, second_df],
        ignore_index=True
    )


def load_captions(
    path: Path,
    video_ids: set
) -> pd.DataFrame:
    usecols = [
        "final_video_id",
        "caption"
    ]

    parts = []

    for chunk in pd.read_csv(
        path,
        usecols=usecols,
        chunksize=500_000
    ):
        matched = chunk[
            chunk["final_video_id"].isin(video_ids)
        ]

        if not matched.empty:
            parts.append(matched)

    if not parts:
        return pd.DataFrame(columns=usecols)

    return (
        pd.concat(parts, ignore_index=True)
        .drop_duplicates(subset="final_video_id")
    )


def load_categories(
    path: Path,
    video_ids: set
) -> pd.DataFrame:
    usecols = [
        "final_video_id",
        "first_level_category_name",
        "second_level_category_name"
    ]

    parts = []

    for chunk in pd.read_csv(
        path,
        usecols=usecols,
        chunksize=500_000
    ):
        matched = chunk[
            chunk["final_video_id"].isin(video_ids)
        ]

        if not matched.empty:
            parts.append(matched)

    if not parts:
        return pd.DataFrame(columns=usecols)

    return (
        pd.concat(parts, ignore_index=True)
        .drop_duplicates(subset="final_video_id")
    )
def safe_rate(series):
    """
    Return the mean of a binary column.
    If there are no rows, return None.
    """
    if len(series) == 0:
        return None

    return float(series.mean())


def format_rate(value):
    """
    Format a rate for the prompt.
    """
    if value is None or pd.isna(value):
        return "not available"

    return f"{value:.3f}"


def build_user_summary(
    history_df,
    candidate_first_category
):
    """
    Build a summary using only interactions
    that occurred before the candidate video.
    """

    history_df = history_df.copy()

    total_interactions = len(history_df)

    overall_click_rate = safe_rate(
        history_df["is_click"]
    )

    overall_long_view_rate = safe_rate(
        history_df["long_view"]
    )

    recent_5_df = history_df.tail(5)

    recent_5_click_rate = safe_rate(
        recent_5_df["is_click"]
    )

    recent_5_long_view_rate = safe_rate(
        recent_5_df["long_view"]
    )

    same_category_df = history_df[
        history_df["first_level_category_name"]
        == candidate_first_category
    ]

    same_category_count = len(
        same_category_df
    )

    same_category_click_rate = safe_rate(
        same_category_df["is_click"]
    )

    same_category_long_view_rate = safe_rate(
        same_category_df["long_view"]
    )

    unique_category_count = (
        history_df[
            "first_level_category_name"
        ]
        .dropna()
        .nunique()
    )

    summary = f"""
    USER BEHAVIOR SUMMARY
    This summary is calculated only from the chronological
    interaction history shown below.
    
    Number of history interactions: {total_interactions}
    Number of unique first-level categories: {unique_category_count}
    
    Overall click rate: {format_rate(overall_click_rate)}
    Overall long-view rate: {format_rate(overall_long_view_rate)}
    
    Click rate in the most recent 5 interactions:
    {format_rate(recent_5_click_rate)}
    
    Long-view rate in the most recent 5 interactions:
    {format_rate(recent_5_long_view_rate)}
    
    Candidate first-level category:
    {candidate_first_category}
    
    Number of previous interactions with the candidate category:
    {same_category_count}
    
    Click rate for the candidate category:
    {format_rate(same_category_click_rate)}
    
    Long-view rate for the candidate category:
    {format_rate(same_category_long_view_rate)}
    """.strip()
    return summary    
def build_prompt(
    history_df: pd.DataFrame,
    candidate_row: pd.Series,
    user_summary:str
) -> tuple[str, str]:
    system_prompt = (
        "You simulate user behavior in a short-video recommender system. "
        "Use only the provided interaction history and candidate metadata. "
        "Predict two separate binary outcomes and justify the prediction "
        "using evidence from the interaction history.\n\n"

        "Definitions:\n"
        "- click = 1 means the user starts or validly plays the video; "
        "click = 0 means the user does not click or validly play it.\n"
        "- long_view = 1 means the user watches the video long enough to "
        "count as a long view; long_view = 0 means they do not.\n\n"

        "Important:\n"
        "- Click and long_view are related but not identical.\n"
        "- Click and long_view are recorded independently.\n"
        "- A user may watch most of an automatically played video without "
        "a click, and a user may click a video without producing a long view.\n"
        "- Predict each outcome separately.\n"
        "- Use category preferences, caption content, and previous click "
        "and long-view patterns.\n"
        "- The explanation must be based only on the provided history.\n"
        "- Do not invent interests or preferences that are not supported "
        "by the history.\n"
        "- Return only valid JSON."
    )

    history_lines = []

    for history_index, (_, row) in enumerate(
        history_df.iterrows(),
        start=1
    ):
        history_lines.append(
            f"Interaction {history_index}:\n"
            f"Category: {row['first_level_category_name']} / "
            f"{row['second_level_category_name']}\n"
            f"Caption: {row['caption']}\n"
            f"Click: {int(row['is_click'])}\n"
            f"Long view: {int(row['long_view'])}"
        )

    if history_lines:
        history_text = "\n\n".join(history_lines)
    else:
        history_text = (
            "No previous user interaction history is available."
        )

    user_prompt = f"""
    {user_summary}
    User interaction history:
    
    {history_text}
    
    Candidate video:
    Category: {candidate_row['first_level_category_name']} / {candidate_row['second_level_category_name']}
    Caption: {candidate_row['caption']}
    
    Predict the user's behavior for the candidate video.
    
    Predict click and long_view independently.
    
    All four output combinations are possible:
    - click = 0, long_view = 0
    - click = 0, long_view = 1
    - click = 1, long_view = 0
    - click = 1, long_view = 1
    
    Return only valid JSON in exactly this structure:
    
    {{
      "predicted_click": 0,
      "predicted_long_view": 0,
      "reason": "A short explanation based only on the provided history.",
      "evidence_history_indices": [1, 4, 7]
    }}
    
    Rules for the explanation:
    - Refer to relevant history items by their interaction numbers.
    - Explain which categories, captions, clicks, or long-view patterns support the prediction.
    - Do not mention evidence that is not present in the history.
    - Use only the provided history and candidate metadata.
    - If no relevant evidence exists, return an empty list and state that the prediction is uncertain.
    """.strip()

    return system_prompt, user_prompt
def print_binary_metrics(
    actual: pd.Series,
    predicted: pd.Series,
    label_name: str
) -> None:
    actual = actual.astype(int)
    predicted = predicted.astype(int)

    accuracy = accuracy_score(
        actual,
        predicted
    )

    precision = precision_score(
        actual,
        predicted,
        zero_division=0
    )

    recall = recall_score(
        actual,
        predicted,
        zero_division=0
    )

    f1 = f1_score(
        actual,
        predicted,
        zero_division=0
    )

    matrix = confusion_matrix(
        actual,
        predicted,
        labels=[0, 1]
    )

    print(f"\n--- {label_name} metrics ---")
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1 score:  {f1:.4f}")

    print("\nConfusion matrix:")
    print(matrix)

    print("\nClassification report:")
    print(
        classification_report(
            actual,
            predicted,
            labels=[0, 1],
            target_names=["Class 0", "Class 1"],
            zero_division=0
        )
    )
def parse_prediction(
    model_response: str
) -> tuple[int, int, str, list[int]]:
    if not isinstance(model_response, str):
        raise ValueError("Model response is not a string.")

    cleaned_response = model_response.strip()

    if "</think>" in cleaned_response:
        cleaned_response = cleaned_response.split(
            "</think>",
            1
        )[1].strip()

    # Markdown JSON code fence varsa kaldır.
    if cleaned_response.startswith("```json"):
        cleaned_response = cleaned_response[
            len("```json"):
        ].strip()

    elif cleaned_response.startswith("```"):
        cleaned_response = cleaned_response[
            len("```"):
        ].strip()

    if cleaned_response.endswith("```"):
        cleaned_response = cleaned_response[:-3].strip()

    # Model JSON öncesinde/sonrasında metin yazdıysa
    # yalnızca ilk JSON nesnesini al.
    json_start = cleaned_response.find("{")
    json_end = cleaned_response.rfind("}")

    if json_start == -1 or json_end == -1:
        raise ValueError(
            f"No JSON object found: {model_response}"
        )

    json_text = cleaned_response[
        json_start:json_end + 1
    ]

    try:
        parsed = json.loads(json_text)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Invalid JSON response: {json_text}"
        ) from exc

    predicted_click = int(
        parsed["predicted_click"]
    )

    predicted_long_view = int(
        parsed["predicted_long_view"]
    )

    if predicted_click not in (0, 1):
        raise ValueError(
            "predicted_click must be 0 or 1."
        )

    if predicted_long_view not in (0, 1):
        raise ValueError(
            "predicted_long_view must be 0 or 1."
        )

    reason = str(
        parsed.get("reason", "")
    ).strip()

    raw_indices = parsed.get(
        "evidence_history_indices",
        []
    )

    if not isinstance(raw_indices, list):
        raw_indices = []

    evidence_history_indices = []

    for value in raw_indices:
        try:
            index = int(value)
        except (TypeError, ValueError):
            continue

        if index >= 1:
            evidence_history_indices.append(index)

    return (
        predicted_click,
        predicted_long_view,
        reason,
        evidence_history_indices
    )
    
MIN_CATEGORY_EVIDENCE = 3


def category_baseline(
    history_df: pd.DataFrame,
    candidate_row: pd.Series
) -> dict:
    candidate_first_category = candidate_row[
        "first_level_category_name"
    ]

    candidate_second_category = candidate_row[
        "second_level_category_name"
    ]

    # Candidate ile aynı second-level category içindeki
    # geçmiş etkileşimleri seç.
    if pd.notna(candidate_second_category):
        same_second_level_history = history_df[
            history_df["second_level_category_name"]
            == candidate_second_category
        ].copy()
    else:
        same_second_level_history = history_df.iloc[0:0].copy()

    # Candidate ile aynı first-level category içindeki
    # geçmiş etkileşimleri seç. 
    same_first_level_history = history_df[
        history_df["first_level_category_name"]
        == candidate_first_category
    ].copy()

    # Öncelik sırası:
    # 1. Same second-level category
    # 2. Same first-level category
    # 3. Overall history
    if (
        len(same_second_level_history)
        >= MIN_CATEGORY_EVIDENCE
    ):
        reference_df = same_second_level_history
        evidence_type = "same_second_level_category"

    elif (
        len(same_first_level_history)
        >= MIN_CATEGORY_EVIDENCE
    ):
        reference_df = same_first_level_history
        evidence_type = "same_first_level_category"

    else:
        reference_df = history_df
        evidence_type = "overall_history"

    # History=0 durumunda kullanıcıya ait bilgi yoktur.
    if reference_df.empty:
        click_probability = 0.5
        long_view_probability = 0.5

        predicted_click = 1
        predicted_long_view = 1

        evidence_count = 0

        reason = (
            "No user history was available. "
            "The baseline used a neutral probability of 0.5."
        )

    else:
        click_probability = reference_df[
            "is_click"
        ].mean()

        long_view_probability = reference_df[
            "long_view"
        ].mean()

        predicted_click = int(
            click_probability >= 0.5
        )

        predicted_long_view = int(
            long_view_probability >= 0.5
        )

        evidence_count = len(reference_df)

        clicked_count = int(
            reference_df["is_click"].sum()
        )

        long_view_count = int(
            reference_df["long_view"].sum()
        )

        if (
            evidence_type
            == "same_second_level_category"
        ):
            reason = (
                f"The candidate belongs to the second-level "
                f"category '{candidate_second_category}'. "
                f"The user clicked {clicked_count} of "
                f"{evidence_count} previous videos in this "
                f"second-level category and long-viewed "
                f"{long_view_count} of them."
            )

        elif (
            evidence_type
            == "same_first_level_category"
        ):
            reason = (
                f"There were fewer than "
                f"{MIN_CATEGORY_EVIDENCE} previous videos "
                f"from the second-level category "
                f"'{candidate_second_category}'. "
                f"The baseline therefore used the first-level "
                f"category '{candidate_first_category}'. "
                f"The user clicked {clicked_count} of "
                f"{evidence_count} previous videos in this "
                f"category and long-viewed "
                f"{long_view_count} of them."
            )

        else:
            reason = (
                f"There were fewer than "
                f"{MIN_CATEGORY_EVIDENCE} previous videos "
                f"in both the matching second-level and "
                f"first-level categories. "
                f"The baseline therefore used all "
                f"{evidence_count} history interactions. "
                f"The user clicked {clicked_count} of them "
                f"and long-viewed {long_view_count} of them."
            )

    return {
        "baseline_predicted_click": predicted_click,
        "baseline_predicted_long_view": (
            predicted_long_view
        ),
        "baseline_click_probability": (
            click_probability
        ),
        "baseline_long_view_probability": (
            long_view_probability
        ),
        "baseline_evidence_type": evidence_type,
        "baseline_evidence_count": evidence_count,
        "baseline_reason": reason
    }
    
def main() -> None:
    experiment_start = time.perf_counter()
    standard_df = load_standard_log(
        STANDARD_PATH_1,
        STANDARD_PATH_2
    )

    standard_df = standard_df.sort_values(
        ["user_id", "time_ms"]
    ).reset_index(drop=True)

    print(
        "Distinct dates:",
        standard_df["date"].nunique()
    )
    print(
        "First date:",
        standard_df["date"].min()
    )
    print(
        "Last date:",
        standard_df["date"].max()
    )

    # Her kullanıcının kaç farklı günde aktif olduğunu bul
    active_day_counts = (
        standard_df.groupby("user_id")["date"]
        .nunique()
    )

    # Yalnızca 31 farklı günde aktif kullanıcılar
    active_users = active_day_counts[
        active_day_counts == 31
    ].index

    selected_users = list(
        active_users[:NUMBER_OF_USERS]
    )
    standard_df = standard_df[
        standard_df["user_id"].isin(selected_users)
    ].copy()

    print(
        "Users active on 31 days:",
        len(active_users)
    )
    print(
        "Interactions after active-user filtering:",
        len(standard_df)
    )

    video_ids = set(
        standard_df["video_id"]
        .dropna()
        .unique()
    )

    print(
        "Unique videos to match:",
        len(video_ids)
    )

    captions_df = load_captions(
        CAPTION_PATH,
        video_ids
    )

    categories_df = load_categories(
        CATEGORY_PATH,
        video_ids
    )

    print(
        "Matched captions:",
        len(captions_df)
    )
    print(
        "Matched categories:",
        len(categories_df)
    )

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

    # Caption ve ilk seviye kategori zorunlu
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

    print(
        "\nUsable interactions:",
        len(usable_df)
    )
    print(
        "Usable users:",
        usable_df["user_id"].nunique()
    )

    print("\nSample:")
    print(
        usable_df[
            [
                "user_id",
                "video_id",
                "date",
                "time_ms",
                "is_click",
                "long_view",
                "first_level_category_name",
                "second_level_category_name",
                "caption"
            ]
        ]
        .head()
        .to_string()
    )

    print("\nSelected users:", selected_users)

    results = []

    for user_id in selected_users:
        user_df = (
            usable_df[usable_df["user_id"] == user_id]
            .sort_values(["time_ms", "video_id"])
            .reset_index(drop=True)
        )

        minimum_required = (
            CANDIDATE_CUTOFF + CANDIDATES_PER_USER
        )

        if len(user_df) < minimum_required:
            print(
                f"User {user_id} skipped: "
                f"only {len(user_df)} usable interactions."
            )
            continue

        print(
            f"\nUser {user_id}: "
            f"{len(user_df)} usable interactions"
        )

        
        # Candidate seçimi tüm history-length deneylerinde aynı noktadan yapılacak
        candidate_reference_df = user_df.iloc[:CANDIDATE_CUTOFF].copy()
        
        candidate_cutoff_time = candidate_reference_df["time_ms"].max()
        
        future_df = user_df[
            user_df["time_ms"] > candidate_cutoff_time
        ].copy()
        
        future_df = (
            future_df
            .sort_values(["time_ms", "video_id"])
            .reset_index(drop=True)
        )
        
        if len(future_df) < CANDIDATES_PER_USER:
            print(
                f"User {user_id} skipped: "
                f"only {len(future_df)} future candidates."
            )
            continue
        
        for candidate_number in range(CANDIDATES_PER_USER):
            candidate_row = future_df.iloc[
                candidate_number
            ].copy()
        
            candidate_time = candidate_row["time_ms"]
        
            eligible_history_df = user_df[
                user_df["time_ms"] < candidate_time
            ].copy()
        
            eligible_history_df = (
                eligible_history_df
                .sort_values(["time_ms", "video_id"])
                .reset_index(drop=True)
            )
        
            if HISTORY_LENGTH == 0:
                history_df = eligible_history_df.iloc[0:0].copy()
            else:
                history_df = (
                    eligible_history_df
                    .tail(HISTORY_LENGTH)
                    .copy()
                )
            candidate_first_category = candidate_row[
                "first_level_category_name"
            ]
            
            user_summary = build_user_summary(
                history_df=history_df,
                candidate_first_category=candidate_first_category
            )
            if SHUFFLE_HISTORY and not history_df.empty:
                history_df = (
                    history_df
                    .sample(
                        frac=1,
                        random_state=RANDOM_SEED
                    )
                    .reset_index(drop=True)
                )
            print(
                f"History size: {len(history_df)}"
            )
                    
            print(
                f"History length: {HISTORY_LENGTH} | "
                f"Actual history rows: {len(history_df)} | "
                f"Candidate cutoff time: {int(candidate_cutoff_time)} | "
                f"Candidate time: {int(candidate_time)}"
            )

            system_prompt, user_prompt = build_prompt(
                history_df=history_df,
                candidate_row=candidate_row,
                user_summary=user_summary
            )

            prediction_time_seconds = None
            model_response = None


            try:
                prediction_start = time.perf_counter()
            
                model_response = query_model(
                    system_prompt,
                    user_prompt,
                    temperature=TEMPERATURE
                )
            
                prediction_time_seconds = (
                    time.perf_counter() - prediction_start
                )
            
                (
                    predicted_click,
                    predicted_long_view,
                    prediction_reason,
                    evidence_history_indices
                ) = parse_prediction(model_response)
            
                error = None
            
            except Exception as exc:
                prediction_reason = None
                evidence_history_indices = []
                predicted_click = None
                predicted_long_view = None
                error = str(exc)
                print(
                    f"Prediction error for user {user_id}: {error}"
                )

            baseline_result = category_baseline(
                history_df=history_df,
                candidate_row=candidate_row
            )

            actual_click = int(candidate_row["is_click"])
            actual_long_view = int(
                candidate_row["long_view"]
            )

            results.append(
                {
                    "user_id": int(user_id),
                    "candidate_number": candidate_number + 1,
                    "history_length": HISTORY_LENGTH,
                    "candidate_video_id": int(
                        candidate_row["video_id"]
                    ),
                    "candidate_date": int(
                        candidate_row["date"]
                    ),
                    "candidate_time_ms": int(
                        candidate_row["time_ms"]
                    ),
                    "first_level_category": candidate_row[
                        "first_level_category_name"
                    ],
                    "second_level_category": candidate_row[
                        "second_level_category_name"
                    ],
                    "caption": candidate_row["caption"],
                    "temperature": TEMPERATURE,
                    "prediction_time_seconds": prediction_time_seconds,
                    "predicted_click": predicted_click,
                    "actual_click": actual_click,
                    "click_correct": (
                        predicted_click == actual_click
                        if predicted_click is not None
                        else None
                    ),
                    "predicted_long_view": (
                        predicted_long_view
                    ),
                    "actual_long_view": actual_long_view,
                    "long_view_correct": (
                        predicted_long_view
                        == actual_long_view
                        if predicted_long_view is not None
                        else None
                    ),
                    "baseline_predicted_click": baseline_result[
                        "baseline_predicted_click"
                    ],
                    "baseline_predicted_long_view": baseline_result[
                        "baseline_predicted_long_view"
                    ],
                    "baseline_click_probability": baseline_result[
                        "baseline_click_probability"
                    ],
                    "baseline_long_view_probability": baseline_result[
                        "baseline_long_view_probability"
                    ],
                    "baseline_evidence_type": baseline_result[
                        "baseline_evidence_type"
                    ],
                    "baseline_evidence_count": baseline_result[
                        "baseline_evidence_count"
                    ],
                    "baseline_reason": baseline_result[
                        "baseline_reason"
                    ],
                    "prediction_reason": prediction_reason,

                    "evidence_history_indices": json.dumps(
                        evidence_history_indices
                    ),
                    
                    "evidence_count": len(
                        evidence_history_indices
),
                    "model_response": model_response,
                    "error": error
                }
            )

            print(
                f"User {user_id}, "
                f"candidate {candidate_number + 1}: "
                f"predicted=({predicted_click}, "
                f"{predicted_long_view}), "
                f"actual=({actual_click}, "
                f"{actual_long_view})"
            )

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        OUTPUT_PATH,
        index=False
    )

    print(
        f"\nResults saved to: "
        f"{OUTPUT_PATH.resolve()}"
    )

    valid_results = results_df.dropna(
        subset=[
        "predicted_click",
        "predicted_long_view"
        ]
    )

    if not valid_results.empty:
        print_binary_metrics(
            actual=valid_results["actual_click"],
            predicted=valid_results["predicted_click"],
            label_name="Click"
        )

        print_binary_metrics(
            actual=valid_results["actual_long_view"],
            predicted=valid_results["predicted_long_view"],
            label_name="Long-view"
        )

        print("\nClick actual distribution:")
        print(
            valid_results["actual_click"]
            .value_counts()
            .sort_index()
        )

        print("\nClick predicted distribution:")
        print(
            valid_results["predicted_click"]
            .value_counts()
            .sort_index()
        )

        print("\nLong-view actual distribution:")
        print(
            valid_results["actual_long_view"]
            .value_counts()
            .sort_index()
        )

        print("\nLong-view predicted distribution:")
        print(
            valid_results["predicted_long_view"]
            .value_counts()
            .sort_index()
        )

        print("\nPredicted behavior combinations:")
        print(
            valid_results[
                [
                    "predicted_click",
                    "predicted_long_view"
                ]
            ]
            .value_counts()
            .sort_index()
        )

        print("\nActual behavior combinations:")
        print(
            valid_results[
                [
                    "actual_click",
                    "actual_long_view"
                ]
            ]
            .value_counts()
            .sort_index()
        )
        print("\n========== CATEGORY BASELINE ==========")

        print_binary_metrics(
            actual=valid_results["actual_click"],
            predicted=valid_results[
                "baseline_predicted_click"
            ],
            label_name="Baseline click"
        )
        
        print_binary_metrics(
            actual=valid_results["actual_long_view"],
            predicted=valid_results[
                "baseline_predicted_long_view"
            ],
            label_name="Baseline long-view"
        )


if __name__ == "__main__":
    main()