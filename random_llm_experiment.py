from pathlib import Path

import pandas as pd


DATA_PATH = Path(
    "/home/datasets/KuaiRand/KuaiRand-1K/data/"
    "log_random_4_22_to_5_08_1k.csv"
)

CAPTION_PATH = Path(
    "/home/datasets/KuaiRand/kuairand_video_captions.csv"
)

CATEGORY_PATH = Path(
    "/home/datasets/KuaiRand/kuairand_video_categories.csv"
)


def load_random_log(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    return pd.read_csv(path)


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


def main() -> None:
    random_df = load_random_log(DATA_PATH)

    random_df = random_df.sort_values(
        ["user_id", "time_ms"]
    ).reset_index(drop=True)

    # Her kullanıcının kaç farklı günde aktif olduğunu bul
    active_day_counts = (
        random_df.groupby("user_id")["date"]
        .nunique()
    )

    # Yalnızca 31 farklı günde aktif kullanıcılar
    active_users = active_day_counts[
        active_day_counts == 31
    ].index

    random_df = random_df[
        random_df["user_id"].isin(active_users)
    ].copy()

    print("Users active on 31 days:", len(active_users))
    print(
        "Interactions after active-user filtering:",
        len(random_df)
    )

    video_ids = set(
        random_df["video_id"]
        .dropna()
        .unique()
    )

    print("Unique videos to match:", len(video_ids))

    captions_df = load_captions(
        CAPTION_PATH,
        video_ids
    )

    categories_df = load_categories(
        CATEGORY_PATH,
        video_ids
    )

    print("Matched captions:", len(captions_df))
    print("Matched categories:", len(categories_df))

    merged_df = random_df.merge(
        captions_df,
        left_on="video_id",
        right_on="final_video_id",
        how="left"
    )

    merged_df = merged_df.drop(
        columns="final_video_id"
    )

    merged_df = merged_df.merge(
        categories_df,
        left_on="video_id",
        right_on="final_video_id",
        how="left"
    )

    merged_df = merged_df.drop(
        columns="final_video_id"
    )

    # Başlangıçta gerçek caption ve kategori şart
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

    print("\nUsable interactions:", len(usable_df))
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


if __name__ == "__main__":
    main()