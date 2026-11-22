"""Convert MovieLens ratings into per-user sequences for recommendation models."""

from __future__ import annotations

import argparse
import math
import random
import sys
from pathlib import Path
from typing import NamedTuple

# This script name otherwise shadows Python's standard-library tokenize module.
_script_dir = Path(__file__).resolve().parent
sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != _script_dir]

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

SECONDS_PER_DAY = 24 * 60 * 60
MIN_INTERACTIONS = 3
GAP_BUCKETS = {
    0: "start",
    1: "same_day",
    2: "within_week",
    3: "within_month",
    4: "30_days_or_more",
}

SEQUENCES_SCHEMA = pa.schema(
    [
        ("user_id", pa.int32()),
        ("train_tokens", pa.list_(pa.int32())),
        ("train_ratings", pa.list_(pa.float32())),
        ("train_gap_buckets", pa.list_(pa.int8())),
        ("validation_token", pa.int32()),
        ("validation_rating", pa.float32()),
        ("validation_gap_bucket", pa.int8()),
        ("test_token", pa.int32()),
    ]
)


class TokenizedRatings(NamedTuple):
    user_ids: np.ndarray
    movie_ids: np.ndarray
    tokens: np.ndarray
    ratings: np.ndarray
    timestamps: np.ndarray
    starts: np.ndarray
    ends: np.ndarray
    initial_interactions: int
    rating_filtered_interactions: int = 0
    duplicate_interactions: int = 0
    short_users_dropped: int = 0
    short_user_interactions_dropped: int = 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("~/data/movielens/ml-25m").expanduser(),
        help="Directory containing ratings.csv and movies.csv.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("~/data/movielens/processed").expanduser(),
        help="Directory for sequences.parquet and items.parquet.",
    )
    parser.add_argument(
        "--min-rating",
        type=float,
        default=None,
        help="Drop ratings strictly below this threshold immediately after loading (default: no filtering).",
    )
    parser.add_argument("--batch-users", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--spot-check-user",
        type=int,
        help="User ID to print for the title/order spot check (random if omitted).",
    )
    parser.add_argument(
        "--drop-short-users",
        action="store_true",
        help=f"Drop users with fewer than {MIN_INTERACTIONS} interactions instead of raising.",
    )
    args = parser.parse_args()
    args.input_dir = args.input_dir.expanduser()
    args.output_dir = args.output_dir.expanduser()
    if args.batch_users < 1:
        parser.error("--batch-users must be positive")
    if args.min_rating is not None and not math.isfinite(args.min_rating):
        parser.error("--min-rating must be a finite number")
    return args


def load_and_tokenize_ratings(
    ratings_path: Path,
    *,
    min_rating: float | None = None,
    drop_short_users: bool = False,
) -> tuple[TokenizedRatings, np.ndarray]:
    """Load ratings.csv, optionally filter by rating, deduplicate, and factorize movieIds."""
    ratings = pd.read_csv(
        ratings_path,
        usecols=["userId", "movieId", "rating", "timestamp"],
        dtype={
            "userId": np.int32,
            "movieId": np.int32,
            "rating": np.float32,
            "timestamp": np.int64,
        },
        engine="pyarrow",
    )
    initial_interactions = len(ratings)
    if not initial_interactions:
        raise ValueError(f"No ratings found in {ratings_path}")

    rating_filtered_interactions = 0
    if min_rating is not None:
        ratings = ratings.loc[ratings["rating"] >= min_rating].reset_index(drop=True)
        rating_filtered_interactions = initial_interactions - len(ratings)
        if not len(ratings):
            raise ValueError(
                f"No ratings >= {min_rating} found in {ratings_path}"
            )

    after_rating_filter = len(ratings)

    # Single-pass stable lexsort preserves source order for equal (userId, timestamp).
    ratings = ratings.sort_values(
        ["userId", "timestamp"], kind="stable", ignore_index=True
    )
    ratings = ratings.drop_duplicates(
        ["userId", "movieId"], keep="last", ignore_index=True
    )
    duplicate_interactions = after_rating_filter - len(ratings)

    user_ids = ratings["userId"].to_numpy()
    starts = np.r_[0, np.flatnonzero(user_ids[1:] != user_ids[:-1]) + 1]
    ends = np.r_[starts[1:], len(ratings)]
    sequence_lengths = ends - starts

    short_users_dropped = 0
    short_user_interactions_dropped = 0
    short_mask = sequence_lengths < MIN_INTERACTIONS
    if np.any(short_mask):
        if not (drop_short_users or min_rating is not None):
            short_users = user_ids[starts[short_mask]][:10].tolist()
            raise ValueError(
                f"Each user needs at least {MIN_INTERACTIONS} interactions for "
                f"train/validation/test splitting; userId examples: {short_users}"
            )
        short_users_dropped = int(short_mask.sum())
        short_user_interactions_dropped = int(sequence_lengths[short_mask].sum())
        keep_user_mask = ~short_mask
        keep_row_mask = np.repeat(keep_user_mask, sequence_lengths)
        ratings = ratings.loc[keep_row_mask].reset_index(drop=True)
        if not len(ratings):
            raise ValueError(
                f"No users have at least {MIN_INTERACTIONS} interactions after filtering"
            )
        user_ids = ratings["userId"].to_numpy()
        starts = np.r_[0, np.flatnonzero(user_ids[1:] != user_ids[:-1]) + 1]
        ends = np.r_[starts[1:], len(ratings)]

    codes, unique_movies = pd.factorize(ratings["movieId"], sort=True)
    tokens = (codes + 1).astype(np.int32)

    tokenized = TokenizedRatings(
        user_ids=user_ids,
        movie_ids=ratings["movieId"].to_numpy(),
        tokens=tokens,
        ratings=ratings["rating"].to_numpy(),
        timestamps=ratings["timestamp"].to_numpy(),
        starts=starts,
        ends=ends,
        initial_interactions=initial_interactions,
        rating_filtered_interactions=rating_filtered_interactions,
        duplicate_interactions=duplicate_interactions,
        short_users_dropped=short_users_dropped,
        short_user_interactions_dropped=short_user_interactions_dropped,
    )
    return tokenized, unique_movies.to_numpy(dtype=np.int32)


def build_items_table(movies_path: Path, unique_movies: np.ndarray) -> pd.DataFrame:
    """Build the vocabulary DataFrame joined with movie titles and genres."""
    movies = pd.read_csv(
        movies_path,
        usecols=["movieId", "title", "genres"],
        dtype={"movieId": np.int32},
        engine="pyarrow",
    )
    if movies["movieId"].duplicated().any():
        raise ValueError("movies.csv contains duplicate movieId values")

    vocabulary = pd.DataFrame(
        {
            "token_id": np.arange(1, len(unique_movies) + 1, dtype=np.int32),
            "movieId": unique_movies,
        }
    )
    items = vocabulary.merge(movies, on="movieId", how="left", validate="one_to_one")
    if items["title"].isna().any():
        missing_ids = items.loc[items["title"].isna(), "movieId"].head(10).tolist()
        raise ValueError(
            f"Rated movies are missing metadata; movieId examples: {missing_ids}"
        )
    return items


def compute_gap_buckets(timestamps: np.ndarray, starts: np.ndarray) -> np.ndarray:
    """Compute discretized time-gap buckets between consecutive user interactions."""
    gap_buckets = np.empty(len(timestamps), dtype=np.int8)
    gap_buckets[0] = 0
    elapsed_seconds = np.diff(timestamps)
    gap_buckets[1:] = np.select(
        [
            elapsed_seconds < SECONDS_PER_DAY,
            elapsed_seconds < 7 * SECONDS_PER_DAY,
            elapsed_seconds < 30 * SECONDS_PER_DAY,
        ],
        [1, 2, 3],
        default=4,
    )
    gap_buckets[starts] = 0
    return gap_buckets


def build_sequences_table(
    data: TokenizedRatings, gap_buckets: np.ndarray
) -> pa.Table:
    """Construct the Arrow table of per-user sequences without Python row loops."""
    num_interactions = len(data.tokens)
    is_train = np.ones(num_interactions, dtype=bool)
    is_train[data.ends - 2] = False
    is_train[data.ends - 1] = False

    training_lengths = (data.ends - data.starts) - 2
    offsets = pa.array(
        np.r_[np.int32(0), np.cumsum(training_lengths, dtype=np.int32)],
        type=pa.int32(),
    )

    return pa.Table.from_arrays(
        [
            pa.array(data.user_ids[data.starts], type=pa.int32()),
            pa.ListArray.from_arrays(
                offsets, pa.array(data.tokens[is_train], type=pa.int32())
            ),
            pa.ListArray.from_arrays(
                offsets, pa.array(data.ratings[is_train], type=pa.float32())
            ),
            pa.ListArray.from_arrays(
                offsets, pa.array(gap_buckets[is_train], type=pa.int8())
            ),
            pa.array(data.tokens[data.ends - 2], type=pa.int32()),
            pa.array(data.ratings[data.ends - 2], type=pa.float32()),
            pa.array(gap_buckets[data.ends - 2], type=pa.int8()),
            pa.array(data.tokens[data.ends - 1], type=pa.int32()),
        ],
        schema=SEQUENCES_SCHEMA,
    )


def verify_and_spot_check(
    data: TokenizedRatings,
    items: pd.DataFrame,
    *,
    seed: int,
    spot_check_user: int | None,
) -> tuple[int, int, list[str], list[str]]:
    """Run leakage checks on sampled users and verify title order for one user."""
    rng = random.Random(seed)
    num_users = len(data.starts)
    check_indices = rng.sample(range(num_users), min(5, num_users))
    for index in check_indices:
        start, end = int(data.starts[index]), int(data.ends[index])
        training_tokens = data.tokens[start : end - 2]
        if data.tokens[end - 1] in training_tokens:
            raise AssertionError(
                f"Test token leaked into training for user {data.user_ids[start]}"
            )
        if data.tokens[end - 2] in training_tokens:
            raise AssertionError(
                f"Validation token leaked into training for user {data.user_ids[start]}"
            )

    if spot_check_user is None:
        spot_index = rng.randrange(num_users)
    else:
        matching = np.flatnonzero(data.user_ids[data.starts] == spot_check_user)
        if not len(matching):
            raise ValueError(f"Unknown spot-check userId: {spot_check_user}")
        spot_index = int(matching[0])

    spot_start, spot_end = int(data.starts[spot_index]), int(data.ends[spot_index])
    spot_user_id = int(data.user_ids[spot_start])
    user_movie_ids = data.movie_ids[spot_start:spot_end]
    user_tokens = data.tokens[spot_start:spot_end]

    # Direct array indexing via binary search on sorted movieIds and 1-based token_id.
    item_titles = items["title"].to_numpy()
    item_movie_ids = items["movieId"].to_numpy()
    movie_positions = np.searchsorted(item_movie_ids, user_movie_ids)
    raw_titles = item_titles[movie_positions].tolist()
    decoded_titles = item_titles[user_tokens - 1].tolist()
    if raw_titles != decoded_titles:
        raise AssertionError(
            "Spot-check title order differs between raw movies and tokens"
        )

    return len(check_indices), spot_user_id, raw_titles, decoded_titles


def main() -> None:
    args = parse_args()
    ratings_path = args.input_dir / "ratings.csv"
    movies_path = args.input_dir / "movies.csv"
    for path in (ratings_path, movies_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required input file does not exist: {path}")

    data, unique_movies = load_and_tokenize_ratings(
        ratings_path,
        min_rating=args.min_rating,
        drop_short_users=args.drop_short_users,
    )
    items = build_items_table(movies_path, unique_movies)
    gap_buckets = compute_gap_buckets(data.timestamps, data.starts)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    items_path = args.output_dir / "items.parquet"
    items.to_parquet(items_path, index=False)

    sequences_path = args.output_dir / "sequences.parquet"
    sequences_table = build_sequences_table(data, gap_buckets)
    pq.write_table(
        sequences_table,
        sequences_path,
        compression="zstd",
        row_group_size=args.batch_users,
    )
    rows_written = sequences_table.num_rows

    num_checked, spot_user_id, raw_titles, decoded_titles = verify_and_spot_check(
        data,
        items,
        seed=args.seed,
        spot_check_user=args.spot_check_user,
    )

    sequence_lengths = data.ends - data.starts
    training_lengths = sequence_lengths - 2
    num_interactions = len(data.tokens)

    if args.min_rating is None:
        print(f"Users: {len(data.starts):,} (MovieLens 25M expected: 162,541)")
    else:
        print(f"Users: {len(data.starts):,} (min_rating={args.min_rating})")
        print(
            f"Raw interactions: {data.initial_interactions:,} "
            f"(dropped {data.rating_filtered_interactions:,} with rating < {args.min_rating})"
        )
    print(
        f"Interactions kept: {num_interactions:,} "
        f"(removed {data.duplicate_interactions:,} repeated user/movie pairs, "
        f"dropped {data.short_users_dropped:,} short users with "
        f"{data.short_user_interactions_dropped:,} interactions)"
    )
    print(f"Vocabulary size: {len(items):,} (token 0 reserved for padding)")
    print(
        "Full history lengths: "
        f"min={sequence_lengths.min()}, mean={sequence_lengths.mean():.1f}, "
        f"max={sequence_lengths.max()}"
    )
    print(
        "Training sequence lengths: "
        f"min={training_lengths.min()}, mean={training_lengths.mean():.1f}, "
        f"max={training_lengths.max()}"
    )
    print(f"Gap bucket IDs: {GAP_BUCKETS}")
    print(
        f"Leakage check: passed for {num_checked} sampled users "
        "(validation/test answers are not in training)."
    )
    print(f"Spot check user {spot_user_id} raw ordered titles: {raw_titles}")
    print(f"Spot check user {spot_user_id} decoded token titles: {decoded_titles}")
    print(f"Wrote {rows_written:,} users to {sequences_path}")
    print(f"Wrote {len(items):,} vocabulary items to {items_path}")


if __name__ == "__main__":
    main()
