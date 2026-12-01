"""Dataset, DataLoader, evaluation helpers, and genre mapping for Transformer v1."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

# Prevent src/tokenize.py from shadowing Python's standard-library tokenize module.
_script_dir = Path(__file__).resolve().parent
_repo_root = _script_dir.parent
sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != _script_dir]
if str(_repo_root) not in sys.path:
    sys.path.insert(0, str(_repo_root))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402

DEFAULT_DATA_DIR = Path("~/data/movielens/processed").expanduser()
DEFAULT_GENRE_MAP_PATH = _script_dir / "genre_map.json"
DEFAULT_TOKEN_GENRES_PATH = _script_dir / "token_genres.npy"
DEFAULT_MAX_LEN = 500


def compute_genre_mapping(
    items_path: Path = DEFAULT_DATA_DIR / "items.parquet",
) -> tuple[dict[str, Any], np.ndarray]:
    """Compute first-genre mapping dict and per-token genre ID array from items.parquet."""
    items_path = Path(items_path).expanduser()
    items = pd.read_parquet(items_path, columns=["token_id", "genres"])
    token_ids = items["token_id"].to_numpy(dtype=np.int64)
    num_items = len(items)
    if num_items == 0:
        raise ValueError(f"items.parquet is empty: {items_path}")
    if not np.array_equal(token_ids, np.arange(1, num_items + 1, dtype=np.int64)):
        raise ValueError("items.parquet token_id must be contiguous 1..num_items")
    if items["genres"].isna().any():
        raise ValueError("items.parquet contains null genres")

    first_genres = items["genres"].astype(str).str.split("|").str[0]
    distinct_genres = sorted(first_genres.unique().tolist())
    genre_to_id = {genre: idx for idx, genre in enumerate(distinct_genres)}

    token_genres = np.full(num_items + 1, -1, dtype=np.int16)
    token_genres[1:] = first_genres.map(genre_to_id).to_numpy(dtype=np.int16)

    if (token_genres[1:] < 0).any() or (token_genres[1:] >= len(distinct_genres)).any():
        raise ValueError("Invalid genre ID encountered while building token_genres")

    genre_map = {
        "genre_to_id": genre_to_id,
        "id_to_genre": distinct_genres,
        "num_genres": len(distinct_genres),
        "num_items": num_items,
        "padding_token_id": 0,
        "padding_genre_id": -1,
    }
    return genre_map, token_genres


def build_genre_mapping(
    items_path: Path = DEFAULT_DATA_DIR / "items.parquet",
    genre_map_path: Path = DEFAULT_GENRE_MAP_PATH,
    token_genres_path: Path = DEFAULT_TOKEN_GENRES_PATH,
) -> tuple[dict[str, Any], np.ndarray]:
    """Build first-genre mapping JSON and per-token genre ID array from items.parquet."""
    genre_map, token_genres = compute_genre_mapping(items_path)
    genre_map_path = Path(genre_map_path).expanduser()
    token_genres_path = Path(token_genres_path).expanduser()

    genre_map_path.parent.mkdir(parents=True, exist_ok=True)
    with genre_map_path.open("w", encoding="utf-8") as f:
        json.dump(genre_map, f, indent=2)
        f.write("\n")

    token_genres_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(token_genres_path, token_genres)
    return genre_map, token_genres


def load_genre_mapping(
    genre_map_path: Path | None = DEFAULT_GENRE_MAP_PATH,
    token_genres_path: Path | None = DEFAULT_TOKEN_GENRES_PATH,
    items_path: Path | None = DEFAULT_DATA_DIR / "items.parquet",
) -> tuple[dict[str, Any], np.ndarray]:
    """Load genre_map.json and token_genres.npy, or compute in-memory when paths are None."""
    if genre_map_path is None or token_genres_path is None:
        if items_path is None:
            raise ValueError(
                "items_path is required when genre_map_path or token_genres_path is None"
            )
        return compute_genre_mapping(items_path)

    genre_map_path = Path(genre_map_path).expanduser()
    token_genres_path = Path(token_genres_path).expanduser()
    if not genre_map_path.is_file() or not token_genres_path.is_file():
        if items_path is None:
            raise FileNotFoundError(
                f"Genre mapping files not found: {genre_map_path}, {token_genres_path}"
            )
        return build_genre_mapping(items_path, genre_map_path, token_genres_path)

    with genre_map_path.open("r", encoding="utf-8") as f:
        genre_map = json.load(f)
    token_genres = np.load(token_genres_path)
    if token_genres.ndim != 1 or len(token_genres) != genre_map["num_items"] + 1:
        raise ValueError(
            f"token_genres shape {token_genres.shape} does not match "
            f"num_items + 1 ({genre_map['num_items'] + 1})"
        )
    return genre_map, token_genres


def build_item_genre_vectors(
    items_path: Path = DEFAULT_DATA_DIR / "items.parquet",
    genre_map_path: Path | None = DEFAULT_GENRE_MAP_PATH,
    *,
    dtype: np.dtype[Any] | type[np.floating[Any]] = np.float32,
) -> np.ndarray:
    """Build per-token uniform multi-genre probability vectors (num_items + 1, num_genres).

    Row 0 (padding token) is the zero vector. Every real movie row is uniform over its
    pipe-separated genres in items.parquet and sums to 1. "(no genres listed)" maps to
    genre 0 alone. When genre_map_path is None, the genre vocabulary is derived directly
    from items_path without reading or writing external mapping files.
    """
    items_path = Path(items_path).expanduser()
    items = pd.read_parquet(items_path, columns=["token_id", "genres"])
    token_ids = items["token_id"].to_numpy(dtype=np.int64)
    num_items = len(items)
    if num_items == 0:
        raise ValueError(f"items.parquet is empty: {items_path}")
    if not np.array_equal(token_ids, np.arange(1, num_items + 1, dtype=np.int64)):
        raise ValueError("items.parquet token_id must be contiguous 1..num_items")
    if items["genres"].isna().any():
        raise ValueError("items.parquet contains null genres")

    genres_series = items["genres"].astype(str)
    if genre_map_path is not None:
        resolved_genre_map_path = Path(genre_map_path).expanduser()
        with resolved_genre_map_path.open("r", encoding="utf-8") as f:
            genre_map = json.load(f)
        genre_to_id: dict[str, int] = genre_map["genre_to_id"]
        num_genres = int(genre_map["num_genres"])
        if num_genres < 1:
            raise ValueError(f"num_genres must be positive, got {num_genres}")
        if genre_to_id.get("(no genres listed)") != 0:
            raise ValueError(
                f"Expected '(no genres listed)' at genre ID 0 in {resolved_genre_map_path}, "
                f"got {genre_to_id.get('(no genres listed)')!r}"
            )
    else:
        all_genres = sorted(
            {
                genre
                for genres_str in genres_series
                for genre in (
                    ["(no genres listed)"]
                    if genres_str == "(no genres listed)"
                    else genres_str.split("|")
                )
            }
        )
        genre_to_id = {genre: idx for idx, genre in enumerate(all_genres)}
        num_genres = len(all_genres)
        if num_genres < 1:
            raise ValueError(f"num_genres must be positive, got {num_genres}")
        if (
            "(no genres listed)" in genre_to_id
            and genre_to_id["(no genres listed)"] != 0
        ):
            raise ValueError(
                f"Expected '(no genres listed)' at genre ID 0, "
                f"got {genre_to_id['(no genres listed)']!r}"
            )

    vectors = np.zeros((num_items + 1, num_genres), dtype=np.float64)
    for tid, genres_str in zip(token_ids, genres_series):
        if genres_str == "(no genres listed)":
            vectors[tid, genre_to_id["(no genres listed)"]] = 1.0
            continue
        parts = genres_str.split("|")
        if not parts or any(not g for g in parts):
            raise ValueError(f"Invalid empty genre for token_id={tid}: {genres_str!r}")
        weight = 1.0 / len(parts)
        for genre in parts:
            if genre not in genre_to_id:
                raise ValueError(f"Unknown genre {genre!r} for token_id={tid}")
            vectors[tid, genre_to_id[genre]] += weight

    return vectors.astype(dtype, copy=False)


def compute_cumulative_genre_profiles(
    train_offsets: np.ndarray,
    train_tokens: np.ndarray,
    item_genre_vectors: np.ndarray,
    *,
    val_tokens: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Compute causal per-event cumulative mean genre profiles aligned with CSR arrays.

    For each user u and event index i (0 <= i < L), train_profiles[s + i] is the mean
    of item_genre_vectors[train_tokens[s : s + i + 1]] accumulated in float64 per user
    and stored as float32. When val_tokens is provided, also returns per-user final-position
    test profiles (num_users, num_genres) in float32 equal to the cumulative mean over
    each user's full training history plus val_tokens[u].
    """
    item_vecs_f64 = np.asarray(item_genre_vectors, dtype=np.float64)
    if item_vecs_f64.ndim != 2 or item_vecs_f64.shape[1] < 1:
        raise ValueError(
            f"item_genre_vectors must be 2D with positive num_genres, got {item_vecs_f64.shape}"
        )
    if len(train_offsets) < 1:
        raise ValueError("train_offsets must have at least 1 entry")
    num_users = len(train_offsets) - 1
    num_events = len(train_tokens)
    num_genres = int(item_vecs_f64.shape[1])
    if int(train_offsets[0]) != 0 or int(train_offsets[-1]) != num_events:
        raise ValueError(
            f"train_offsets bounds ({int(train_offsets[0])}, {int(train_offsets[-1])}) "
            f"do not match len(train_tokens)={num_events}"
        )
    if val_tokens is not None and len(val_tokens) != num_users:
        raise ValueError(
            f"val_tokens length {len(val_tokens)} does not match num_users {num_users}"
        )

    train_profiles = np.empty((num_events, num_genres), dtype=np.float32)
    test_last_profiles = (
        np.empty((num_users, num_genres), dtype=np.float32)
        if val_tokens is not None
        else None
    )

    lengths = np.diff(train_offsets)
    max_seq_len = int(lengths.max()) if len(lengths) > 0 else 0
    counts = np.arange(1, max_seq_len + 1, dtype=np.float64)[:, None]

    for u in range(num_users):
        s = int(train_offsets[u])
        e = int(train_offsets[u + 1])
        seq_len = e - s
        if seq_len > 0:
            cs = np.cumsum(item_vecs_f64[train_tokens[s:e]], axis=0)
            if test_last_profiles is not None:
                assert val_tokens is not None
                test_last_profiles[u] = (
                    cs[-1] + item_vecs_f64[int(val_tokens[u])]
                ) / float(seq_len + 1)
            cs /= counts[:seq_len]
            train_profiles[s:e] = cs
        elif test_last_profiles is not None:
            assert val_tokens is not None
            test_last_profiles[u] = item_vecs_f64[int(val_tokens[u])]

    return train_profiles, test_last_profiles


def build_sorted_history(
    num_users: int,
    train_offsets: np.ndarray,
    train_tokens: np.ndarray,
) -> np.ndarray:
    """Return per-user sorted train_tokens (int32) aligned with train_offsets."""
    lengths = np.diff(train_offsets)
    pair_users = np.repeat(np.arange(num_users, dtype=np.int32), lengths)
    order = np.lexsort((train_tokens, pair_users))
    return np.ascontiguousarray(train_tokens[order], dtype=np.int32)


class SequenceData:
    """In-memory CSR representation of MovieLens sequences for training and evaluation."""

    def __init__(
        self,
        num_users: int,
        num_items: int,
        train_offsets: np.ndarray,
        train_tokens: np.ndarray,
        train_ratings: np.ndarray,
        train_gap_buckets: np.ndarray,
        val_tokens: np.ndarray,
        val_ratings: np.ndarray,
        val_gap_buckets: np.ndarray,
        test_tokens: np.ndarray,
        sorted_history_tokens: np.ndarray,
        train_genre_profiles: np.ndarray | None = None,
        test_last_genre_profiles: np.ndarray | None = None,
    ) -> None:
        self.num_users = num_users
        self.num_items = num_items
        self.train_offsets = train_offsets
        self.train_tokens = train_tokens
        self.train_ratings = train_ratings
        self.train_gap_buckets = train_gap_buckets
        self.val_tokens = val_tokens
        self.val_ratings = val_ratings
        self.val_gap_buckets = val_gap_buckets
        self.test_tokens = test_tokens
        self.sorted_history_tokens = sorted_history_tokens

        if train_genre_profiles is not None:
            if (
                train_genre_profiles.ndim != 2
                or train_genre_profiles.shape[0] != len(train_tokens)
                or train_genre_profiles.dtype != np.float32
            ):
                raise ValueError(
                    "train_genre_profiles must be float32 of shape (len(train_tokens), num_genres), "
                    f"got {train_genre_profiles.shape} ({train_genre_profiles.dtype})"
                )
            self.num_genres = int(train_genre_profiles.shape[1])
            if test_last_genre_profiles is not None and (
                test_last_genre_profiles.shape != (num_users, self.num_genres)
                or test_last_genre_profiles.dtype != np.float32
            ):
                raise ValueError(
                    "test_last_genre_profiles must be float32 of shape (num_users, num_genres), "
                    f"got {test_last_genre_profiles.shape} ({test_last_genre_profiles.dtype})"
                )
        else:
            self.num_genres = 0
        self.train_genre_profiles = train_genre_profiles
        self.test_last_genre_profiles = test_last_genre_profiles

        lengths = np.diff(train_offsets)
        self.max_hist_len = int(lengths.max()) if len(lengths) > 0 else 0
        self.max_search_steps = max(1, self.max_hist_len.bit_length())

    @property
    def has_genre_profiles(self) -> bool:
        """Whether per-event cumulative genre profiles are loaded."""
        return self.train_genre_profiles is not None

    @classmethod
    def load(
        cls,
        data_dir: Path = DEFAULT_DATA_DIR,
        *,
        max_users: int | None = None,
        train_user_frac: float | None = None,
        frac_seed: int = 42,
        include_genre_profiles: bool = False,
        genre_map_path: Path | None = None,
    ) -> SequenceData:
        """Load items.parquet and sequences.parquet from data_dir."""
        data_dir = Path(data_dir).expanduser()
        items_table = pq.read_table(data_dir / "items.parquet", columns=["token_id"])
        num_items = items_table.num_rows

        seq_table = pq.read_table(
            data_dir / "sequences.parquet",
            columns=[
                "train_tokens",
                "train_ratings",
                "train_gap_buckets",
                "validation_token",
                "validation_rating",
                "validation_gap_bucket",
                "test_token",
            ],
        )
        if train_user_frac is not None:
            if not (0.0 < train_user_frac <= 1.0):
                raise ValueError(
                    f"train_user_frac must be in (0.0, 1.0], got {train_user_frac}"
                )
            if train_user_frac < 1.0:
                keep_count = max(1, int(round(seq_table.num_rows * train_user_frac)))
                rng = np.random.default_rng(frac_seed)
                keep_indices = np.sort(
                    rng.choice(seq_table.num_rows, size=keep_count, replace=False)
                )
                seq_table = seq_table.take(keep_indices)
        if max_users is not None:
            if max_users < 1:
                raise ValueError(f"max_users must be positive, got {max_users}")
            if max_users < seq_table.num_rows:
                seq_table = seq_table.slice(0, max_users)

        num_users = seq_table.num_rows

        tok_list = seq_table["train_tokens"].combine_chunks()
        rat_list = seq_table["train_ratings"].combine_chunks()
        gap_list = seq_table["train_gap_buckets"].combine_chunks()

        raw_offsets = np.array(
            tok_list.offsets.to_numpy(zero_copy_only=False), dtype=np.int64, copy=True
        )
        rat_offsets = np.array(
            rat_list.offsets.to_numpy(zero_copy_only=False), dtype=np.int64, copy=True
        )
        gap_offsets = np.array(
            gap_list.offsets.to_numpy(zero_copy_only=False), dtype=np.int64, copy=True
        )
        if not (
            np.array_equal(raw_offsets, rat_offsets)
            and np.array_equal(raw_offsets, gap_offsets)
        ):
            raise ValueError(
                "train_tokens, train_ratings, and train_gap_buckets offsets do not match"
            )

        base_offset = int(raw_offsets[0])
        end_offset = int(raw_offsets[-1])
        train_offsets = raw_offsets - base_offset

        train_tokens = np.array(
            tok_list.values.to_numpy(zero_copy_only=False)[base_offset:end_offset],
            dtype=np.int32,
            copy=True,
        )
        train_ratings = np.array(
            rat_list.values.to_numpy(zero_copy_only=False)[base_offset:end_offset],
            dtype=np.float32,
            copy=True,
        )
        train_gap_buckets = np.array(
            gap_list.values.to_numpy(zero_copy_only=False)[base_offset:end_offset],
            dtype=np.int8,
            copy=True,
        )
        val_tokens = np.array(
            seq_table["validation_token"].to_numpy(zero_copy_only=False),
            dtype=np.int32,
            copy=True,
        )
        val_ratings = np.array(
            seq_table["validation_rating"].to_numpy(zero_copy_only=False),
            dtype=np.float32,
            copy=True,
        )
        val_gap_buckets = np.array(
            seq_table["validation_gap_bucket"].to_numpy(zero_copy_only=False),
            dtype=np.int8,
            copy=True,
        )
        test_tokens = np.array(
            seq_table["test_token"].to_numpy(zero_copy_only=False),
            dtype=np.int32,
            copy=True,
        )
        sorted_history_tokens = build_sorted_history(
            num_users, train_offsets, train_tokens
        )

        train_genre_profiles: np.ndarray | None = None
        test_last_genre_profiles: np.ndarray | None = None
        if include_genre_profiles:
            if genre_map_path is not None:
                effective_genre_map_path: Path | None = Path(genre_map_path).expanduser()
            elif (
                data_dir.resolve() == DEFAULT_DATA_DIR.resolve()
                and DEFAULT_GENRE_MAP_PATH.is_file()
            ):
                effective_genre_map_path = DEFAULT_GENRE_MAP_PATH
            elif (data_dir / "genre_map.json").is_file():
                effective_genre_map_path = data_dir / "genre_map.json"
            else:
                effective_genre_map_path = None
            item_genre_vectors = build_item_genre_vectors(
                items_path=data_dir / "items.parquet",
                genre_map_path=effective_genre_map_path,
                dtype=np.float64,
            )
            train_genre_profiles, test_last_genre_profiles = (
                compute_cumulative_genre_profiles(
                    train_offsets,
                    train_tokens,
                    item_genre_vectors,
                    val_tokens=val_tokens,
                )
            )

        return cls(
            num_users=num_users,
            num_items=num_items,
            train_offsets=train_offsets,
            train_tokens=train_tokens,
            train_ratings=train_ratings,
            train_gap_buckets=train_gap_buckets,
            val_tokens=val_tokens,
            val_ratings=val_ratings,
            val_gap_buckets=val_gap_buckets,
            test_tokens=test_tokens,
            sorted_history_tokens=sorted_history_tokens,
            train_genre_profiles=train_genre_profiles,
            test_last_genre_profiles=test_last_genre_profiles,
        )

    def get_train_batch(
        self,
        user_indices: np.ndarray,
        max_len: int = DEFAULT_MAX_LEN,
    ) -> dict[str, torch.Tensor]:
        """Build a left-padded training batch for the given user indices."""
        user_indices = np.asarray(user_indices, dtype=np.int64)
        bsz = len(user_indices)

        tokens = np.zeros((bsz, max_len), dtype=np.int32)
        ratings = np.zeros((bsz, max_len), dtype=np.float32)
        gap_buckets = np.zeros((bsz, max_len), dtype=np.int8)
        targets = np.zeros((bsz, max_len), dtype=np.int32)

        offsets = self.train_offsets
        src_tokens = self.train_tokens
        src_ratings = self.train_ratings
        src_gaps = self.train_gap_buckets
        src_profiles = self.train_genre_profiles
        genre_profiles = (
            np.zeros((bsz, max_len, self.num_genres), dtype=np.float32)
            if src_profiles is not None
            else None
        )

        for row, u in enumerate(user_indices):
            s = int(offsets[u])
            e = int(offsets[u + 1])
            seq_len = e - s
            if seq_len >= 2:
                take = min(seq_len - 1, max_len)
                start_pos = e - (take + 1)
                dst = max_len - take
                tokens[row, dst:] = src_tokens[start_pos : e - 1]
                ratings[row, dst:] = src_ratings[start_pos : e - 1]
                gap_buckets[row, dst:] = src_gaps[start_pos : e - 1]
                targets[row, dst:] = src_tokens[start_pos + 1 : e]
                if genre_profiles is not None:
                    assert src_profiles is not None
                    genre_profiles[row, dst:] = src_profiles[start_pos : e - 1]

        batch = {
            "user_ids": torch.from_numpy(user_indices),
            "tokens": torch.from_numpy(tokens),
            "ratings": torch.from_numpy(ratings),
            "gap_buckets": torch.from_numpy(gap_buckets),
            "targets": torch.from_numpy(targets),
        }
        if genre_profiles is not None:
            batch["genre_profiles"] = torch.from_numpy(genre_profiles)
        return batch

    def get_eval_batch(
        self,
        start: int,
        end: int,
        *,
        split: str,
        max_len: int = DEFAULT_MAX_LEN,
        include_genre_profiles: bool = False,
    ) -> (
        tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        | tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
    ):
        """Build left-padded evaluation tensors for users [start:end]."""
        if split not in ("val", "test"):
            raise ValueError(f"split must be 'val' or 'test', got {split!r}")
        bsz = end - start

        tokens = np.zeros((bsz, max_len), dtype=np.int32)
        ratings = np.zeros((bsz, max_len), dtype=np.float32)
        gap_buckets = np.zeros((bsz, max_len), dtype=np.int8)

        offsets = self.train_offsets
        src_tokens = self.train_tokens
        src_ratings = self.train_ratings
        src_gaps = self.train_gap_buckets
        val_tokens = self.val_tokens
        val_ratings = self.val_ratings
        val_gap_buckets = self.val_gap_buckets

        genre_profiles: np.ndarray | None = None
        src_profiles = self.train_genre_profiles
        test_last_profiles = self.test_last_genre_profiles
        if include_genre_profiles:
            if src_profiles is None:
                raise ValueError(
                    "Genre profiles were not loaded on this SequenceData instance"
                )
            if split == "test" and test_last_profiles is None:
                raise ValueError(
                    "test_last_genre_profiles were not loaded on this SequenceData instance"
                )
            genre_profiles = np.zeros((bsz, max_len, self.num_genres), dtype=np.float32)

        if split == "val":
            for row, u in enumerate(range(start, end)):
                s = int(offsets[u])
                e = int(offsets[u + 1])
                take = min(e - s, max_len)
                if take > 0:
                    dst = max_len - take
                    tokens[row, dst:] = src_tokens[e - take : e]
                    ratings[row, dst:] = src_ratings[e - take : e]
                    gap_buckets[row, dst:] = src_gaps[e - take : e]
                    if genre_profiles is not None:
                        assert src_profiles is not None
                        genre_profiles[row, dst:] = src_profiles[e - take : e]
        else:
            for row, u in enumerate(range(start, end)):
                s = int(offsets[u])
                e = int(offsets[u + 1])
                hist_take = min(e - s, max_len - 1)
                if hist_take > 0:
                    dst = max_len - 1 - hist_take
                    tokens[row, dst : max_len - 1] = src_tokens[e - hist_take : e]
                    ratings[row, dst : max_len - 1] = src_ratings[e - hist_take : e]
                    gap_buckets[row, dst : max_len - 1] = src_gaps[e - hist_take : e]
                    if genre_profiles is not None:
                        assert src_profiles is not None
                        genre_profiles[row, dst : max_len - 1] = src_profiles[
                            e - hist_take : e
                        ]
                tokens[row, max_len - 1] = val_tokens[u]
                ratings[row, max_len - 1] = val_ratings[u]
                gap_buckets[row, max_len - 1] = val_gap_buckets[u]
                if genre_profiles is not None:
                    assert test_last_profiles is not None
                    genre_profiles[row, max_len - 1] = test_last_profiles[u]

        if genre_profiles is not None:
            return (
                torch.from_numpy(tokens),
                torch.from_numpy(ratings),
                torch.from_numpy(gap_buckets),
                torch.from_numpy(genre_profiles),
            )
        return (
            torch.from_numpy(tokens),
            torch.from_numpy(ratings),
            torch.from_numpy(gap_buckets),
        )

    def get_eval_inputs(
        self,
        split: str,
        *,
        num_eval_users: int | None = None,
    ) -> dict[str, np.ndarray | None]:
        """Return arguments expected by src.metrics.evaluate_ranking for val or test."""
        if split not in ("val", "test"):
            raise ValueError(f"split must be 'val' or 'test', got {split!r}")
        n = (
            self.num_users
            if num_eval_users is None
            else min(num_eval_users, self.num_users)
        )
        if n < 1:
            raise ValueError(f"num_eval_users must be positive, got {n}")

        history_offsets = self.train_offsets[: n + 1]
        history_tokens = self.train_tokens[: int(history_offsets[-1])]
        if split == "val":
            return {
                "targets": self.val_tokens[:n],
                "history_offsets": history_offsets,
                "history_tokens": history_tokens,
                "extra_history_tokens": None,
            }
        return {
            "targets": self.test_tokens[:n],
            "history_offsets": history_offsets,
            "history_tokens": history_tokens,
            "extra_history_tokens": self.val_tokens[:n],
        }


class NextItemDataset(Dataset[dict[str, torch.Tensor]]):
    """PyTorch Dataset yielding left-padded next-item training sequences."""

    def __init__(self, data: SequenceData, max_len: int = DEFAULT_MAX_LEN) -> None:
        self.data = data
        self.max_len = max_len

    def __len__(self) -> int:
        return self.data.num_users

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        batch = self.data.get_train_batch(np.array([idx], dtype=np.int64), self.max_len)
        return {key: val.squeeze(0) for key, val in batch.items()}

    def __getitems__(self, indices: list[int]) -> dict[str, torch.Tensor]:
        return self.data.get_train_batch(np.asarray(indices, dtype=np.int64), self.max_len)


def _identity_collate(batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return batch


def build_train_loader(
    data: SequenceData,
    *,
    batch_size: int = 64,
    max_len: int = DEFAULT_MAX_LEN,
    shuffle: bool = True,
    seed: int = 42,
    epoch: int = 0,
    pin_memory: bool = True,
) -> DataLoader[dict[str, torch.Tensor]]:
    """Construct a deterministic DataLoader yielding batches of left-padded sequences."""
    dataset = NextItemDataset(data, max_len=max_len)
    generator = torch.Generator()
    generator.manual_seed(seed + epoch)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator,
        collate_fn=_identity_collate,
        num_workers=0,
        pin_memory=pin_memory,
    )


def verify_test_validation_append(
    data_dir: Path = DEFAULT_DATA_DIR,
    *,
    num_sample_users: int = 200,
    max_len: int = DEFAULT_MAX_LEN,
    seed: int = 42,
) -> int:
    """Assert that test-batch appended events match parquet validation_rating and validation_gap_bucket."""
    if num_sample_users < 100:
        raise ValueError(f"num_sample_users must be at least 100, got {num_sample_users}")

    data_dir = Path(data_dir).expanduser()
    data = SequenceData.load(data_dir)
    seq_table = pq.read_table(
        data_dir / "sequences.parquet",
        columns=["validation_token", "validation_rating", "validation_gap_bucket"],
    )
    pq_val_toks = seq_table["validation_token"].to_numpy(zero_copy_only=False)
    pq_val_rats = seq_table["validation_rating"].to_numpy(zero_copy_only=False)
    pq_val_gaps = seq_table["validation_gap_bucket"].to_numpy(zero_copy_only=False)

    rng = np.random.default_rng(seed)
    sample_size = min(num_sample_users, data.num_users)
    sampled_users = np.sort(rng.choice(data.num_users, size=sample_size, replace=False))

    for u in sampled_users:
        idx = int(u)
        toks, rats, gaps = data.get_eval_batch(idx, idx + 1, split="test", max_len=max_len)
        last_tok = int(toks[0, -1].item())
        last_rat = float(rats[0, -1].item())
        last_gap = int(gaps[0, -1].item())
        if last_tok != int(pq_val_toks[idx]):
            raise AssertionError(
                f"User {idx} test batch last token {last_tok} != parquet {int(pq_val_toks[idx])}"
            )
        if last_rat != float(pq_val_rats[idx]):
            raise AssertionError(
                f"User {idx} test batch last rating {last_rat} != parquet {float(pq_val_rats[idx])}"
            )
        if last_gap != int(pq_val_gaps[idx]):
            raise AssertionError(
                f"User {idx} test batch last gap {last_gap} != parquet {int(pq_val_gaps[idx])}"
            )

    # Also verify contiguous multi-user batching on the first sample_size users.
    b_toks, b_rats, b_gaps = data.get_eval_batch(0, sample_size, split="test", max_len=max_len)
    if not np.array_equal(b_toks[:, -1].numpy(), pq_val_toks[:sample_size]):
        raise AssertionError("Contiguous test batch last tokens do not match parquet")
    if not np.array_equal(b_rats[:, -1].numpy(), pq_val_rats[:sample_size]):
        raise AssertionError("Contiguous test batch last ratings do not match parquet")
    if not np.array_equal(b_gaps[:, -1].numpy(), pq_val_gaps[:sample_size]):
        raise AssertionError("Contiguous test batch last gap buckets do not match parquet")
    return sample_size


def verify_genre_profiles(
    data_dir: Path = DEFAULT_DATA_DIR,
    *,
    genre_map_path: Path | None = None,
    num_sample_users: int = 3,
    max_len: int = DEFAULT_MAX_LEN,
    max_users: int | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Verify per-event genre profiles: independent spot check and truncation causality."""
    if num_sample_users < 1:
        raise ValueError(f"num_sample_users must be positive, got {num_sample_users}")

    data_dir = Path(data_dir).expanduser()
    if genre_map_path is not None:
        effective_genre_map_path: Path | None = Path(genre_map_path).expanduser()
    elif (
        data_dir.resolve() == DEFAULT_DATA_DIR.resolve()
        and DEFAULT_GENRE_MAP_PATH.is_file()
    ):
        effective_genre_map_path = DEFAULT_GENRE_MAP_PATH
    elif (data_dir / "genre_map.json").is_file():
        effective_genre_map_path = data_dir / "genre_map.json"
    else:
        effective_genre_map_path = None

    data = SequenceData.load(
        data_dir,
        max_users=max_users,
        include_genre_profiles=True,
        genre_map_path=effective_genre_map_path,
    )
    assert data.train_genre_profiles is not None
    assert data.test_last_genre_profiles is not None

    if effective_genre_map_path is not None:
        with effective_genre_map_path.open("r", encoding="utf-8") as f:
            genre_map = json.load(f)
    else:
        genre_map, _ = compute_genre_mapping(data_dir / "items.parquet")
    genre_to_id: dict[str, int] = genre_map["genre_to_id"]
    num_genres = int(genre_map["num_genres"])

    items_df = pd.read_parquet(data_dir / "items.parquet", columns=["token_id", "genres"])
    tid_to_genres: dict[int, str] = dict(
        zip(items_df["token_id"].to_numpy(dtype=np.int64), items_df["genres"].astype(str))
    )

    def independent_movie_vec(token_id: int) -> np.ndarray:
        vec = np.zeros(num_genres, dtype=np.float64)
        genres_str = tid_to_genres[int(token_id)]
        if genres_str == "(no genres listed)":
            vec[0] = 1.0
        else:
            parts = genres_str.split("|")
            w = 1.0 / len(parts)
            for g in parts:
                vec[genre_to_id[g]] += w
        return vec

    rng = np.random.default_rng(seed)
    sample_size = min(num_sample_users, data.num_users)
    sampled_users = np.sort(rng.choice(data.num_users, size=sample_size, replace=False))

    val_max_abs_diff = 0.0
    test_max_abs_diff = 0.0
    per_user_spot: list[dict[str, Any]] = []
    for u_raw in sampled_users:
        u = int(u_raw)
        s = int(data.train_offsets[u])
        e = int(data.train_offsets[u + 1])
        hist_tokens = data.train_tokens[s:e]

        indep_train = np.mean(
            [independent_movie_vec(int(t)) for t in hist_tokens], axis=0
        )
        stored_final = data.train_genre_profiles[e - 1].astype(np.float64)
        diff_stored = float(np.max(np.abs(stored_final - indep_train)))

        _, _, _, val_prof = data.get_eval_batch(
            u, u + 1, split="val", max_len=max_len, include_genre_profiles=True
        )
        val_last = val_prof[0, -1].numpy().astype(np.float64)
        diff_val = float(np.max(np.abs(val_last - indep_train)))

        indep_test = np.mean(
            [independent_movie_vec(int(t)) for t in hist_tokens]
            + [independent_movie_vec(int(data.val_tokens[u]))],
            axis=0,
        )
        _, _, _, test_prof = data.get_eval_batch(
            u, u + 1, split="test", max_len=max_len, include_genre_profiles=True
        )
        test_last = test_prof[0, -1].numpy().astype(np.float64)
        diff_test = float(np.max(np.abs(test_last - indep_test)))

        val_max_abs_diff = max(val_max_abs_diff, diff_stored, diff_val)
        test_max_abs_diff = max(test_max_abs_diff, diff_test)
        if diff_stored >= 1e-6 or diff_val >= 1e-6 or diff_test >= 1e-6:
            raise AssertionError(
                f"Spot check failed for user {u}: stored={diff_stored:.3e}, "
                f"val_eval={diff_val:.3e}, test_eval={diff_test:.3e}"
            )
        per_user_spot.append(
            {
                "user_idx": u,
                "train_len": int(e - s),
                "stored_diff": diff_stored,
                "val_eval_diff": diff_val,
                "test_eval_diff": diff_test,
            }
        )

    # Causality check: truncate a sampled user's history at position k and verify
    # stored profiles at positions 0..k are bitwise identical to the untruncated ones.
    item_vecs = build_item_genre_vectors(
        items_path=data_dir / "items.parquet",
        genre_map_path=effective_genre_map_path,
        dtype=np.float64,
    )
    causality_user = int(sampled_users[0])
    s = int(data.train_offsets[causality_user])
    e = int(data.train_offsets[causality_user + 1])
    seq_len = e - s
    if seq_len < 3:
        raise AssertionError(
            f"Causality user {causality_user} sequence too short: {seq_len}"
        )
    k = seq_len // 2
    full_user_profiles = data.train_genre_profiles[s:e]
    trunc_tokens = data.train_tokens[s : s + k + 1]
    trunc_offsets = np.array([0, k + 1], dtype=np.int64)
    trunc_profiles, _ = compute_cumulative_genre_profiles(
        trunc_offsets, trunc_tokens, item_vecs
    )
    causality_max_diff = float(
        np.max(np.abs(trunc_profiles - full_user_profiles[: k + 1]))
    )
    if not np.array_equal(trunc_profiles, full_user_profiles[: k + 1]):
        raise AssertionError(
            f"Causality check failed for user {causality_user} at k={k}: "
            f"max_diff={causality_max_diff:.3e}"
        )

    return {
        "sampled_users": [int(u) for u in sampled_users],
        "per_user_spot": per_user_spot,
        "val_max_abs_diff": val_max_abs_diff,
        "test_max_abs_diff": test_max_abs_diff,
        "causality_user": causality_user,
        "causality_seq_len": seq_len,
        "causality_k": k,
        "causality_max_diff": causality_max_diff,
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--genre-map-path", type=Path, default=None)
    parser.add_argument("--token-genres-path", type=Path, default=None)
    parser.add_argument(
        "--build-genre-map",
        action="store_true",
        help="Build and save src/genre_map.json and src/token_genres.npy.",
    )
    parser.add_argument(
        "--verify-test-append",
        action="store_true",
        help="Verify appended validation rating and gap bucket in test batches.",
    )
    parser.add_argument(
        "--verify-genre-profiles",
        action="store_true",
        help="Verify per-event cumulative genre profiles (spot check and causality).",
    )
    parser.add_argument("--sample-users", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    args.data_dir = args.data_dir.expanduser()
    if args.genre_map_path is not None:
        args.genre_map_path = args.genre_map_path.expanduser()
    if args.token_genres_path is not None:
        args.token_genres_path = args.token_genres_path.expanduser()
    return args


def main() -> None:
    args = _parse_args()
    if args.build_genre_map:
        genre_map_path = args.genre_map_path or DEFAULT_GENRE_MAP_PATH
        token_genres_path = args.token_genres_path or DEFAULT_TOKEN_GENRES_PATH
        genre_map, token_genres = build_genre_mapping(
            items_path=args.data_dir / "items.parquet",
            genre_map_path=genre_map_path,
            token_genres_path=token_genres_path,
        )
        print(
            f"Built genre map with {genre_map['num_genres']} genres for "
            f"{genre_map['num_items']:,} items."
        )
        print(f"Saved mapping to {genre_map_path}")
        print(
            f"Saved token genre array {token_genres.shape} ({token_genres.dtype}) "
            f"to {token_genres_path}"
        )
    elif args.verify_test_append:
        checked = verify_test_validation_append(
            args.data_dir,
            num_sample_users=args.sample_users,
            seed=args.seed,
        )
        print(
            f"Test validation-append unit check passed for {checked} sampled users "
            f"(seed={args.seed}) plus {checked} contiguous users."
        )
    elif args.verify_genre_profiles:
        summary = verify_genre_profiles(
            args.data_dir,
            genre_map_path=args.genre_map_path,
            num_sample_users=max(3, min(args.sample_users, 10)),
            seed=args.seed,
        )
        print(
            f"Genre profile spot check passed for users {summary['sampled_users']}: "
            f"val_max_abs_diff={summary['val_max_abs_diff']:.3e}, "
            f"test_max_abs_diff={summary['test_max_abs_diff']:.3e}."
        )
        for entry in summary["per_user_spot"]:
            print(
                f"  user={entry['user_idx']} (train_len={entry['train_len']}): "
                f"stored_diff={entry['stored_diff']:.3e}, "
                f"val_eval_diff={entry['val_eval_diff']:.3e}, "
                f"test_eval_diff={entry['test_eval_diff']:.3e}"
            )
        print(
            f"Genre profile causality check passed for user {summary['causality_user']} "
            f"(len={summary['causality_seq_len']}, k={summary['causality_k']}): "
            f"max_diff={summary['causality_max_diff']:.3e}."
        )
    else:
        data = SequenceData.load(args.data_dir, max_users=128)
        loader = build_train_loader(
            data, batch_size=64, max_len=DEFAULT_MAX_LEN, pin_memory=False
        )
        batch = next(iter(loader))
        print(
            f"Loaded {data.num_users} users, {data.num_items:,} items. "
            f"Batch shapes: "
            + ", ".join(f"{k}={tuple(v.shape)}" for k, v in batch.items())
        )


if __name__ == "__main__":
    main()
