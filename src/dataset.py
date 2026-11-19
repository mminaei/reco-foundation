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


def build_genre_mapping(
    items_path: Path = DEFAULT_DATA_DIR / "items.parquet",
    genre_map_path: Path = DEFAULT_GENRE_MAP_PATH,
    token_genres_path: Path = DEFAULT_TOKEN_GENRES_PATH,
) -> tuple[dict[str, Any], np.ndarray]:
    """Build first-genre mapping JSON and per-token genre ID array from items.parquet."""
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

    genre_map_path.parent.mkdir(parents=True, exist_ok=True)
    with genre_map_path.open("w", encoding="utf-8") as f:
        json.dump(genre_map, f, indent=2)
        f.write("\n")

    token_genres_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(token_genres_path, token_genres)
    return genre_map, token_genres


def load_genre_mapping(
    genre_map_path: Path = DEFAULT_GENRE_MAP_PATH,
    token_genres_path: Path = DEFAULT_TOKEN_GENRES_PATH,
    items_path: Path | None = DEFAULT_DATA_DIR / "items.parquet",
) -> tuple[dict[str, Any], np.ndarray]:
    """Load genre_map.json and token_genres.npy, building them first if missing."""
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

        lengths = np.diff(train_offsets)
        self.max_hist_len = int(lengths.max()) if len(lengths) > 0 else 0
        self.max_search_steps = max(1, self.max_hist_len.bit_length())

    @classmethod
    def load(
        cls,
        data_dir: Path = DEFAULT_DATA_DIR,
        *,
        max_users: int | None = None,
    ) -> SequenceData:
        """Load items.parquet and sequences.parquet from data_dir."""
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

        return {
            "user_ids": torch.from_numpy(user_indices),
            "tokens": torch.from_numpy(tokens),
            "ratings": torch.from_numpy(ratings),
            "gap_buckets": torch.from_numpy(gap_buckets),
            "targets": torch.from_numpy(targets),
        }

    def get_eval_batch(
        self,
        start: int,
        end: int,
        *,
        split: str,
        max_len: int = DEFAULT_MAX_LEN,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Build left-padded (tokens, ratings, gap_buckets) tensors for users [start:end]."""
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
                tokens[row, max_len - 1] = val_tokens[u]
                ratings[row, max_len - 1] = val_ratings[u]
                gap_buckets[row, max_len - 1] = val_gap_buckets[u]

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


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--genre-map-path", type=Path, default=DEFAULT_GENRE_MAP_PATH)
    parser.add_argument(
        "--token-genres-path", type=Path, default=DEFAULT_TOKEN_GENRES_PATH
    )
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
    parser.add_argument("--sample-users", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    if args.build_genre_map:
        genre_map, token_genres = build_genre_mapping(
            items_path=args.data_dir / "items.parquet",
            genre_map_path=args.genre_map_path,
            token_genres_path=args.token_genres_path,
        )
        print(
            f"Built genre map with {genre_map['num_genres']} genres for "
            f"{genre_map['num_items']:,} items."
        )
        print(f"Saved mapping to {args.genre_map_path}")
        print(
            f"Saved token genre array {token_genres.shape} ({token_genres.dtype}) "
            f"to {args.token_genres_path}"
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
