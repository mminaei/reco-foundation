"""Pattern A (Embeddings as Features): 2-stage retrieval + downstream ranker on MovieLens 25M.

Consumes the versioned Part 8 embedding artifact exclusively for Stage 1 retrieval,
feature generation, ranker training, and Protocol A test evaluation. The Part 3
Transformer v1 checkpoint is loaded only in the final batch-size-1 latency benchmark.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Prevent src/tokenize.py from shadowing Python's standard-library tokenize module
# (must run before stdlib imports such as dataclasses/inspect/linecache).
_script_dir = Path(__file__).resolve().parent
_repo_root = _script_dir.parent
sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != _script_dir]
if str(_repo_root) not in sys.path:
    sys.path.insert(0, str(_repo_root))

import argparse  # noqa: E402
import copy  # noqa: E402
import datetime  # noqa: E402
import json  # noqa: E402
import random  # noqa: E402
import time  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from src.dataset import (  # noqa: E402
    DEFAULT_DATA_DIR,
    DEFAULT_GENRE_MAP_PATH,
    SequenceData,
)
from src.metrics import _batch_metric_sums, evaluate_ranking  # noqa: E402

EXPECTED_ARTIFACT_VERSION = "fullattn_fullsoftmax_seed43_20261124"
DEFAULT_ARTIFACT_DIR = (
    _repo_root / "artifacts" / "embeddings" / EXPECTED_ARTIFACT_VERSION
)
DEFAULT_CHECKPOINT_PATH = (
    DEFAULT_DATA_DIR
    / "checkpoints"
    / "transformer_v1_direct_seed43_fullattn_fullsoftmax.pt"
)
DEFAULT_OUTPUT_DIR = _repo_root / "artifacts" / "pattern_a"
DEFAULT_RESULTS_PATH = _repo_root / "results" / "pattern_a.md"

TRANSFORMER_E2E_TEST_METRICS: dict[str, float] = {
    "hr@10": 0.315680,
    "ndcg@10": 0.193148,
    "mrr@10": 0.155590,
}
PART9_LINEAR_TEST_METRICS: dict[str, float] = {
    "hr@10": 0.247390,
    "ndcg@10": 0.140473,
    "mrr@10": 0.107881,
}
PART9_BROKEN_MLP_TEST_METRICS: dict[str, float] = {
    "hr@10": 0.090353,
    "ndcg@10": 0.059895,
    "mrr@10": 0.050376,
}
PART9_STAGE1_TEST_NDCG = 0.14136705294688923
PART9_CASCADE_LATENCY_MS: dict[str, float] = {
    "p50_ms": 0.778,
    "p99_ms": 0.990,
}

RANK_BUCKETS: tuple[tuple[int, int], ...] = (
    (0, 10),
    (10, 50),
    (50, 100),
    (100, 180),
    (180, 199),
    (199, 210),
    (210, 300),
    (300, 500),
)

SCALAR_FEATURE_NAMES: tuple[str, ...] = (
    "dot",
    "cosine",
    "item_log_popularity",
    "item_norm",
    "user_norm",
    "user_event_count",
    "genre_match",
)
NUM_SCALAR_FEATURES = len(SCALAR_FEATURE_NAMES)
NO_GENRES_LABEL = "(no genres listed)"

DEFAULT_SEED = 42
NUM_CANDIDATES = 500
NUM_HARD_NEGATIVES = 199
NUM_RANDOM_NEGATIVES = 57
SCORED_SET_SIZE = 1 + NUM_HARD_NEGATIVES + NUM_RANDOM_NEGATIVES  # 257
NUM_HOLDOUT_USERS = 10_000
DEFAULT_RETRIEVAL_CHUNK_SIZE = 4096
DEFAULT_EVAL_BATCH_USERS = 512
DEFAULT_BATCH_SIZE = 8192
DEFAULT_USER_BATCH_SIZE = 64
DEFAULT_LR = 1e-3
DEFAULT_MAX_EPOCHS = 30
DEFAULT_PATIENCE = 5
MLP_HIDDEN_1 = 256
MLP_HIDDEN_2 = 64
MLP_DROPOUT = 0.1
DEFAULT_LATENCY_WARMUP = 50
DEFAULT_LATENCY_USERS = 500

EPSILON = 1e-12
STD_FLOOR = 1e-8
NON_CANDIDATE_SCORE_FLOOR = -1e9
MIN_VALID_CANDIDATE_SCORE = -1e8


@dataclass(frozen=True)
class EmbeddingArtifact:
    """Validated Part 8 versioned embedding artifact loaded from disk."""

    version: str
    artifact_dir: Path
    manifest: dict[str, Any]
    item_embeddings: np.ndarray  # (num_items, embed_dim), float32
    user_embeddings: np.ndarray  # (num_users, embed_dim), float32
    item_ids: np.ndarray  # (num_items,), int32
    user_ids: np.ndarray  # (num_users,), int32
    user_event_counts: np.ndarray  # (num_users,), int32

    @property
    def num_items(self) -> int:
        return int(self.item_embeddings.shape[0])

    @property
    def num_users(self) -> int:
        return int(self.user_embeddings.shape[0])

    @property
    def embed_dim(self) -> int:
        return int(self.item_embeddings.shape[1])


@dataclass(frozen=True)
class FeatureTables:
    """GPU-resident lookup tables used for Stage 1 retrieval and Stage 2 features."""

    user_emb: torch.Tensor  # (num_users, D), float32
    item_emb: torch.Tensor  # (num_items + 1, D), float32 (row 0 padding = 0)
    user_norm: torch.Tensor  # (num_users,), float32
    item_norm: torch.Tensor  # (num_items + 1,), float32
    item_log_pop: torch.Tensor  # (num_items + 1,), float32
    user_event_count: torch.Tensor  # (num_users,), float32
    user_genre_share: torch.Tensor  # (num_users, num_genres), float32
    item_genre_weights: torch.Tensor  # (num_items + 1, num_genres), float32


@dataclass(frozen=True)
class FeatureScaler:
    """Standardization parameters fit strictly on ranker-train pairs."""

    mean: torch.Tensor  # (7,), float32 on device
    std: torch.Tensor  # (7,), float32 on device

    def transform(self, raw_features: torch.Tensor) -> torch.Tensor:
        return (raw_features - self.mean) / self.std

    def to_dict(self) -> dict[str, dict[str, float]]:
        means = self.mean.detach().cpu().tolist()
        stds = self.std.detach().cpu().tolist()
        return {
            name: {"mean": float(m), "std": float(s)}
            for name, m, s in zip(SCALAR_FEATURE_NAMES, means, stds)
        }


@dataclass(frozen=True)
class TrainingPool:
    """Full Stage 1 top-K training pool per ranker-train user (+ appended positive when missed)."""

    items: np.ndarray  # (num_train_users, K + 1), int32; slot K is 0 when not appended
    valid_mask: np.ndarray  # (num_train_users, K + 1), bool
    pos_col: np.ndarray  # (num_train_users,), int64; index in [0, K] of positive item
    appended_count: int
    num_valid_pairs: int

    @property
    def num_users(self) -> int:
        return int(self.items.shape[0])

    @property
    def pool_width(self) -> int:
        return int(self.items.shape[1])


class LinearRanker(nn.Module):
    """Logistic regression over the 7 standardized scalar features."""

    def __init__(self, num_features: int = NUM_SCALAR_FEATURES) -> None:
        super().__init__()
        self.linear = nn.Linear(num_features, 1)

    def forward(self, scalar_features: torch.Tensor) -> torch.Tensor:
        return self.linear(scalar_features).squeeze(-1)


class MLPRanker(nn.Module):
    """MLP over [user_emb, item_emb, user_emb * item_emb] (768) + 7 scalar features."""

    def __init__(
        self,
        embed_dim: int = 256,
        num_scalar_features: int = NUM_SCALAR_FEATURES,
        hidden_1: int = MLP_HIDDEN_1,
        hidden_2: int = MLP_HIDDEN_2,
        dropout: float = MLP_DROPOUT,
    ) -> None:
        super().__init__()
        input_dim = 3 * embed_dim + num_scalar_features
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_1, hidden_2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_2, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features).squeeze(-1)


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs deterministically."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--artifact-dir",
        type=Path,
        default=DEFAULT_ARTIFACT_DIR,
        help="Path to the Part 8 versioned embedding artifact directory.",
    )
    parser.add_argument(
        "--expected-version",
        type=str,
        default=EXPECTED_ARTIFACT_VERSION,
        help="Expected artifact_version string in manifest.json.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Protocol A processed data directory (items.parquet, sequences.parquet).",
    )
    parser.add_argument(
        "--genre-map-path",
        type=Path,
        default=DEFAULT_GENRE_MAP_PATH,
        help="Path to src/genre_map.json.",
    )
    parser.add_argument(
        "--checkpoint-path",
        type=Path,
        default=DEFAULT_CHECKPOINT_PATH,
        help="Transformer v1 checkpoint used ONLY in the Task 5 latency benchmark.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for gitignored run summary JSON and ranker checkpoints.",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--retrieval-chunk-size",
        type=int,
        default=DEFAULT_RETRIEVAL_CHUNK_SIZE,
    )
    parser.add_argument(
        "--eval-batch-users",
        type=int,
        default=DEFAULT_EVAL_BATCH_USERS,
    )
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument(
        "--user-batch-size",
        type=int,
        default=DEFAULT_USER_BATCH_SIZE,
        help="Users per optimizer step for --fixed-mlp listwise training.",
    )
    parser.add_argument("--lr", type=float, default=DEFAULT_LR)
    parser.add_argument("--max-epochs", type=int, default=DEFAULT_MAX_EPOCHS)
    parser.add_argument("--patience", type=int, default=DEFAULT_PATIENCE)
    parser.add_argument("--latency-warmup", type=int, default=DEFAULT_LATENCY_WARMUP)
    parser.add_argument("--latency-users", type=int, default=DEFAULT_LATENCY_USERS)
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run fast 1-epoch verification without touching the test set.",
    )
    parser.add_argument(
        "--skip-latency",
        action="store_true",
        help="Skip Task 5 latency benchmark (for smoke tests only).",
    )
    parser.add_argument(
        "--latency-only",
        action="store_true",
        help="Run only Task 5 latency benchmark using saved MLP checkpoint (never touches test set).",
    )
    parser.add_argument(
        "--fixed-mlp",
        action="store_true",
        help=(
            "Run Part 9.1 fixed MLP mode: full Stage 1 top-500 training pool (+ appended positive "
            "when outside top-500), listwise softmax cross-entropy loss, and holdout top-500 cascade "
            "early stopping."
        ),
    )
    args = parser.parse_args(argv)
    if args.fixed_mlp and args.latency_only:
        raise ValueError("--fixed-mlp cannot be combined with --latency-only")
    if args.user_batch_size <= 0:
        raise ValueError(f"--user-batch-size must be positive, got {args.user_batch_size}")
    args.artifact_dir = args.artifact_dir.expanduser().resolve()
    args.data_dir = args.data_dir.expanduser().resolve()
    args.genre_map_path = args.genre_map_path.expanduser().resolve()
    args.checkpoint_path = args.checkpoint_path.expanduser().resolve()
    args.output_dir = args.output_dir.expanduser().resolve()
    return args


def load_and_validate_artifact(
    artifact_dir: Path,
    expected_version: str = EXPECTED_ARTIFACT_VERSION,
) -> EmbeddingArtifact:
    """Load Part 8 embedding artifact and assert manifest version, shapes, dtypes, and finiteness."""
    manifest_path = artifact_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Embedding manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    actual_version = manifest.get("artifact_version")
    if actual_version != expected_version:
        raise AssertionError(
            f"Artifact version mismatch: got {actual_version!r}, expected {expected_version!r}"
        )

    num_items = int(manifest["counts"]["num_items"])
    num_users = int(manifest["counts"]["num_users"])
    embed_dim = int(manifest["checkpoint"]["metadata"]["model_config"]["embed_dim"])

    expected_specs: dict[str, tuple[tuple[int, ...], str]] = {
        "item_embeddings.npy": ((num_items, embed_dim), "float32"),
        "user_embeddings.npy": ((num_users, embed_dim), "float32"),
        "item_ids.npy": ((num_items,), "int32"),
        "user_ids.npy": ((num_users,), "int32"),
        "user_event_counts.npy": ((num_users,), "int32"),
    }

    arrays: dict[str, np.ndarray] = {}
    for fname, (exp_shape, exp_dtype) in expected_specs.items():
        path = artifact_dir / fname
        if not path.is_file():
            raise FileNotFoundError(f"Missing artifact array: {path}")
        meta = manifest["arrays"][fname]
        if tuple(meta["shape"]) != exp_shape or meta["dtype"] != exp_dtype:
            raise AssertionError(
                f"Manifest spec mismatch for {fname}: {meta} vs {(exp_shape, exp_dtype)}"
            )
        arr = np.load(path)
        if tuple(arr.shape) != exp_shape:
            raise AssertionError(
                f"{fname} shape {tuple(arr.shape)} != expected {exp_shape}"
            )
        if str(arr.dtype) != exp_dtype:
            raise AssertionError(
                f"{fname} dtype {arr.dtype} != expected {exp_dtype}"
            )
        arrays[fname] = arr

    item_emb = arrays["item_embeddings.npy"]
    user_emb = arrays["user_embeddings.npy"]
    if not np.isfinite(item_emb).all():
        raise AssertionError("item_embeddings.npy contains non-finite values")
    if not np.isfinite(user_emb).all():
        raise AssertionError("user_embeddings.npy contains non-finite values")

    user_ids = arrays["user_ids.npy"]
    item_ids = arrays["item_ids.npy"]
    if not bool(np.all(user_ids[1:] > user_ids[:-1])):
        raise AssertionError("Artifact user_ids.npy is not strictly ascending")
    if len(np.unique(item_ids)) != num_items:
        raise AssertionError("Artifact item_ids.npy contains duplicates")

    return EmbeddingArtifact(
        version=str(actual_version),
        artifact_dir=artifact_dir,
        manifest=manifest,
        item_embeddings=item_emb,
        user_embeddings=user_emb,
        item_ids=item_ids,
        user_ids=user_ids,
        user_event_counts=arrays["user_event_counts.npy"],
    )


def load_aligned_data(
    data_dir: Path,
    artifact: EmbeddingArtifact,
) -> tuple[SequenceData, pd.DataFrame]:
    """Load items.parquet and SequenceData and verify exact alignment with artifact IDs."""
    items_path = data_dir / "items.parquet"
    sequences_path = data_dir / "sequences.parquet"
    items_df = pd.read_parquet(items_path, columns=["token_id", "movieId", "genres"])
    if len(items_df) != artifact.num_items:
        raise AssertionError(
            f"items.parquet row count ({len(items_df)}) != artifact num_items ({artifact.num_items})"
        )
    token_ids = items_df["token_id"].to_numpy(dtype=np.int64)
    if not np.array_equal(token_ids, np.arange(1, artifact.num_items + 1, dtype=np.int64)):
        raise AssertionError("items.parquet token_id column is not contiguous 1..num_items")
    movie_ids = items_df["movieId"].to_numpy(dtype=np.int32)
    if not np.array_equal(movie_ids, artifact.item_ids):
        raise AssertionError("items.parquet movieId order does not match artifact item_ids.npy")

    uid_table = pq.read_table(sequences_path, columns=["user_id"])
    seq_user_ids = np.asarray(
        uid_table["user_id"].to_numpy(zero_copy_only=False), dtype=np.int32
    )
    if not np.array_equal(seq_user_ids, artifact.user_ids):
        raise AssertionError(
            "sequences.parquet user_id order does not match artifact user_ids.npy"
        )

    seq_data = SequenceData.load(data_dir)
    if seq_data.num_users != artifact.num_users or seq_data.num_items != artifact.num_items:
        raise AssertionError(
            f"SequenceData shape ({seq_data.num_users}, {seq_data.num_items}) != "
            f"artifact ({artifact.num_users}, {artifact.num_items})"
        )
    return seq_data, items_df


def build_genre_matrices(
    items_df: pd.DataFrame,
    genre_map_path: Path,
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Build binary item-genre indicators and per-item mean genre weights.

    Column 0 ("(no genres listed)") is zeroed in both matrices so items with
    "(no genres listed)" always receive genre_match == 0.0.
    """
    genre_map = json.loads(genre_map_path.read_text(encoding="utf-8"))
    genre_to_id: dict[str, int] = genre_map["genre_to_id"]
    num_genres = int(genre_map["num_genres"])
    if genre_to_id.get(NO_GENRES_LABEL) != 0:
        raise ValueError(
            f"Expected {NO_GENRES_LABEL!r} at index 0 in {genre_map_path}"
        )

    num_items = len(items_df)
    item_has_genre = np.zeros((num_items + 1, num_genres), dtype=np.float32)
    item_genre_weights = np.zeros((num_items + 1, num_genres), dtype=np.float32)

    token_ids = items_df["token_id"].to_numpy(dtype=np.int64)
    genres_list = items_df["genres"].astype(str).tolist()
    for tid, genres_str in zip(token_ids, genres_list):
        if genres_str == NO_GENRES_LABEL:
            continue
        parts = genres_str.split("|")
        if not parts or any(not g for g in parts):
            raise ValueError(f"Invalid empty genre for token_id={tid}: {genres_str!r}")
        unique_parts = list(dict.fromkeys(parts))
        if len(unique_parts) != len(parts):
            raise ValueError(f"Duplicate genre in token_id={tid}: {genres_str!r}")
        weight = 1.0 / len(parts)
        for genre in parts:
            if genre == NO_GENRES_LABEL:
                raise ValueError(
                    f"Unexpected mixed {NO_GENRES_LABEL!r} for token_id={tid}: {genres_str!r}"
                )
            gid = genre_to_id.get(genre)
            if gid is None:
                raise ValueError(f"Unknown genre {genre!r} for token_id={tid}")
            item_has_genre[tid, gid] = 1.0
            item_genre_weights[tid, gid] = weight

    return item_has_genre, item_genre_weights, genre_to_id


def compute_user_genre_shares(
    train_offsets: np.ndarray,
    train_tokens: np.ndarray,
    item_has_genre: np.ndarray,
    *,
    chunk_users: int = 8192,
) -> np.ndarray:
    """Compute share of each user's train events whose movie carries each genre."""
    num_users = len(train_offsets) - 1
    num_genres = item_has_genre.shape[1]
    shares = np.zeros((num_users, num_genres), dtype=np.float32)

    for start in range(0, num_users, chunk_users):
        end = min(start + chunk_users, num_users)
        local_offsets = train_offsets[start : end + 1]
        seg_start = int(local_offsets[0])
        seg_end = int(local_offsets[-1])
        lengths = np.diff(local_offsets)
        if (lengths <= 0).any():
            raise ValueError(f"Empty train history in user slice [{start}:{end}]")

        chunk_tokens = train_tokens[seg_start:seg_end]
        chunk_indicators = item_has_genre[chunk_tokens]
        rel_starts = local_offsets[:-1] - seg_start
        sums = np.add.reduceat(
            chunk_indicators.astype(np.float64, copy=False),
            rel_starts,
            axis=0,
        )
        shares[start:end] = (sums / lengths[:, None]).astype(np.float32)

    return shares


def verify_genre_match_spot_check(
    seq_data: SequenceData,
    items_df: pd.DataFrame,
    user_genre_shares: np.ndarray,
    item_genre_weights: np.ndarray,
    *,
    seed: int = DEFAULT_SEED,
) -> None:
    """Independently verify genre_match against raw items.parquet strings."""
    rng = np.random.default_rng(seed)
    genres_list = items_df["genres"].astype(str).tolist()

    no_genre_tokens = [i + 1 for i, g in enumerate(genres_list) if g == NO_GENRES_LABEL]
    multi_genre_tokens = [i + 1 for i, g in enumerate(genres_list) if "|" in g]
    single_genre_tokens = [
        i + 1 for i, g in enumerate(genres_list) if g != NO_GENRES_LABEL and "|" not in g
    ]
    probe_items = [
        no_genre_tokens[0],
        single_genre_tokens[0],
        multi_genre_tokens[0],
        multi_genre_tokens[len(multi_genre_tokens) // 2],
    ]
    probe_users = rng.choice(seq_data.num_users, size=5, replace=False).tolist()

    for u in probe_users:
        s = int(seq_data.train_offsets[u])
        e = int(seq_data.train_offsets[u + 1])
        hist_toks = seq_data.train_tokens[s:e]
        hist_len = len(hist_toks)
        hist_genre_sets = [
            set() if genres_list[t - 1] == NO_GENRES_LABEL else set(genres_list[t - 1].split("|"))
            for t in hist_toks
        ]
        for item_tok in probe_items:
            raw_g = genres_list[item_tok - 1]
            if raw_g == NO_GENRES_LABEL:
                expected = 0.0
            else:
                listed = raw_g.split("|")
                per_genre_shares = [
                    sum(1 for gset in hist_genre_sets if g in gset) / hist_len
                    for g in listed
                ]
                expected = sum(per_genre_shares) / len(listed)
            actual = float(np.dot(user_genre_shares[u], item_genre_weights[item_tok]))
            if abs(actual - expected) > 1e-6:
                raise AssertionError(
                    f"genre_match spot check failed for u={u}, item={item_tok} ({raw_g}): "
                    f"actual={actual:.8f} vs expected={expected:.8f}"
                )
            if raw_g == NO_GENRES_LABEL and actual != 0.0:
                raise AssertionError(
                    f"Expected 0.0 genre_match for {NO_GENRES_LABEL!r}, got {actual}"
                )


def compute_item_log_popularity(
    seq_data: SequenceData,
) -> np.ndarray:
    """Compute log(1 + number of users with item in train history) for tokens 0..num_items."""
    # Assert no user has duplicate items inside sorted_history_tokens so bincount equals user count.
    offsets = seq_data.train_offsets
    sorted_toks = seq_data.sorted_history_tokens
    if len(sorted_toks) > 1:
        same_as_prev = sorted_toks[1:] == sorted_toks[:-1]
        is_user_boundary = np.zeros(len(sorted_toks) - 1, dtype=bool)
        internal_starts = offsets[1:-1]
        internal_starts = internal_starts[internal_starts < len(sorted_toks)]
        is_user_boundary[internal_starts - 1] = True
        if bool((same_as_prev & ~is_user_boundary).any()):
            raise AssertionError("Duplicate tokens found within a user's train history")

    counts = np.bincount(seq_data.train_tokens, minlength=seq_data.num_items + 1)
    counts[0] = 0
    return np.log1p(counts.astype(np.float64)).astype(np.float32)


def build_feature_tables(
    artifact: EmbeddingArtifact,
    seq_data: SequenceData,
    items_df: pd.DataFrame,
    genre_map_path: Path,
    device: torch.device,
    *,
    seed: int = DEFAULT_SEED,
) -> FeatureTables:
    """Build GPU-resident lookup tables for retrieval and all 7 pinned scalar features."""
    item_has_genre, item_genre_weights_np, _ = build_genre_matrices(
        items_df, genre_map_path
    )
    user_genre_shares_np = compute_user_genre_shares(
        seq_data.train_offsets, seq_data.train_tokens, item_has_genre
    )
    verify_genre_match_spot_check(
        seq_data, items_df, user_genre_shares_np, item_genre_weights_np, seed=seed
    )

    item_log_pop_np = compute_item_log_popularity(seq_data)

    item_emb_padded = np.zeros(
        (artifact.num_items + 1, artifact.embed_dim), dtype=np.float32
    )
    item_emb_padded[1:] = artifact.item_embeddings

    user_norm_np = np.linalg.norm(
        artifact.user_embeddings.astype(np.float64), axis=1
    ).astype(np.float32)
    item_norm_np = np.zeros(artifact.num_items + 1, dtype=np.float32)
    item_norm_np[1:] = np.linalg.norm(
        artifact.item_embeddings.astype(np.float64), axis=1
    ).astype(np.float32)

    return FeatureTables(
        user_emb=torch.from_numpy(artifact.user_embeddings).to(device),
        item_emb=torch.from_numpy(item_emb_padded).to(device),
        user_norm=torch.from_numpy(user_norm_np).to(device),
        item_norm=torch.from_numpy(item_norm_np).to(device),
        item_log_pop=torch.from_numpy(item_log_pop_np).to(device),
        user_event_count=torch.from_numpy(
            artifact.user_event_counts.astype(np.float32)
        ).to(device),
        user_genre_share=torch.from_numpy(user_genre_shares_np).to(device),
        item_genre_weights=torch.from_numpy(item_genre_weights_np).to(device),
    )


@torch.no_grad()
def retrieve_top_k_candidates(
    tables: FeatureTables,
    train_offsets: np.ndarray,
    train_tokens: np.ndarray,
    *,
    extra_mask_tokens: np.ndarray | None = None,
    k: int = NUM_CANDIDATES,
    chunk_size: int = DEFAULT_RETRIEVAL_CHUNK_SIZE,
) -> tuple[np.ndarray, np.ndarray]:
    """Chunked full-catalog dot-product retrieval with history masking, returning top-k tokens & scores."""
    device = tables.user_emb.device
    num_users = tables.user_emb.shape[0]
    top_tokens = np.empty((num_users, k), dtype=np.int32)
    top_scores = np.empty((num_users, k), dtype=np.float32)
    neg_inf = float("-inf")
    item_emb_t = tables.item_emb.T

    for start in range(0, num_users, chunk_size):
        end = min(start + chunk_size, num_users)
        bsz = end - start

        scores = torch.matmul(tables.user_emb[start:end], item_emb_t)
        scores[:, 0] = neg_inf

        seg_start = int(train_offsets[start])
        seg_end = int(train_offsets[end])
        if seg_end > seg_start:
            lengths = train_offsets[start + 1 : end + 1] - train_offsets[start:end]
            row_ids = np.repeat(np.arange(bsz, dtype=np.int64), lengths)
            tok_ids = train_tokens[seg_start:seg_end].astype(np.int64, copy=False)
            scores[
                torch.from_numpy(row_ids).to(device=device, non_blocking=True),
                torch.from_numpy(tok_ids).to(device=device, non_blocking=True),
            ] = neg_inf

        if extra_mask_tokens is not None:
            extra_toks = torch.from_numpy(
                extra_mask_tokens[start:end].astype(np.int64, copy=False)
            ).to(device=device, non_blocking=True)
            row_arange = torch.arange(bsz, device=device, dtype=torch.long)
            scores[row_arange, extra_toks] = neg_inf

        vals, idxs = torch.topk(scores, k=k, dim=1, largest=True, sorted=True)
        if not torch.isfinite(vals).all():
            raise AssertionError(
                f"Non-finite top-{k} retrieval scores encountered in chunk [{start}:{end}]"
            )
        top_tokens[start:end] = idxs.cpu().numpy().astype(np.int32)
        top_scores[start:end] = vals.cpu().numpy().astype(np.float32)

    sync_device(device)
    return top_tokens, top_scores


def compute_recall_at_k(top_tokens: np.ndarray, targets: np.ndarray) -> float:
    """Fraction of users whose target token is inside their top-k candidate list."""
    hits = (top_tokens == targets[:, None]).any(axis=1)
    return float(hits.mean(dtype=np.float64))


def split_users(
    user_ids: np.ndarray,
    *,
    num_holdout: int = NUM_HOLDOUT_USERS,
    seed: int = DEFAULT_SEED,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministically shuffle userIds (seed 42) into ranker-train and ranker-holdout row indices."""
    num_users = len(user_ids)
    if num_holdout <= 0 or num_holdout >= num_users:
        raise ValueError(f"Invalid num_holdout={num_holdout} for num_users={num_users}")
    rng = np.random.default_rng(seed)
    perm = rng.permutation(num_users).astype(np.int64)
    num_train = num_users - num_holdout
    train_idx = perm[:num_train]
    holdout_idx = perm[num_train:]
    return train_idx, holdout_idx


@torch.no_grad()
def _in_sorted_history(
    users: torch.Tensor,
    candidates: torch.Tensor,
    offsets_gpu: torch.Tensor,
    sorted_tokens_gpu: torch.Tensor,
    max_search_steps: int,
) -> torch.Tensor:
    """Vectorized GPU binary search checking if candidates[i] is in users[i]'s sorted train history."""
    lo = offsets_gpu[users]
    hi = offsets_gpu[users + 1]
    end = hi
    max_idx = sorted_tokens_gpu.numel() - 1
    for _ in range(max_search_steps):
        mid = ((lo + hi) >> 1).clamp_max(max_idx)
        val = sorted_tokens_gpu[mid]
        active = lo < hi
        less = val < candidates
        lo = torch.where(active & less, mid + 1, lo)
        hi = torch.where(active & ~less, mid, hi)
    clamped_lo = lo.clamp_max(max_idx)
    return (lo < end) & (sorted_tokens_gpu[clamped_lo] == candidates)


@torch.no_grad()
def _in_sorted_fixed_rows(
    candidates: torch.Tensor,
    sorted_rows: torch.Tensor,
) -> torch.Tensor:
    """Vectorized GPU binary search checking if candidates[u, j] is in sorted_rows[u, :]."""
    width = sorted_rows.shape[1]
    steps = width.bit_length()
    lo = torch.zeros_like(candidates, dtype=torch.long)
    hi = torch.full_like(candidates, width, dtype=torch.long)
    for _ in range(steps):
        mid = ((lo + hi) >> 1).clamp_max(width - 1)
        val = sorted_rows.gather(1, mid)
        active = lo < hi
        less = val < candidates
        lo = torch.where(active & less, mid + 1, lo)
        hi = torch.where(active & ~less, mid, hi)
    clamped = lo.clamp_max(width - 1)
    return (lo < width) & (sorted_rows.gather(1, clamped) == candidates)


@torch.no_grad()
def build_scored_sets(
    val_top_tokens: np.ndarray,
    val_tokens: np.ndarray,
    seq_data: SequenceData,
    *,
    num_hard: int = NUM_HARD_NEGATIVES,
    num_random: int = NUM_RANDOM_NEGATIVES,
    seed: int = DEFAULT_SEED,
    device: torch.device,
) -> np.ndarray:
    """Build (num_users, 257) int32 scored candidate sets for ranker training and holdout.

    Columns:
      - 0: validation_token (positive)
      - 1..199: top 199 dot-product candidates excluding positive and train history
      - 200..256: 57 distinct uniform random negatives outside train history, positive, and hard negatives
    """
    num_users = seq_data.num_users
    num_items = seq_data.num_items
    if val_top_tokens.shape[1] < num_hard + 1:
        raise ValueError(
            f"Need at least {num_hard + 1} retrieved candidates to select {num_hard} hard negatives"
        )

    # Select first num_hard items from val_top_tokens excluding val_tokens[u].
    # val_top_tokens already excludes padding token 0 and all train_tokens.
    candidates_prefix = val_top_tokens[:, : num_hard + 1]
    is_pos = candidates_prefix == val_tokens[:, None]
    has_pos = is_pos.any(axis=1)
    drop_col = np.where(has_pos, np.argmax(is_pos, axis=1), num_hard)
    col_grid = np.broadcast_to(
        np.arange(num_hard + 1, dtype=np.int64)[None, :], (num_users, num_hard + 1)
    )
    keep_mask = col_grid != drop_col[:, None]
    hard_negs_np = candidates_prefix[keep_mask].reshape(num_users, num_hard).astype(np.int32)

    if bool((hard_negs_np == val_tokens[:, None]).any()):
        raise AssertionError("Positive validation token leaked into hard negatives")

    # Vectorized rejection sampling for num_random distinct uniform negatives on GPU.
    offsets_gpu = torch.from_numpy(seq_data.train_offsets).to(device)
    sorted_hist_gpu = torch.from_numpy(seq_data.sorted_history_tokens).to(device)
    val_gpu = torch.from_numpy(val_tokens).to(device=device, dtype=torch.int32)
    hard_sorted_gpu = torch.sort(
        torch.from_numpy(hard_negs_np).to(device=device, dtype=torch.int32), dim=1
    ).values

    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    rand_negs = torch.randint(
        1,
        num_items + 1,
        (num_users, num_random),
        generator=gen,
        device=device,
        dtype=torch.int32,
    )
    user_rows_flat = (
        torch.arange(num_users, device=device, dtype=torch.long)
        .unsqueeze(1)
        .expand(num_users, num_random)
        .reshape(-1)
    )

    max_rounds = 100
    for _ in range(max_rounds):
        in_hist = _in_sorted_history(
            user_rows_flat,
            rand_negs.reshape(-1),
            offsets_gpu,
            sorted_hist_gpu,
            seq_data.max_search_steps,
        ).view(num_users, num_random)
        is_val = rand_negs == val_gpu.unsqueeze(1)
        in_hard = _in_sorted_fixed_rows(rand_negs, hard_sorted_gpu)

        sorted_r, order = torch.sort(rand_negs, dim=1)
        dup_sorted = torch.zeros_like(sorted_r, dtype=torch.bool)
        dup_sorted[:, 1:] = sorted_r[:, 1:] == sorted_r[:, :-1]
        is_dup = torch.zeros_like(dup_sorted)
        is_dup.scatter_(1, order, dup_sorted)

        bad = in_hist | is_val | in_hard | is_dup
        if not bool(bad.any().item()):
            break

        num_bad = int(bad.sum().item())
        rand_negs[bad] = torch.randint(
            1,
            num_items + 1,
            (num_bad,),
            generator=gen,
            device=device,
            dtype=torch.int32,
        )
    else:
        raise RuntimeError(f"Random negative rejection sampling did not converge in {max_rounds} rounds")

    rand_negs_np = rand_negs.cpu().numpy().astype(np.int32)
    scored_items = np.empty((num_users, 1 + num_hard + num_random), dtype=np.int32)
    scored_items[:, 0] = val_tokens
    scored_items[:, 1 : 1 + num_hard] = hard_negs_np
    scored_items[:, 1 + num_hard :] = rand_negs_np

    # Exhaustive integrity checks across all users.
    if int(scored_items.min()) < 1 or int(scored_items.max()) > num_items:
        raise AssertionError("Scored items contain out-of-range token IDs")
    scored_gpu = torch.from_numpy(scored_items).to(device)
    sorted_all = torch.sort(scored_gpu, dim=1).values
    if bool((sorted_all[:, 1:] == sorted_all[:, :-1]).any().item()):
        raise AssertionError("Duplicate item found within a user's 257-item scored set")
    all_users_flat = (
        torch.arange(num_users, device=device, dtype=torch.long)
        .unsqueeze(1)
        .expand(num_users, scored_items.shape[1])
        .reshape(-1)
    )
    any_in_train = _in_sorted_history(
        all_users_flat,
        scored_gpu.reshape(-1),
        offsets_gpu,
        sorted_hist_gpu,
        seq_data.max_search_steps,
    )
    if bool(any_in_train.any().item()):
        raise AssertionError("Train-history token leaked into scored sets")

    del offsets_gpu, sorted_hist_gpu, val_gpu, hard_sorted_gpu, rand_negs, scored_gpu, sorted_all
    return scored_items


def compute_pair_scalar_features(
    u_idx: torch.Tensor,
    i_tok: torch.Tensor,
    tables: FeatureTables,
    *,
    u_emb: torch.Tensor | None = None,
    i_emb: torch.Tensor | None = None,
    prod: torch.Tensor | None = None,
    dot: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute the 7 pinned raw scalar features for aligned 1D tensors (u_idx, i_tok)."""
    if dot is None:
        if prod is not None:
            dot = prod.sum(dim=-1)
        else:
            if u_emb is None:
                u_emb = tables.user_emb[u_idx]
            if i_emb is None:
                i_emb = tables.item_emb[i_tok]
            dot = (u_emb * i_emb).sum(dim=-1)

    i_norm = tables.item_norm[i_tok]
    u_norm = tables.user_norm[u_idx]
    cosine = dot / (u_norm * i_norm).clamp_min(EPSILON)
    log_pop = tables.item_log_pop[i_tok]
    u_cnt = tables.user_event_count[u_idx]
    genre_match = (
        tables.user_genre_share[u_idx] * tables.item_genre_weights[i_tok]
    ).sum(dim=-1)

    return torch.stack(
        [dot, cosine, log_pop, i_norm, u_norm, u_cnt, genre_match],
        dim=-1,
    )


@torch.no_grad()
def fit_scalar_scaler(
    train_user_idx: np.ndarray,
    scored_items: np.ndarray,
    tables: FeatureTables,
    *,
    chunk_users: int = 4096,
) -> FeatureScaler:
    """Fit exact float64 mean and std over ranker-train pairs only."""
    device = tables.user_emb.device
    num_train_users = len(train_user_idx)
    set_size = scored_items.shape[1]

    sum_f64 = torch.zeros(NUM_SCALAR_FEATURES, dtype=torch.float64, device=device)
    sum_sq_f64 = torch.zeros(NUM_SCALAR_FEATURES, dtype=torch.float64, device=device)
    total_pairs = 0

    for start in range(0, num_train_users, chunk_users):
        end = min(start + chunk_users, num_train_users)
        u_batch = torch.from_numpy(train_user_idx[start:end]).to(device=device, dtype=torch.long)
        i_batch = torch.from_numpy(scored_items[train_user_idx[start:end]]).to(
            device=device, dtype=torch.long
        )
        u_flat = u_batch.unsqueeze(1).expand(-1, set_size).reshape(-1)
        i_flat = i_batch.reshape(-1)
        feats = compute_pair_scalar_features(u_flat, i_flat, tables).to(torch.float64)
        sum_f64 += feats.sum(dim=0)
        sum_sq_f64 += (feats * feats).sum(dim=0)
        total_pairs += int(feats.shape[0])

    mean_f64 = sum_f64 / total_pairs
    var_f64 = (sum_sq_f64 / total_pairs) - mean_f64 * mean_f64
    std_f64 = torch.sqrt(var_f64.clamp_min(0.0)).clamp_min(STD_FLOOR)
    return FeatureScaler(mean=mean_f64.float(), std=std_f64.float())


@torch.no_grad()
def evaluate_holdout_scored_set(
    model: nn.Module | None,
    holdout_user_idx: np.ndarray,
    scored_items: np.ndarray,
    tables: FeatureTables,
    scaler: FeatureScaler,
    *,
    is_mlp: bool,
    batch_users: int = DEFAULT_EVAL_BATCH_USERS,
    k: int = 10,
) -> dict[str, float]:
    """Compute HR@10, NDCG@10, MRR@10 on the 10,000 holdout users' 257-item scored sets.

    When model is None, scores by raw dot product (Stage 1 baseline on holdout sets).
    """
    device = tables.user_emb.device
    if model is not None:
        model.eval()
    num_holdout = len(holdout_user_idx)
    set_size = scored_items.shape[1]

    total_hr = 0.0
    total_ndcg = 0.0
    total_mrr = 0.0

    for start in range(0, num_holdout, batch_users):
        end = min(start + batch_users, num_holdout)
        bsz = end - start
        u_batch = torch.from_numpy(holdout_user_idx[start:end]).to(
            device=device, dtype=torch.long
        )
        i_batch = torch.from_numpy(scored_items[holdout_user_idx[start:end]]).to(
            device=device, dtype=torch.long
        )
        u_flat = u_batch.unsqueeze(1).expand(bsz, set_size).reshape(-1)
        i_flat = i_batch.reshape(-1)

        if model is None:
            logits_flat = (tables.user_emb[u_flat] * tables.item_emb[i_flat]).sum(dim=-1)
        elif not is_mlp:
            raw_scalars = compute_pair_scalar_features(u_flat, i_flat, tables)
            logits_flat = model(scaler.transform(raw_scalars))
        else:
            u_e = tables.user_emb[u_flat]
            i_e = tables.item_emb[i_flat]
            prod = u_e * i_e
            raw_scalars = compute_pair_scalar_features(
                u_flat, i_flat, tables, u_emb=u_e, i_emb=i_e, prod=prod
            )
            mlp_in = torch.cat([u_e, i_e, prod, scaler.transform(raw_scalars)], dim=-1)
            logits_flat = model(mlp_in)

        scores = logits_flat.view(bsz, set_size)
        targets = torch.zeros(bsz, device=device, dtype=torch.long)
        hr_sum, ndcg_sum, mrr_sum = _batch_metric_sums(scores, targets, k=k)
        total_hr += hr_sum
        total_ndcg += ndcg_sum
        total_mrr += mrr_sum

    return {
        f"hr@{k}": total_hr / num_holdout,
        f"ndcg@{k}": total_ndcg / num_holdout,
        f"mrr@{k}": total_mrr / num_holdout,
    }


def train_linear_ranker(
    train_user_idx: np.ndarray,
    holdout_user_idx: np.ndarray,
    scored_items: np.ndarray,
    tables: FeatureTables,
    scaler: FeatureScaler,
    *,
    max_iters: int = 30,
    grad_tol: float = 1e-10,
    eval_batch_users: int = DEFAULT_EVAL_BATCH_USERS,
) -> tuple[LinearRanker, dict[str, Any]]:
    """Fit exact unregularized logistic regression via chunked float64 Newton-Raphson (IRLS) in PyTorch."""
    device = tables.user_emb.device
    num_train_users = len(train_user_idx)
    set_size = scored_items.shape[1]
    num_pairs = num_train_users * set_size

    # Precompute standardized (num_pairs, 7) scalar features on GPU (~1.1 GB).
    t_prep0 = time.perf_counter()
    x_train = torch.empty((num_pairs, NUM_SCALAR_FEATURES), dtype=torch.float32, device=device)
    y_train = torch.zeros(num_pairs, dtype=torch.float32, device=device)
    chunk_users = 4096
    with torch.no_grad():
        for start in range(0, num_train_users, chunk_users):
            end = min(start + chunk_users, num_train_users)
            bsz = end - start
            u_batch = torch.from_numpy(train_user_idx[start:end]).to(
                device=device, dtype=torch.long
            )
            i_batch = torch.from_numpy(scored_items[train_user_idx[start:end]]).to(
                device=device, dtype=torch.long
            )
            u_flat = u_batch.unsqueeze(1).expand(bsz, set_size).reshape(-1)
            i_flat = i_batch.reshape(-1)
            raw = compute_pair_scalar_features(u_flat, i_flat, tables)
            p_start = start * set_size
            p_end = end * set_size
            x_train[p_start:p_end] = scaler.transform(raw)
            y_train[p_start:p_end:set_size] = 1.0
    sync_device(device)
    prep_s = time.perf_counter() - t_prep0
    print(
        f"[Linear] Precomputed standardized features {tuple(x_train.shape)} in {prep_s:.2f}s",
        flush=True,
    )

    # Exact Newton-Raphson over theta = [w_0..w_6, bias] in float64.
    t_train0 = time.perf_counter()
    dim_aug = NUM_SCALAR_FEATURES + 1
    theta = torch.zeros(dim_aug, dtype=torch.float64, device=device)
    pos_rate = 1.0 / float(set_size)
    theta[-1] = float(np.log(pos_rate / (1.0 - pos_rate)))
    eval_chunk = 524_288

    @torch.no_grad()
    def loss_grad_hess(
        params: torch.Tensor, *, need_hess: bool
    ) -> tuple[float, torch.Tensor, torch.Tensor | None]:
        w = params[:-1]
        b = params[-1]
        loss_sum = torch.zeros((), dtype=torch.float64, device=device)
        grad_sum = torch.zeros(dim_aug, dtype=torch.float64, device=device)
        hess_sum = (
            torch.zeros((dim_aug, dim_aug), dtype=torch.float64, device=device)
            if need_hess
            else None
        )
        for start in range(0, num_pairs, eval_chunk):
            end = min(start + eval_chunk, num_pairs)
            xb = x_train[start:end].to(torch.float64)
            yb = y_train[start:end].to(torch.float64)
            z = xb @ w + b
            # Numerically stable BCE sum: softplus(z) - y * z
            loss_sum += (F.softplus(z) - yb * z).sum()
            p = torch.sigmoid(z)
            diff = p - yb
            grad_sum[:-1] += xb.T @ diff
            grad_sum[-1] += diff.sum()
            if hess_sum is not None:
                wt = (p * (1.0 - p)).clamp_min(1e-16)
                xw = xb * wt.unsqueeze(1)
                hess_sum[:-1, :-1] += xb.T @ xw
                xw_sum = xw.sum(dim=0)
                hess_sum[:-1, -1] += xw_sum
                hess_sum[-1, :-1] += xw_sum
                hess_sum[-1, -1] += wt.sum()
        inv_n = 1.0 / float(num_pairs)
        return (
            float((loss_sum * inv_n).item()),
            grad_sum * inv_n,
            hess_sum * inv_n if hess_sum is not None else None,
        )

    iter_logs: list[dict[str, Any]] = []
    cur_loss, grad, hess = loss_grad_hess(theta, need_hess=True)
    for it in range(1, max_iters + 1):
        grad_norm = float(torch.linalg.norm(grad).item())
        iter_logs.append({"iter": it - 1, "train_bce": cur_loss, "grad_norm": grad_norm})
        if grad_norm < grad_tol:
            break
        assert hess is not None
        step = torch.linalg.solve(hess, grad)
        # Backtracking line search to guarantee monotone decrease of convex BCE.
        alpha = 1.0
        directional = float(torch.dot(grad, step).item())
        accepted = False
        for _ in range(20):
            cand = theta - alpha * step
            cand_loss, _, _ = loss_grad_hess(cand, need_hess=False)
            if cand_loss <= cur_loss - 1e-4 * alpha * directional:
                theta = cand
                accepted = True
                break
            alpha *= 0.5
        if not accepted:
            theta = theta - alpha * step
        cur_loss, grad, hess = loss_grad_hess(theta, need_hess=True)

    final_grad_norm = float(torch.linalg.norm(grad).item())
    sync_device(device)
    total_train_s = time.perf_counter() - t_train0

    model = LinearRanker(NUM_SCALAR_FEATURES).to(device)
    with torch.no_grad():
        model.linear.weight.copy_(theta[:-1].float().unsqueeze(0))
        model.linear.bias.copy_(theta[-1:].float())
    model.eval()

    holdout_metrics = evaluate_holdout_scored_set(
        model,
        holdout_user_idx,
        scored_items,
        tables,
        scaler,
        is_mlp=False,
        batch_users=eval_batch_users,
        k=10,
    )
    print(
        f"[Linear] Newton-Raphson converged in {len(iter_logs)} iters ({total_train_s:.2f}s) | "
        f"train_bce={cur_loss:.6f}, grad_norm={final_grad_norm:.3e} | "
        f"holdout HR@10={holdout_metrics['hr@10']:.6f} "
        f"NDCG@10={holdout_metrics['ndcg@10']:.6f} "
        f"MRR@10={holdout_metrics['mrr@10']:.6f}",
        flush=True,
    )

    del x_train, y_train
    if device.type == "cuda":
        torch.cuda.empty_cache()

    weights = model.linear.weight.detach().cpu().squeeze(0).tolist()
    bias = float(model.linear.bias.detach().cpu().item())
    coefficients = {
        name: float(w) for name, w in zip(SCALAR_FEATURE_NAMES, weights)
    }

    summary = {
        "solver": "pytorch_newton_raphson_irls_fp64",
        "iterations": len(iter_logs),
        "best_holdout_metrics": holdout_metrics,
        "full_train_bce_at_best": cur_loss,
        "grad_norm_at_best": final_grad_norm,
        "coefficients_standardized": coefficients,
        "intercept": bias,
        "prep_seconds": prep_s,
        "train_seconds": total_train_s,
        "num_params": sum(p.numel() for p in model.parameters()),
        "iter_logs": iter_logs,
    }
    return model, summary


def train_mlp_ranker(
    train_user_idx: np.ndarray,
    holdout_user_idx: np.ndarray,
    scored_items: np.ndarray,
    tables: FeatureTables,
    scaler: FeatureScaler,
    *,
    lr: float = DEFAULT_LR,
    batch_size: int = DEFAULT_BATCH_SIZE,
    max_epochs: int = DEFAULT_MAX_EPOCHS,
    patience: int = DEFAULT_PATIENCE,
    seed: int = DEFAULT_SEED,
    eval_batch_users: int = DEFAULT_EVAL_BATCH_USERS,
) -> tuple[MLPRanker, dict[str, Any]]:
    """Train the MLP ranker with on-the-fly GPU feature assembly over all ranker-train pairs."""
    set_seed(seed)
    device = tables.user_emb.device
    embed_dim = tables.user_emb.shape[1]
    num_train_users = len(train_user_idx)
    set_size = scored_items.shape[1]
    num_pairs = num_train_users * set_size

    train_u_gpu = torch.from_numpy(train_user_idx.astype(np.int32)).to(device)
    train_items_gpu = torch.from_numpy(scored_items[train_user_idx]).to(device)

    model = MLPRanker(
        embed_dim=embed_dim,
        num_scalar_features=NUM_SCALAR_FEATURES,
        hidden_1=MLP_HIDDEN_1,
        hidden_2=MLP_HIDDEN_2,
        dropout=MLP_DROPOUT,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_metrics: dict[str, float] | None = None
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    epochs_no_improve = 0
    epoch_logs: list[dict[str, Any]] = []
    t_train0 = time.perf_counter()

    for epoch in range(1, max_epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        gen = torch.Generator(device=device)
        gen.manual_seed(seed + epoch)
        perm = torch.randperm(num_pairs, generator=gen, device=device)

        loss_sum = torch.zeros((), dtype=torch.float64, device=device)
        num_steps = 0
        for start in range(0, num_pairs, batch_size):
            idx = perm[start : start + batch_size]
            row = torch.div(idx, set_size, rounding_mode="floor")
            col = idx - row * set_size
            u_idx = train_u_gpu[row].long()
            i_tok = train_items_gpu[row, col].long()
            labels = (col == 0).float()

            u_e = tables.user_emb[u_idx]
            i_e = tables.item_emb[i_tok]
            prod = u_e * i_e
            raw_scalars = compute_pair_scalar_features(
                u_idx, i_tok, tables, u_emb=u_e, i_emb=i_e, prod=prod
            )
            mlp_in = torch.cat([u_e, i_e, prod, scaler.transform(raw_scalars)], dim=-1)

            logits = model(mlp_in)
            loss = F.binary_cross_entropy_with_logits(logits, labels)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            loss_sum += loss.detach().to(torch.float64)
            num_steps += 1

        holdout_metrics = evaluate_holdout_scored_set(
            model,
            holdout_user_idx,
            scored_items,
            tables,
            scaler,
            is_mlp=True,
            batch_users=eval_batch_users,
            k=10,
        )
        sync_device(device)
        ep_s = time.perf_counter() - ep_t0
        avg_loss = float((loss_sum / num_steps).item())

        improved = (
            best_metrics is None
            or holdout_metrics["ndcg@10"] > best_metrics["ndcg@10"]
        )
        if improved:
            best_metrics = holdout_metrics
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            epochs_no_improve = 0
            marker = " *best*"
        else:
            epochs_no_improve += 1
            marker = ""

        print(
            f"[MLP]    Epoch {epoch:2d}/{max_epochs} | loss={avg_loss:.6f} | "
            f"holdout HR@10={holdout_metrics['hr@10']:.6f} "
            f"NDCG@10={holdout_metrics['ndcg@10']:.6f} "
            f"MRR@10={holdout_metrics['mrr@10']:.6f} | {ep_s:.2f}s{marker}",
            flush=True,
        )
        epoch_logs.append(
            {
                "epoch": epoch,
                "train_bce": avg_loss,
                "holdout": holdout_metrics,
                "seconds": ep_s,
            }
        )
        if epochs_no_improve >= patience:
            print(
                f"[MLP]    Early stopping at epoch {epoch} "
                f"(best epoch {best_epoch}, patience {patience}).",
                flush=True,
            )
            break

    assert best_state is not None and best_metrics is not None
    model.load_state_dict(best_state)
    model.eval()
    total_train_s = time.perf_counter() - t_train0

    del train_u_gpu, train_items_gpu
    if device.type == "cuda":
        torch.cuda.empty_cache()

    summary = {
        "best_epoch": best_epoch,
        "stopped_epoch": epoch_logs[-1]["epoch"],
        "best_holdout_metrics": best_metrics,
        "train_seconds": total_train_s,
        "num_params": sum(p.numel() for p in model.parameters()),
        "epoch_logs": epoch_logs,
    }
    return model, summary


@torch.no_grad()
def diagnose_holdout_top500_profile(
    linear_model: LinearRanker,
    mlp_model: MLPRanker,
    holdout_user_idx: np.ndarray,
    val_top_tokens: np.ndarray,
    val_top_dots: np.ndarray,
    val_tokens: np.ndarray,
    tables: FeatureTables,
    scaler: FeatureScaler,
    *,
    batch_users: int = DEFAULT_EVAL_BATCH_USERS,
    k: int = 10,
) -> dict[str, Any]:
    """Compute test-free holdout top-500 validation metrics and mean logits by retrieval rank."""
    device = tables.user_emb.device
    linear_model.eval()
    mlp_model.eval()

    num_holdout = len(holdout_user_idx)
    num_cands = val_top_tokens.shape[1]
    rank_buckets = [
        (0, 10),
        (10, 50),
        (50, 100),
        (100, 180),
        (180, 199),
        (199, 210),
        (210, 300),
        (300, 500),
    ]
    bucket_sums = {
        key: np.zeros(len(rank_buckets), dtype=np.float64)
        for key in ("dot", "linear", "mlp")
    }
    bucket_counts = np.zeros(len(rank_buckets), dtype=np.int64)
    metric_sums = {
        key: np.zeros(3, dtype=np.float64) for key in ("dot", "linear", "mlp")
    }
    ranks_f64 = torch.arange(1, k + 1, device=device, dtype=torch.float64)
    discounts = 1.0 / torch.log2(ranks_f64 + 1.0)
    reciprocals = 1.0 / ranks_f64

    for start in range(0, num_holdout, batch_users):
        end = min(start + batch_users, num_holdout)
        bsz = end - start
        u_np = holdout_user_idx[start:end]
        u_batch = torch.from_numpy(u_np).to(device=device, dtype=torch.long)
        c_toks = torch.from_numpy(val_top_tokens[u_np]).to(device=device, dtype=torch.long)
        c_dots = torch.from_numpy(val_top_dots[u_np]).to(device=device, dtype=torch.float32)
        targets = torch.from_numpy(val_tokens[u_np].astype(np.int64)).to(device=device)

        u_flat = u_batch.unsqueeze(1).expand(bsz, num_cands).reshape(-1)
        i_flat = c_toks.reshape(-1)
        dot_flat = c_dots.reshape(-1)
        u_e = tables.user_emb[u_flat]
        i_e = tables.item_emb[i_flat]
        prod = u_e * i_e
        raw_scalars = compute_pair_scalar_features(
            u_flat, i_flat, tables, u_emb=u_e, i_emb=i_e, prod=prod, dot=dot_flat
        )
        scaled = scaler.transform(raw_scalars)
        lin_logits = linear_model(scaled).view(bsz, num_cands)
        mlp_logits = mlp_model(torch.cat([u_e, i_e, prod, scaled], dim=-1)).view(
            bsz, num_cands
        )

        for name, score_mat in (
            ("dot", c_dots),
            ("linear", lin_logits),
            ("mlp", mlp_logits),
        ):
            top_pos = torch.topk(score_mat, k=k, dim=1, largest=True, sorted=True).indices
            top_toks = c_toks.gather(1, top_pos)
            hits = top_toks == targets.unsqueeze(1)
            hits_f64 = hits.to(torch.float64)
            metric_sums[name][0] += hits.any(dim=1).to(torch.float64).sum().item()
            metric_sums[name][1] += (hits_f64 * discounts).sum().item()
            metric_sums[name][2] += (hits_f64 * reciprocals).sum().item()

            for bi, (lo, hi) in enumerate(rank_buckets):
                bucket_sums[name][bi] += score_mat[:, lo:hi].to(torch.float64).sum().item()

        for bi, (lo, hi) in enumerate(rank_buckets):
            bucket_counts[bi] += bsz * (hi - lo)

    profile: list[dict[str, Any]] = []
    for bi, (lo, hi) in enumerate(rank_buckets):
        cnt = float(bucket_counts[bi])
        profile.append(
            {
                "rank_range": f"{lo + 1}-{hi}",
                "mean_dot": float(bucket_sums["dot"][bi] / cnt),
                "mean_linear_logit": float(bucket_sums["linear"][bi] / cnt),
                "mean_mlp_logit": float(bucket_sums["mlp"][bi] / cnt),
            }
        )

    holdout_val_top500_metrics = {
        name: {
            f"hr@{k}": float(vals[0] / num_holdout),
            f"ndcg@{k}": float(vals[1] / num_holdout),
            f"mrr@{k}": float(vals[2] / num_holdout),
        }
        for name, vals in metric_sums.items()
    }
    val_recall_199 = compute_recall_at_k(
        val_top_tokens[:, :NUM_HARD_NEGATIVES], val_tokens
    )
    return {
        "val_recall_at_199_all_users": val_recall_199,
        "holdout_val_top500_metrics": holdout_val_top500_metrics,
        "mean_logit_by_retrieval_rank": profile,
    }


@torch.no_grad()
def evaluate_cascade_on_split(
    model: nn.Module | None,
    cand_tokens: np.ndarray,
    cand_dots: np.ndarray,
    seq_data: SequenceData,
    tables: FeatureTables,
    scaler: FeatureScaler,
    *,
    split: str,
    is_mlp: bool,
    batch_users: int = DEFAULT_EVAL_BATCH_USERS,
    k: int = 10,
) -> dict[str, float]:
    """Evaluate cascade through frozen src/metrics.py::evaluate_ranking and cross-check on candidates."""
    device = tables.user_emb.device
    if model is not None:
        model.eval()
    num_items = seq_data.num_items
    num_cands = cand_tokens.shape[1]
    eval_inputs = seq_data.get_eval_inputs(split)

    direct_hr = 0.0
    direct_ndcg = 0.0
    direct_mrr = 0.0
    tied_top_k_users = 0
    tie_free_mismatches = 0

    def cascade_score_fn(start: int, end: int) -> torch.Tensor:
        nonlocal direct_hr, direct_ndcg, direct_mrr, tied_top_k_users, tie_free_mismatches
        bsz = end - start
        u_batch = torch.arange(start, end, device=device, dtype=torch.long)
        c_toks = torch.from_numpy(cand_tokens[start:end]).to(device=device, dtype=torch.long)
        c_dots = torch.from_numpy(cand_dots[start:end]).to(device=device, dtype=torch.float32)

        if model is None:
            cand_logits = c_dots
        else:
            u_flat = u_batch.unsqueeze(1).expand(bsz, num_cands).reshape(-1)
            i_flat = c_toks.reshape(-1)
            dot_flat = c_dots.reshape(-1)
            if not is_mlp:
                raw_scalars = compute_pair_scalar_features(
                    u_flat, i_flat, tables, dot=dot_flat
                )
                cand_logits = model(scaler.transform(raw_scalars)).view(bsz, num_cands)
            else:
                u_e = tables.user_emb[u_flat]
                i_e = tables.item_emb[i_flat]
                prod = u_e * i_e
                raw_scalars = compute_pair_scalar_features(
                    u_flat, i_flat, tables, u_emb=u_e, i_emb=i_e, prod=prod, dot=dot_flat
                )
                mlp_in = torch.cat(
                    [u_e, i_e, prod, scaler.transform(raw_scalars)], dim=-1
                )
                cand_logits = model(mlp_in).view(bsz, num_cands)

        if not torch.isfinite(cand_logits).all():
            raise AssertionError(
                f"Non-finite ranker logits encountered in cascade batch [{start}:{end}]"
            )
        if float(cand_logits.min().item()) <= MIN_VALID_CANDIDATE_SCORE:
            raise AssertionError(
                f"Ranker logit {float(cand_logits.min().item())} fell below floor margin"
            )

        # Direct candidate-set metric accumulation and tie detection (top k+1 values).
        top_k1_vals, top_k1_pos = torch.topk(
            cand_logits, k=k + 1, dim=1, largest=True, sorted=True
        )
        has_tie = (top_k1_vals[:, :-1] == top_k1_vals[:, 1:]).any(dim=1)
        tied_top_k_users += int(has_tie.sum().item())

        top_item_toks = c_toks.gather(1, top_k1_pos[:, :k])
        batch_targets = torch.from_numpy(
            eval_inputs["targets"][start:end].astype(np.int64, copy=False)
        ).to(device=device)
        hits = top_item_toks == batch_targets.unsqueeze(1)
        hits_f64 = hits.to(torch.float64)
        ranks = torch.arange(1, k + 1, device=device, dtype=torch.float64)
        direct_hr += hits.any(dim=1).to(torch.float64).sum().item()
        direct_ndcg += (hits_f64 / torch.log2(ranks + 1.0)).sum().item()
        direct_mrr += (hits_f64 / ranks).sum().item()

        # Scatter candidate scores into full-catalog buffer with finite floor for non-candidates.
        full_scores = torch.full(
            (bsz, num_items + 1),
            NON_CANDIDATE_SCORE_FLOOR,
            dtype=torch.float32,
            device=device,
        )
        full_scores.scatter_(1, c_toks, cand_logits)

        # Verify exact user-by-user top-k identity for every tie-free user.
        full_top_toks = torch.topk(full_scores, k=k, dim=1, largest=True, sorted=True).indices
        tie_free = ~has_tie
        if bool(tie_free.any().item()):
            diff_rows = (full_top_toks[tie_free] != top_item_toks[tie_free]).any(dim=1)
            tie_free_mismatches += int(diff_rows.sum().item())

        return full_scores

    metrics = evaluate_ranking(
        cascade_score_fn,
        eval_inputs["targets"],
        eval_inputs["history_offsets"],
        eval_inputs["history_tokens"],
        extra_history_tokens=eval_inputs["extra_history_tokens"],
        batch_size=batch_users,
        k=k,
    )

    if tie_free_mismatches != 0:
        raise AssertionError(
            f"Full-catalog vs direct top-{k} disagreed on {tie_free_mismatches} tie-free users"
        )
    num_users = len(eval_inputs["targets"])
    direct_metrics = {
        f"hr@{k}": direct_hr / num_users,
        f"ndcg@{k}": direct_ndcg / num_users,
        f"mrr@{k}": direct_mrr / num_users,
    }
    max_tie_bound = tied_top_k_users / float(num_users) + 1e-12
    for metric_name, val in metrics.items():
        if abs(val - direct_metrics[metric_name]) > max_tie_bound:
            raise AssertionError(
                f"Cascade evaluate_ranking mismatch for {metric_name}: "
                f"full_catalog={val:.12f} vs direct={direct_metrics[metric_name]:.12f} "
                f"(tied_top_k_users={tied_top_k_users})"
            )
    if tied_top_k_users > 0:
        print(
            f"[Check]  Cascade ({split}): 0 mismatches on tie-free users; "
            f"{tied_top_k_users} users had exact float32 score ties in top-{k} "
            f"(max metric diff={max(abs(metrics[m] - direct_metrics[m]) for m in metrics):.2e})",
            flush=True,
        )
    return metrics


@torch.no_grad()
def benchmark_latency(
    mlp_ranker: MLPRanker,
    seq_data: SequenceData,
    tables: FeatureTables,
    scaler: FeatureScaler,
    checkpoint_path: Path,
    *,
    warmup_users: int = DEFAULT_LATENCY_WARMUP,
    timed_users: int = DEFAULT_LATENCY_USERS,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Benchmark batch-size-1 per-user serving latency (p50, p99 in ms) on GPU.

    This is the sole place where the Transformer v1 checkpoint is loaded.
    """
    from src.train_v1 import autocast_ctx, load_checkpoint

    device = tables.user_emb.device
    if device.type != "cuda":
        raise RuntimeError(f"Task 5 latency benchmark requires CUDA GPU, got {device}")
    if timed_users < 300:
        raise ValueError(f"timed_users must be at least 300, got {timed_users}")

    total_needed = warmup_users + timed_users
    rng = np.random.default_rng(seed)
    sampled_users = rng.choice(seq_data.num_users, size=total_needed, replace=False)
    warmup_idx = sampled_users[:warmup_users]
    timed_idx = sampled_users[warmup_users:]

    # Load Transformer v1 checkpoint strictly for latency measurement.
    transformer, ckpt = load_checkpoint(checkpoint_path, device)
    transformer.eval()
    max_len = int(transformer.max_len)
    use_bf16 = True

    # Pre-build per-user GPU inputs (excluded from timed inference blocks).
    # Keep both fixed max_len=500 left-padded inputs (exact eval_batch path) and
    # unpadded actual-length inputs (no wasted attention compute on padding at batch=1).
    padded_inputs: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    unpadded_inputs: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    hist_tensors: dict[int, torch.Tensor] = {}
    seq_lens: list[int] = []

    for u_raw in sampled_users:
        u = int(u_raw)
        s = int(seq_data.train_offsets[u])
        e = int(seq_data.train_offsets[u + 1])
        hist_toks = seq_data.train_tokens[s:e]
        hist_tensors[u] = torch.from_numpy(hist_toks.astype(np.int64)).to(device)

        take = min(e - s, max_len)
        seq_lens.append(take)

        # Unpadded (1, take)
        u_toks = torch.from_numpy(seq_data.train_tokens[e - take : e].copy()).unsqueeze(0).to(device)
        u_rats = torch.from_numpy(seq_data.train_ratings[e - take : e].copy()).unsqueeze(0).to(device)
        u_gaps = torch.from_numpy(seq_data.train_gap_buckets[e - take : e].copy()).unsqueeze(0).to(device)
        unpadded_inputs[u] = (u_toks, u_rats, u_gaps)

        # Fixed left-padded (1, max_len)
        p_toks, p_rats, p_gaps = seq_data.get_eval_batch(
            u, u + 1, split="val", max_len=max_len
        )
        padded_inputs[u] = (
            p_toks.to(device),
            p_rats.to(device),
            p_gaps.to(device),
        )

    def summarize_ms(samples_ms: list[float]) -> dict[str, float]:
        arr = np.asarray(samples_ms, dtype=np.float64)
        return {
            "p50_ms": float(np.percentile(arr, 50)),
            "p90_ms": float(np.percentile(arr, 90)),
            "p99_ms": float(np.percentile(arr, 99)),
            "mean_ms": float(arr.mean()),
            "min_ms": float(arr.min()),
            "max_ms": float(arr.max()),
        }

    # Keep both models resident in VRAM (< 500 MB total) and interleave timed calls
    # user-by-user with alternating execution order so GPU clock/thermal state is
    # identical for End-to-End Transformer and Cascade.
    mlp_ranker.eval()
    item_emb_all = tables.item_emb  # (num_items + 1, 256)
    item_norm_all = tables.item_norm
    item_pop_all = tables.item_log_pop
    item_genre_all = tables.item_genre_weights
    scaler_mean = scaler.mean
    scaler_std = scaler.std
    neg_inf = float("-inf")

    def run_transformer_once(
        inputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        hist_idx: torch.Tensor,
        *,
        include_mask_topk: bool,
    ) -> torch.Tensor:
        toks, rats, gaps = inputs
        with autocast_ctx(device, use_bf16):
            h_last = transformer.encode(toks, rats, gaps)[:, -1, :]
        scores = transformer.score_all_items(h_last).squeeze(0)
        if include_mask_topk:
            scores[0] = neg_inf
            scores[hist_idx] = neg_inf
            return torch.topk(scores, k=10, largest=True, sorted=True).indices
        return scores

    def run_cascade_end_to_end_single_sync(u: int, hist_idx: torch.Tensor) -> torch.Tensor:
        u_emb = tables.user_emb[u]
        dots = torch.mv(item_emb_all, u_emb)
        dots[0] = neg_inf
        dots[hist_idx] = neg_inf
        top_dots, top_toks = torch.topk(dots, k=NUM_CANDIDATES, largest=True, sorted=True)

        cand_emb = item_emb_all[top_toks]
        u_emb_exp = u_emb.unsqueeze(0).expand(NUM_CANDIDATES, -1)
        prod = u_emb_exp * cand_emb
        u_norm = tables.user_norm[u]
        i_norm = item_norm_all[top_toks]
        cosine = top_dots / (u_norm * i_norm).clamp_min(EPSILON)
        log_pop = item_pop_all[top_toks]
        u_norm_exp = u_norm.expand(NUM_CANDIDATES)
        u_cnt_exp = tables.user_event_count[u].expand(NUM_CANDIDATES)
        genre_match = torch.mv(item_genre_all[top_toks], tables.user_genre_share[u])

        raw_scalars = torch.stack(
            [top_dots, cosine, log_pop, i_norm, u_norm_exp, u_cnt_exp, genre_match],
            dim=-1,
        )
        scaled_scalars = (raw_scalars - scaler_mean) / scaler_std
        mlp_in = torch.cat([u_emb_exp, cand_emb, prod, scaled_scalars], dim=-1)
        logits = mlp_ranker(mlp_in)
        top10_pos = torch.topk(logits, k=10, largest=True, sorted=True).indices
        return top_toks[top10_pos]

    def run_cascade_split_timing(
        u: int, hist_idx: torch.Tensor
    ) -> tuple[float, float]:
        sync_device(device)
        t0 = time.perf_counter()
        u_emb = tables.user_emb[u]
        dots = torch.mv(item_emb_all, u_emb)
        dots[0] = neg_inf
        dots[hist_idx] = neg_inf
        top_dots, top_toks = torch.topk(dots, k=NUM_CANDIDATES, largest=True, sorted=True)
        sync_device(device)
        t1 = time.perf_counter()

        cand_emb = item_emb_all[top_toks]
        u_emb_exp = u_emb.unsqueeze(0).expand(NUM_CANDIDATES, -1)
        prod = u_emb_exp * cand_emb
        u_norm = tables.user_norm[u]
        i_norm = item_norm_all[top_toks]
        cosine = top_dots / (u_norm * i_norm).clamp_min(EPSILON)
        log_pop = item_pop_all[top_toks]
        u_norm_exp = u_norm.expand(NUM_CANDIDATES)
        u_cnt_exp = tables.user_event_count[u].expand(NUM_CANDIDATES)
        genre_match = torch.mv(item_genre_all[top_toks], tables.user_genre_share[u])

        raw_scalars = torch.stack(
            [top_dots, cosine, log_pop, i_norm, u_norm_exp, u_cnt_exp, genre_match],
            dim=-1,
        )
        scaled_scalars = (raw_scalars - scaler_mean) / scaler_std
        mlp_in = torch.cat([u_emb_exp, cand_emb, prod, scaled_scalars], dim=-1)
        logits = mlp_ranker(mlp_in)
        top10_pos = torch.topk(logits, k=10, largest=True, sorted=True).indices
        _ = top_toks[top10_pos]
        sync_device(device)
        t2 = time.perf_counter()
        return (t1 - t0) * 1000.0, (t2 - t1) * 1000.0

    def time_one(fn) -> float:
        sync_device(device)
        t0 = time.perf_counter()
        _ = fn()
        sync_device(device)
        return (time.perf_counter() - t0) * 1000.0

    # Joint warmup across all code paths so kernels and GPU clocks stabilize together.
    for _ in range(3):
        for u_raw in warmup_idx:
            u = int(u_raw)
            _ = run_transformer_once(padded_inputs[u], hist_tensors[u], include_mask_topk=False)
            _ = run_transformer_once(padded_inputs[u], hist_tensors[u], include_mask_topk=True)
            _ = run_transformer_once(unpadded_inputs[u], hist_tensors[u], include_mask_topk=False)
            _ = run_transformer_once(unpadded_inputs[u], hist_tensors[u], include_mask_topk=True)
            _ = run_cascade_end_to_end_single_sync(u, hist_tensors[u])
    sync_device(device)

    e2e_padded_score_only_ms: list[float] = []
    e2e_padded_full_ms: list[float] = []
    e2e_unpadded_score_only_ms: list[float] = []
    e2e_unpadded_full_ms: list[float] = []
    cascade_total_ms: list[float] = []
    cascade_stage1_ms: list[float] = []
    cascade_stage2_ms: list[float] = []

    for idx_i, u_raw in enumerate(timed_idx):
        u = int(u_raw)
        h_idx = hist_tensors[u]
        p_in = padded_inputs[u]
        u_in = unpadded_inputs[u]

        if idx_i % 2 == 0:
            t_ps = time_one(lambda: run_transformer_once(p_in, h_idx, include_mask_topk=False))
            t_pf = time_one(lambda: run_transformer_once(p_in, h_idx, include_mask_topk=True))
            t_us = time_one(lambda: run_transformer_once(u_in, h_idx, include_mask_topk=False))
            t_uf = time_one(lambda: run_transformer_once(u_in, h_idx, include_mask_topk=True))
            t_c = time_one(lambda: run_cascade_end_to_end_single_sync(u, h_idx))
        else:
            t_c = time_one(lambda: run_cascade_end_to_end_single_sync(u, h_idx))
            t_uf = time_one(lambda: run_transformer_once(u_in, h_idx, include_mask_topk=True))
            t_us = time_one(lambda: run_transformer_once(u_in, h_idx, include_mask_topk=False))
            t_pf = time_one(lambda: run_transformer_once(p_in, h_idx, include_mask_topk=True))
            t_ps = time_one(lambda: run_transformer_once(p_in, h_idx, include_mask_topk=False))

        s1_ms, s2_ms = run_cascade_split_timing(u, h_idx)

        e2e_padded_score_only_ms.append(t_ps)
        e2e_padded_full_ms.append(t_pf)
        e2e_unpadded_score_only_ms.append(t_us)
        e2e_unpadded_full_ms.append(t_uf)
        cascade_total_ms.append(t_c)
        cascade_stage1_ms.append(s1_ms)
        cascade_stage2_ms.append(s2_ms)

    del transformer, padded_inputs, unpadded_inputs
    torch.cuda.empty_cache()

    timed_lens = np.asarray(seq_lens[warmup_users:], dtype=np.int64)
    return {
        "device_name": torch.cuda.get_device_name(device),
        "torch_version": torch.__version__,
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_best_epoch": ckpt.get("best_epoch"),
        "warmup_users": warmup_users,
        "timed_users": timed_users,
        "batch_size": 1,
        "timed_seq_len_stats": {
            "min": int(timed_lens.min()),
            "median": float(np.median(timed_lens)),
            "mean": float(timed_lens.mean()),
            "max": int(timed_lens.max()),
        },
        "transformer_e2e_padded_500_score_only": summarize_ms(e2e_padded_score_only_ms),
        "transformer_e2e_padded_500_with_mask_topk": summarize_ms(e2e_padded_full_ms),
        "transformer_e2e_unpadded_score_only": summarize_ms(e2e_unpadded_score_only_ms),
        "transformer_e2e_unpadded_with_mask_topk": summarize_ms(e2e_unpadded_full_ms),
        "cascade_total": summarize_ms(cascade_total_ms),
        "cascade_stage1_retrieval": summarize_ms(cascade_stage1_ms),
        "cascade_stage2_mlp_ranker": summarize_ms(cascade_stage2_ms),
    }


@torch.no_grad()
def build_full_top_k_training_pool(
    train_user_idx: np.ndarray,
    val_top_tokens: np.ndarray,
    val_tokens: np.ndarray,
    seq_data: SequenceData,
    *,
    device: torch.device,
    verify_chunk_users: int = 16_384,
) -> TrainingPool:
    """Build full Stage 1 top-K training pool for ranker-train users, appending missed positives.

    For each ranker-train user:
      - Start from their exact Stage 1 top-K validation candidate list (train history masked).
      - If val_tokens[u] is already inside top-K, valid length is K and slot K is padding (0).
      - If val_tokens[u] is outside top-K, append val_tokens[u] at slot K (valid length K + 1).
    """
    num_train = len(train_user_idx)
    k = int(val_top_tokens.shape[1])
    num_items = seq_data.num_items

    train_top = val_top_tokens[train_user_idx]
    train_val = val_tokens[train_user_idx]

    matches = train_top == train_val[:, None]
    if int(matches.sum(axis=1).max()) > 1:
        raise AssertionError("Duplicate positive validation token found inside Stage 1 top-K")
    in_top = matches.any(axis=1)
    appended_mask = ~in_top
    appended_count = int(appended_mask.sum())

    pool_items = np.zeros((num_train, k + 1), dtype=np.int32)
    pool_items[:, :k] = train_top
    pool_items[appended_mask, k] = train_val[appended_mask]

    valid_mask = np.ones((num_train, k + 1), dtype=bool)
    valid_mask[:, k] = appended_mask

    pos_col = np.where(in_top, np.argmax(matches, axis=1), k).astype(np.int64)
    num_valid_pairs = int(num_train * k + appended_count)

    # Exhaustive integrity checks across every ranker-train user.
    row_arange = np.arange(num_train, dtype=np.int64)
    if not np.array_equal(pool_items[row_arange, pos_col], train_val):
        raise AssertionError("Positive column index does not match validation target")
    if not bool(valid_mask[row_arange, pos_col].all()):
        raise AssertionError("Positive column is marked invalid")
    if int(pool_items[valid_mask].min()) < 1 or int(pool_items[valid_mask].max()) > num_items:
        raise AssertionError("Valid pool items contain out-of-range token IDs")
    if int(pool_items[~valid_mask].max(initial=0)) != 0 or int(pool_items[~valid_mask].min(initial=0)) != 0:
        raise AssertionError("Invalid padding slots must contain token 0")

    offsets_gpu = torch.from_numpy(seq_data.train_offsets).to(device)
    sorted_hist_gpu = torch.from_numpy(seq_data.sorted_history_tokens).to(device)
    width = k + 1

    for start in range(0, num_train, verify_chunk_users):
        end = min(start + verify_chunk_users, num_train)
        bsz = end - start
        items_chunk = torch.from_numpy(pool_items[start:end]).to(device=device, dtype=torch.int32)
        # Because padding slots hold 0 and valid slots hold >= 1 (at most one 0 per row),
        # adjacent equality in sorted rows catches any duplicate valid token in the row.
        sorted_rows = torch.sort(items_chunk, dim=1).values
        if bool((sorted_rows[:, 1:] == sorted_rows[:, :-1]).any().item()):
            raise AssertionError(
                f"Duplicate candidate token detected in training pool chunk [{start}:{end}]"
            )

        valid_chunk = torch.from_numpy(valid_mask[start:end]).to(device=device)
        u_chunk = torch.from_numpy(train_user_idx[start:end]).to(device=device, dtype=torch.long)
        u_flat = u_chunk.unsqueeze(1).expand(bsz, width)[valid_chunk]
        i_flat = items_chunk[valid_chunk]
        in_hist = _in_sorted_history(
            u_flat,
            i_flat,
            offsets_gpu,
            sorted_hist_gpu,
            seq_data.max_search_steps,
        )
        if bool(in_hist.any().item()):
            raise AssertionError(
                f"Train-history token leaked into training pool chunk [{start}:{end}]"
            )

    del offsets_gpu, sorted_hist_gpu
    return TrainingPool(
        items=pool_items,
        valid_mask=valid_mask,
        pos_col=pos_col,
        appended_count=appended_count,
        num_valid_pairs=num_valid_pairs,
    )


def compute_batched_mlp_inputs(
    u_batch: torch.Tensor,
    item_batch: torch.Tensor,
    tables: FeatureTables,
    scaler: FeatureScaler,
    *,
    dot: torch.Tensor | None = None,
) -> torch.Tensor:
    """Assemble (bsz * width, 3 * D + 7) MLP inputs for a batch of users and candidate lists."""
    bsz, width = item_batch.shape
    embed_dim = tables.user_emb.shape[1]

    u_e = tables.user_emb[u_batch].unsqueeze(1).expand(bsz, width, embed_dim)
    i_e = tables.item_emb[item_batch]
    prod = u_e * i_e
    if dot is None:
        dot = prod.sum(dim=-1)

    u_norm = tables.user_norm[u_batch].unsqueeze(1).expand(bsz, width)
    i_norm = tables.item_norm[item_batch]
    cosine = dot / (u_norm * i_norm).clamp_min(EPSILON)
    log_pop = tables.item_log_pop[item_batch]
    u_cnt = tables.user_event_count[u_batch].unsqueeze(1).expand(bsz, width)
    genre_match = torch.bmm(
        tables.item_genre_weights[item_batch],
        tables.user_genre_share[u_batch].unsqueeze(-1),
    ).squeeze(-1)

    raw_scalars = torch.stack(
        [dot, cosine, log_pop, i_norm, u_norm, u_cnt, genre_match],
        dim=-1,
    )
    scaled_scalars = scaler.transform(raw_scalars)
    return torch.cat([u_e, i_e, prod, scaled_scalars], dim=-1).reshape(
        bsz * width, 3 * embed_dim + NUM_SCALAR_FEATURES
    )


@torch.no_grad()
def fit_scalar_scaler_from_pool(
    train_user_idx: np.ndarray,
    pool: TrainingPool,
    tables: FeatureTables,
    *,
    chunk_users: int = 2048,
) -> FeatureScaler:
    """Fit exact float64 mean and std strictly on valid ranker-train pool pairs."""
    device = tables.user_emb.device
    num_train = len(train_user_idx)
    width = pool.pool_width

    sum_f64 = torch.zeros(NUM_SCALAR_FEATURES, dtype=torch.float64, device=device)
    sum_sq_f64 = torch.zeros(NUM_SCALAR_FEATURES, dtype=torch.float64, device=device)
    total_pairs = 0

    for start in range(0, num_train, chunk_users):
        end = min(start + chunk_users, num_train)
        bsz = end - start
        u_batch = torch.from_numpy(train_user_idx[start:end]).to(device=device, dtype=torch.long)
        i_batch = torch.from_numpy(pool.items[start:end]).to(device=device, dtype=torch.long)
        v_batch = torch.from_numpy(pool.valid_mask[start:end]).to(device=device)

        u_flat = u_batch.unsqueeze(1).expand(bsz, width)[v_batch]
        i_flat = i_batch[v_batch]
        feats = compute_pair_scalar_features(u_flat, i_flat, tables).to(torch.float64)
        sum_f64 += feats.sum(dim=0)
        sum_sq_f64 += (feats * feats).sum(dim=0)
        total_pairs += int(feats.shape[0])

    if total_pairs != pool.num_valid_pairs:
        raise AssertionError(
            f"Scaler pair count ({total_pairs}) != pool valid pair count ({pool.num_valid_pairs})"
        )
    mean_f64 = sum_f64 / total_pairs
    var_f64 = (sum_sq_f64 / total_pairs) - mean_f64 * mean_f64
    std_f64 = torch.sqrt(var_f64.clamp_min(0.0)).clamp_min(STD_FLOOR)
    return FeatureScaler(mean=mean_f64.float(), std=std_f64.float())


@torch.no_grad()
def evaluate_holdout_cascade_top500(
    model: MLPRanker | None,
    holdout_user_idx: np.ndarray,
    val_top_tokens: np.ndarray,
    val_top_dots: np.ndarray,
    val_tokens: np.ndarray,
    tables: FeatureTables,
    scaler: FeatureScaler,
    *,
    batch_users: int = DEFAULT_EVAL_BATCH_USERS,
    k: int = 10,
) -> dict[str, float]:
    """Evaluate holdout users as a TRUE top-500 validation cascade (no appending; missed targets score 0)."""
    device = tables.user_emb.device
    if model is not None:
        model.eval()
    num_holdout = len(holdout_user_idx)
    num_cands = int(val_top_tokens.shape[1])

    ranks_f64 = torch.arange(1, k + 1, device=device, dtype=torch.float64)
    discounts = 1.0 / torch.log2(ranks_f64 + 1.0)
    reciprocals = 1.0 / ranks_f64

    total_hr = 0.0
    total_ndcg = 0.0
    total_mrr = 0.0

    for start in range(0, num_holdout, batch_users):
        end = min(start + batch_users, num_holdout)
        bsz = end - start
        u_np = holdout_user_idx[start:end]
        u_batch = torch.from_numpy(u_np).to(device=device, dtype=torch.long)
        c_toks = torch.from_numpy(val_top_tokens[u_np]).to(device=device, dtype=torch.long)
        c_dots = torch.from_numpy(val_top_dots[u_np]).to(device=device, dtype=torch.float32)
        targets = torch.from_numpy(val_tokens[u_np].astype(np.int64)).to(device=device)

        if model is None:
            scores = c_dots
        else:
            mlp_in = compute_batched_mlp_inputs(u_batch, c_toks, tables, scaler, dot=c_dots)
            scores = model(mlp_in).view(bsz, num_cands)

        if not torch.isfinite(scores).all():
            raise AssertionError(
                f"Non-finite holdout cascade scores in batch [{start}:{end}]"
            )

        top_pos = torch.topk(scores, k=k, dim=1, largest=True, sorted=True).indices
        top_toks = c_toks.gather(1, top_pos)
        hits = top_toks == targets.unsqueeze(1)
        hits_f64 = hits.to(torch.float64)
        total_hr += hits.any(dim=1).to(torch.float64).sum().item()
        total_ndcg += (hits_f64 * discounts).sum().item()
        total_mrr += (hits_f64 * reciprocals).sum().item()

    return {
        f"hr@{k}": total_hr / num_holdout,
        f"ndcg@{k}": total_ndcg / num_holdout,
        f"mrr@{k}": total_mrr / num_holdout,
    }


@torch.no_grad()
def diagnose_holdout_top500_mlp_profile(
    mlp_model: MLPRanker,
    holdout_user_idx: np.ndarray,
    val_top_tokens: np.ndarray,
    val_top_dots: np.ndarray,
    val_tokens: np.ndarray,
    tables: FeatureTables,
    scaler: FeatureScaler,
    *,
    batch_users: int = DEFAULT_EVAL_BATCH_USERS,
    k: int = 10,
) -> dict[str, Any]:
    """Compute Part 9's Stage 1 rank-bucket logit diagnostic on the 10,000 holdout users."""
    device = tables.user_emb.device
    mlp_model.eval()
    num_holdout = len(holdout_user_idx)
    num_cands = int(val_top_tokens.shape[1])

    bucket_sums = {
        "dot": np.zeros(len(RANK_BUCKETS), dtype=np.float64),
        "fixed_mlp": np.zeros(len(RANK_BUCKETS), dtype=np.float64),
    }
    bucket_counts = np.zeros(len(RANK_BUCKETS), dtype=np.int64)
    metric_sums = {
        "dot": np.zeros(3, dtype=np.float64),
        "fixed_mlp": np.zeros(3, dtype=np.float64),
    }
    ranks_f64 = torch.arange(1, k + 1, device=device, dtype=torch.float64)
    discounts = 1.0 / torch.log2(ranks_f64 + 1.0)
    reciprocals = 1.0 / ranks_f64

    for start in range(0, num_holdout, batch_users):
        end = min(start + batch_users, num_holdout)
        bsz = end - start
        u_np = holdout_user_idx[start:end]
        u_batch = torch.from_numpy(u_np).to(device=device, dtype=torch.long)
        c_toks = torch.from_numpy(val_top_tokens[u_np]).to(device=device, dtype=torch.long)
        c_dots = torch.from_numpy(val_top_dots[u_np]).to(device=device, dtype=torch.float32)
        targets = torch.from_numpy(val_tokens[u_np].astype(np.int64)).to(device=device)

        mlp_in = compute_batched_mlp_inputs(u_batch, c_toks, tables, scaler, dot=c_dots)
        mlp_logits = mlp_model(mlp_in).view(bsz, num_cands)

        for name, score_mat in (("dot", c_dots), ("fixed_mlp", mlp_logits)):
            top_pos = torch.topk(score_mat, k=k, dim=1, largest=True, sorted=True).indices
            top_toks = c_toks.gather(1, top_pos)
            hits = top_toks == targets.unsqueeze(1)
            hits_f64 = hits.to(torch.float64)
            metric_sums[name][0] += hits.any(dim=1).to(torch.float64).sum().item()
            metric_sums[name][1] += (hits_f64 * discounts).sum().item()
            metric_sums[name][2] += (hits_f64 * reciprocals).sum().item()

            for bi, (lo, hi) in enumerate(RANK_BUCKETS):
                bucket_sums[name][bi] += score_mat[:, lo:hi].to(torch.float64).sum().item()

        for bi, (lo, hi) in enumerate(RANK_BUCKETS):
            bucket_counts[bi] += bsz * (hi - lo)

    profile: list[dict[str, Any]] = []
    mlp_means: list[float] = []
    for bi, (lo, hi) in enumerate(RANK_BUCKETS):
        cnt = float(bucket_counts[bi])
        mean_dot = float(bucket_sums["dot"][bi] / cnt)
        mean_mlp = float(bucket_sums["fixed_mlp"][bi] / cnt)
        mlp_means.append(mean_mlp)
        profile.append(
            {
                "rank_range": f"{lo + 1}-{hi}",
                "mean_dot": mean_dot,
                "mean_fixed_mlp_logit": mean_mlp,
            }
        )

    is_monotone_decreasing = all(
        mlp_means[i] > mlp_means[i + 1] for i in range(len(mlp_means) - 1)
    )
    # Index 4 is "181-199", index 5 is "200-210".
    delta_across_199 = mlp_means[5] - mlp_means[4]

    holdout_val_top500_metrics = {
        name: {
            f"hr@{k}": float(vals[0] / num_holdout),
            f"ndcg@{k}": float(vals[1] / num_holdout),
            f"mrr@{k}": float(vals[2] / num_holdout),
        }
        for name, vals in metric_sums.items()
    }
    return {
        "holdout_val_top500_metrics": holdout_val_top500_metrics,
        "mean_logit_by_retrieval_rank": profile,
        "is_strictly_monotone_decreasing": is_monotone_decreasing,
        "delta_200_210_minus_181_199": float(delta_across_199),
    }


def train_fixed_mlp_ranker(
    train_user_idx: np.ndarray,
    holdout_user_idx: np.ndarray,
    pool: TrainingPool,
    val_top_tokens: np.ndarray,
    val_top_dots: np.ndarray,
    val_tokens: np.ndarray,
    tables: FeatureTables,
    scaler: FeatureScaler,
    *,
    lr: float = DEFAULT_LR,
    user_batch_size: int = DEFAULT_USER_BATCH_SIZE,
    max_epochs: int = DEFAULT_MAX_EPOCHS,
    patience: int = DEFAULT_PATIENCE,
    seed: int = DEFAULT_SEED,
    eval_batch_users: int = DEFAULT_EVAL_BATCH_USERS,
) -> tuple[MLPRanker, dict[str, Any]]:
    """Train Part 9.1 fixed MLP with listwise softmax CE over the full top-500 (+ appended) pool."""
    set_seed(seed)
    device = tables.user_emb.device
    embed_dim = tables.user_emb.shape[1]
    num_train_users = len(train_user_idx)
    width = pool.pool_width
    neg_inf = float("-inf")

    train_u_gpu = torch.from_numpy(train_user_idx.astype(np.int32)).to(device)
    pool_items_gpu = torch.from_numpy(pool.items).to(device)
    pool_valid_gpu = torch.from_numpy(pool.valid_mask).to(device)
    pool_pos_gpu = torch.from_numpy(pool.pos_col).to(device)

    model = MLPRanker(
        embed_dim=embed_dim,
        num_scalar_features=NUM_SCALAR_FEATURES,
        hidden_1=MLP_HIDDEN_1,
        hidden_2=MLP_HIDDEN_2,
        dropout=MLP_DROPOUT,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_metrics: dict[str, float] | None = None
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    epochs_no_improve = 0
    epoch_logs: list[dict[str, Any]] = []
    t_train0 = time.perf_counter()

    for epoch in range(1, max_epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        gen = torch.Generator(device=device)
        gen.manual_seed(seed + epoch)
        perm = torch.randperm(num_train_users, generator=gen, device=device)

        loss_sum = torch.zeros((), dtype=torch.float64, device=device)
        for start in range(0, num_train_users, user_batch_size):
            rows = perm[start : start + user_batch_size]
            bsz = int(rows.shape[0])
            u_b = train_u_gpu[rows].long()
            i_b = pool_items_gpu[rows].long()
            valid_b = pool_valid_gpu[rows]
            pos_b = pool_pos_gpu[rows]

            mlp_in = compute_batched_mlp_inputs(u_b, i_b, tables, scaler)
            logits = model(mlp_in).view(bsz, width)
            logits = logits.masked_fill(~valid_b, neg_inf)

            loss = F.cross_entropy(logits, pos_b)
            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"Non-finite listwise cross-entropy loss at epoch {epoch}, step_start={start}"
                )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            loss_sum += loss.detach().to(torch.float64) * bsz

        holdout_metrics = evaluate_holdout_cascade_top500(
            model,
            holdout_user_idx,
            val_top_tokens,
            val_top_dots,
            val_tokens,
            tables,
            scaler,
            batch_users=eval_batch_users,
            k=10,
        )
        sync_device(device)
        ep_s = time.perf_counter() - ep_t0
        avg_loss = float((loss_sum / num_train_users).item())

        improved = (
            best_metrics is None
            or holdout_metrics["ndcg@10"] > best_metrics["ndcg@10"]
        )
        if improved:
            best_metrics = holdout_metrics
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            epochs_no_improve = 0
            marker = " *best*"
        else:
            epochs_no_improve += 1
            marker = ""

        print(
            f"[FixedMLP] Epoch {epoch:2d}/{max_epochs} | listwise_ce={avg_loss:.6f} | "
            f"holdout cascade HR@10={holdout_metrics['hr@10']:.6f} "
            f"NDCG@10={holdout_metrics['ndcg@10']:.6f} "
            f"MRR@10={holdout_metrics['mrr@10']:.6f} | {ep_s:.2f}s{marker}",
            flush=True,
        )
        epoch_logs.append(
            {
                "epoch": epoch,
                "train_listwise_ce": avg_loss,
                "holdout_cascade": holdout_metrics,
                "seconds": ep_s,
            }
        )
        if epochs_no_improve >= patience:
            print(
                f"[FixedMLP] Early stopping at epoch {epoch} "
                f"(best epoch {best_epoch}, patience {patience}).",
                flush=True,
            )
            break

    assert best_state is not None and best_metrics is not None
    model.load_state_dict(best_state)
    model.eval()
    total_train_s = time.perf_counter() - t_train0

    del train_u_gpu, pool_items_gpu, pool_valid_gpu, pool_pos_gpu
    if device.type == "cuda":
        torch.cuda.empty_cache()

    summary = {
        "loss": "listwise_softmax_cross_entropy",
        "user_batch_size": user_batch_size,
        "lr": lr,
        "max_epochs": max_epochs,
        "patience": patience,
        "selection_metric": "holdout_val_top500_cascade_ndcg@10",
        "best_epoch": best_epoch,
        "stopped_epoch": epoch_logs[-1]["epoch"],
        "best_holdout_cascade_metrics": best_metrics,
        "train_seconds": total_train_s,
        "num_params": sum(p.numel() for p in model.parameters()),
        "epoch_logs": epoch_logs,
    }
    return model, summary


def verify_fixed_mlp_invariants(
    mlp_model: MLPRanker,
    train_user_idx: np.ndarray,
    holdout_user_idx: np.ndarray,
    pool: TrainingPool,
    val_top_tokens: np.ndarray,
    tables: FeatureTables,
    scaler: FeatureScaler,
    *,
    seed: int,
) -> None:
    """Smoke-test mathematical checks: feature parity, masked CE grad parity, permutation invariance."""
    device = tables.user_emb.device
    mlp_model.eval()

    # 1. Verify batched feature builder matches compute_pair_scalar_features exactly.
    sample_rows = np.arange(min(32, pool.num_users), dtype=np.int64)
    u_b = torch.from_numpy(train_user_idx[sample_rows]).to(device=device, dtype=torch.long)
    i_b = torch.from_numpy(pool.items[sample_rows]).to(device=device, dtype=torch.long)
    with torch.no_grad():
        batched_in = compute_batched_mlp_inputs(u_b, i_b, tables, scaler)
        u_flat = u_b.unsqueeze(1).expand_as(i_b).reshape(-1)
        i_flat = i_b.reshape(-1)
        u_e = tables.user_emb[u_flat]
        i_e = tables.item_emb[i_flat]
        prod = u_e * i_e
        raw_s = compute_pair_scalar_features(u_flat, i_flat, tables, u_emb=u_e, i_emb=i_e, prod=prod)
        flat_in = torch.cat([u_e, i_e, prod, scaler.transform(raw_s)], dim=-1)
        feat_diff = float((batched_in - flat_in).abs().max().item())
    if feat_diff > 1e-5:
        raise AssertionError(f"Batched MLP input diverged from flat helper: max_diff={feat_diff}")
    print(f"[Check]  Batched vs flat MLP feature parity verified (max_diff={feat_diff:.2e})", flush=True)

    # 2. Verify masked dense (B, 501) listwise CE matches exact variable-length per-user CE
    #    on both loss and gradients for a mixed batch of appended & non-appended users.
    appended_rows = np.flatnonzero(pool.valid_mask[:, -1])[:16]
    in_top_rows = np.flatnonzero(~pool.valid_mask[:, -1])[:16]
    mix_rows = np.concatenate([appended_rows, in_top_rows])
    u_m = torch.from_numpy(train_user_idx[mix_rows]).to(device=device, dtype=torch.long)
    i_m = torch.from_numpy(pool.items[mix_rows]).to(device=device, dtype=torch.long)
    v_m = torch.from_numpy(pool.valid_mask[mix_rows]).to(device=device)
    p_m = torch.from_numpy(pool.pos_col[mix_rows]).to(device=device, dtype=torch.long)
    width = pool.pool_width

    model_dense = copy.deepcopy(mlp_model).eval()
    model_loop = copy.deepcopy(mlp_model).eval()

    logits_dense = model_dense(compute_batched_mlp_inputs(u_m, i_m, tables, scaler)).view(
        len(mix_rows), width
    )
    loss_dense = F.cross_entropy(logits_dense.masked_fill(~v_m, float("-inf")), p_m)
    loss_dense.backward()

    loss_loop_terms: list[torch.Tensor] = []
    for r in range(len(mix_rows)):
        valid_len = width if bool(v_m[r, -1].item()) else (width - 1)
        logits_r = model_loop(
            compute_batched_mlp_inputs(u_m[r : r + 1], i_m[r : r + 1, :valid_len], tables, scaler)
        ).view(1, valid_len)
        loss_loop_terms.append(F.cross_entropy(logits_r, p_m[r : r + 1]))
    loss_loop = torch.stack(loss_loop_terms).mean()
    loss_loop.backward()

    loss_diff = abs(float(loss_dense.item()) - float(loss_loop.item()))
    max_grad_diff = 0.0
    for (name_a, pa), (_, pb) in zip(model_dense.named_parameters(), model_loop.named_parameters()):
        assert pa.grad is not None and pb.grad is not None
        if not torch.isfinite(pa.grad).all():
            raise AssertionError(f"Non-finite gradient in dense masked CE for {name_a}")
        max_grad_diff = max(max_grad_diff, float((pa.grad - pb.grad).abs().max().item()))
    if loss_diff > 1e-5 or max_grad_diff > 1e-5:
        raise AssertionError(
            f"Masked dense CE vs variable-length loop mismatch: "
            f"loss_diff={loss_diff:.2e}, max_grad_diff={max_grad_diff:.2e}"
        )
    print(
        f"[Check]  Masked listwise CE loss & grad parity verified "
        f"(loss_diff={loss_diff:.2e}, max_grad_diff={max_grad_diff:.2e})",
        flush=True,
    )

    # 3. Verify column-order / candidate permutation invariance on 500 holdout users.
    rng_perm = np.random.default_rng(seed + 999)
    sample_h = holdout_user_idx[:500]
    num_cands = int(val_top_tokens.shape[1])
    col_perm = rng_perm.permutation(num_cands)
    with torch.no_grad():
        u_h = torch.from_numpy(sample_h).to(device=device, dtype=torch.long)
        i_orig = torch.from_numpy(val_top_tokens[sample_h]).to(device=device, dtype=torch.long)
        i_perm = torch.from_numpy(val_top_tokens[sample_h][:, col_perm]).to(
            device=device, dtype=torch.long
        )
        s_orig = mlp_model(compute_batched_mlp_inputs(u_h, i_orig, tables, scaler)).view(
            len(sample_h), num_cands
        )
        s_perm = mlp_model(compute_batched_mlp_inputs(u_h, i_perm, tables, scaler)).view(
            len(sample_h), num_cands
        )
        max_perm_diff = float((s_orig[:, col_perm] - s_perm).abs().max().item())
    if max_perm_diff > 1e-5:
        raise AssertionError(f"Column-order invariance check failed: max_diff={max_perm_diff}")
    print(
        f"[Check]  Column-order invariance verified on 500 holdout users "
        f"(max_diff={max_perm_diff:.2e})",
        flush=True,
    )


def run_fixed_mlp_mode(
    args: argparse.Namespace,
    artifact: EmbeddingArtifact,
    seq_data: SequenceData,
    tables: FeatureTables,
    device: torch.device,
    t_all0: float,
) -> None:
    """Execute Part 9.1: retrain ONLY the MLP on full top-500 pool with listwise softmax CE."""
    # Task 1: Stage 1 validation retrieval (identical to Part 9) + full top-500 training pool.
    t1 = time.perf_counter()
    val_top_tokens, val_top_dots = retrieve_top_k_candidates(
        tables,
        seq_data.train_offsets,
        seq_data.train_tokens,
        extra_mask_tokens=None,
        k=NUM_CANDIDATES,
        chunk_size=args.retrieval_chunk_size,
    )
    val_recall_500 = compute_recall_at_k(val_top_tokens, seq_data.val_tokens)
    val_ret_s = time.perf_counter() - t1
    print(
        f"[Task 1] Validation retrieval top-{NUM_CANDIDATES} done in {val_ret_s:.2f}s | "
        f"Val Recall@{NUM_CANDIDATES} = {val_recall_500:.6f}",
        flush=True,
    )

    dummy_scaler = FeatureScaler(
        mean=torch.zeros(NUM_SCALAR_FEATURES, device=device),
        std=torch.ones(NUM_SCALAR_FEATURES, device=device),
    )
    val_dot_metrics = evaluate_cascade_on_split(
        None,
        val_top_tokens,
        val_top_dots,
        seq_data,
        tables,
        dummy_scaler,
        split="val",
        is_mlp=False,
        batch_users=args.eval_batch_users,
        k=10,
    )
    ckpt_val_ndcg = float(
        artifact.manifest["checkpoint"]["metadata"]["best_val_metrics"]["ndcg@10"]
    )
    if abs(val_dot_metrics["ndcg@10"] - ckpt_val_ndcg) > 1e-5:
        raise AssertionError(
            f"Stage 1 val NDCG@10 ({val_dot_metrics['ndcg@10']:.6f}) diverged from "
            f"manifest ({ckpt_val_ndcg:.6f})"
        )
    print(
        f"[Check]  Stage 1 val full-catalog metrics match manifest: "
        f"HR@10={val_dot_metrics['hr@10']:.6f}, NDCG@10={val_dot_metrics['ndcg@10']:.6f}, "
        f"MRR@10={val_dot_metrics['mrr@10']:.6f}",
        flush=True,
    )

    t_pool = time.perf_counter()
    train_user_idx, holdout_user_idx = split_users(
        artifact.user_ids, num_holdout=NUM_HOLDOUT_USERS, seed=args.seed
    )
    pool = build_full_top_k_training_pool(
        train_user_idx,
        val_top_tokens,
        seq_data.val_tokens,
        seq_data,
        device=device,
    )
    holdout_missed_count = int(
        (~(val_top_tokens[holdout_user_idx] == seq_data.val_tokens[holdout_user_idx, None]).any(axis=1)).sum()
    )
    scaler = fit_scalar_scaler_from_pool(train_user_idx, pool, tables)
    pool_prep_s = time.perf_counter() - t_pool
    appended_count = pool.appended_count
    num_valid_pairs = pool.num_valid_pairs
    appended_frac = appended_count / float(pool.num_users)
    print(
        f"[Task 1] Built full top-{NUM_CANDIDATES} training pool for {pool.num_users:,} train users "
        f"in {pool_prep_s:.2f}s | appended positives = {appended_count:,} / {pool.num_users:,} "
        f"({appended_frac * 100:.2f}%) | valid train pairs = {num_valid_pairs:,}",
        flush=True,
    )
    print(
        f"[Task 1] Holdout ({len(holdout_user_idx):,} users): {holdout_missed_count:,} "
        f"({holdout_missed_count / len(holdout_user_idx) * 100:.2f}%) outside top-{NUM_CANDIDATES} "
        f"(NEVER appended; recall ceiling stays honest).",
        flush=True,
    )
    print("[Task 1] Ranker-train pool scalar feature stats (mean / std):", flush=True)
    for fname, stat in scaler.to_dict().items():
        print(f"  {fname:22s}: mean={stat['mean']:10.5f}, std={stat['std']:10.5f}", flush=True)

    holdout_dot_cascade = evaluate_holdout_cascade_top500(
        None,
        holdout_user_idx,
        val_top_tokens,
        val_top_dots,
        seq_data.val_tokens,
        tables,
        scaler,
        batch_users=args.eval_batch_users,
        k=10,
    )
    print(
        f"[Task 2] Holdout TRUE top-{NUM_CANDIDATES} cascade baseline (Stage 1 raw dot): "
        f"HR@10={holdout_dot_cascade['hr@10']:.6f}, "
        f"NDCG@10={holdout_dot_cascade['ndcg@10']:.6f}, "
        f"MRR@10={holdout_dot_cascade['mrr@10']:.6f}",
        flush=True,
    )

    # Task 2: Train fixed MLP with listwise softmax cross entropy & true holdout cascade early stopping.
    max_epochs = 1 if args.smoke_test else args.max_epochs
    mlp_model, mlp_summary = train_fixed_mlp_ranker(
        train_user_idx,
        holdout_user_idx,
        pool,
        val_top_tokens,
        val_top_dots,
        seq_data.val_tokens,
        tables,
        scaler,
        lr=args.lr,
        user_batch_size=args.user_batch_size,
        max_epochs=max_epochs,
        patience=args.patience,
        seed=args.seed,
        eval_batch_users=args.eval_batch_users,
    )

    # Task 3: Reproduce Part 9's Stage 1 rank-bucket logit diagnostic on the 10,000 holdout users.
    holdout_diag = diagnose_holdout_top500_mlp_profile(
        mlp_model,
        holdout_user_idx,
        val_top_tokens,
        val_top_dots,
        seq_data.val_tokens,
        tables,
        scaler,
        batch_users=args.eval_batch_users,
        k=10,
    )
    print("\n=== Task 3: Holdout Top-500 Rank-Bucket Diagnostic (10,000 holdout users) ===", flush=True)
    for name, m in holdout_diag["holdout_val_top500_metrics"].items():
        print(
            f"  {name:10s}: HR@10={m['hr@10']:.6f}, NDCG@10={m['ndcg@10']:.6f}, "
            f"MRR@10={m['mrr@10']:.6f}",
            flush=True,
        )
    print(
        f"  Strictly monotone decreasing: {holdout_diag['is_strictly_monotone_decreasing']} | "
        f"Delta (200-210 minus 181-199): {holdout_diag['delta_200_210_minus_181_199']:+.4f}",
        flush=True,
    )
    for row in holdout_diag["mean_logit_by_retrieval_rank"]:
        print(
            f"  ranks {row['rank_range']:7s}: dot={row['mean_dot']:+7.3f} | "
            f"fixed_mlp={row['mean_fixed_mlp_logit']:+7.3f}",
            flush=True,
        )

    diag_mlp_ndcg = holdout_diag["holdout_val_top500_metrics"]["fixed_mlp"]["ndcg@10"]
    best_mlp_ndcg = mlp_summary["best_holdout_cascade_metrics"]["ndcg@10"]
    if abs(diag_mlp_ndcg - best_mlp_ndcg) > 1e-12:
        raise AssertionError(
            f"Diagnostic holdout NDCG@10 ({diag_mlp_ndcg:.12f}) != "
            f"best checkpoint holdout NDCG@10 ({best_mlp_ndcg:.12f})"
        )

    if args.smoke_test:
        verify_fixed_mlp_invariants(
            mlp_model,
            train_user_idx,
            holdout_user_idx,
            pool,
            val_top_tokens,
            tables,
            scaler,
            seed=args.seed,
        )
        print(
            f"\n[Smoke Test --fixed-mlp] Completed in {time.perf_counter() - t_all0:.2f}s "
            "(test set untouched).",
            flush=True,
        )
        return

    del val_top_tokens, val_top_dots, pool

    # Task 4: Final Protocol A Test Evaluation (all 162,541 users, fixed MLP evaluated ONCE).
    t4 = time.perf_counter()
    test_top_tokens, test_top_dots = retrieve_top_k_candidates(
        tables,
        seq_data.train_offsets,
        seq_data.train_tokens,
        extra_mask_tokens=seq_data.val_tokens,
        k=NUM_CANDIDATES,
        chunk_size=args.retrieval_chunk_size,
    )
    test_recall_500 = compute_recall_at_k(test_top_tokens, seq_data.test_tokens)
    test_ret_s = time.perf_counter() - t4
    print(
        f"\n[Task 4] Test retrieval top-{NUM_CANDIDATES} done in {test_ret_s:.2f}s | "
        f"Test Recall@{NUM_CANDIDATES} = {test_recall_500:.6f}",
        flush=True,
    )

    test_stage1_dot = evaluate_cascade_on_split(
        None,
        test_top_tokens,
        test_top_dots,
        seq_data,
        tables,
        scaler,
        split="test",
        is_mlp=False,
        batch_users=args.eval_batch_users,
        k=10,
    )
    if abs(test_stage1_dot["ndcg@10"] - PART9_STAGE1_TEST_NDCG) > 1e-6:
        raise AssertionError(
            f"Stage 1 test NDCG@10 ({test_stage1_dot['ndcg@10']:.6f}) diverged from "
            f"Part 9 ({PART9_STAGE1_TEST_NDCG:.6f})"
        )

    test_cascade_fixed_mlp = evaluate_cascade_on_split(
        mlp_model,
        test_top_tokens,
        test_top_dots,
        seq_data,
        tables,
        scaler,
        split="test",
        is_mlp=True,
        batch_users=args.eval_batch_users,
        k=10,
    )
    test_eval_s = time.perf_counter() - t4

    print("\n=== Task 4: Protocol A Test Results (all 162,541 users) ===", flush=True)
    print(f"Retriever Recall@500 (Val):  {val_recall_500:.6f}", flush=True)
    print(f"Retriever Recall@500 (Test): {test_recall_500:.6f}", flush=True)
    print(
        f"Best holdout cascade NDCG@10 (epoch {mlp_summary['best_epoch']}): "
        f"{mlp_summary['best_holdout_cascade_metrics']['ndcg@10']:.6f}",
        flush=True,
    )
    print(
        f"Transformer end-to-end (restated): HR@10={TRANSFORMER_E2E_TEST_METRICS['hr@10']:.6f}, "
        f"NDCG@10={TRANSFORMER_E2E_TEST_METRICS['ndcg@10']:.6f}, "
        f"MRR@10={TRANSFORMER_E2E_TEST_METRICS['mrr@10']:.6f}",
        flush=True,
    )
    print(
        f"Stage 1 dot product only:          HR@10={test_stage1_dot['hr@10']:.6f}, "
        f"NDCG@10={test_stage1_dot['ndcg@10']:.6f}, "
        f"MRR@10={test_stage1_dot['mrr@10']:.6f}",
        flush=True,
    )
    print(
        f"Cascade + linear (Part 9):         HR@10={PART9_LINEAR_TEST_METRICS['hr@10']:.6f}, "
        f"NDCG@10={PART9_LINEAR_TEST_METRICS['ndcg@10']:.6f}, "
        f"MRR@10={PART9_LINEAR_TEST_METRICS['mrr@10']:.6f}",
        flush=True,
    )
    print(
        f"Cascade + broken MLP (Part 9):     HR@10={PART9_BROKEN_MLP_TEST_METRICS['hr@10']:.6f}, "
        f"NDCG@10={PART9_BROKEN_MLP_TEST_METRICS['ndcg@10']:.6f}, "
        f"MRR@10={PART9_BROKEN_MLP_TEST_METRICS['mrr@10']:.6f}",
        flush=True,
    )
    print(
        f"Cascade + fixed MLP (Part 9.1):    HR@10={test_cascade_fixed_mlp['hr@10']:.6f}, "
        f"NDCG@10={test_cascade_fixed_mlp['ndcg@10']:.6f}, "
        f"MRR@10={test_cascade_fixed_mlp['mrr@10']:.6f}",
        flush=True,
    )
    print(
        f"Latency: unchanged (identical architecture & top-{NUM_CANDIDATES} pool); "
        f"Part 9 latency stands (p50={PART9_CASCADE_LATENCY_MS['p50_ms']:.3f} ms, "
        f"p99={PART9_CASCADE_LATENCY_MS['p99_ms']:.3f} ms).",
        flush=True,
    )

    del test_top_tokens, test_top_dots

    # Save gitignored checkpoint & summary JSON to distinct Part 9.1 filenames.
    args.output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = args.output_dir / f"mlp_ranker_fixed_seed{args.seed}.pt"
    torch.save(
        {
            "mode": "part_9_1_fixed_mlp",
            "state_dict": mlp_model.state_dict(),
            "scaler": scaler.to_dict(),
            "feature_names": list(SCALAR_FEATURE_NAMES),
            "artifact_version": artifact.version,
            "arch": {
                "embed_dim": artifact.embed_dim,
                "num_scalar_features": NUM_SCALAR_FEATURES,
                "hidden_1": MLP_HIDDEN_1,
                "hidden_2": MLP_HIDDEN_2,
                "dropout": MLP_DROPOUT,
            },
        },
        ckpt_path,
    )

    total_runtime_s = time.perf_counter() - t_all0
    report = {
        "mode": "part_9_1_fixed_mlp",
        "timestamp": datetime.datetime.now().astimezone().isoformat(),
        "artifact_version": artifact.version,
        "seed": args.seed,
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
        "torch_version": torch.__version__,
        "counts": {
            "num_users": artifact.num_users,
            "num_items": artifact.num_items,
            "ranker_train_users": int(len(train_user_idx)),
            "ranker_holdout_users": int(len(holdout_user_idx)),
            "candidates_per_user": NUM_CANDIDATES,
            "appended_positive_train_users": appended_count,
            "appended_positive_train_fraction": appended_frac,
            "valid_ranker_train_pairs": num_valid_pairs,
            "holdout_missed_top500_users": holdout_missed_count,
            "holdout_missed_top500_fraction": holdout_missed_count / float(len(holdout_user_idx)),
        },
        "retrieval": {
            "val_recall_at_500": val_recall_500,
            "test_recall_at_500": test_recall_500,
            "val_stage1_dot_full_catalog": val_dot_metrics,
            "val_retrieval_seconds": val_ret_s,
            "test_retrieval_seconds": test_ret_s,
        },
        "scaler": scaler.to_dict(),
        "holdout_dot_cascade_baseline": holdout_dot_cascade,
        "holdout_val_top500_diagnostic": holdout_diag,
        "fixed_mlp_ranker": mlp_summary,
        "test_results": {
            "transformer_e2e_restated": TRANSFORMER_E2E_TEST_METRICS,
            "stage1_dot_only": test_stage1_dot,
            "cascade_linear_part9": PART9_LINEAR_TEST_METRICS,
            "cascade_broken_mlp_part9": PART9_BROKEN_MLP_TEST_METRICS,
            "cascade_fixed_mlp": test_cascade_fixed_mlp,
            "test_eval_seconds": test_eval_s,
        },
        "latency_note": (
            "Unchanged from Part 9 (identical architecture and top-500 pool size): "
            f"p50={PART9_CASCADE_LATENCY_MS['p50_ms']:.3f} ms, "
            f"p99={PART9_CASCADE_LATENCY_MS['p99_ms']:.3f} ms."
        ),
        "total_runtime_seconds": total_runtime_s,
    }
    report_path = args.output_dir / f"summary_fixed_mlp_seed{args.seed}.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"\nSaved fixed MLP checkpoint ({ckpt_path.name}) and summary JSON ({report_path.name}) "
        f"to {args.output_dir} (total runtime: {total_runtime_s:.2f}s).",
        flush=True,
    )


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    t_all0 = time.perf_counter()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"=== Pattern A Downstream Ranker (seed={args.seed}, device={device}, "
        f"fixed_mlp={args.fixed_mlp}, smoke_test={args.smoke_test}) ===",
        flush=True,
    )

    # 1. Load & validate Part 8 embedding artifact (no checkpoint loaded here).
    t0 = time.perf_counter()
    artifact = load_and_validate_artifact(args.artifact_dir, args.expected_version)
    seq_data, items_df = load_aligned_data(args.data_dir, artifact)
    tables = build_feature_tables(
        artifact,
        seq_data,
        items_df,
        args.genre_map_path,
        device,
        seed=args.seed,
    )
    print(
        f"Loaded & verified artifact {artifact.version!r}: "
        f"{artifact.num_users:,} users, {artifact.num_items:,} items, dim={artifact.embed_dim} "
        f"({time.perf_counter() - t0:.2f}s)",
        flush=True,
    )

    if args.fixed_mlp:
        run_fixed_mlp_mode(args, artifact, seq_data, tables, device, t_all0)
        return

    if args.latency_only:
        mlp_ckpt_path = args.output_dir / f"mlp_ranker_seed{args.seed}.pt"
        if not mlp_ckpt_path.is_file():
            raise FileNotFoundError(
                f"Saved MLP ranker checkpoint not found for --latency-only: {mlp_ckpt_path}"
            )
        saved = torch.load(mlp_ckpt_path, map_location=device, weights_only=False)
        if saved.get("artifact_version") != artifact.version:
            raise AssertionError(
                f"MLP checkpoint artifact_version {saved.get('artifact_version')!r} != {artifact.version!r}"
            )
        mlp_model = MLPRanker(**saved["arch"]).to(device)
        mlp_model.load_state_dict(saved["state_dict"])
        mlp_model.eval()
        scaler = FeatureScaler(
            mean=torch.tensor(
                [saved["scaler"][k]["mean"] for k in SCALAR_FEATURE_NAMES],
                dtype=torch.float32,
                device=device,
            ),
            std=torch.tensor(
                [saved["scaler"][k]["std"] for k in SCALAR_FEATURE_NAMES],
                dtype=torch.float32,
                device=device,
            ),
        )
        t5 = time.perf_counter()
        latency_summary = benchmark_latency(
            mlp_model,
            seq_data,
            tables,
            scaler,
            args.checkpoint_path,
            warmup_users=args.latency_warmup,
            timed_users=args.latency_users,
            seed=args.seed,
        )
        print(
            f"\n=== Task 5: Latency Benchmark (batch_size=1, {args.latency_users} users, "
            f"{time.perf_counter() - t5:.2f}s) ===",
            flush=True,
        )
        for key in (
            "transformer_e2e_padded_500_score_only",
            "transformer_e2e_padded_500_with_mask_topk",
            "transformer_e2e_unpadded_score_only",
            "transformer_e2e_unpadded_with_mask_topk",
            "cascade_total",
            "cascade_stage1_retrieval",
            "cascade_stage2_mlp_ranker",
        ):
            st = latency_summary[key]
            print(
                f"  {key:44s}: p50={st['p50_ms']:.3f} ms, p99={st['p99_ms']:.3f} ms, "
                f"mean={st['mean_ms']:.3f} ms",
                flush=True,
            )
        report_path = args.output_dir / f"summary_seed{args.seed}.json"
        if report_path.is_file():
            report = json.loads(report_path.read_text(encoding="utf-8"))
            report["latency"] = latency_summary
            report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            print(f"Updated latency block in {report_path} (test set untouched).", flush=True)
        return

    # 2. Task 1 (validation split): chunked full-catalog dot-product retrieval, masking train history.
    t1 = time.perf_counter()
    val_top_tokens, val_top_dots = retrieve_top_k_candidates(
        tables,
        seq_data.train_offsets,
        seq_data.train_tokens,
        extra_mask_tokens=None,
        k=NUM_CANDIDATES,
        chunk_size=args.retrieval_chunk_size,
    )
    val_recall_500 = compute_recall_at_k(val_top_tokens, seq_data.val_tokens)
    val_ret_s = time.perf_counter() - t1
    print(
        f"[Task 1] Validation retrieval top-{NUM_CANDIDATES} done in {val_ret_s:.2f}s | "
        f"Val Recall@{NUM_CANDIDATES} = {val_recall_500:.6f}",
        flush=True,
    )

    # Cross-check validation top-10 against manifest's recorded checkpoint validation metrics.
    dummy_scaler = FeatureScaler(
        mean=torch.zeros(NUM_SCALAR_FEATURES, device=device),
        std=torch.ones(NUM_SCALAR_FEATURES, device=device),
    )
    val_dot_metrics = evaluate_cascade_on_split(
        None,
        val_top_tokens,
        val_top_dots,
        seq_data,
        tables,
        dummy_scaler,
        split="val",
        is_mlp=False,
        batch_users=args.eval_batch_users,
        k=10,
    )
    ckpt_val_ndcg = float(
        artifact.manifest["checkpoint"]["metadata"]["best_val_metrics"]["ndcg@10"]
    )
    if abs(val_dot_metrics["ndcg@10"] - ckpt_val_ndcg) > 1e-5:
        raise AssertionError(
            f"Stage 1 val NDCG@10 ({val_dot_metrics['ndcg@10']:.6f}) diverged from "
            f"manifest ({ckpt_val_ndcg:.6f})"
        )
    print(
        f"[Check]  Stage 1 val full-catalog metrics match manifest: "
        f"HR@10={val_dot_metrics['hr@10']:.6f}, NDCG@10={val_dot_metrics['ndcg@10']:.6f}, "
        f"MRR@10={val_dot_metrics['mrr@10']:.6f}",
        flush=True,
    )

    # 3. Task 2: deterministic user split (152,541 train / 10,000 holdout) & 257-item scored sets.
    t2 = time.perf_counter()
    train_user_idx, holdout_user_idx = split_users(
        artifact.user_ids, num_holdout=NUM_HOLDOUT_USERS, seed=args.seed
    )
    scored_items = build_scored_sets(
        val_top_tokens,
        seq_data.val_tokens,
        seq_data,
        num_hard=NUM_HARD_NEGATIVES,
        num_random=NUM_RANDOM_NEGATIVES,
        seed=args.seed,
        device=device,
    )
    scaler = fit_scalar_scaler(train_user_idx, scored_items, tables)
    data_prep_s = time.perf_counter() - t2
    print(
        f"[Task 2] Built scored sets {scored_items.shape} "
        f"(train_users={len(train_user_idx):,}, holdout_users={len(holdout_user_idx):,}) "
        f"and fit scaler in {data_prep_s:.2f}s",
        flush=True,
    )
    print("[Task 2] Ranker-train scalar feature stats (mean / std):", flush=True)
    for fname, stat in scaler.to_dict().items():
        print(f"  {fname:22s}: mean={stat['mean']:10.5f}, std={stat['std']:10.5f}", flush=True)

    # Holdout baseline (raw dot product on the 10,000 holdout users' 257-item sets).
    holdout_dot_metrics = evaluate_holdout_scored_set(
        None,
        holdout_user_idx,
        scored_items,
        tables,
        scaler,
        is_mlp=False,
        batch_users=args.eval_batch_users,
        k=10,
    )
    print(
        f"[Task 3] Holdout baseline (raw dot on 257-set): "
        f"HR@10={holdout_dot_metrics['hr@10']:.6f}, "
        f"NDCG@10={holdout_dot_metrics['ndcg@10']:.6f}, "
        f"MRR@10={holdout_dot_metrics['mrr@10']:.6f}",
        flush=True,
    )

    # 4. Task 3: train Linear and MLP rankers.
    max_epochs = 1 if args.smoke_test else args.max_epochs
    linear_model, linear_summary = train_linear_ranker(
        train_user_idx,
        holdout_user_idx,
        scored_items,
        tables,
        scaler,
        eval_batch_users=args.eval_batch_users,
    )
    print("[Task 3] Linear ranker learned standardized coefficients:", flush=True)
    for fname, coef in linear_summary["coefficients_standardized"].items():
        print(f"  {fname:22s}: {coef:+.6f}", flush=True)
    print(f"  {'intercept':22s}: {linear_summary['intercept']:+.6f}", flush=True)
    print(
        f"  grad_norm_at_best={linear_summary['grad_norm_at_best']:.3e}, "
        f"full_train_bce={linear_summary['full_train_bce_at_best']:.6f}",
        flush=True,
    )

    mlp_model, mlp_summary = train_mlp_ranker(
        train_user_idx,
        holdout_user_idx,
        scored_items,
        tables,
        scaler,
        lr=args.lr,
        batch_size=args.batch_size,
        max_epochs=max_epochs,
        patience=args.patience,
        seed=args.seed,
        eval_batch_users=args.eval_batch_users,
    )

    holdout_diag = diagnose_holdout_top500_profile(
        linear_model,
        mlp_model,
        holdout_user_idx,
        val_top_tokens,
        val_top_dots,
        seq_data.val_tokens,
        tables,
        scaler,
        batch_users=args.eval_batch_users,
        k=10,
    )
    print(
        f"[Diag]   Val Recall@199 (all users) = "
        f"{holdout_diag['val_recall_at_199_all_users']:.6f}",
        flush=True,
    )
    print("[Diag]   Holdout (10,000 users) VAL top-500 cascade metrics:", flush=True)
    for name, m in holdout_diag["holdout_val_top500_metrics"].items():
        print(
            f"  {name:8s}: HR@10={m['hr@10']:.6f}, NDCG@10={m['ndcg@10']:.6f}, "
            f"MRR@10={m['mrr@10']:.6f}",
            flush=True,
        )
    print("[Diag]   Mean logit by Stage-1 retrieval rank (10,000 holdout users, VAL top-500):", flush=True)
    for row in holdout_diag["mean_logit_by_retrieval_rank"]:
        print(
            f"  ranks {row['rank_range']:7s}: dot={row['mean_dot']:+7.3f} | "
            f"lin={row['mean_linear_logit']:+7.3f} | mlp={row['mean_mlp_logit']:+7.3f}",
            flush=True,
        )

    del val_top_tokens, val_top_dots

    if args.smoke_test:
        # Verify column-order invariance on holdout users (proves model never depends on slot position).
        rng_perm = np.random.default_rng(args.seed + 999)
        sample_h = holdout_user_idx[:500]
        orig_scores = []
        perm_scores = []
        mlp_model.eval()
        with torch.no_grad():
            u_b = torch.from_numpy(sample_h).to(device=device, dtype=torch.long)
            items_orig = scored_items[sample_h]
            col_perm = rng_perm.permutation(SCORED_SET_SIZE)
            items_perm = items_orig[:, col_perm]
            for arr, out in ((items_orig, orig_scores), (items_perm, perm_scores)):
                i_b = torch.from_numpy(arr).to(device=device, dtype=torch.long)
                u_f = u_b.unsqueeze(1).expand(len(sample_h), SCORED_SET_SIZE).reshape(-1)
                i_f = i_b.reshape(-1)
                u_e = tables.user_emb[u_f]
                i_e = tables.item_emb[i_f]
                prod = u_e * i_e
                raw_s = compute_pair_scalar_features(
                    u_f, i_f, tables, u_emb=u_e, i_emb=i_e, prod=prod
                )
                out.append(
                    mlp_model(torch.cat([u_e, i_e, prod, scaler.transform(raw_s)], dim=-1))
                    .view(len(sample_h), SCORED_SET_SIZE)
                    .cpu()
                    .numpy()
                )
        max_perm_diff = float(np.max(np.abs(orig_scores[0][:, col_perm] - perm_scores[0])))
        if max_perm_diff > 1e-5:
            raise AssertionError(f"Column-order invariance check failed: max diff={max_perm_diff}")
        print(
            f"[Check]  Column-order invariance verified on 500 holdout users "
            f"(max_diff={max_perm_diff:.2e})",
            flush=True,
        )
        print(
            f"\n[Smoke Test] Completed in {time.perf_counter() - t_all0:.2f}s "
            "(test set untouched).",
            flush=True,
        )
        return

    del scored_items

    # 5. Task 1 (test split) + Task 4: Final Test Evaluation (Protocol A, touched ONCE).
    t4 = time.perf_counter()
    test_top_tokens, test_top_dots = retrieve_top_k_candidates(
        tables,
        seq_data.train_offsets,
        seq_data.train_tokens,
        extra_mask_tokens=seq_data.val_tokens,
        k=NUM_CANDIDATES,
        chunk_size=args.retrieval_chunk_size,
    )
    test_recall_500 = compute_recall_at_k(test_top_tokens, seq_data.test_tokens)
    test_ret_s = time.perf_counter() - t4
    print(
        f"\n[Task 1/4] Test retrieval top-{NUM_CANDIDATES} done in {test_ret_s:.2f}s | "
        f"Test Recall@{NUM_CANDIDATES} = {test_recall_500:.6f}",
        flush=True,
    )

    test_stage1_dot = evaluate_cascade_on_split(
        None,
        test_top_tokens,
        test_top_dots,
        seq_data,
        tables,
        scaler,
        split="test",
        is_mlp=False,
        batch_users=args.eval_batch_users,
        k=10,
    )
    test_cascade_linear = evaluate_cascade_on_split(
        linear_model,
        test_top_tokens,
        test_top_dots,
        seq_data,
        tables,
        scaler,
        split="test",
        is_mlp=False,
        batch_users=args.eval_batch_users,
        k=10,
    )
    test_cascade_mlp = evaluate_cascade_on_split(
        mlp_model,
        test_top_tokens,
        test_top_dots,
        seq_data,
        tables,
        scaler,
        split="test",
        is_mlp=True,
        batch_users=args.eval_batch_users,
        k=10,
    )
    test_eval_s = time.perf_counter() - t4

    print("\n=== Task 4: Protocol A Test Results (all 162,541 users) ===", flush=True)
    print(f"Retriever Recall@500 (Val):  {val_recall_500:.6f}", flush=True)
    print(f"Retriever Recall@500 (Test): {test_recall_500:.6f}", flush=True)
    print(
        f"Transformer end-to-end (restated): HR@10={TRANSFORMER_E2E_TEST_METRICS['hr@10']:.6f}, "
        f"NDCG@10={TRANSFORMER_E2E_TEST_METRICS['ndcg@10']:.6f}, "
        f"MRR@10={TRANSFORMER_E2E_TEST_METRICS['mrr@10']:.6f}",
        flush=True,
    )
    print(
        f"Stage 1 dot product only:          HR@10={test_stage1_dot['hr@10']:.6f}, "
        f"NDCG@10={test_stage1_dot['ndcg@10']:.6f}, "
        f"MRR@10={test_stage1_dot['mrr@10']:.6f}",
        flush=True,
    )
    print(
        f"Cascade + linear ranker:           HR@10={test_cascade_linear['hr@10']:.6f}, "
        f"NDCG@10={test_cascade_linear['ndcg@10']:.6f}, "
        f"MRR@10={test_cascade_linear['mrr@10']:.6f}",
        flush=True,
    )
    print(
        f"Cascade + MLP ranker:              HR@10={test_cascade_mlp['hr@10']:.6f}, "
        f"NDCG@10={test_cascade_mlp['ndcg@10']:.6f}, "
        f"MRR@10={test_cascade_mlp['mrr@10']:.6f}",
        flush=True,
    )

    del test_top_tokens, test_top_dots

    # 6. Task 5: Batch-size-1 GPU Latency Benchmark.
    latency_summary: dict[str, Any] | None = None
    if not args.skip_latency:
        t5 = time.perf_counter()
        latency_summary = benchmark_latency(
            mlp_model,
            seq_data,
            tables,
            scaler,
            args.checkpoint_path,
            warmup_users=args.latency_warmup,
            timed_users=args.latency_users,
            seed=args.seed,
        )
        print(
            f"\n=== Task 5: Latency Benchmark (batch_size=1, {args.latency_users} users, "
            f"{time.perf_counter() - t5:.2f}s) ===",
            flush=True,
        )
        for key in (
            "transformer_e2e_padded_500_score_only",
            "transformer_e2e_padded_500_with_mask_topk",
            "transformer_e2e_unpadded_score_only",
            "transformer_e2e_unpadded_with_mask_topk",
            "cascade_total",
            "cascade_stage1_retrieval",
            "cascade_stage2_mlp_ranker",
        ):
            st = latency_summary[key]
            print(
                f"  {key:44s}: p50={st['p50_ms']:.3f} ms, p99={st['p99_ms']:.3f} ms, "
                f"mean={st['mean_ms']:.3f} ms",
                flush=True,
            )

    # 7. Save gitignored checkpoints and full JSON report under artifacts/pattern_a/.
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": linear_model.state_dict(),
            "scaler": scaler.to_dict(),
            "feature_names": list(SCALAR_FEATURE_NAMES),
            "artifact_version": artifact.version,
        },
        args.output_dir / "linear_ranker_seed42.pt",
    )
    torch.save(
        {
            "state_dict": mlp_model.state_dict(),
            "scaler": scaler.to_dict(),
            "feature_names": list(SCALAR_FEATURE_NAMES),
            "artifact_version": artifact.version,
            "arch": {
                "embed_dim": artifact.embed_dim,
                "num_scalar_features": NUM_SCALAR_FEATURES,
                "hidden_1": MLP_HIDDEN_1,
                "hidden_2": MLP_HIDDEN_2,
                "dropout": MLP_DROPOUT,
            },
        },
        args.output_dir / "mlp_ranker_seed42.pt",
    )

    total_runtime_s = time.perf_counter() - t_all0
    report = {
        "timestamp": datetime.datetime.now().astimezone().isoformat(),
        "artifact_version": artifact.version,
        "seed": args.seed,
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
        "torch_version": torch.__version__,
        "counts": {
            "num_users": artifact.num_users,
            "num_items": artifact.num_items,
            "ranker_train_users": int(len(train_user_idx)),
            "ranker_holdout_users": int(len(holdout_user_idx)),
            "pairs_per_user": SCORED_SET_SIZE,
            "ranker_train_pairs": int(len(train_user_idx) * SCORED_SET_SIZE),
            "ranker_holdout_pairs": int(len(holdout_user_idx) * SCORED_SET_SIZE),
            "candidates_per_user": NUM_CANDIDATES,
        },
        "retrieval": {
            "val_recall_at_500": val_recall_500,
            "test_recall_at_500": test_recall_500,
            "val_stage1_dot_full_catalog": val_dot_metrics,
            "val_retrieval_seconds": val_ret_s,
            "test_retrieval_seconds": test_ret_s,
        },
        "scaler": scaler.to_dict(),
        "holdout_dot_baseline": holdout_dot_metrics,
        "holdout_val_top500_diagnostic": holdout_diag,
        "linear_ranker": linear_summary,
        "mlp_ranker": mlp_summary,
        "test_results": {
            "transformer_e2e_restated": TRANSFORMER_E2E_TEST_METRICS,
            "stage1_dot_only": test_stage1_dot,
            "cascade_linear": test_cascade_linear,
            "cascade_mlp": test_cascade_mlp,
            "test_eval_seconds": test_eval_s,
        },
        "latency": latency_summary,
        "total_runtime_seconds": total_runtime_s,
    }
    report_path = args.output_dir / "summary_seed42.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"\nSaved checkpoints and summary JSON to {args.output_dir} "
        f"(total runtime: {total_runtime_s:.2f}s).",
        flush=True,
    )


if __name__ == "__main__":
    main()
