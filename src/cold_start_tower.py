"""Part 12: Multimodal Cold-Start Tower on MovieLens 25M (Protocol A).

Builds and evaluates an offline cold-start item tower that maps pure content features
(20-dim genre multi-hot from items.parquet + normalized clipped release year + has-year
flag from movies.csv, total dim 22; zero interaction-derived inputs) to the frozen
winning Transformer v1 item embedding space (dim 256):

  - Task 1: Harness & mandatory fail-fast sanity gate reproducing full-catalog validation
    metrics over all 162,541 users (HR@10 0.348687, NDCG@10 0.211680, MRR@10 0.169642)
    within 1e-6 using frozen Part 8 embeddings and src/metrics.py::evaluate_ranking.
  - Task 2: Item-level cold-start split (seed 42: 5,000 simulated-cold items sampled from
    items with >= 100 train interactions; remaining >= 100 items form warm-train; < 100
    items keep learned embeddings). Train MLP (22 -> 256 -> 256 -> 256, dropout 0.1) with
    MSE loss, Adam lr 1e-3, batch 512, up to 100 epochs, patience 10, early stopping and
    model selection strictly on validation-task Row (b) NDCG@10. Save best tower under
    artifacts/cold_start/. Test targets are never read in Tasks 1-2.
  - Task 3: Validation first, test once. Evaluate three rows (Oracle, Tower, No
    information = mean of all learned item embeddings) over users whose target item is
    simulated-cold using full-catalog history-masked ranking via src/metrics.py. Test user
    states come from the frozen winning Transformer checkpoint over train + val history.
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
import datetime  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
import time  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from src.dataset import (  # noqa: E402
    DEFAULT_DATA_DIR,
    DEFAULT_GENRE_MAP_PATH,
    DEFAULT_MAX_LEN,
    SequenceData,
)
from src.export_embeddings import (  # noqa: E402
    DEFAULT_CHECKPOINT_PATH,
    get_git_provenance,
    load_authoritative_item_mapping,
)
from src.metrics import evaluate_ranking  # noqa: E402
from src.model import RecoFoundationTransformerV1  # noqa: E402
from src.pattern_a_ranker import (  # noqa: E402
    DEFAULT_ARTIFACT_DIR,
    EXPECTED_ARTIFACT_VERSION,
    NO_GENRES_LABEL,
    load_and_validate_artifact,
    set_seed,
)
from src.pattern_c_finetune import (  # noqa: E402
    EXPECTED_WINNING_CHECKPOINT_SHA256,
    RELOAD_PARITY_TOL,
    SANITY_GATE_TOL,
    SANITY_GATE_VAL_METRICS,
    _atomic_save_json,
    _atomic_save_torch,
    load_test_tokens_once,
    load_val_only_data,
    load_winning_backbone,
)
from src.train_v1 import autocast_ctx, sync_device  # noqa: E402

DEFAULT_OUTPUT_DIR = _repo_root / "artifacts" / "cold_start"
DEFAULT_MOVIES_CSV_CANDIDATES: tuple[Path, ...] = (
    Path("~/data/movielens/movies.csv"),
    Path("~/data/movielens/ml-25m/movies.csv"),
)

DEFAULT_SEED = 42
DEFAULT_MIN_TRAIN_INTERACTIONS = 100
DEFAULT_SIM_COLD_COUNT = 5000
LOW_INTERACTION_THRESHOLD = 10

NUM_GENRES = 20
CONTENT_INPUT_DIM = 22
TOWER_HIDDEN_1 = 256
TOWER_HIDDEN_2 = 256
TOWER_DROPOUT = 0.1
EMBED_DIM = 256

YEAR_CENTER = 1995.0
YEAR_SCALE = 25.0
YEAR_CLIP_MIN = -2.0
YEAR_CLIP_MAX = 2.0
MIN_VALID_RELEASE_YEAR = 1870
MAX_VALID_RELEASE_YEAR = 2030

DEFAULT_LR = 1e-3
DEFAULT_BATCH_SIZE = 512
DEFAULT_MAX_EPOCHS = 100
DEFAULT_PATIENCE = 10
DEFAULT_EVAL_K = 10
DEFAULT_SCORE_BATCH_USERS = 1024
DEFAULT_ENCODE_BATCH_USERS = 512

ITEM_EMB_PARITY_TOL = 1e-7
METRIC_KEYS: tuple[str, ...] = ("hr@10", "ndcg@10", "mrr@10")

# Matches parenthesized 4-digit year; we take the last valid occurrence in a title.
_PAREN_YEAR_RE = re.compile(r"\((\d{4})\)")


@dataclass(frozen=True)
class ItemSplit:
    """Item-level cold-start split (1-indexed token IDs in 1..num_items)."""

    seed: int
    min_train_interactions: int
    num_items: int
    eligible_tokens: np.ndarray  # >= min_train_interactions
    sim_cold_tokens: np.ndarray  # 5,000 sampled from eligible_tokens
    warm_train_tokens: np.ndarray  # eligible_tokens \ sim_cold_tokens
    other_tokens: np.ndarray  # < min_train_interactions
    sim_cold_mask: np.ndarray  # bool array of shape (num_items + 1,)


@dataclass(frozen=True)
class EvalSubset:
    """Contiguous CSR ranking evaluation inputs for a subset of users."""

    user_indices: np.ndarray  # original user row indices in [0, num_users)
    targets: np.ndarray  # shape (num_eval_users,), int32
    history_offsets: np.ndarray  # shape (num_eval_users + 1,), int64
    history_tokens: np.ndarray  # flat 1D int32
    extra_history_tokens: np.ndarray | None  # shape (num_eval_users,) or None


class ColdStartTower(nn.Module):
    """MLP mapping 22-dim item content features to 256-dim item embeddings."""

    def __init__(
        self,
        input_dim: int = CONTENT_INPUT_DIM,
        hidden_1: int = TOWER_HIDDEN_1,
        hidden_2: int = TOWER_HIDDEN_2,
        output_dim: int = EMBED_DIM,
        dropout: float = TOWER_DROPOUT,
    ) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.hidden_1 = int(hidden_1)
        self.hidden_2 = int(hidden_2)
        self.output_dim = int(output_dim)
        self.dropout = float(dropout)
        self.net = nn.Sequential(
            nn.Linear(self.input_dim, self.hidden_1),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.hidden_1, self.hidden_2),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.hidden_2, self.output_dim),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features)

    def count_trainable_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def arch_config(self) -> dict[str, Any]:
        return {
            "input_dim": self.input_dim,
            "hidden_1": self.hidden_1,
            "hidden_2": self.hidden_2,
            "output_dim": self.output_dim,
            "dropout": self.dropout,
        }


def resolve_movies_csv_path(explicit_path: Path | None) -> Path:
    """Resolve movies.csv path from explicit CLI arg or standard MovieLens locations."""
    if explicit_path is not None:
        resolved = explicit_path.expanduser().resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"movies.csv not found at explicit path: {resolved}")
        return resolved
    for candidate in DEFAULT_MOVIES_CSV_CANDIDATES:
        resolved = candidate.expanduser().resolve()
        if resolved.is_file():
            return resolved
    tried = ", ".join(str(c.expanduser().resolve()) for c in DEFAULT_MOVIES_CSV_CANDIDATES)
    raise FileNotFoundError(f"movies.csv not found; checked: {tried}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Protocol A processed data directory (items.parquet, sequences.parquet).",
    )
    parser.add_argument(
        "--artifact-dir",
        type=Path,
        default=DEFAULT_ARTIFACT_DIR,
        help="Frozen Part 8 versioned embedding artifact directory.",
    )
    parser.add_argument(
        "--checkpoint-path",
        type=Path,
        default=DEFAULT_CHECKPOINT_PATH,
        help="Frozen winning Transformer v1 checkpoint (used to encode test user states).",
    )
    parser.add_argument(
        "--expected-sha256",
        type=str,
        default=EXPECTED_WINNING_CHECKPOINT_SHA256,
        help="Expected SHA-256 of the frozen winning checkpoint (empty string disables).",
    )
    parser.add_argument(
        "--genre-map-path",
        type=Path,
        default=DEFAULT_GENRE_MAP_PATH,
        help="Path to src/genre_map.json.",
    )
    parser.add_argument(
        "--movies-csv",
        type=Path,
        default=None,
        help="Path to MovieLens movies.csv (defaults to ~/data/movielens/[ml-25m/]movies.csv).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Output directory for best cold-start tower checkpoint and JSON summary.",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--min-train-interactions",
        type=int,
        default=DEFAULT_MIN_TRAIN_INTERACTIONS,
    )
    parser.add_argument("--sim-cold-count", type=int, default=DEFAULT_SIM_COLD_COUNT)
    parser.add_argument("--lr", type=float, default=DEFAULT_LR)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--max-epochs", type=int, default=DEFAULT_MAX_EPOCHS)
    parser.add_argument("--patience", type=int, default=DEFAULT_PATIENCE)
    parser.add_argument("--score-batch-users", type=int, default=DEFAULT_SCORE_BATCH_USERS)
    parser.add_argument("--encode-batch-users", type=int, default=DEFAULT_ENCODE_BATCH_USERS)
    parser.add_argument("--device", type=str, default="auto", choices=("auto", "cuda", "cpu"))
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run fast deterministic self-checks (no test-set evaluation).",
    )
    return parser.parse_args(argv)


def _validate_args(args: argparse.Namespace) -> None:
    if args.min_train_interactions < 1:
        raise ValueError(f"--min-train-interactions must be >= 1, got {args.min_train_interactions}")
    if args.sim_cold_count < 1:
        raise ValueError(f"--sim-cold-count must be >= 1, got {args.sim_cold_count}")
    if not (math.isfinite(args.lr) and args.lr > 0.0):
        raise ValueError(f"--lr must be finite and positive, got {args.lr}")
    if args.batch_size < 1:
        raise ValueError(f"--batch-size must be >= 1, got {args.batch_size}")
    if args.max_epochs < 1:
        raise ValueError(f"--max-epochs must be >= 1, got {args.max_epochs}")
    if args.patience < 1:
        raise ValueError(f"--patience must be >= 1, got {args.patience}")
    if args.score_batch_users < 1 or args.encode_batch_users < 1:
        raise ValueError("Batch user sizes must be >= 1")

    args.data_dir = args.data_dir.expanduser().resolve()
    args.artifact_dir = args.artifact_dir.expanduser().resolve()
    args.checkpoint_path = args.checkpoint_path.expanduser().resolve()
    args.genre_map_path = args.genre_map_path.expanduser().resolve()
    args.output_dir = args.output_dir.expanduser().resolve()


def select_device(requested: str) -> torch.device:
    if requested == "cpu":
        return torch.device("cpu")
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def parse_release_year(title: str) -> int | None:
    """Parse a 4-digit release year from a MovieLens title, or return None if absent."""
    matches = _PAREN_YEAR_RE.findall(title)
    for candidate in reversed(matches):
        year = int(candidate)
        if MIN_VALID_RELEASE_YEAR <= year <= MAX_VALID_RELEASE_YEAR:
            return year
    return None


def build_item_content_features(
    items_df: pd.DataFrame,
    genre_map_path: Path,
    movies_csv_path: Path,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Build 22-dim pure content feature matrix aligned with token IDs 0..num_items.

    Columns:
      - 0..19: 20-dim genre multi-hot from items.parquet via src/genre_map.json
        (all listed genres, including index 0 '(no genres listed)' when present).
      - 20: normalized release year = clip((year - 1995) / 25, -2, 2), or 0.0 if missing.
      - 21: has_year flag (1.0 when a release year parsed from movies.csv, else 0.0).

    Strictly content-only: no interaction counts, ratings, or popularity data are accepted.
    """
    if not genre_map_path.is_file():
        raise FileNotFoundError(f"genre_map.json not found: {genre_map_path}")
    genre_map = json.loads(genre_map_path.read_text(encoding="utf-8"))
    genre_to_id: dict[str, int] = genre_map["genre_to_id"]
    num_genres = int(genre_map["num_genres"])
    if num_genres != NUM_GENRES:
        raise ValueError(f"Expected {NUM_GENRES} genres in {genre_map_path}, got {num_genres}")
    if genre_to_id.get(NO_GENRES_LABEL) != 0:
        raise ValueError(f"Expected {NO_GENRES_LABEL!r} at index 0 in {genre_map_path}")

    movies_df = pd.read_csv(movies_csv_path, usecols=["movieId", "title"])
    if movies_df["movieId"].isna().any() or movies_df["movieId"].duplicated().any():
        raise ValueError(f"movies.csv has null or duplicate movieId values: {movies_csv_path}")

    movie_id_to_title: dict[int, str] = dict(
        zip(movies_df["movieId"].astype(np.int64).tolist(), movies_df["title"].astype(str).tolist())
    )

    num_items = len(items_df)
    features = np.zeros((num_items + 1, CONTENT_INPUT_DIM), dtype=np.float32)

    token_ids = items_df["token_id"].to_numpy(dtype=np.int64)
    movie_ids = items_df["movieId"].to_numpy(dtype=np.int64)
    genres_list = items_df["genres"].astype(str).tolist()

    parsed_years: list[int] = []
    missing_year_count = 0
    clipped_low_count = 0
    clipped_high_count = 0
    no_genres_count = 0
    total_genre_tags = 0

    for tid, mid, genres_str in zip(token_ids, movie_ids, genres_list):
        parts = genres_str.split("|")
        if not parts or any(p == "" for p in parts):
            raise ValueError(f"Empty genre component for token_id={tid}: {genres_str!r}")
        if len(set(parts)) != len(parts):
            raise ValueError(f"Duplicate genre in token_id={tid}: {genres_str!r}")
        if NO_GENRES_LABEL in parts and len(parts) > 1:
            raise ValueError(f"Mixed {NO_GENRES_LABEL!r} with real genres for token_id={tid}")

        if genres_str == NO_GENRES_LABEL:
            no_genres_count += 1
        for genre in parts:
            gid = genre_to_id.get(genre)
            if gid is None:
                raise ValueError(f"Unknown genre {genre!r} for token_id={tid}")
            features[tid, gid] = 1.0
        total_genre_tags += len(parts)

        title = movie_id_to_title.get(int(mid))
        if title is None:
            raise KeyError(
                f"movieId={mid} (token_id={tid}) from items.parquet not found in {movies_csv_path}"
            )
        year = parse_release_year(title)
        if year is None:
            missing_year_count += 1
            features[tid, NUM_GENRES] = 0.0
            features[tid, NUM_GENRES + 1] = 0.0
        else:
            parsed_years.append(year)
            raw_norm = (float(year) - YEAR_CENTER) / YEAR_SCALE
            if raw_norm < YEAR_CLIP_MIN:
                clipped_low_count += 1
            elif raw_norm > YEAR_CLIP_MAX:
                clipped_high_count += 1
            clipped = float(np.clip(raw_norm, YEAR_CLIP_MIN, YEAR_CLIP_MAX))
            features[tid, NUM_GENRES] = clipped
            features[tid, NUM_GENRES + 1] = 1.0

    if not np.isfinite(features).all():
        raise AssertionError("Non-finite value encountered in content features")
    if float(np.abs(features[0]).max()) != 0.0:
        raise AssertionError("Padding row 0 must remain exact zeros in content features")

    stats = {
        "input_dim": CONTENT_INPUT_DIM,
        "num_items": num_items,
        "num_genres": num_genres,
        "movies_csv_path": str(movies_csv_path),
        "no_genres_listed_items": no_genres_count,
        "mean_genres_per_item": float(total_genre_tags / num_items),
        "parsed_year_items": len(parsed_years),
        "missing_year_items": missing_year_count,
        "year_min": int(min(parsed_years)) if parsed_years else None,
        "year_max": int(max(parsed_years)) if parsed_years else None,
        "year_clipped_low": clipped_low_count,
        "year_clipped_high": clipped_high_count,
    }
    return features, stats


def split_items_cold_start(
    train_tokens: np.ndarray,
    num_items: int,
    *,
    seed: int = DEFAULT_SEED,
    min_train_interactions: int = DEFAULT_MIN_TRAIN_INTERACTIONS,
    sim_cold_count: int = DEFAULT_SIM_COLD_COUNT,
) -> tuple[ItemSplit, np.ndarray]:
    """Create deterministic item-level warm-train / simulated-cold / other split."""
    train_counts = np.bincount(train_tokens, minlength=num_items + 1)
    if int(train_counts[0]) != 0:
        raise AssertionError(f"Padding token 0 appeared {train_counts[0]} times in train_tokens")

    eligible_tokens = (np.flatnonzero(train_counts[1:] >= min_train_interactions) + 1).astype(
        np.int32
    )
    if len(eligible_tokens) <= sim_cold_count:
        raise ValueError(
            f"Need > {sim_cold_count} eligible items (>= {min_train_interactions} train "
            f"interactions), found only {len(eligible_tokens)}"
        )

    rng = np.random.default_rng(seed)
    sim_cold_tokens = np.sort(
        rng.choice(eligible_tokens, size=sim_cold_count, replace=False)
    ).astype(np.int32)
    warm_train_tokens = np.setdiff1d(eligible_tokens, sim_cold_tokens, assume_unique=True).astype(
        np.int32
    )
    other_tokens = (np.flatnonzero(train_counts[1:] < min_train_interactions) + 1).astype(np.int32)

    sim_cold_mask = np.zeros(num_items + 1, dtype=bool)
    sim_cold_mask[sim_cold_tokens] = True

    # Verify partition invariants strictly.
    if len(sim_cold_tokens) != sim_cold_count:
        raise AssertionError("Simulated-cold sample size mismatch")
    if len(warm_train_tokens) + len(sim_cold_tokens) != len(eligible_tokens):
        raise AssertionError("Warm-train + simulated-cold does not equal eligible set")
    if len(eligible_tokens) + len(other_tokens) != num_items:
        raise AssertionError("Eligible + other does not partition 1..num_items")
    if np.intersect1d(warm_train_tokens, sim_cold_tokens).size != 0:
        raise AssertionError("Leakage: warm-train and simulated-cold overlap")
    if np.intersect1d(other_tokens, eligible_tokens).size != 0:
        raise AssertionError("Partition error: other and eligible overlap")
    if bool((train_counts[warm_train_tokens] < min_train_interactions).any()):
        raise AssertionError("Warm-train contains item below min_train_interactions")
    if bool((train_counts[sim_cold_tokens] < min_train_interactions).any()):
        raise AssertionError("Simulated-cold contains item below min_train_interactions")

    split = ItemSplit(
        seed=seed,
        min_train_interactions=min_train_interactions,
        num_items=num_items,
        eligible_tokens=eligible_tokens,
        sim_cold_tokens=sim_cold_tokens,
        warm_train_tokens=warm_train_tokens,
        other_tokens=other_tokens,
        sim_cold_mask=sim_cold_mask,
    )
    return split, train_counts


def build_eval_subset(
    seq_data: SequenceData,
    target_tokens: np.ndarray,
    sim_cold_mask: np.ndarray,
    *,
    include_val_in_history: bool,
) -> EvalSubset:
    """Build contiguous CSR history + target arrays for users targeting a simulated-cold item."""
    if len(target_tokens) != seq_data.num_users:
        raise ValueError(
            f"target_tokens length ({len(target_tokens)}) != num_users ({seq_data.num_users})"
        )
    user_indices = np.flatnonzero(sim_cold_mask[target_tokens]).astype(np.int64)
    if len(user_indices) == 0:
        raise ValueError("Evaluation subset has zero users targeting a simulated-cold item")

    all_lengths = np.diff(seq_data.train_offsets)
    sub_lengths = all_lengths[user_indices]
    sub_offsets = np.empty(len(user_indices) + 1, dtype=np.int64)
    sub_offsets[0] = 0
    np.cumsum(sub_lengths, out=sub_offsets[1:])

    total_events = int(sub_offsets[-1])
    sub_history = np.empty(total_events, dtype=np.int32)
    src_offsets = seq_data.train_offsets
    src_tokens = seq_data.train_tokens

    for row_idx, u_raw in enumerate(user_indices):
        u = int(u_raw)
        src_s = int(src_offsets[u])
        src_e = int(src_offsets[u + 1])
        dst_s = int(sub_offsets[row_idx])
        dst_e = int(sub_offsets[row_idx + 1])
        sub_history[dst_s:dst_e] = src_tokens[src_s:src_e]

    sub_targets = target_tokens[user_indices].astype(np.int32, copy=True)
    sub_extra = (
        seq_data.val_tokens[user_indices].astype(np.int32, copy=True)
        if include_val_in_history
        else None
    )

    return EvalSubset(
        user_indices=user_indices,
        targets=sub_targets,
        history_offsets=sub_offsets,
        history_tokens=sub_history,
        extra_history_tokens=sub_extra,
    )


def build_padded_item_matrix(
    item_embeddings_no_pad: np.ndarray,
    device: torch.device,
) -> torch.Tensor:
    """Prepend zero row for padding token 0 and move (num_items + 1, D) to device."""
    num_items, embed_dim = item_embeddings_no_pad.shape
    padded = np.zeros((num_items + 1, embed_dim), dtype=np.float32)
    padded[1:] = item_embeddings_no_pad
    return torch.from_numpy(padded).to(device=device, dtype=torch.float32)


@torch.no_grad()
def evaluate_with_item_matrix(
    user_embeddings: torch.Tensor,
    item_matrix: torch.Tensor,
    targets: np.ndarray,
    history_offsets: np.ndarray,
    history_tokens: np.ndarray,
    *,
    extra_history_tokens: np.ndarray | None = None,
    batch_size: int = DEFAULT_SCORE_BATCH_USERS,
    k: int = DEFAULT_EVAL_K,
) -> dict[str, float]:
    """Evaluate full-catalog dot-product ranking via frozen src/metrics.py::evaluate_ranking."""
    item_matrix_t = item_matrix.t().contiguous()
    device = item_matrix.device

    def score_fn(start: int, end: int) -> torch.Tensor:
        u_batch = user_embeddings[start:end]
        if u_batch.device != device:
            u_batch = u_batch.to(device=device, non_blocking=True)
        return torch.matmul(u_batch, item_matrix_t)

    return evaluate_ranking(
        score_fn,
        targets,
        history_offsets,
        history_tokens,
        extra_history_tokens=extra_history_tokens,
        batch_size=batch_size,
        k=k,
    )


@torch.no_grad()
def compute_embedding_diagnostics(
    pred: torch.Tensor,
    target: torch.Tensor,
) -> dict[str, float]:
    """Compute float64 MSE, mean cosine similarity, and L2 norm diagnostics."""
    if pred.shape != target.shape or pred.ndim != 2:
        raise ValueError(f"Expected matching 2D tensors, got {pred.shape} vs {target.shape}")
    pred_f64 = pred.detach().to(dtype=torch.float64)
    targ_f64 = target.detach().to(dtype=torch.float64)
    mse = float(F.mse_loss(pred_f64, targ_f64, reduction="mean").item())
    cos = float(F.cosine_similarity(pred_f64, targ_f64, dim=-1, eps=1e-12).mean().item())
    pred_norm = float(torch.linalg.vector_norm(pred_f64, dim=-1).mean().item())
    targ_norm = float(torch.linalg.vector_norm(targ_f64, dim=-1).mean().item())
    return {
        "mse": mse,
        "mean_cosine": cos,
        "pred_mean_l2_norm": pred_norm,
        "target_mean_l2_norm": targ_norm,
    }


def make_replaced_item_matrix(
    learned_item_matrix: torch.Tensor,
    sim_cold_tokens_dev: torch.Tensor,
    replacement_embeddings: torch.Tensor,
) -> torch.Tensor:
    """Clone learned_item_matrix and replace simulated-cold rows without mutating input."""
    replaced = learned_item_matrix.clone()
    replaced[sim_cold_tokens_dev] = replacement_embeddings.to(
        device=replaced.device, dtype=replaced.dtype
    )
    return replaced


def run_task1_sanity_gate(
    val_user_emb_cpu: np.ndarray,
    learned_item_matrix: torch.Tensor,
    seq_data: SequenceData,
    *,
    score_batch_users: int,
    device: torch.device,
) -> dict[str, Any]:
    """Task 1: Reproduce full-catalog validation metrics across all 162,541 users within 1e-6."""
    t0 = time.perf_counter()
    user_tensor = torch.from_numpy(val_user_emb_cpu).to(device=device, dtype=torch.float32)
    obtained = evaluate_with_item_matrix(
        user_tensor,
        learned_item_matrix,
        seq_data.val_tokens,
        seq_data.train_offsets,
        seq_data.train_tokens,
        extra_history_tokens=None,
        batch_size=score_batch_users,
        k=DEFAULT_EVAL_K,
    )
    sync_device(device)
    elapsed_s = time.perf_counter() - t0

    signed_diffs = {m: obtained[m] - SANITY_GATE_VAL_METRICS[m] for m in METRIC_KEYS}
    max_abs_diff = max(abs(v) for v in signed_diffs.values())

    print(
        f"[Task 1 Sanity Gate] Full-catalog validation (all {seq_data.num_users:,} users, "
        f"{elapsed_s:.2f}s):\n"
        f"  Obtained: HR@10={obtained['hr@10']:.6f}, NDCG@10={obtained['ndcg@10']:.6f}, "
        f"MRR@10={obtained['mrr@10']:.6f}\n"
        f"  Target:   HR@10={SANITY_GATE_VAL_METRICS['hr@10']:.6f}, "
        f"NDCG@10={SANITY_GATE_VAL_METRICS['ndcg@10']:.6f}, "
        f"MRR@10={SANITY_GATE_VAL_METRICS['mrr@10']:.6f}\n"
        f"  Max abs diff: {max_abs_diff:.3e} (tol <= {SANITY_GATE_TOL:.1e})",
        flush=True,
    )
    if max_abs_diff > SANITY_GATE_TOL:
        raise AssertionError(
            f"Task 1 sanity gate FAILED: max_abs_diff={max_abs_diff:.3e} > {SANITY_GATE_TOL:.1e}. "
            f"Obtained={obtained}, Expected={SANITY_GATE_VAL_METRICS}"
        )

    return {
        "num_users": int(seq_data.num_users),
        "obtained": obtained,
        "target": dict(SANITY_GATE_VAL_METRICS),
        "signed_diff": signed_diffs,
        "max_abs_diff": float(max_abs_diff),
        "tolerance": SANITY_GATE_TOL,
        "passed": True,
        "elapsed_s": float(elapsed_s),
    }


def train_cold_start_tower(
    content_features: np.ndarray,
    learned_item_matrix: torch.Tensor,
    item_split: ItemSplit,
    val_subset: EvalSubset,
    val_user_emb_subset: torch.Tensor,
    *,
    output_dir: Path,
    seed: int,
    lr: float,
    batch_size: int,
    max_epochs: int,
    patience: int,
    score_batch_users: int,
    device: torch.device,
) -> tuple[ColdStartTower, dict[str, Any]]:
    """Task 2: Train MLP cold-start tower on warm-train items with validation-task early stopping."""
    t0 = time.perf_counter()
    set_seed(seed)

    # Strict disjointness check before touching any tensors.
    if np.intersect1d(item_split.warm_train_tokens, item_split.sim_cold_tokens).size != 0:
        raise AssertionError("warm_train_tokens and sim_cold_tokens must be disjoint")

    warm_idx_dev = torch.from_numpy(item_split.warm_train_tokens.astype(np.int64)).to(device)
    cold_idx_dev = torch.from_numpy(item_split.sim_cold_tokens.astype(np.int64)).to(device)
    features_dev = torch.from_numpy(content_features).to(device=device, dtype=torch.float32)

    x_train = features_dev[warm_idx_dev]
    y_train = learned_item_matrix[warm_idx_dev].detach()
    x_cold = features_dev[cold_idx_dev]
    y_cold = learned_item_matrix[cold_idx_dev].detach()

    # Mean of ALL 59,047 learned item embeddings (excluding padding token 0).
    mean_learned_emb = learned_item_matrix[1:].mean(dim=0)
    mean_cold_rep = mean_learned_emb.unsqueeze(0).expand(len(item_split.sim_cold_tokens), -1)

    # Precompute static validation Row (a) Oracle and Row (c) No information.
    val_oracle = evaluate_with_item_matrix(
        val_user_emb_subset,
        learned_item_matrix,
        val_subset.targets,
        val_subset.history_offsets,
        val_subset.history_tokens,
        extra_history_tokens=val_subset.extra_history_tokens,
        batch_size=score_batch_users,
        k=DEFAULT_EVAL_K,
    )
    no_info_item_matrix = make_replaced_item_matrix(
        learned_item_matrix, cold_idx_dev, mean_cold_rep
    )
    val_no_info = evaluate_with_item_matrix(
        val_user_emb_subset,
        no_info_item_matrix,
        val_subset.targets,
        val_subset.history_offsets,
        val_subset.history_tokens,
        extra_history_tokens=val_subset.extra_history_tokens,
        batch_size=score_batch_users,
        k=DEFAULT_EVAL_K,
    )
    no_info_diag = compute_embedding_diagnostics(mean_cold_rep, y_cold)

    print(
        f"[Task 2 Setup] Val eval population: {len(val_subset.user_indices):,} users\n"
        f"  Val Row (a) Oracle:         HR@10={val_oracle['hr@10']:.6f}, "
        f"NDCG@10={val_oracle['ndcg@10']:.6f}, MRR@10={val_oracle['mrr@10']:.6f}\n"
        f"  Val Row (c) No information: HR@10={val_no_info['hr@10']:.6f}, "
        f"NDCG@10={val_no_info['ndcg@10']:.6f}, MRR@10={val_no_info['mrr@10']:.6f} "
        f"(cold MSE={no_info_diag['mse']:.6f}, cos={no_info_diag['mean_cosine']:.6f})",
        flush=True,
    )

    tower = ColdStartTower(
        input_dim=CONTENT_INPUT_DIM,
        hidden_1=TOWER_HIDDEN_1,
        hidden_2=TOWER_HIDDEN_2,
        output_dim=EMBED_DIM,
        dropout=TOWER_DROPOUT,
    ).to(device)
    optimizer = torch.optim.Adam(tower.parameters(), lr=lr)

    num_train_items = x_train.shape[0]
    best_checkpoint_path = output_dir / f"cold_start_tower_seed{seed}.pt"

    best_val_ndcg = -1.0
    best_epoch = 0
    best_val_metrics: dict[str, float] | None = None
    best_heldout_diag: dict[str, float] | None = None
    best_train_diag: dict[str, float] | None = None
    epochs_without_improvement = 0
    epoch_history: list[dict[str, Any]] = []
    stopped_early = False

    for epoch in range(1, max_epochs + 1):
        ep_t0 = time.perf_counter()
        tower.train()
        perm_gen = torch.Generator(device="cpu")
        perm_gen.manual_seed(seed * 10_000 + epoch)
        perm = torch.randperm(num_train_items, generator=perm_gen).to(device)

        running_loss_sum = 0.0
        seen_items = 0
        for start in range(0, num_train_items, batch_size):
            idx = perm[start : start + batch_size]
            bx = x_train[idx]
            by = y_train[idx]
            optimizer.zero_grad(set_to_none=True)
            pred = tower(bx)
            loss = F.mse_loss(pred, by, reduction="mean")
            loss.backward()
            optimizer.step()
            bsz = bx.shape[0]
            running_loss_sum += float(loss.item()) * bsz
            seen_items += bsz

        train_epoch_mse = running_loss_sum / seen_items

        tower.eval()
        with torch.no_grad():
            pred_train_eval = tower(x_train)
            pred_cold_eval = tower(x_cold)
            train_diag = compute_embedding_diagnostics(pred_train_eval, y_train)
            heldout_diag = compute_embedding_diagnostics(pred_cold_eval, y_cold)
            tower_item_matrix = make_replaced_item_matrix(
                learned_item_matrix, cold_idx_dev, pred_cold_eval
            )
            val_tower = evaluate_with_item_matrix(
                val_user_emb_subset,
                tower_item_matrix,
                val_subset.targets,
                val_subset.history_offsets,
                val_subset.history_tokens,
                extra_history_tokens=val_subset.extra_history_tokens,
                batch_size=score_batch_users,
                k=DEFAULT_EVAL_K,
            )

        sync_device(device)
        ep_elapsed = time.perf_counter() - ep_t0

        val_ndcg = val_tower["ndcg@10"]
        improved = val_ndcg > best_val_ndcg
        if improved:
            best_val_ndcg = val_ndcg
            best_epoch = epoch
            best_val_metrics = dict(val_tower)
            best_heldout_diag = dict(heldout_diag)
            best_train_diag = dict(train_diag)
            epochs_without_improvement = 0
            _atomic_save_torch(
                best_checkpoint_path,
                {
                    "state_dict": {k: v.detach().cpu() for k, v in tower.state_dict().items()},
                    "arch": tower.arch_config(),
                    "seed": seed,
                    "lr": lr,
                    "batch_size": batch_size,
                    "best_epoch": best_epoch,
                    "val_metrics": best_val_metrics,
                    "heldout_warm_diagnostics": best_heldout_diag,
                    "train_warm_diagnostics": best_train_diag,
                    "artifact_version": EXPECTED_ARTIFACT_VERSION,
                    "min_train_interactions": item_split.min_train_interactions,
                    "sim_cold_count": len(item_split.sim_cold_tokens),
                },
            )
        else:
            epochs_without_improvement += 1

        record = {
            "epoch": epoch,
            "train_step_mse": float(train_epoch_mse),
            "train_eval_mse": train_diag["mse"],
            "train_eval_cosine": train_diag["mean_cosine"],
            "heldout_warm_mse": heldout_diag["mse"],
            "heldout_warm_cosine": heldout_diag["mean_cosine"],
            "heldout_pred_l2_norm": heldout_diag["pred_mean_l2_norm"],
            "val_hr@10": val_tower["hr@10"],
            "val_ndcg@10": val_tower["ndcg@10"],
            "val_mrr@10": val_tower["mrr@10"],
            "improved": improved,
            "elapsed_s": float(ep_elapsed),
        }
        epoch_history.append(record)

        marker = " *BEST*" if improved else ""
        if epoch == 1 or improved or epoch % 5 == 0 or epochs_without_improvement >= patience:
            print(
                f"  [Epoch {epoch:3d}/{max_epochs}] train_mse={train_epoch_mse:.6f} "
                f"heldout_mse={heldout_diag['mse']:.6f} heldout_cos={heldout_diag['mean_cosine']:.4f} "
                f"val_HR@10={val_tower['hr@10']:.6f} val_NDCG@10={val_tower['ndcg@10']:.6f} "
                f"val_MRR@10={val_tower['mrr@10']:.6f} ({ep_elapsed:.2f}s){marker}",
                flush=True,
            )

        if epochs_without_improvement >= patience:
            stopped_early = True
            print(
                f"  Early stopping at epoch {epoch} (patience={patience}; "
                f"best_epoch={best_epoch}, best_val_NDCG@10={best_val_ndcg:.6f})",
                flush=True,
            )
            break

    assert best_val_metrics is not None and best_heldout_diag is not None and best_train_diag is not None

    # Reload best checkpoint into a fresh model and verify exact validation parity.
    saved = torch.load(best_checkpoint_path, map_location=device, weights_only=True)
    reloaded = ColdStartTower(**saved["arch"]).to(device)
    reloaded.load_state_dict(saved["state_dict"])
    reloaded.eval()
    with torch.no_grad():
        reloaded_cold_pred = reloaded(x_cold)
        reloaded_item_matrix = make_replaced_item_matrix(
            learned_item_matrix, cold_idx_dev, reloaded_cold_pred
        )
        reloaded_val_metrics = evaluate_with_item_matrix(
            val_user_emb_subset,
            reloaded_item_matrix,
            val_subset.targets,
            val_subset.history_offsets,
            val_subset.history_tokens,
            extra_history_tokens=val_subset.extra_history_tokens,
            batch_size=score_batch_users,
            k=DEFAULT_EVAL_K,
        )
    reload_max_diff = max(
        abs(reloaded_val_metrics[m] - best_val_metrics[m]) for m in METRIC_KEYS
    )
    if reload_max_diff > RELOAD_PARITY_TOL:
        raise AssertionError(
            f"Reloaded tower validation parity failed: max_abs_diff={reload_max_diff:.3e}"
        )

    total_train_s = time.perf_counter() - t0
    beats_floor_on_val = best_val_metrics["ndcg@10"] > val_no_info["ndcg@10"]
    print(
        f"[Task 2 Complete] epochs_run={len(epoch_history)}, best_epoch={best_epoch}, "
        f"reload_max_diff={reload_max_diff:.2e}, beats_floor_on_val={beats_floor_on_val}, "
        f"elapsed={total_train_s:.2f}s",
        flush=True,
    )

    summary = {
        "checkpoint_path": str(best_checkpoint_path),
        "trainable_params": reloaded.count_trainable_parameters(),
        "arch": reloaded.arch_config(),
        "optimizer": "Adam",
        "lr": lr,
        "batch_size": batch_size,
        "max_epochs": max_epochs,
        "patience": patience,
        "epochs_run": len(epoch_history),
        "stopped_early": stopped_early,
        "best_epoch": best_epoch,
        "best_train_warm_diagnostics": best_train_diag,
        "best_heldout_warm_diagnostics": best_heldout_diag,
        "no_info_heldout_warm_diagnostics": no_info_diag,
        "reload_max_abs_diff": float(reload_max_diff),
        "beats_floor_on_val": beats_floor_on_val,
        "elapsed_s": float(total_train_s),
        "validation_results": {
            "eval_population_users": int(len(val_subset.user_indices)),
            "total_users": int(len(val_subset.user_indices)),
            "oracle": val_oracle,
            "tower": best_val_metrics,
            "no_information": val_no_info,
        },
        "epoch_history": epoch_history,
    }
    return reloaded, summary


@torch.no_grad()
def encode_test_user_states_for_subset(
    transformer: RecoFoundationTransformerV1,
    seq_data: SequenceData,
    test_tokens: np.ndarray,
    subset_user_indices: np.ndarray,
    *,
    batch_size: int,
    device: torch.device,
) -> tuple[np.ndarray, float]:
    """Encode fresh train+val user states via the frozen winning checkpoint in 512-user batches.

    Uses contiguous batches over 0..num_users matching Part 8 / Part 10 / Part 11 batching
    and retains the final hidden states for subset_user_indices, asserting strict left-padding,
    exact appended val_token, and zero test_token leakage in every batch.
    """
    t0 = time.perf_counter()
    transformer.eval()
    use_bf16 = device.type == "cuda"
    num_users = seq_data.num_users
    max_len = int(transformer.max_len)
    embed_dim = int(transformer.embed_dim)

    expected_counts = np.minimum(np.diff(seq_data.train_offsets) + 1, max_len).astype(np.int32)

    subset_mask = np.zeros(num_users, dtype=bool)
    subset_mask[subset_user_indices] = True
    subset_out = np.empty((len(subset_user_indices), embed_dim), dtype=np.float32)
    out_cursor = 0

    for start in range(0, num_users, batch_size):
        end = min(start + batch_size, num_users)
        batch_mask = subset_mask[start:end]
        if not bool(batch_mask.any()):
            continue

        tokens, ratings, gap_buckets = seq_data.get_eval_batch(
            start, end, split="test", max_len=max_len
        )
        tokens_np = tokens.numpy()
        non_pad = tokens_np != 0
        if not bool(non_pad[:, -1].all()):
            raise AssertionError(f"Empty test context at batch [{start}:{end}]")
        if bool((non_pad[:, :-1] & ~non_pad[:, 1:]).any()):
            raise AssertionError(f"Non-left-padded test context at batch [{start}:{end}]")
        if not np.array_equal(non_pad.sum(axis=1, dtype=np.int32), expected_counts[start:end]):
            raise AssertionError(f"Test context event count mismatch at batch [{start}:{end}]")
        if not np.array_equal(tokens_np[:, -1], seq_data.val_tokens[start:end]):
            raise AssertionError(f"Final test context token != val_token at batch [{start}:{end}]")
        if bool((tokens_np == test_tokens[start:end, None]).any()):
            raise AssertionError(f"Test token leaked into test context at batch [{start}:{end}]")

        with autocast_ctx(device, use_bf16):
            h_last = transformer.encode(
                tokens.to(device, non_blocking=True),
                ratings.to(device, non_blocking=True),
                gap_buckets.to(device, non_blocking=True),
            )[:, -1, :]
        h_last_f32 = h_last.float()
        if not torch.isfinite(h_last_f32).all():
            raise AssertionError(f"Non-finite test user state in batch [{start}:{end}]")

        selected = h_last_f32[torch.from_numpy(batch_mask).to(device)].cpu().numpy()
        n_sel = selected.shape[0]
        subset_out[out_cursor : out_cursor + n_sel] = selected
        out_cursor += n_sel

    sync_device(device)
    if out_cursor != len(subset_user_indices):
        raise AssertionError(f"Encoded {out_cursor} subset users != {len(subset_user_indices)}")
    return subset_out, float(time.perf_counter() - t0)


def run_task3_test_evaluation(
    tower: ColdStartTower,
    content_features: np.ndarray,
    learned_item_matrix: torch.Tensor,
    item_split: ItemSplit,
    train_counts: np.ndarray,
    seq_data: SequenceData,
    user_ids: np.ndarray,
    *,
    data_dir: Path,
    checkpoint_path: Path,
    expected_sha256: str,
    encode_batch_users: int,
    score_batch_users: int,
    device: torch.device,
) -> dict[str, Any]:
    """Task 3: Single Protocol A test evaluation on the frozen selected cold-start tower."""
    t0 = time.perf_counter()
    test_tokens = load_test_tokens_once(data_dir, seq_data, user_ids)

    # Descriptive stats on genuinely low-interaction test targets (< 10 train interactions).
    test_target_train_counts = train_counts[test_tokens]
    low_int_test_targets = int((test_target_train_counts < LOW_INTERACTION_THRESHOLD).sum())
    zero_int_test_targets = int((test_target_train_counts == 0).sum())

    test_subset = build_eval_subset(
        seq_data,
        test_tokens,
        item_split.sim_cold_mask,
        include_val_in_history=True,
    )

    transformer, _, ckpt_sha256 = load_winning_backbone(
        checkpoint_path,
        data_dir,
        device,
        expected_sha256=expected_sha256 or None,
        trainable=False,
    )
    # Verify exact item embedding parity between frozen checkpoint and Part 8 artifact.
    ckpt_item_emb = transformer.item_emb.weight.detach()[1:].float()
    item_emb_diff = float((ckpt_item_emb - learned_item_matrix[1:]).abs().max().item())
    if item_emb_diff > ITEM_EMB_PARITY_TOL:
        raise AssertionError(
            f"Frozen checkpoint item_emb differs from Part 8 artifact: max_abs_diff={item_emb_diff:.3e}"
        )

    test_user_emb_np, encode_elapsed_s = encode_test_user_states_for_subset(
        transformer,
        seq_data,
        test_tokens,
        test_subset.user_indices,
        batch_size=encode_batch_users,
        device=device,
    )
    del transformer
    if device.type == "cuda":
        torch.cuda.empty_cache()

    test_user_emb_dev = torch.from_numpy(test_user_emb_np).to(device=device, dtype=torch.float32)

    cold_idx_dev = torch.from_numpy(item_split.sim_cold_tokens.astype(np.int64)).to(device)
    features_dev = torch.from_numpy(content_features).to(device=device, dtype=torch.float32)

    tower.eval()
    with torch.no_grad():
        tower_cold_pred = tower(features_dev[cold_idx_dev])
    mean_learned_emb = learned_item_matrix[1:].mean(dim=0)
    mean_cold_rep = mean_learned_emb.unsqueeze(0).expand(len(item_split.sim_cold_tokens), -1)

    tower_item_matrix = make_replaced_item_matrix(
        learned_item_matrix, cold_idx_dev, tower_cold_pred
    )
    no_info_item_matrix = make_replaced_item_matrix(
        learned_item_matrix, cold_idx_dev, mean_cold_rep
    )

    test_oracle = evaluate_with_item_matrix(
        test_user_emb_dev,
        learned_item_matrix,
        test_subset.targets,
        test_subset.history_offsets,
        test_subset.history_tokens,
        extra_history_tokens=test_subset.extra_history_tokens,
        batch_size=score_batch_users,
        k=DEFAULT_EVAL_K,
    )
    test_tower = evaluate_with_item_matrix(
        test_user_emb_dev,
        tower_item_matrix,
        test_subset.targets,
        test_subset.history_offsets,
        test_subset.history_tokens,
        extra_history_tokens=test_subset.extra_history_tokens,
        batch_size=score_batch_users,
        k=DEFAULT_EVAL_K,
    )
    test_no_info = evaluate_with_item_matrix(
        test_user_emb_dev,
        no_info_item_matrix,
        test_subset.targets,
        test_subset.history_offsets,
        test_subset.history_tokens,
        extra_history_tokens=test_subset.extra_history_tokens,
        batch_size=score_batch_users,
        k=DEFAULT_EVAL_K,
    )
    sync_device(device)
    total_elapsed_s = time.perf_counter() - t0

    print(
        f"[Task 3 Test Evaluation] Eval population: {len(test_subset.user_indices):,} / "
        f"{seq_data.num_users:,} users (encode={encode_elapsed_s:.2f}s, total={total_elapsed_s:.2f}s)\n"
        f"  Genuinely low-interaction test targets (< {LOW_INTERACTION_THRESHOLD} train): "
        f"{low_int_test_targets:,} / {seq_data.num_users:,} "
        f"({100.0 * low_int_test_targets / seq_data.num_users:.2f}%; zero train: {zero_int_test_targets:,})\n"
        f"  Test Row (a) Oracle:         HR@10={test_oracle['hr@10']:.6f}, "
        f"NDCG@10={test_oracle['ndcg@10']:.6f}, MRR@10={test_oracle['mrr@10']:.6f}\n"
        f"  Test Row (b) Tower:          HR@10={test_tower['hr@10']:.6f}, "
        f"NDCG@10={test_tower['ndcg@10']:.6f}, MRR@10={test_tower['mrr@10']:.6f}\n"
        f"  Test Row (c) No information: HR@10={test_no_info['hr@10']:.6f}, "
        f"NDCG@10={test_no_info['ndcg@10']:.6f}, MRR@10={test_no_info['mrr@10']:.6f}",
        flush=True,
    )

    return {
        "eval_population_users": int(len(test_subset.user_indices)),
        "total_users": int(seq_data.num_users),
        "checkpoint_sha256": ckpt_sha256,
        "checkpoint_vs_artifact_item_emb_max_diff": item_emb_diff,
        "encode_elapsed_s": encode_elapsed_s,
        "elapsed_s": float(total_elapsed_s),
        "low_interaction_test_targets": {
            "threshold_lt": LOW_INTERACTION_THRESHOLD,
            "count": low_int_test_targets,
            "zero_train_count": zero_int_test_targets,
            "pct_of_all_users": float(100.0 * low_int_test_targets / seq_data.num_users),
        },
        "oracle": test_oracle,
        "tower": test_tower,
        "no_information": test_no_info,
    }


def run_smoke_test(args: argparse.Namespace, device: torch.device) -> None:
    """Fast deterministic self-check covering features, split, subset CSR, and tower loop."""
    t0 = time.perf_counter()
    print("[Smoke Test] Starting cold-start tower verification...", flush=True)

    # 1. Release year parser edge cases.
    assert parse_release_year("Toy Story (1995)") == 1995
    assert parse_release_year("2001: A Space Odyssey (1968)") == 1968
    assert parse_release_year("The Naked Truth (1957) (Your Past Is Showing)") == 1957
    assert parse_release_year("Mona (1983))") == 1983
    assert parse_release_year("Untitled Film") is None
    print("[Smoke 1] parse_release_year edge cases passed", flush=True)

    # 2. Content features and item split on real Protocol A data (no test_token read).
    seq_data, user_ids = load_val_only_data(args.data_dir)
    items_df = load_authoritative_item_mapping(args.data_dir / "items.parquet")
    movies_csv = resolve_movies_csv_path(args.movies_csv)
    features, feat_stats = build_item_content_features(items_df, args.genre_map_path, movies_csv)
    assert features.shape == (seq_data.num_items + 1, CONTENT_INPUT_DIM)
    assert features.dtype == np.float32
    assert float(features[:, :NUM_GENRES].min()) == 0.0
    assert float(features[:, :NUM_GENRES].max()) == 1.0
    assert float(features[1:, NUM_GENRES].min()) >= YEAR_CLIP_MIN
    assert float(features[1:, NUM_GENRES].max()) <= YEAR_CLIP_MAX
    assert set(np.unique(features[1:, NUM_GENRES + 1]).tolist()) == {0.0, 1.0}
    # Verify Toy Story (movieId=1, token_id=1) exact features.
    toy_row = items_df.iloc[0]
    assert int(toy_row["token_id"]) == 1 and int(toy_row["movieId"]) == 1
    assert abs(float(features[1, NUM_GENRES]) - 0.0) < 1e-6  # (1995 - 1995) / 25 == 0.0
    assert float(features[1, NUM_GENRES + 1]) == 1.0
    assert int(features[1, :NUM_GENRES].sum()) == 5
    print(
        f"[Smoke 2] Content features verified: shape={features.shape}, "
        f"parsed_year={feat_stats['parsed_year_items']}, missing_year={feat_stats['missing_year_items']}",
        flush=True,
    )

    # 3. Deterministic item split invariants & repeatability.
    split1, _ = split_items_cold_start(
        seq_data.train_tokens,
        seq_data.num_items,
        seed=args.seed,
        min_train_interactions=args.min_train_interactions,
        sim_cold_count=args.sim_cold_count,
    )
    split2, _ = split_items_cold_start(
        seq_data.train_tokens,
        seq_data.num_items,
        seed=args.seed,
        min_train_interactions=args.min_train_interactions,
        sim_cold_count=args.sim_cold_count,
    )
    assert np.array_equal(split1.sim_cold_tokens, split2.sim_cold_tokens)
    assert np.array_equal(split1.warm_train_tokens, split2.warm_train_tokens)
    print(
        f"[Smoke 3] Deterministic item split verified: eligible={len(split1.eligible_tokens)}, "
        f"warm_train={len(split1.warm_train_tokens)}, sim_cold={len(split1.sim_cold_tokens)}, "
        f"other={len(split1.other_tokens)}",
        flush=True,
    )

    # 4. EvalSubset CSR slicing parity on first 64 users of val_subset.
    val_subset = build_eval_subset(
        seq_data, seq_data.val_tokens, split1.sim_cold_mask, include_val_in_history=False
    )
    for row_i in range(min(64, len(val_subset.user_indices))):
        u = int(val_subset.user_indices[row_i])
        expected_hist = seq_data.train_tokens[seq_data.train_offsets[u] : seq_data.train_offsets[u + 1]]
        got_hist = val_subset.history_tokens[
            val_subset.history_offsets[row_i] : val_subset.history_offsets[row_i + 1]
        ]
        assert np.array_equal(got_hist, expected_hist)
        assert int(val_subset.targets[row_i]) == int(seq_data.val_tokens[u])
    print(f"[Smoke 4] CSR EvalSubset parity verified (val_pop={len(val_subset.user_indices):,})", flush=True)

    # 5. Tower forward shape, non-mutation of learned matrix, and 2-step gradient update.
    set_seed(args.seed)
    tower = ColdStartTower().to(device)
    assert tower.count_trainable_parameters() == (22 * 256 + 256) + (256 * 256 + 256) * 2
    x_dummy = torch.from_numpy(features[split1.warm_train_tokens[:64]]).to(device)
    y_dummy = torch.randn((64, EMBED_DIM), device=device)
    opt = torch.optim.Adam(tower.parameters(), lr=args.lr)
    loss0 = float(F.mse_loss(tower(x_dummy), y_dummy).item())
    for _ in range(5):
        opt.zero_grad(set_to_none=True)
        loss = F.mse_loss(tower(x_dummy), y_dummy)
        loss.backward()
        opt.step()
    loss5 = float(F.mse_loss(tower(x_dummy), y_dummy).item())
    assert loss5 < loss0, f"Expected loss decrease on dummy batch, got {loss0} -> {loss5}"

    base_mat = torch.randn((100, EMBED_DIM), device=device)
    base_copy = base_mat.clone()
    rep = make_replaced_item_matrix(
        base_mat,
        torch.tensor([1, 5, 9], device=device, dtype=torch.long),
        torch.zeros((3, EMBED_DIM), device=device),
    )
    assert torch.equal(base_mat, base_copy), "make_replaced_item_matrix mutated input"
    assert float(rep[[1, 5, 9]].abs().max().item()) == 0.0
    assert torch.equal(rep[2], base_mat[2])

    # 6. Validate Part 8 artifact alignment with user_ids & items_df.
    artifact = load_and_validate_artifact(args.artifact_dir)
    assert np.array_equal(artifact.user_ids, user_ids)
    assert np.array_equal(artifact.item_ids, items_df["movieId"].to_numpy(dtype=np.int32))
    print(
        f"[Smoke 5] Tower gradient, non-mutation, and Part 8 artifact alignment passed "
        f"({time.perf_counter() - t0:.2f}s)",
        flush=True,
    )


def main(argv: list[str] | None = None) -> None:
    overall_t0 = time.perf_counter()
    args = parse_args(argv)
    _validate_args(args)
    device = select_device(args.device)

    if args.smoke_test:
        run_smoke_test(args, device)
        return

    print(
        f"=== Part 12: Multimodal Cold-Start Tower ===\n"
        f"  device={device}, seed={args.seed}, lr={args.lr}, batch_size={args.batch_size}, "
        f"max_epochs={args.max_epochs}, patience={args.patience}",
        flush=True,
    )

    # Load train + validation data ONLY (test_token unread until Task 3).
    seq_data, user_ids = load_val_only_data(args.data_dir)
    items_df = load_authoritative_item_mapping(args.data_dir / "items.parquet")
    movies_csv_path = resolve_movies_csv_path(args.movies_csv)

    # Load and validate frozen Part 8 embedding artifact.
    artifact = load_and_validate_artifact(args.artifact_dir)
    if not np.array_equal(artifact.user_ids, user_ids):
        raise AssertionError("Part 8 artifact user_ids do not align with sequences.parquet")
    if not np.array_equal(artifact.item_ids, items_df["movieId"].to_numpy(dtype=np.int32)):
        raise AssertionError("Part 8 artifact item_ids do not align with items.parquet")
    if artifact.num_items != seq_data.num_items or artifact.num_users != seq_data.num_users:
        raise AssertionError("Part 8 artifact counts do not match sequences.parquet")

    learned_item_matrix = build_padded_item_matrix(artifact.item_embeddings, device)

    # Task 1: Mandatory fail-fast sanity gate over all 162,541 users.
    gate_summary = run_task1_sanity_gate(
        artifact.user_embeddings,
        learned_item_matrix,
        seq_data,
        score_batch_users=args.score_batch_users,
        device=device,
    )

    # Build pure content features (22-dim) and deterministic item split (seed 42).
    content_features, feature_stats = build_item_content_features(
        items_df, args.genre_map_path, movies_csv_path
    )
    item_split, train_counts = split_items_cold_start(
        seq_data.train_tokens,
        seq_data.num_items,
        seed=args.seed,
        min_train_interactions=args.min_train_interactions,
        sim_cold_count=args.sim_cold_count,
    )
    print(
        f"[Item Split (seed={args.seed})] total={item_split.num_items:,}, "
        f"eligible(>={item_split.min_train_interactions})={len(item_split.eligible_tokens):,}, "
        f"warm_train={len(item_split.warm_train_tokens):,}, "
        f"sim_cold={len(item_split.sim_cold_tokens):,}, "
        f"other(<{item_split.min_train_interactions})={len(item_split.other_tokens):,}",
        flush=True,
    )
    print(
        f"[Content Features] dim={feature_stats['input_dim']}, "
        f"parsed_year={feature_stats['parsed_year_items']:,}, "
        f"missing_year={feature_stats['missing_year_items']:,}, "
        f"year_range=[{feature_stats['year_min']}, {feature_stats['year_max']}], "
        f"clipped_low={feature_stats['year_clipped_low']:,}, "
        f"no_genres={feature_stats['no_genres_listed_items']:,}",
        flush=True,
    )

    # Build validation evaluation subset (users whose validation_token is simulated-cold).
    val_subset = build_eval_subset(
        seq_data,
        seq_data.val_tokens,
        item_split.sim_cold_mask,
        include_val_in_history=False,
    )
    val_user_emb_subset = torch.from_numpy(
        artifact.user_embeddings[val_subset.user_indices]
    ).to(device=device, dtype=torch.float32)

    # Task 2: Train cold-start tower & select best checkpoint on validation Row (b) NDCG@10.
    best_tower, train_summary = train_cold_start_tower(
        content_features,
        learned_item_matrix,
        item_split,
        val_subset,
        val_user_emb_subset,
        output_dir=args.output_dir,
        seed=args.seed,
        lr=args.lr,
        batch_size=args.batch_size,
        max_epochs=args.max_epochs,
        patience=args.patience,
        score_batch_users=args.score_batch_users,
        device=device,
    )
    train_summary["validation_results"]["total_users"] = int(seq_data.num_users)

    del val_user_emb_subset
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Task 3: Single test evaluation on frozen selected tower (reads test_token once).
    test_summary = run_task3_test_evaluation(
        best_tower,
        content_features,
        learned_item_matrix,
        item_split,
        train_counts,
        seq_data,
        user_ids,
        data_dir=args.data_dir,
        checkpoint_path=args.checkpoint_path,
        expected_sha256=args.expected_sha256,
        encode_batch_users=args.encode_batch_users,
        score_batch_users=args.score_batch_users,
        device=device,
    )

    total_runtime_s = time.perf_counter() - overall_t0
    git_commit, git_dirty = get_git_provenance(_repo_root)
    payload: dict[str, Any] = {
        "created_at": datetime.datetime.now().astimezone().isoformat(),
        "script": "src/cold_start_tower.py",
        "git_commit": git_commit,
        "git_tracked_dirty": git_dirty,
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "torch_version": torch.__version__,
        "artifact_version": EXPECTED_ARTIFACT_VERSION,
        "seed": args.seed,
        "task1_sanity_gate": gate_summary,
        "content_features": feature_stats,
        "item_split": {
            "seed": item_split.seed,
            "min_train_interactions": item_split.min_train_interactions,
            "total_items": item_split.num_items,
            "eligible_items": int(len(item_split.eligible_tokens)),
            "warm_train_items": int(len(item_split.warm_train_tokens)),
            "simulated_cold_items": int(len(item_split.sim_cold_tokens)),
            "other_items": int(len(item_split.other_tokens)),
        },
        "task2_training": train_summary,
        "task3_test": test_summary,
        "total_runtime_s": float(total_runtime_s),
    }
    summary_path = args.output_dir / f"summary_seed{args.seed}.json"
    _atomic_save_json(summary_path, payload)
    print(
        f"=== Part 12 Complete in {total_runtime_s:.2f}s ===\n"
        f"  Saved checkpoint: {train_summary['checkpoint_path']}\n"
        f"  Saved summary:    {summary_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
