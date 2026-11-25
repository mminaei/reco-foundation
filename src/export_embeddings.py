"""Export versioned item and user embeddings with provenance from Transformer v1."""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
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
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import torch  # noqa: E402

from src.dataset import DEFAULT_DATA_DIR, SequenceData  # noqa: E402
from src.metrics import evaluate_ranking  # noqa: E402
from src.model import RecoFoundationTransformerV1  # noqa: E402
from src.train_v1 import (  # noqa: E402
    DEFAULT_CHECKPOINT_DIR,
    DEFAULT_RESULTS_PATH,
    autocast_ctx,
    load_checkpoint,
    normalize_data_dir,
    sync_device,
)

EXPORT_SCRIPT_NAME = "src/export_embeddings.py"
DEFAULT_ARTIFACT_NAME = "fullattn_fullsoftmax_seed43_20261124"
DEFAULT_OUTPUT_DIR = _repo_root / "artifacts" / "embeddings" / DEFAULT_ARTIFACT_NAME
DEFAULT_CHECKPOINT_PATH = (
    DEFAULT_CHECKPOINT_DIR / "transformer_v1_direct_seed43_fullattn_fullsoftmax.pt"
)
DEFAULT_BATCH_SIZE = 512
DEFAULT_PROBE_MOVIE_IDS = (260, 1, 858)
DEFAULT_TOP_K_NEIGHBORS = 5
HASH_CHUNK_BYTES = 8 * 1024 * 1024
USER_EMBEDDING_DEFINITION = "final transformer hidden state over train history only"

EXPECTED_WINNING_SETTINGS: dict[str, Any] = {
    "mode": "direct",
    "seed": 43,
    "run_tag": "fullattn_fullsoftmax",
    "full_softmax": True,
    "genre_profile": False,
    "best_epoch": 50,
    "trainable_params": 20_777_216,
    "model_config": {
        "num_items": 59_047,
        "embed_dim": 256,
        "max_len": 500,
        "num_layers": 7,
        "num_heads": 8,
        "window_size": 0,
        "dropout": 0.2,
    },
}


def compute_sha256(path: Path) -> str:
    """Compute the SHA-256 hex digest of a file using streaming reads."""
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(HASH_CHUNK_BYTES)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def get_git_provenance(repo_root: Path = _repo_root) -> tuple[str, bool]:
    """Return (HEAD commit SHA, tracked_files_dirty) for repo_root."""
    commit = subprocess.check_output(
        ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
        text=True,
    ).strip()
    tracked_status = subprocess.check_output(
        ["git", "-C", str(repo_root), "status", "--porcelain", "--untracked-files=no"],
        text=True,
    ).strip()
    return commit, bool(tracked_status)


def lookup_results_table_settings(
    results_path: Path,
    checkpoint_path: Path,
) -> str | None:
    """Look up the Key Settings cell matching checkpoint_path in results/transformer_v1.md."""
    if not results_path.is_file():
        return None
    resolved_ckpt = str(checkpoint_path.expanduser().resolve())
    for line in results_path.read_text(encoding="utf-8").splitlines():
        if not line.startswith("| "):
            continue
        parts = [p.strip() for p in line.strip("|").split("|")]
        if len(parts) != 14 or parts[0] in ("Mode", "---"):
            continue
        cell_ckpt = parts[13].strip("`").strip()
        if not cell_ckpt:
            continue
        if str(Path(cell_ckpt).expanduser().resolve()) == resolved_ckpt:
            return parts[2]
    return None


def format_checkpoint_settings(ckpt: dict[str, Any]) -> str:
    """Format a deterministic full settings string from the checkpoint's recorded metadata."""
    cfg = ckpt["model_config"]
    loss_str = "full_softmax" if ckpt.get("full_softmax", False) else "sampled"
    genre_profile_str = "on" if ckpt.get("genre_profile", False) else "off"
    parts = [
        f"mode={ckpt.get('mode')}",
        f"seed={ckpt.get('seed')}",
        f"num_items={cfg['num_items']}",
        f"dim={cfg['embed_dim']}",
        f"max_len={cfg['max_len']}",
        f"layers={cfg['num_layers']}",
        f"heads={cfg['num_heads']}",
        f"window={cfg['window_size']}",
        f"genre_profile={genre_profile_str}",
        f"dropout={cfg['dropout']}",
        f"loss={loss_str}",
        f"best_epoch={ckpt.get('best_epoch')}",
        f"trainable_params={ckpt.get('trainable_params')}",
    ]
    run_tag = str(ckpt.get("run_tag", "")).strip()
    if run_tag:
        parts.append(f"tag={run_tag}")
    if ckpt.get("data_dir") is not None:
        parts.append(f"data_dir={ckpt['data_dir']}")
    return ", ".join(parts)


def validate_checkpoint_settings(
    ckpt: dict[str, Any],
    *,
    expected: dict[str, Any],
    data_dir: Path,
) -> None:
    """Fail fast if any recorded checkpoint field disagrees with expected winning settings."""
    mismatches: list[str] = []

    for key in (
        "mode",
        "seed",
        "run_tag",
        "full_softmax",
        "genre_profile",
        "best_epoch",
        "trainable_params",
    ):
        if key in expected and ckpt.get(key) != expected[key]:
            mismatches.append(f"{key}: got {ckpt.get(key)!r}, expected {expected[key]!r}")

    cfg = ckpt.get("model_config")
    expected_cfg = expected.get("model_config", {})
    if not isinstance(cfg, dict):
        mismatches.append(f"model_config: missing or invalid ({cfg!r})")
    else:
        for cfg_key, cfg_expected in expected_cfg.items():
            if cfg.get(cfg_key) != cfg_expected:
                mismatches.append(
                    f"model_config.{cfg_key}: got {cfg.get(cfg_key)!r}, "
                    f"expected {cfg_expected!r}"
                )
        if bool(cfg.get("use_genre_profile", False)) != bool(
            expected.get("genre_profile", False)
        ):
            mismatches.append(
                f"model_config.use_genre_profile: got {cfg.get('use_genre_profile', False)!r}, "
                f"expected {expected.get('genre_profile', False)!r}"
            )

    ckpt_data_dir = ckpt.get("data_dir")
    if ckpt_data_dir is not None:
        resolved_ckpt_dir = normalize_data_dir(Path(str(ckpt_data_dir)))
        resolved_data_dir = normalize_data_dir(data_dir)
        if resolved_ckpt_dir != resolved_data_dir:
            mismatches.append(
                f"data_dir: got {resolved_ckpt_dir}, expected {resolved_data_dir}"
            )

    if mismatches:
        joined = "; ".join(mismatches)
        raise ValueError(f"Checkpoint metadata does not match expected run: {joined}")


def load_authoritative_item_mapping(items_path: Path) -> pd.DataFrame:
    """Load items.parquet and validate contiguous 1..N token_id to unique movieId mapping."""
    if not items_path.is_file():
        raise FileNotFoundError(f"Authoritative items file not found: {items_path}")
    items = pd.read_parquet(items_path, columns=["token_id", "movieId", "title", "genres"])
    num_items = len(items)
    if num_items == 0:
        raise ValueError(f"items.parquet is empty: {items_path}")

    token_ids = items["token_id"].to_numpy(dtype=np.int64)
    if not np.array_equal(token_ids, np.arange(1, num_items + 1, dtype=np.int64)):
        raise ValueError(
            f"items.parquet token_id column is not contiguous 1..{num_items}"
        )
    if items["movieId"].isna().any():
        raise ValueError("items.parquet contains null movieId values")
    if items["movieId"].duplicated().any():
        raise ValueError("items.parquet contains duplicate movieId values")
    return items


def load_user_ids_and_order(
    sequences_path: Path,
    expected_num_users: int,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Load user_id column from sequences.parquet and return sorted IDs and optional permutation."""
    if not sequences_path.is_file():
        raise FileNotFoundError(f"sequences.parquet not found: {sequences_path}")
    table = pq.read_table(sequences_path, columns=["user_id"])
    raw_user_ids = np.array(
        table["user_id"].to_numpy(zero_copy_only=False), dtype=np.int32, copy=True
    )
    if len(raw_user_ids) != expected_num_users:
        raise ValueError(
            f"sequences.parquet user_id length ({len(raw_user_ids)}) != "
            f"SequenceData.num_users ({expected_num_users})"
        )
    if len(raw_user_ids) == 0:
        raise ValueError("sequences.parquet has zero users")

    is_strictly_ascending = bool(np.all(raw_user_ids[1:] > raw_user_ids[:-1]))
    if is_strictly_ascending:
        return raw_user_ids, None

    order = np.argsort(raw_user_ids, kind="stable")
    sorted_user_ids = raw_user_ids[order]
    if not bool(np.all(sorted_user_ids[1:] > sorted_user_ids[:-1])):
        raise ValueError("sequences.parquet contains duplicate user_id values")
    return sorted_user_ids, order


def reorder_sequence_data(data: SequenceData, order: np.ndarray) -> SequenceData:
    """Return a new SequenceData with users permuted into `order` (ascending userId)."""
    lengths = np.diff(data.train_offsets)
    ordered_lengths = lengths[order]
    new_offsets = np.empty(len(order) + 1, dtype=np.int64)
    new_offsets[0] = 0
    np.cumsum(ordered_lengths, out=new_offsets[1:])

    total_events = int(new_offsets[-1])
    new_tokens = np.empty(total_events, dtype=data.train_tokens.dtype)
    new_ratings = np.empty(total_events, dtype=data.train_ratings.dtype)
    new_gaps = np.empty(total_events, dtype=data.train_gap_buckets.dtype)
    new_profiles = (
        np.empty((total_events, data.num_genres), dtype=np.float32)
        if data.train_genre_profiles is not None
        else None
    )

    for dst_u, src_u_raw in enumerate(order):
        src_u = int(src_u_raw)
        src_s = int(data.train_offsets[src_u])
        src_e = int(data.train_offsets[src_u + 1])
        dst_s = int(new_offsets[dst_u])
        dst_e = int(new_offsets[dst_u + 1])
        new_tokens[dst_s:dst_e] = data.train_tokens[src_s:src_e]
        new_ratings[dst_s:dst_e] = data.train_ratings[src_s:src_e]
        new_gaps[dst_s:dst_e] = data.train_gap_buckets[src_s:src_e]
        if new_profiles is not None and data.train_genre_profiles is not None:
            new_profiles[dst_s:dst_e] = data.train_genre_profiles[src_s:src_e]

    new_test_last_profiles = (
        data.test_last_genre_profiles[order].copy()
        if data.test_last_genre_profiles is not None
        else None
    )

    return SequenceData(
        num_users=len(order),
        num_items=data.num_items,
        train_offsets=new_offsets,
        train_tokens=new_tokens,
        train_ratings=new_ratings,
        train_gap_buckets=new_gaps,
        val_tokens=data.val_tokens[order].copy(),
        val_ratings=data.val_ratings[order].copy(),
        val_gap_buckets=data.val_gap_buckets[order].copy(),
        test_tokens=data.test_tokens[order].copy(),
        sorted_history_tokens=np.empty(0, dtype=np.int32),
        train_genre_profiles=new_profiles,
        test_last_genre_profiles=new_test_last_profiles,
    )


def extract_item_embeddings(model: RecoFoundationTransformerV1) -> np.ndarray:
    """Extract raw item embeddings for tokens 1..num_items (excluding padding row 0)."""
    weight = model.item_emb.weight.detach()
    expected_shape = (model.num_items + 1, model.embed_dim)
    if tuple(weight.shape) != expected_shape:
        raise ValueError(
            f"Unexpected item_emb.weight shape {tuple(weight.shape)}, expected {expected_shape}"
        )
    item_emb = (
        weight[1:]
        .to(device="cpu", dtype=torch.float32)
        .contiguous()
        .numpy()
        .copy()
    )
    return item_emb


@torch.no_grad()
def extract_user_embeddings(
    model: RecoFoundationTransformerV1,
    data: SequenceData,
    *,
    device: torch.device,
    use_bf16: bool,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Run batched eval inference over train histories only and return raw final hidden states.

    Uses SequenceData.get_eval_batch(..., split='val', max_len=model.max_len), which feeds
    each user's left-padded train sequence (full history minus validation and test items,
    truncated to the most recent max_len events) and never accesses validation or test items.
    """
    if batch_size < 1:
        raise ValueError(f"batch_size must be positive, got {batch_size}")

    model.eval()
    num_users = data.num_users
    embed_dim = model.embed_dim
    max_len = model.max_len

    user_embeddings = np.empty((num_users, embed_dim), dtype=np.float32)
    user_event_counts = np.empty((num_users,), dtype=np.int32)
    val_leak_count = 0
    test_leak_count = 0

    raw_train_lengths = np.diff(data.train_offsets)
    expected_used_counts = np.minimum(raw_train_lengths, max_len).astype(np.int32)

    for start in range(0, num_users, batch_size):
        end = min(start + batch_size, num_users)
        if model.use_genre_profile:
            tokens, ratings, gap_buckets, genre_profiles = data.get_eval_batch(
                start,
                end,
                split="val",
                max_len=max_len,
                include_genre_profiles=True,
            )
        else:
            tokens, ratings, gap_buckets = data.get_eval_batch(
                start,
                end,
                split="val",
                max_len=max_len,
            )
            genre_profiles = None

        # Verify left-padding invariant: every user has at least 1 train event at position -1,
        # and padding (0) never appears after a non-padding token.
        tokens_np = tokens.numpy()
        non_pad_mask = tokens_np != 0
        if not bool(non_pad_mask[:, -1].all()):
            bad_rows = np.flatnonzero(~non_pad_mask[:, -1]) + start
            raise ValueError(
                f"Encountered empty train history at user row(s) {bad_rows[:5].tolist()}"
            )
        # Left-padded means non_pad_mask is monotonically non-decreasing along time.
        if bool((non_pad_mask[:, :-1] & ~non_pad_mask[:, 1:]).any()):
            raise ValueError(
                f"Non-left-padded sequence encountered in batch [{start}:{end}]"
            )

        batch_counts = non_pad_mask.sum(axis=1, dtype=np.int32)
        if not np.array_equal(batch_counts, expected_used_counts[start:end]):
            raise AssertionError(
                f"Batch non-padding counts diverged from expected train counts in [{start}:{end}]"
            )

        # Exhaustive per-user leakage check against held-out validation and test tokens.
        val_toks = data.val_tokens[start:end, None]
        test_toks = data.test_tokens[start:end, None]
        val_hits = int((tokens_np == val_toks).any(axis=1).sum())
        test_hits = int((tokens_np == test_toks).any(axis=1).sum())
        val_leak_count += val_hits
        test_leak_count += test_hits
        if val_hits or test_hits:
            raise AssertionError(
                f"Held-out token leakage detected in batch [{start}:{end}]: "
                f"val_hits={val_hits}, test_hits={test_hits}"
            )

        tokens_dev = tokens.to(device, non_blocking=True)
        ratings_dev = ratings.to(device, non_blocking=True)
        gaps_dev = gap_buckets.to(device, non_blocking=True)
        profiles_dev = (
            genre_profiles.to(device, non_blocking=True)
            if genre_profiles is not None
            else None
        )

        with autocast_ctx(device, use_bf16):
            hidden = model.encode(
                tokens_dev,
                ratings_dev,
                gaps_dev,
                genre_profiles=profiles_dev,
            )
            # Last non-padding position is -1 because sequences are strictly left-padded.
            h_last = hidden[:, -1, :]

        user_embeddings[start:end] = h_last.float().cpu().numpy()
        user_event_counts[start:end] = batch_counts

    sync_device(device)
    leakage_stats = {
        "users_checked": num_users,
        "val_token_collisions": val_leak_count,
        "test_token_collisions": test_leak_count,
        "users_truncated_to_max_len": int((raw_train_lengths > max_len).sum()),
        "raw_train_len_min": int(raw_train_lengths.min()),
        "raw_train_len_max": int(raw_train_lengths.max()),
        "used_train_len_min": int(user_event_counts.min()),
        "used_train_len_max": int(user_event_counts.max()),
    }
    return user_embeddings, user_event_counts, leakage_stats


def atomic_save_npy(path: Path, array: np.ndarray) -> None:
    """Save a NumPy array atomically via a sibling temporary file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp")
    with tmp_path.open("wb") as f:
        np.save(f, array)
    os.replace(tmp_path, path)


def atomic_save_json(path: Path, payload: dict[str, Any]) -> None:
    """Save formatted JSON atomically via a sibling temporary file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp")
    tmp_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_path, path)


def compute_norm_stats(embeddings: np.ndarray) -> dict[str, float]:
    """Compute row-wise L2 norm min, mean, and max in float64."""
    norms = np.linalg.norm(embeddings.astype(np.float64), axis=1)
    return {
        "min": float(norms.min()),
        "mean": float(norms.mean()),
        "max": float(norms.max()),
    }


def cosine_nearest_neighbors(
    item_embeddings: np.ndarray,
    item_ids: np.ndarray,
    items_df: pd.DataFrame,
    query_movie_id: int,
    *,
    top_k: int = DEFAULT_TOP_K_NEIGHBORS,
) -> dict[str, Any]:
    """Return top_k cosine nearest neighbors (excluding self) for query_movie_id."""
    matches = np.flatnonzero(item_ids == query_movie_id)
    if len(matches) != 1:
        raise ValueError(
            f"Expected exactly one row for movieId={query_movie_id}, found {len(matches)}"
        )
    query_idx = int(matches[0])

    emb_f64 = item_embeddings.astype(np.float64)
    norms = np.linalg.norm(emb_f64, axis=1)
    query_norm = float(norms[query_idx])
    if query_norm == 0.0:
        raise ValueError(f"Query movieId={query_movie_id} has zero embedding norm")

    sims = (emb_f64 @ emb_f64[query_idx]) / np.maximum(norms * query_norm, 1e-12)
    sims[norms == 0.0] = -np.inf
    sims[query_idx] = -np.inf

    k = min(top_k, len(item_ids) - 1)
    top_indices = np.argpartition(sims, -k)[-k:]
    top_indices = top_indices[np.argsort(sims[top_indices])[::-1]]

    titles = items_df["title"].to_numpy()
    genres = items_df["genres"].to_numpy()
    token_ids = items_df["token_id"].to_numpy(dtype=np.int32)

    neighbors = [
        {
            "rank": rank,
            "cosine": float(sims[idx]),
            "movieId": int(item_ids[idx]),
            "token_id": int(token_ids[idx]),
            "title": str(titles[idx]),
            "genres": str(genres[idx]),
        }
        for rank, idx in enumerate(top_indices, start=1)
    ]
    return {
        "query": {
            "movieId": int(item_ids[query_idx]),
            "token_id": int(token_ids[query_idx]),
            "title": str(titles[query_idx]),
            "genres": str(genres[query_idx]),
        },
        "neighbors": neighbors,
    }


def verify_exported_artifact(
    output_dir: Path,
    *,
    data_dir: Path,
    probe_movie_ids: tuple[int, ...] = DEFAULT_PROBE_MOVIE_IDS,
    top_k: int = DEFAULT_TOP_K_NEIGHBORS,
    verify_val_ranking: bool = True,
    eval_batch_size: int = DEFAULT_BATCH_SIZE,
) -> dict[str, Any]:
    """Reload saved artifact fresh from disk and run all integrity, alignment, and probe checks."""
    manifest_path = output_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"manifest.json not found in {output_dir}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    item_embeddings = np.load(output_dir / "item_embeddings.npy")
    user_embeddings = np.load(output_dir / "user_embeddings.npy")
    item_ids = np.load(output_dir / "item_ids.npy")
    user_ids = np.load(output_dir / "user_ids.npy")
    user_event_counts = np.load(output_dir / "user_event_counts.npy")

    expected_items = int(manifest["counts"]["num_items"])
    expected_users = int(manifest["counts"]["num_users"])
    embed_dim = int(manifest["checkpoint"]["metadata"]["model_config"]["embed_dim"])
    max_len = int(manifest["checkpoint"]["metadata"]["model_config"]["max_len"])

    loaded_arrays: dict[str, tuple[np.ndarray, tuple[int, ...], str]] = {
        "item_embeddings.npy": (item_embeddings, (expected_items, embed_dim), "float32"),
        "user_embeddings.npy": (user_embeddings, (expected_users, embed_dim), "float32"),
        "item_ids.npy": (item_ids, (expected_items,), "int32"),
        "user_ids.npy": (user_ids, (expected_users,), "int32"),
        "user_event_counts.npy": (user_event_counts, (expected_users,), "int32"),
    }

    for filename, (arr, exp_shape, exp_dtype) in loaded_arrays.items():
        if tuple(arr.shape) != exp_shape:
            raise AssertionError(
                f"{filename} shape {tuple(arr.shape)} != expected {exp_shape}"
            )
        if str(arr.dtype) != exp_dtype:
            raise AssertionError(
                f"{filename} dtype {arr.dtype} != expected {exp_dtype}"
            )
        meta = manifest["arrays"][filename]
        if tuple(meta["shape"]) != exp_shape or meta["dtype"] != exp_dtype:
            raise AssertionError(f"Manifest entry mismatch for {filename}: {meta}")
        disk_path = output_dir / filename
        if disk_path.stat().st_size != int(meta["size_bytes"]):
            raise AssertionError(
                f"{filename} size {disk_path.stat().st_size} != manifest {meta['size_bytes']}"
            )
        if "sha256" in meta and compute_sha256(disk_path) != meta["sha256"]:
            raise AssertionError(f"{filename} sha256 does not match manifest")

    item_nans = int(np.isnan(item_embeddings).sum())
    item_infs = int(np.isinf(item_embeddings).sum())
    user_nans = int(np.isnan(user_embeddings).sum())
    user_infs = int(np.isinf(user_embeddings).sum())
    if item_nans or item_infs or user_nans or user_infs:
        raise AssertionError(
            f"Non-finite values found: item(nan={item_nans}, inf={item_infs}), "
            f"user(nan={user_nans}, inf={user_infs})"
        )

    unique_item_ids = int(len(np.unique(item_ids)))
    unique_user_ids = int(len(np.unique(user_ids)))
    if unique_item_ids != expected_items:
        raise AssertionError(
            f"item_ids unique count {unique_item_ids} != expected {expected_items}"
        )
    if unique_user_ids != expected_users:
        raise AssertionError(
            f"user_ids unique count {unique_user_ids} != expected {expected_users}"
        )
    if not bool(np.all(user_ids[1:] > user_ids[:-1])):
        raise AssertionError("user_ids is not strictly ascending")

    items_df = load_authoritative_item_mapping(data_dir / "items.parquet")
    expected_movie_ids = items_df["movieId"].to_numpy(dtype=np.int32)
    if not np.array_equal(item_ids, expected_movie_ids):
        raise AssertionError("Reloaded item_ids does not match items.parquet movieId order")

    seq_data = SequenceData.load(data_dir)
    expected_sorted_uids, order = load_user_ids_and_order(
        data_dir / "sequences.parquet", seq_data.num_users
    )
    if order is not None:
        seq_data = reorder_sequence_data(seq_data, order)
    if not np.array_equal(user_ids, expected_sorted_uids):
        raise AssertionError(
            "Reloaded user_ids does not match ascending sequences.parquet user_id order"
        )

    raw_train_lengths = np.diff(seq_data.train_offsets)
    expected_counts = np.minimum(raw_train_lengths, max_len).astype(np.int32)
    if not np.array_equal(user_event_counts, expected_counts):
        raise AssertionError(
            "Reloaded user_event_counts does not match min(len(train_tokens), max_len)"
        )

    item_norms = compute_norm_stats(item_embeddings)
    user_norms = compute_norm_stats(user_embeddings)

    probes = [
        cosine_nearest_neighbors(
            item_embeddings,
            item_ids,
            items_df,
            mid,
            top_k=top_k,
        )
        for mid in probe_movie_ids
    ]

    val_ranking_check: dict[str, Any] | None = None
    if verify_val_ranking:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        item_table_t = torch.zeros(
            (expected_items + 1, embed_dim), dtype=torch.float32, device=device
        )
        item_table_t[1:] = torch.from_numpy(item_embeddings).to(device)

        @torch.no_grad()
        def exported_val_score_fn(start: int, end: int) -> torch.Tensor:
            u_batch = torch.from_numpy(user_embeddings[start:end]).to(device)
            return torch.matmul(u_batch, item_table_t.T)

        val_inputs = seq_data.get_eval_inputs("val")
        recomputed = evaluate_ranking(
            exported_val_score_fn,
            val_inputs["targets"],
            val_inputs["history_offsets"],
            val_inputs["history_tokens"],
            batch_size=eval_batch_size,
            k=10,
        )
        ckpt_val = manifest["checkpoint"]["metadata"].get("best_val_metrics")
        ndcg_diff = (
            abs(recomputed["ndcg@10"] - float(ckpt_val["ndcg@10"]))
            if isinstance(ckpt_val, dict) and "ndcg@10" in ckpt_val
            else None
        )
        if ndcg_diff is not None and ndcg_diff > 1e-4:
            raise AssertionError(
                f"Exported embedding val NDCG@10 ({recomputed['ndcg@10']:.6f}) "
                f"diverged from checkpoint ({float(ckpt_val['ndcg@10']):.6f}, diff={ndcg_diff:.2e})"
            )
        val_ranking_check = {
            "recomputed": recomputed,
            "checkpoint_best_val": ckpt_val,
            "ndcg10_abs_diff": ndcg_diff,
        }

    return {
        "shapes": {name: list(arr.shape) for name, (arr, _, _) in loaded_arrays.items()},
        "dtypes": {name: str(arr.dtype) for name, (arr, _, _) in loaded_arrays.items()},
        "non_finite": {
            "item_nan": item_nans,
            "item_inf": item_infs,
            "user_nan": user_nans,
            "user_inf": user_infs,
        },
        "item_norm_stats": item_norms,
        "user_norm_stats": user_norms,
        "unique_item_ids": unique_item_ids,
        "unique_user_ids": unique_user_ids,
        "user_event_counts_stats": {
            "min": int(user_event_counts.min()),
            "mean": float(user_event_counts.mean()),
            "max": int(user_event_counts.max()),
            "raw_train_min": int(raw_train_lengths.min()),
            "raw_train_mean": float(raw_train_lengths.mean()),
            "raw_train_max": int(raw_train_lengths.max()),
            "users_truncated_to_max_len": int((raw_train_lengths > max_len).sum()),
        },
        "probes": probes,
        "val_ranking_check": val_ranking_check,
    }


def print_verification_report(
    output_dir: Path,
    report: dict[str, Any],
    leakage_stats: dict[str, int] | None = None,
) -> None:
    """Print human-readable verification output."""
    print("\n=== Embedding Export Verification ===")
    print(f"Artifact directory: {output_dir}")
    print("Shapes and dtypes (reloaded fresh):")
    for fname in (
        "item_embeddings.npy",
        "user_embeddings.npy",
        "item_ids.npy",
        "user_ids.npy",
        "user_event_counts.npy",
    ):
        size_bytes = (output_dir / fname).stat().st_size
        print(
            f"  {fname:24s} shape={tuple(report['shapes'][fname])!s:14s} "
            f"dtype={report['dtypes'][fname]:8s} size={size_bytes:,} bytes"
        )
    manifest_size = (output_dir / "manifest.json").stat().st_size
    print(f"  {'manifest.json':24s} size={manifest_size:,} bytes")

    nf = report["non_finite"]
    print(
        f"Non-finite check: item_embeddings(nan={nf['item_nan']}, inf={nf['item_inf']}), "
        f"user_embeddings(nan={nf['user_nan']}, inf={nf['user_inf']})"
    )

    inorm = report["item_norm_stats"]
    unorm = report["user_norm_stats"]
    print(
        f"Item embedding L2 norms: min={inorm['min']:.6f}, "
        f"mean={inorm['mean']:.6f}, max={inorm['max']:.6f}"
    )
    print(
        f"User embedding L2 norms: min={unorm['min']:.6f}, "
        f"mean={unorm['mean']:.6f}, max={unorm['max']:.6f}"
    )
    print(
        f"Reload & alignment check: unique item_ids={report['unique_item_ids']:,}, "
        f"unique user_ids={report['unique_user_ids']:,} (strictly ascending, matches parquet)"
    )
    cnt = report["user_event_counts_stats"]
    print(
        f"User event counts (fed to model, capped at max_len): "
        f"min={cnt['min']}, mean={cnt['mean']:.2f}, max={cnt['max']} "
        f"(raw train history: min={cnt['raw_train_min']}, mean={cnt['raw_train_mean']:.2f}, "
        f"max={cnt['raw_train_max']}, users_truncated={cnt['users_truncated_to_max_len']:,})"
    )

    if leakage_stats is not None:
        print(
            "Leakage check (by construction via SequenceData.get_eval_batch(split='val') "
            "+ exhaustive per-user scan): "
            f"users_checked={leakage_stats['users_checked']:,}, "
            f"val_token_collisions={leakage_stats['val_token_collisions']}, "
            f"test_token_collisions={leakage_stats['test_token_collisions']}"
        )

    val_check = report.get("val_ranking_check")
    if val_check is not None:
        rec = val_check["recomputed"]
        diff = val_check["ndcg10_abs_diff"]
        diff_str = f", abs_diff_vs_ckpt={diff:.2e}" if diff is not None else ""
        print(
            "Reloaded embeddings val-split ranking cross-check: "
            f"HR@10={rec['hr@10']:.6f}, NDCG@10={rec['ndcg@10']:.6f}, "
            f"MRR@10={rec['mrr@10']:.6f}{diff_str}"
        )

    print("\nQualitative cosine nearest-neighbor probe (top 5, excluding self):")
    for entry in report["probes"]:
        q = entry["query"]
        print(
            f"\n  Query: movieId={q['movieId']} (token={q['token_id']}) | "
            f"{q['title']} [{q['genres']}]"
        )
        for nb in entry["neighbors"]:
            print(
                f"    {nb['rank']}. cos={nb['cosine']:.4f} | movieId={nb['movieId']:6d} "
                f"(token={nb['token_id']:5d}) | {nb['title']} [{nb['genres']}]"
            )


def export_embeddings(
    *,
    checkpoint_path: Path,
    data_dir: Path,
    output_dir: Path,
    batch_size: int = DEFAULT_BATCH_SIZE,
    precision: str = "bf16",
    expected_settings: dict[str, Any] | None = EXPECTED_WINNING_SETTINGS,
    results_path: Path = DEFAULT_RESULTS_PATH,
    probe_movie_ids: tuple[int, ...] = DEFAULT_PROBE_MOVIE_IDS,
    verify_val_ranking: bool = True,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, int]]:
    """Run full validated embedding export, write manifest, and verify saved files."""
    checkpoint_path = Path(checkpoint_path).expanduser().resolve()
    data_dir = normalize_data_dir(data_dir)
    output_dir = Path(output_dir).expanduser().resolve()

    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Winning checkpoint not found at {checkpoint_path}; refusing to substitute."
        )

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = (
        device.type == "cuda"
        and precision == "bf16"
        and torch.cuda.is_bf16_supported()
    )

    model, ckpt = load_checkpoint(checkpoint_path, device)
    if expected_settings is not None:
        validate_checkpoint_settings(
            ckpt,
            expected=expected_settings,
            data_dir=data_dir,
        )

    items_path = data_dir / "items.parquet"
    sequences_path = data_dir / "sequences.parquet"
    items_df = load_authoritative_item_mapping(items_path)
    if len(items_df) != model.num_items:
        raise ValueError(
            f"items.parquet row count ({len(items_df)}) != model.num_items ({model.num_items})"
        )

    seq_data = SequenceData.load(
        data_dir,
        include_genre_profiles=model.use_genre_profile,
    )
    if seq_data.num_items != model.num_items:
        raise ValueError(
            f"SequenceData.num_items ({seq_data.num_items}) != model.num_items ({model.num_items})"
        )
    user_ids, order = load_user_ids_and_order(sequences_path, seq_data.num_users)
    if order is not None:
        seq_data = reorder_sequence_data(seq_data, order)

    item_ids = items_df["movieId"].to_numpy(dtype=np.int32, copy=True)
    item_embeddings = extract_item_embeddings(model)
    user_embeddings, user_event_counts, leakage_stats = extract_user_embeddings(
        model,
        seq_data,
        device=device,
        use_bf16=use_bf16,
        batch_size=batch_size,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    arrays_to_save: dict[str, np.ndarray] = {
        "item_embeddings.npy": item_embeddings,
        "user_embeddings.npy": user_embeddings,
        "item_ids.npy": item_ids,
        "user_ids.npy": user_ids,
        "user_event_counts.npy": user_event_counts,
    }
    arrays_manifest: dict[str, dict[str, Any]] = {}
    for fname, arr in arrays_to_save.items():
        fpath = output_dir / fname
        atomic_save_npy(fpath, arr)
        arrays_manifest[fname] = {
            "shape": list(arr.shape),
            "dtype": str(arr.dtype),
            "size_bytes": int(fpath.stat().st_size),
            "sha256": compute_sha256(fpath),
        }

    git_commit, git_tracked_dirty = get_git_provenance(_repo_root)
    ckpt_sha256 = compute_sha256(checkpoint_path)
    sequences_sha256 = compute_sha256(sequences_path)
    items_sha256 = compute_sha256(items_path)
    ckpt_settings_str = format_checkpoint_settings(ckpt)
    results_table_settings = lookup_results_table_settings(results_path, checkpoint_path)

    ckpt_metadata = {
        k: v for k, v in ckpt.items() if k != "model_state_dict"
    }
    device_name = (
        torch.cuda.get_device_name(device)
        if device.type == "cuda"
        else "CPU"
    )
    created_at = datetime.datetime.now().astimezone().isoformat()

    manifest: dict[str, Any] = {
        "artifact_version": output_dir.name,
        "created_at": created_at,
        "export_script": EXPORT_SCRIPT_NAME,
        "git_commit": git_commit,
        "git_tracked_dirty": git_tracked_dirty,
        "checkpoint": {
            "path": str(checkpoint_path),
            "sha256": ckpt_sha256,
            "settings": ckpt_settings_str,
            "results_table_settings": results_table_settings,
            "metadata": ckpt_metadata,
        },
        "data_fingerprints": {
            "data_dir": str(data_dir),
            "sequences_parquet": {
                "path": str(sequences_path),
                "sha256": sequences_sha256,
            },
            "items_parquet": {
                "path": str(items_path),
                "sha256": items_sha256,
            },
        },
        "counts": {
            "num_items": int(len(item_ids)),
            "num_users": int(len(user_ids)),
        },
        "definitions": {
            "item_embedding": (
                f"model.item_emb.weight rows for tokens 1..{len(item_ids)} "
                "(row 0 padding excluded), raw float32, aligned with items.parquet movieId"
            ),
            "user_embedding": USER_EMBEDDING_DEFINITION,
            "user_event_counts": (
                f"number of non-padding train events fed to the transformer per user "
                f"(min(len(train_tokens), max_len={model.max_len})), aligned with ascending userId"
            ),
        },
        "inference": {
            "device": device_name,
            "autocast_precision": "bf16" if use_bf16 else "fp32",
            "batch_size": int(batch_size),
            "max_len": int(model.max_len),
            "normalized": False,
            "user_ordering": "ascending_user_id",
            "users_truncated_to_max_len": leakage_stats["users_truncated_to_max_len"],
        },
        "arrays": arrays_manifest,
    }
    atomic_save_json(output_dir / "manifest.json", manifest)

    elapsed_s = time.perf_counter() - t0
    print(
        f"Exported {len(item_ids):,} item embeddings and {len(user_ids):,} user embeddings "
        f"on {device_name} ({'bf16' if use_bf16 else 'fp32'}) in {elapsed_s:.2f}s -> {output_dir}"
    )

    verification = verify_exported_artifact(
        output_dir,
        data_dir=data_dir,
        probe_movie_ids=probe_movie_ids,
        verify_val_ranking=verify_val_ranking,
        eval_batch_size=batch_size,
    )
    print_verification_report(output_dir, verification, leakage_stats=leakage_stats)
    return manifest, verification, leakage_stats


def run_unit_tests() -> None:
    """Run synthetic self-contained unit tests for export, validation, ordering, and leakage guards."""
    torch.manual_seed(0)

    # 1. Checkpoint validation rejects mismatched settings instead of silently exporting.
    good_ckpt: dict[str, Any] = {
        "mode": "direct",
        "seed": 43,
        "run_tag": "fullattn_fullsoftmax",
        "full_softmax": True,
        "genre_profile": False,
        "best_epoch": 50,
        "trainable_params": 20_777_216,
        "model_config": dict(EXPECTED_WINNING_SETTINGS["model_config"]),
    }
    validate_checkpoint_settings(
        good_ckpt, expected=EXPECTED_WINNING_SETTINGS, data_dir=DEFAULT_DATA_DIR
    )
    for bad_key, bad_val in (
        ("mode", "multiscale"),
        ("seed", 42),
        ("run_tag", "fullattn"),
        ("full_softmax", False),
        ("genre_profile", True),
        ("best_epoch", 49),
    ):
        bad_ckpt = dict(good_ckpt)
        bad_ckpt[bad_key] = bad_val
        try:
            validate_checkpoint_settings(
                bad_ckpt, expected=EXPECTED_WINNING_SETTINGS, data_dir=DEFAULT_DATA_DIR
            )
        except ValueError:
            pass
        else:
            raise AssertionError(
                f"validate_checkpoint_settings failed to reject {bad_key}={bad_val!r}"
            )

    bad_window_ckpt = dict(good_ckpt)
    bad_window_ckpt["model_config"] = dict(good_ckpt["model_config"], window_size=128)
    try:
        validate_checkpoint_settings(
            bad_window_ckpt, expected=EXPECTED_WINNING_SETTINGS, data_dir=DEFAULT_DATA_DIR
        )
    except ValueError:
        pass
    else:
        raise AssertionError("validate_checkpoint_settings failed to reject window_size=128")

    # 2. Synthetic end-to-end export with unsorted user_ids, truncation > max_len,
    #    padding row exclusion, cosine probe self-exclusion, and leakage guard.
    with tempfile.TemporaryDirectory() as tmp_str:
        tmp = Path(tmp_str)
        data_dir = tmp / "data"
        data_dir.mkdir()
        out_dir = tmp / "artifact"
        ckpt_path = tmp / "tiny.pt"

        num_items = 10
        embed_dim = 16
        max_len = 6
        model = RecoFoundationTransformerV1(
            num_items=num_items,
            embed_dim=embed_dim,
            max_len=max_len,
            num_layers=1,
            num_heads=4,
            window_size=0,
            dropout=0.0,
        )
        # Give item embeddings distinct known rows; poison row 0 so accidental inclusion is caught.
        with torch.no_grad():
            model.item_emb.weight.zero_()
            model.item_emb.weight[0].fill_(999.0)
            for tid in range(1, num_items + 1):
                model.item_emb.weight[tid, tid % embed_dim] = 1.0
                model.item_emb.weight[tid, (tid + 1) % embed_dim] = 0.5
            # Make token 2 almost identical to token 1 for deterministic top-1 neighbor check.
            model.item_emb.weight[2].copy_(model.item_emb.weight[1] * 0.99)
            model.item_emb.weight[2, -1] = 0.01

        items_df = pd.DataFrame(
            {
                "token_id": np.arange(1, num_items + 1, dtype=np.int32),
                "movieId": np.arange(100, 100 + num_items, dtype=np.int32),
                "title": [f"Movie {i}" for i in range(1, num_items + 1)],
                "genres": ["Drama"] * num_items,
            }
        )
        items_df.to_parquet(data_dir / "items.parquet", index=False)

        # Unsorted user IDs [30, 10, 20]; user 10 has 8 train events (> max_len=6).
        seq_table = pa.table(
            {
                "user_id": pa.array([30, 10, 20], type=pa.int32()),
                "train_tokens": pa.array(
                    [[1, 2, 3], [1, 2, 3, 4, 5, 6, 7, 8], [4, 5]],
                    type=pa.list_(pa.int32()),
                ),
                "train_ratings": pa.array(
                    [[4.0, 5.0, 3.5], [4.0] * 8, [3.0, 4.5]],
                    type=pa.list_(pa.float32()),
                ),
                "train_gap_buckets": pa.array(
                    [[0, 1, 2], [0, 1, 1, 2, 2, 3, 3, 4], [0, 2]],
                    type=pa.list_(pa.int8()),
                ),
                "validation_token": pa.array([9, 9, 9], type=pa.int32()),
                "validation_rating": pa.array([4.0, 4.0, 4.0], type=pa.float32()),
                "validation_gap_bucket": pa.array([1, 1, 1], type=pa.int8()),
                "test_token": pa.array([10, 10, 10], type=pa.int32()),
            }
        )
        pq.write_table(seq_table, data_dir / "sequences.parquet")

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "model_config": model.config_dict(),
                "mode": "direct",
                "seed": 43,
                "full_softmax": True,
                "genre_profile": False,
                "run_tag": "unit_test",
                "best_epoch": 1,
                "best_val_metrics": None,
                "trainable_params": model.count_trainable_parameters(),
            },
            ckpt_path,
        )

        manifest, report, leakage = export_embeddings(
            checkpoint_path=ckpt_path,
            data_dir=data_dir,
            output_dir=out_dir,
            batch_size=2,
            precision="fp32",
            expected_settings=None,
            probe_movie_ids=(100,),
            verify_val_ranking=False,
        )

        exported_uids = np.load(out_dir / "user_ids.npy")
        exported_counts = np.load(out_dir / "user_event_counts.npy")
        exported_items = np.load(out_dir / "item_embeddings.npy")
        exported_users = np.load(out_dir / "user_embeddings.npy")

        assert exported_uids.tolist() == [10, 20, 30], f"Unexpected user order: {exported_uids}"
        # User 10 truncated 8 -> 6, user 20 has 2, user 30 has 3.
        assert exported_counts.tolist() == [6, 2, 3], f"Unexpected counts: {exported_counts}"
        assert exported_items.shape == (num_items, embed_dim)
        assert float(np.max(np.abs(exported_items))) < 10.0, "Padding row 0 leaked into item_embeddings"
        assert leakage["val_token_collisions"] == 0 and leakage["test_token_collisions"] == 0
        assert manifest["definitions"]["user_embedding"] == USER_EMBEDDING_DEFINITION

        # Verify user 20's exported vector matches direct model.encode on [4, 5] only.
        model.eval()
        with torch.no_grad():
            tok = torch.tensor([[0, 0, 0, 0, 4, 5]], dtype=torch.long)
            rat = torch.tensor([[0.0, 0.0, 0.0, 0.0, 3.0, 4.5]], dtype=torch.float32)
            gap = torch.tensor([[0, 0, 0, 0, 0, 2]], dtype=torch.long)
            expected_u20 = model.encode(tok, rat, gap)[0, -1].numpy()
        assert np.allclose(exported_users[1], expected_u20, atol=1e-6)

        # Verify cosine probe excluded self (movieId 100) and found movieId 101 first.
        probe_neighbors = report["probes"][0]["neighbors"]
        assert all(nb["movieId"] != 100 for nb in probe_neighbors)
        assert probe_neighbors[0]["movieId"] == 101

        # 3. Leakage detector raises AssertionError if validation token appears in train_tokens.
        leaky_table = pa.table(
            {
                "user_id": pa.array([1], type=pa.int32()),
                "train_tokens": pa.array([[1, 2, 9]], type=pa.list_(pa.int32())),
                "train_ratings": pa.array([[4.0, 4.0, 4.0]], type=pa.list_(pa.float32())),
                "train_gap_buckets": pa.array([[0, 1, 1]], type=pa.list_(pa.int8())),
                "validation_token": pa.array([9], type=pa.int32()),
                "validation_rating": pa.array([4.0], type=pa.float32()),
                "validation_gap_bucket": pa.array([1], type=pa.int8()),
                "test_token": pa.array([10], type=pa.int32()),
            }
        )
        pq.write_table(leaky_table, data_dir / "sequences.parquet")
        leaky_data = SequenceData.load(data_dir)
        try:
            extract_user_embeddings(
                model,
                leaky_data,
                device=torch.device("cpu"),
                use_bf16=False,
                batch_size=1,
            )
        except AssertionError:
            pass
        else:
            raise AssertionError("extract_user_embeddings failed to catch val token leakage")

    print("All export_embeddings unit tests passed.")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_CHECKPOINT_PATH,
        help="Path to the winning Transformer v1 checkpoint (.pt).",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Processed Protocol A data directory containing items.parquet and sequences.parquet.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Versioned artifact directory to write .npy files and manifest.json.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help="Inference batch size for user embedding extraction (default: 512).",
    )
    parser.add_argument(
        "--precision",
        type=str,
        choices=["bf16", "fp32"],
        default="bf16",
        help="CUDA autocast precision (default: bf16, matching training eval).",
    )
    parser.add_argument(
        "--probe-movie-ids",
        type=int,
        nargs="+",
        default=list(DEFAULT_PROBE_MOVIE_IDS),
        help="MovieLens movieIds for the cosine nearest-neighbor qualitative probe.",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Skip export and run verification + probes on an existing --output-dir.",
    )
    parser.add_argument(
        "--skip-val-ranking-check",
        action="store_true",
        help="Skip full-catalog validation ranking cross-check during verification.",
    )
    parser.add_argument(
        "--run-unit-tests",
        action="store_true",
        help="Run self-contained synthetic unit tests and exit.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.run_unit_tests:
        run_unit_tests()
        return

    if args.verify_only:
        output_dir = args.output_dir.expanduser().resolve()
        data_dir = normalize_data_dir(args.data_dir)
        report = verify_exported_artifact(
            output_dir,
            data_dir=data_dir,
            probe_movie_ids=tuple(args.probe_movie_ids),
            verify_val_ranking=not args.skip_val_ranking_check,
            eval_batch_size=args.batch_size,
        )
        print_verification_report(output_dir, report)
        return

    export_embeddings(
        checkpoint_path=args.checkpoint,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        precision=args.precision,
        expected_settings=EXPECTED_WINNING_SETTINGS,
        probe_movie_ids=tuple(args.probe_movie_ids),
        verify_val_ranking=not args.skip_val_ranking_check,
    )


if __name__ == "__main__":
    main()
