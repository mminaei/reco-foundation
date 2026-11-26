"""Pattern C (Fine-Tune the Foundation Backbone and Use It Directly) on MovieLens 25M.

Implements Netflix integration Pattern 3 (Pattern C) under Protocol A (162,541 users,
59,047 items, token 0 reserved for padding, leave-last-2-out by time train -> val -> test):
  - Task 1: Load the winning Transformer v1 checkpoint (seed 43, full attention, full
    softmax, best epoch 50) and run a mandatory fail-fast sanity gate reproducing full
    validation metrics (HR@10 0.348687, NDCG@10 0.211680, MRR@10 0.169642) within 1e-6.
  - Task 2: Fine-tune the backbone directly on the validation task (one example per user:
    context = train history truncated to last 500 events with ratings & gap buckets,
    target = validation item, loss = full softmax CE over tokens 1..59047 at the final
    position). Uses Part 9's exact seed-42 user split (152,541 fine-tune / 10,000 holdout),
    predeclared learning rates (1e-4 and 2e-5), Adam, up to 5 epochs each, patience 2 on
    holdout validation-task NDCG@10. Test data is never read in Tasks 1-2.
  - Task 3: Single Protocol A test evaluation on the selected fine-tuned checkpoint
    (context = train + validation item with its recorded rating and gap bucket, target =
    test item, full catalog, history masked via src/metrics.py), plus interleaved
    batch-size-1 GPU latency benchmark (500 users) against the unmodified E2E reference.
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
import os  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from src.dataset import DEFAULT_DATA_DIR, DEFAULT_MAX_LEN, SequenceData  # noqa: E402
from src.export_embeddings import (  # noqa: E402
    DEFAULT_CHECKPOINT_PATH,
    EXPECTED_WINNING_SETTINGS,
    compute_sha256,
    get_git_provenance,
    validate_checkpoint_settings,
)
from src.metrics import evaluate_ranking  # noqa: E402
from src.model import RecoFoundationTransformerV1  # noqa: E402
from src.pattern_a_ranker import (  # noqa: E402
    DEFAULT_EVAL_BATCH_USERS,
    DEFAULT_LATENCY_USERS,
    DEFAULT_LATENCY_WARMUP,
    NUM_HOLDOUT_USERS,
    set_seed,
    split_users,
)
from src.train_v1 import autocast_ctx, peak_gpu_mb, sync_device  # noqa: E402

DEFAULT_OUTPUT_DIR = _repo_root / "artifacts" / "pattern_c"
DEFAULT_SEED = 42
DEFAULT_EVAL_K = 10
DEFAULT_BATCH_SIZE = 128
DEFAULT_SOFTMAX_CHUNK_SIZE = 128
DEFAULT_MAX_EPOCHS = 5
DEFAULT_PATIENCE = 2
PREDECLARED_LRS: tuple[float, ...] = (1e-4, 2e-5)

EXPECTED_WINNING_CHECKPOINT_SHA256 = (
    "9fd00d0f81153d48aa55a5d3ec728f5fbbb8a45a6110d103743038024340ad5d"
)

# Task 1 sanity gate reference metrics (winning checkpoint on full validation split).
SANITY_GATE_VAL_METRICS: dict[str, float] = {
    "hr@10": 0.348687,
    "ndcg@10": 0.211680,
    "mrr@10": 0.169642,
}
SANITY_GATE_TOL = 1e-6
RELOAD_PARITY_TOL = 1e-6

# Restated Week 2 test comparison baselines (Protocol A, all 162,541 users).
TRANSFORMER_E2E_TEST_METRICS: dict[str, float] = {
    "hr@10": 0.315680,
    "ndcg@10": 0.193148,
    "mrr@10": 0.155590,
}
PATTERN_A_FIXED_MLP_TEST_METRICS: dict[str, float] = {
    "hr@10": 0.253678,
    "ndcg@10": 0.145075,
    "mrr@10": 0.111914,
}
PATTERN_B_FIXED_MLP_TEST_METRICS: dict[str, float] = {
    "hr@10": 0.317132,
    "ndcg@10": 0.194962,
    "mrr@10": 0.157495,
}

METRIC_KEYS: tuple[str, ...] = ("hr@10", "ndcg@10", "mrr@10")
LATENCY_WARMUP_PASSES = 3
MIN_LATENCY_USERS = 300


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Protocol A processed data directory (items.parquet, sequences.parquet).",
    )
    parser.add_argument(
        "--checkpoint-path",
        type=Path,
        default=DEFAULT_CHECKPOINT_PATH,
        help="Path to the winning Transformer v1 checkpoint.",
    )
    parser.add_argument(
        "--expected-sha256",
        type=str,
        default=EXPECTED_WINNING_CHECKPOINT_SHA256,
        help="Expected SHA-256 of the base winning checkpoint (empty string disables check).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for gitignored Pattern C checkpoints and summary JSON.",
    )
    parser.add_argument(
        "--lrs",
        type=float,
        nargs="+",
        default=list(PREDECLARED_LRS),
        help="Learning rate arms to fine-tune (predeclared: 1e-4 2e-5).",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument(
        "--softmax-chunk-size",
        type=int,
        default=DEFAULT_SOFTMAX_CHUNK_SIZE,
        help="Chunk size (users) for float32 full-softmax projection and backward.",
    )
    parser.add_argument("--eval-batch-users", type=int, default=DEFAULT_EVAL_BATCH_USERS)
    parser.add_argument("--max-epochs", type=int, default=DEFAULT_MAX_EPOCHS)
    parser.add_argument("--patience", type=int, default=DEFAULT_PATIENCE)
    parser.add_argument("--latency-warmup", type=int, default=DEFAULT_LATENCY_WARMUP)
    parser.add_argument("--latency-users", type=int, default=DEFAULT_LATENCY_USERS)
    parser.add_argument(
        "--skip-latency",
        action="store_true",
        help="Skip Task 3 batch-1 latency benchmark.",
    )
    parser.add_argument(
        "--latency-only",
        action="store_true",
        help="Run ONLY the interleaved batch-1 latency benchmark on a saved checkpoint (never reads test_token).",
    )
    parser.add_argument(
        "--selected-checkpoint",
        type=Path,
        default=None,
        help="Path to a saved Pattern C checkpoint for --latency-only (defaults to summary_seed<seed>.json selected_arm).",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run fast invariant checks without touching test_token or writing artifacts.",
    )
    args = parser.parse_args(argv)
    _validate_cli_args(args)
    return args


def _validate_cli_args(args: argparse.Namespace) -> None:
    positive_flags = (
        ("--batch-size", args.batch_size),
        ("--softmax-chunk-size", args.softmax_chunk_size),
        ("--eval-batch-users", args.eval_batch_users),
        ("--max-epochs", args.max_epochs),
        ("--patience", args.patience),
    )
    for flag, val in positive_flags:
        if val <= 0:
            raise ValueError(f"{flag} must be positive, got {val}")
    for flag, val in (("--seed", args.seed), ("--latency-warmup", args.latency_warmup)):
        if val < 0:
            raise ValueError(f"{flag} must be non-negative, got {val}")
    if not args.lrs:
        raise ValueError("--lrs must specify at least one learning rate")
    seen_lr_tags: set[str] = set()
    for lr in args.lrs:
        if not (math.isfinite(lr) and lr > 0.0):
            raise ValueError(f"All --lrs must be finite and positive, got {lr}")
        tag = _format_lr_tag(lr)
        if tag in seen_lr_tags:
            raise ValueError(f"Duplicate learning rate tag {tag!r} in --lrs={args.lrs}")
        seen_lr_tags.add(tag)
    if args.smoke_test and args.latency_only:
        raise ValueError("--smoke-test cannot be combined with --latency-only")
    if args.skip_latency and args.latency_only:
        raise ValueError("--skip-latency cannot be combined with --latency-only")
    if not args.smoke_test and not args.skip_latency and args.latency_users < MIN_LATENCY_USERS:
        raise ValueError(
            f"--latency-users must be at least {MIN_LATENCY_USERS}, got {args.latency_users}"
        )

    args.data_dir = args.data_dir.expanduser().resolve()
    args.checkpoint_path = args.checkpoint_path.expanduser().resolve()
    args.output_dir = args.output_dir.expanduser().resolve()
    if args.selected_checkpoint is not None:
        args.selected_checkpoint = args.selected_checkpoint.expanduser().resolve()


def _format_lr_tag(lr: float) -> str:
    """Format a learning rate cleanly for filenames and labels (e.g. 1e-4, 2e-5)."""
    s = f"{lr:.0e}" if math.isclose(lr, float(f"{lr:.0e}"), rel_tol=1e-12) else f"{lr:g}"
    return s.replace("e-0", "e-").replace("e+0", "e+")


def _atomic_save_json(path: Path, payload: dict[str, Any]) -> None:
    """Write JSON atomically via a sibling temp file and os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            json.dump(payload, tmp_file, indent=2)
            tmp_file.write("\n")
        os.replace(tmp_path, path)
        tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
            os.unlink(tmp_path)


def _atomic_save_torch(path: Path, payload: dict[str, Any]) -> None:
    """Write a PyTorch checkpoint atomically via a sibling temp file and os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            torch.save(payload, tmp_file)
        os.replace(tmp_path, path)
        tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
            os.unlink(tmp_path)


def load_val_only_data(data_dir: Path) -> tuple[SequenceData, np.ndarray]:
    """Load train and validation columns ONLY from sequences.parquet (never reading test_token)."""
    items_path = data_dir / "items.parquet"
    sequences_path = data_dir / "sequences.parquet"
    if not items_path.is_file():
        raise FileNotFoundError(f"items.parquet not found: {items_path}")
    if not sequences_path.is_file():
        raise FileNotFoundError(f"sequences.parquet not found: {sequences_path}")

    items_table = pq.read_table(items_path, columns=["token_id"])
    token_ids = np.asarray(
        items_table["token_id"].to_numpy(zero_copy_only=False), dtype=np.int64
    )
    num_items = len(token_ids)
    if num_items == 0 or not np.array_equal(token_ids, np.arange(1, num_items + 1, dtype=np.int64)):
        raise ValueError(f"items.parquet token_id must be contiguous 1..{num_items}")

    # Explicitly exclude 'test_token' so test data is never read during Tasks 1 and 2.
    seq_table = pq.read_table(
        sequences_path,
        columns=[
            "user_id",
            "train_tokens",
            "train_ratings",
            "train_gap_buckets",
            "validation_token",
            "validation_rating",
            "validation_gap_bucket",
        ],
    )
    user_ids = np.array(
        seq_table["user_id"].to_numpy(zero_copy_only=False), dtype=np.int32, copy=True
    )
    num_users = len(user_ids)
    if num_users == 0:
        raise ValueError("sequences.parquet has zero users")
    if not bool(np.all(user_ids[1:] > user_ids[:-1])):
        raise ValueError(
            "sequences.parquet user_id must be strictly ascending to match Part 9 user split"
        )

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
    if not (np.array_equal(raw_offsets, rat_offsets) and np.array_equal(raw_offsets, gap_offsets)):
        raise ValueError("train_tokens, train_ratings, and train_gap_buckets offsets do not match")

    base_offset = int(raw_offsets[0])
    end_offset = int(raw_offsets[-1])
    train_offsets = raw_offsets - base_offset
    lengths = np.diff(train_offsets)
    if (lengths <= 0).any():
        raise ValueError("Encountered user with empty train history")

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

    if int(val_tokens.min()) < 1 or int(val_tokens.max()) > num_items:
        raise ValueError("validation_token contains out-of-range item IDs")

    # Exhaustive zero-leakage check: no user's validation_token may appear in train_tokens.
    user_for_event = np.repeat(np.arange(num_users, dtype=np.int64), lengths)
    if bool((train_tokens == val_tokens[user_for_event]).any()):
        raise AssertionError("Leakage detected: validation_token appears inside train_tokens")

    seq_data = SequenceData(
        num_users=num_users,
        num_items=num_items,
        train_offsets=train_offsets,
        train_tokens=train_tokens,
        train_ratings=train_ratings,
        train_gap_buckets=train_gap_buckets,
        val_tokens=val_tokens,
        val_ratings=val_ratings,
        val_gap_buckets=val_gap_buckets,
        test_tokens=np.empty(0, dtype=np.int32),
        sorted_history_tokens=np.empty(0, dtype=np.int32),
    )
    return seq_data, user_ids


def load_test_tokens_once(
    data_dir: Path,
    seq_data: SequenceData,
    expected_user_ids: np.ndarray,
) -> np.ndarray:
    """Read test_token column ONCE in Task 3 and verify strict user alignment & zero leakage."""
    sequences_path = data_dir / "sequences.parquet"
    table = pq.read_table(sequences_path, columns=["user_id", "test_token"])
    file_user_ids = np.asarray(
        table["user_id"].to_numpy(zero_copy_only=False), dtype=np.int32
    )
    if not np.array_equal(file_user_ids, expected_user_ids):
        raise AssertionError("sequences.parquet user_id order mismatch when reading test_token")

    test_tokens = np.array(
        table["test_token"].to_numpy(zero_copy_only=False), dtype=np.int32, copy=True
    )
    if len(test_tokens) != seq_data.num_users:
        raise AssertionError(
            f"test_tokens length ({len(test_tokens)}) != num_users ({seq_data.num_users})"
        )
    if int(test_tokens.min()) < 1 or int(test_tokens.max()) > seq_data.num_items:
        raise AssertionError("test_token contains out-of-range item IDs")
    if bool((test_tokens == seq_data.val_tokens).any()):
        raise AssertionError("Leakage detected: test_token equals validation_token")
    lengths = np.diff(seq_data.train_offsets)
    user_for_event = np.repeat(np.arange(seq_data.num_users, dtype=np.int64), lengths)
    if bool((seq_data.train_tokens == test_tokens[user_for_event]).any()):
        raise AssertionError("Leakage detected: test_token appears inside train_tokens")
    return test_tokens


def load_winning_backbone(
    checkpoint_path: Path,
    data_dir: Path,
    device: torch.device,
    *,
    expected_sha256: str | None = None,
    trainable: bool = False,
) -> tuple[RecoFoundationTransformerV1, dict[str, Any], str]:
    """Verify SHA-256, safe-load, validate winning settings, and instantiate Transformer v1."""
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Transformer v1 checkpoint not found: {checkpoint_path}")

    actual_sha256 = compute_sha256(checkpoint_path)
    if expected_sha256:
        if actual_sha256 != expected_sha256:
            raise AssertionError(
                f"Transformer checkpoint SHA-256 mismatch for {checkpoint_path}: "
                f"got {actual_sha256}, expected {expected_sha256}"
            )

    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
    if not isinstance(ckpt, dict):
        raise ValueError(f"Transformer checkpoint must be a dict, got {type(ckpt).__name__}")
    if not isinstance(ckpt.get("model_state_dict"), dict):
        raise ValueError("Transformer checkpoint missing valid 'model_state_dict' dict")
    validate_checkpoint_settings(ckpt, expected=EXPECTED_WINNING_SETTINGS, data_dir=data_dir)

    model = RecoFoundationTransformerV1(**ckpt["model_config"]).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    if model.use_genre_profile:
        raise AssertionError("Expected winning Transformer v1 with use_genre_profile=False")

    if trainable:
        model.requires_grad_(True)
        expected_params = int(EXPECTED_WINNING_SETTINGS["trainable_params"])
        actual_params = model.count_trainable_parameters()
        if actual_params != expected_params:
            raise AssertionError(
                f"Expected {expected_params:,} trainable params, got {actual_params:,}"
            )
    else:
        model.eval()
        model.requires_grad_(False)
    return model, ckpt, actual_sha256


def load_finetuned_checkpoint(
    checkpoint_path: Path,
    device: torch.device,
) -> tuple[RecoFoundationTransformerV1, dict[str, Any]]:
    """Safe-load a saved Pattern C fine-tuned checkpoint into a fresh model in eval mode."""
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Fine-tuned Pattern C checkpoint not found: {checkpoint_path}")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
    if (
        not isinstance(ckpt, dict)
        or not isinstance(ckpt.get("model_state_dict"), dict)
        or not isinstance(ckpt.get("model_config"), dict)
    ):
        raise ValueError(f"Invalid Pattern C checkpoint structure at {checkpoint_path}")
    model = RecoFoundationTransformerV1(**ckpt["model_config"]).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    model.requires_grad_(False)
    return model, ckpt


def build_val_task_batch(
    seq_data: SequenceData,
    user_indices: np.ndarray,
    *,
    max_len: int = DEFAULT_MAX_LEN,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build left-padded train-history tensors and validation targets for arbitrary user indices."""
    bsz = len(user_indices)
    tokens = np.zeros((bsz, max_len), dtype=np.int32)
    ratings = np.zeros((bsz, max_len), dtype=np.float32)
    gap_buckets = np.zeros((bsz, max_len), dtype=np.int8)

    offsets = seq_data.train_offsets
    src_tokens = seq_data.train_tokens
    src_ratings = seq_data.train_ratings
    src_gaps = seq_data.train_gap_buckets

    for row, u_raw in enumerate(user_indices):
        u = int(u_raw)
        s = int(offsets[u])
        e = int(offsets[u + 1])
        take = min(e - s, max_len)
        if take > 0:
            dst = max_len - take
            tokens[row, dst:] = src_tokens[e - take : e]
            ratings[row, dst:] = src_ratings[e - take : e]
            gap_buckets[row, dst:] = src_gaps[e - take : e]

    targets = np.ascontiguousarray(seq_data.val_tokens[user_indices], dtype=np.int64)
    return (
        torch.from_numpy(tokens),
        torch.from_numpy(ratings),
        torch.from_numpy(gap_buckets),
        torch.from_numpy(targets),
    )


def build_subset_val_eval_inputs(
    seq_data: SequenceData,
    user_indices: np.ndarray,
) -> dict[str, np.ndarray]:
    """Build CSR history arrays and validation targets for a subset of users."""
    lengths = seq_data.train_offsets[user_indices + 1] - seq_data.train_offsets[user_indices]
    sub_offsets = np.empty(len(user_indices) + 1, dtype=np.int64)
    sub_offsets[0] = 0
    np.cumsum(lengths, out=sub_offsets[1:])

    sub_hist = np.empty(int(sub_offsets[-1]), dtype=seq_data.train_tokens.dtype)
    for row, u_raw in enumerate(user_indices):
        u = int(u_raw)
        src_s = int(seq_data.train_offsets[u])
        src_e = int(seq_data.train_offsets[u + 1])
        dst_s = int(sub_offsets[row])
        dst_e = int(sub_offsets[row + 1])
        sub_hist[dst_s:dst_e] = seq_data.train_tokens[src_s:src_e]

    return {
        "targets": np.ascontiguousarray(seq_data.val_tokens[user_indices], dtype=np.int32),
        "history_offsets": sub_offsets,
        "history_tokens": sub_hist,
    }


@torch.no_grad()
def evaluate_validation_subset(
    model: RecoFoundationTransformerV1,
    seq_data: SequenceData,
    user_indices: np.ndarray,
    subset_eval_inputs: dict[str, np.ndarray],
    device: torch.device,
    *,
    eval_batch_users: int = DEFAULT_EVAL_BATCH_USERS,
    k: int = DEFAULT_EVAL_K,
) -> dict[str, float]:
    """Evaluate model on the validation task for a subset of users via frozen src/metrics.py."""
    model.eval()
    use_bf16 = device.type == "cuda"
    max_len = int(model.max_len)

    def score_fn(start: int, end: int) -> torch.Tensor:
        tokens, ratings, gap_buckets, _ = build_val_task_batch(
            seq_data, user_indices[start:end], max_len=max_len
        )
        with autocast_ctx(device, use_bf16):
            h_last = model.encode(
                tokens.to(device, non_blocking=True),
                ratings.to(device, non_blocking=True),
                gap_buckets.to(device, non_blocking=True),
            )[:, -1, :]
        return model.score_all_items(h_last)

    return evaluate_ranking(
        score_fn,
        subset_eval_inputs["targets"],
        subset_eval_inputs["history_offsets"],
        subset_eval_inputs["history_tokens"],
        extra_history_tokens=None,
        batch_size=eval_batch_users,
        k=k,
    )


@torch.no_grad()
def run_task1_sanity_gate(
    model: RecoFoundationTransformerV1,
    ckpt: dict[str, Any],
    seq_data: SequenceData,
    device: torch.device,
    *,
    eval_batch_users: int = DEFAULT_EVAL_BATCH_USERS,
) -> dict[str, Any]:
    """Task 1: Verify unmodified winning checkpoint reproduces validation metrics within 1e-6."""
    t0 = time.perf_counter()
    model.eval()
    use_bf16 = device.type == "cuda"
    max_len = int(model.max_len)
    val_eval_inputs = seq_data.get_eval_inputs("val")

    def val_score_fn(start: int, end: int) -> torch.Tensor:
        tokens, ratings, gap_buckets = seq_data.get_eval_batch(
            start, end, split="val", max_len=max_len
        )
        with autocast_ctx(device, use_bf16):
            h_last = model.encode(
                tokens.to(device, non_blocking=True),
                ratings.to(device, non_blocking=True),
                gap_buckets.to(device, non_blocking=True),
            )[:, -1, :]
        return model.score_all_items(h_last)

    obtained = evaluate_ranking(
        val_score_fn,
        val_eval_inputs["targets"],
        val_eval_inputs["history_offsets"],
        val_eval_inputs["history_tokens"],
        extra_history_tokens=None,
        batch_size=eval_batch_users,
        k=DEFAULT_EVAL_K,
    )
    sync_device(device)
    elapsed_s = time.perf_counter() - t0

    diffs_vs_spec = {m: obtained[m] - SANITY_GATE_VAL_METRICS[m] for m in METRIC_KEYS}
    max_abs_diff_spec = max(abs(v) for v in diffs_vs_spec.values())

    ckpt_val = ckpt.get("best_val_metrics")
    diffs_vs_ckpt = (
        {m: obtained[m] - float(ckpt_val[m]) for m in METRIC_KEYS}
        if isinstance(ckpt_val, dict) and all(m in ckpt_val for m in METRIC_KEYS)
        else None
    )
    max_abs_diff_ckpt = (
        max(abs(v) for v in diffs_vs_ckpt.values()) if diffs_vs_ckpt is not None else None
    )

    print(
        f"[Task 1 Gate] Full validation ({seq_data.num_users:,} users, bs={eval_batch_users}, "
        f"{elapsed_s:.2f}s):\n"
        f"  Obtained: HR@10={obtained['hr@10']:.6f} ({obtained['hr@10']:.10f}), "
        f"NDCG@10={obtained['ndcg@10']:.6f} ({obtained['ndcg@10']:.10f}), "
        f"MRR@10={obtained['mrr@10']:.6f} ({obtained['mrr@10']:.10f})\n"
        f"  Expected: HR@10={SANITY_GATE_VAL_METRICS['hr@10']:.6f}, "
        f"NDCG@10={SANITY_GATE_VAL_METRICS['ndcg@10']:.6f}, "
        f"MRR@10={SANITY_GATE_VAL_METRICS['mrr@10']:.6f}\n"
        f"  Diff vs spec: HR@10={diffs_vs_spec['hr@10']:+.3e}, "
        f"NDCG@10={diffs_vs_spec['ndcg@10']:+.3e}, MRR@10={diffs_vs_spec['mrr@10']:+.3e} "
        f"(max={max_abs_diff_spec:.3e}, tol<={SANITY_GATE_TOL:.1e})",
        flush=True,
    )
    if diffs_vs_ckpt is not None and max_abs_diff_ckpt is not None:
        print(
            f"  Diff vs ckpt metadata: HR@10={diffs_vs_ckpt['hr@10']:+.3e}, "
            f"NDCG@10={diffs_vs_ckpt['ndcg@10']:+.3e}, MRR@10={diffs_vs_ckpt['mrr@10']:+.3e} "
            f"(max={max_abs_diff_ckpt:.3e})",
            flush=True,
        )

    if not math.isfinite(max_abs_diff_spec) or max_abs_diff_spec > SANITY_GATE_TOL:
        raise AssertionError(
            f"Task 1 sanity gate FAILED: max_abs_diff={max_abs_diff_spec:.3e} > tol={SANITY_GATE_TOL:.1e}. "
            "Stopping before fine-tuning."
        )
    if max_abs_diff_ckpt is not None and (
        not math.isfinite(max_abs_diff_ckpt) or max_abs_diff_ckpt > SANITY_GATE_TOL
    ):
        raise AssertionError(
            f"Task 1 sanity gate FAILED vs checkpoint metadata: "
            f"max_abs_diff={max_abs_diff_ckpt:.3e} > tol={SANITY_GATE_TOL:.1e}. "
            "Stopping before fine-tuning."
        )

    print("[Task 1 Gate] PASSED.", flush=True)
    return {
        "obtained": obtained,
        "expected_spec": SANITY_GATE_VAL_METRICS,
        "diffs_vs_spec": diffs_vs_spec,
        "max_abs_diff_spec": max_abs_diff_spec,
        "expected_ckpt_metadata": ckpt_val,
        "diffs_vs_ckpt_metadata": diffs_vs_ckpt,
        "max_abs_diff_ckpt_metadata": max_abs_diff_ckpt,
        "tolerance": SANITY_GATE_TOL,
        "elapsed_seconds": elapsed_s,
        "passed": True,
    }


def final_pos_full_softmax_loss_and_backward(
    h_last: torch.Tensor,
    targets: torch.Tensor,
    item_emb: nn.Embedding,
    *,
    chunk_size: int = DEFAULT_SOFTMAX_CHUNK_SIZE,
    validate_targets: bool = False,
) -> float:
    """Compute exact full-catalog CE over tokens 1..num_items at the final position and backward.

    When chunk_size >= batch_size, computes logits directly in float32; when chunk_size <
    batch_size, projects and backpropagates in chunks so only (chunk_size, num_items) logits
    exist at once. Padding token 0 is excluded from the softmax denominator.
    """
    if h_last.ndim != 2:
        raise ValueError(f"Expected 2D h_last (B, D), got {tuple(h_last.shape)}")
    bsz = int(h_last.shape[0])
    if targets.ndim != 1 or int(targets.shape[0]) != bsz:
        raise ValueError(f"Expected 1D targets of length {bsz}, got {tuple(targets.shape)}")
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")

    t_zero = targets.long() - 1  # Tokens 1..num_items -> classes 0..num_items - 1
    if validate_targets:
        num_items = int(item_emb.weight.shape[0]) - 1
        if bool((t_zero < 0).any().item()) or bool((t_zero >= num_items).any().item()):
            raise ValueError(f"Target token out of valid range [1, {num_items}]")

    grad_enabled = torch.is_grad_enabled()
    if chunk_size >= bsz:
        weight_items = item_emb.weight[1:].float()
        logits = F.linear(h_last.float(), weight_items)
        loss = F.cross_entropy(logits, t_zero)
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite full-softmax loss: {float(loss.item())}")
        if grad_enabled:
            loss.backward()
        return float(loss.detach().item())

    loss_sum = torch.zeros((), device=h_last.device, dtype=torch.float64)
    h_grad = (
        torch.empty(h_last.shape, device=h_last.device, dtype=torch.float32)
        if grad_enabled
        else None
    )
    for start in range(0, bsz, chunk_size):
        end = min(start + chunk_size, bsz)
        t_chunk = t_zero[start:end]
        if grad_enabled:
            h_chunk = h_last[start:end].detach().float().requires_grad_(True)
        else:
            h_chunk = h_last[start:end].float()
        weight_items = item_emb.weight[1:].float()
        logits = F.linear(h_chunk, weight_items)
        chunk_loss_sum = F.cross_entropy(logits, t_chunk, reduction="sum")
        if not torch.isfinite(chunk_loss_sum):
            raise RuntimeError(
                f"Non-finite chunked full-softmax loss at slice [{start}:{end}]"
            )
        loss_sum = loss_sum + chunk_loss_sum.detach().to(torch.float64)
        if grad_enabled:
            (chunk_loss_sum / float(bsz)).backward()
            assert h_chunk.grad is not None and h_grad is not None
            h_grad[start:end] = h_chunk.grad
        del logits, chunk_loss_sum, h_chunk, weight_items

    if grad_enabled:
        assert h_grad is not None
        h_last.backward(h_grad.to(h_last.dtype))

    return float((loss_sum / float(bsz)).item())


def run_finetune_epoch(
    model: RecoFoundationTransformerV1,
    optimizer: torch.optim.Optimizer,
    seq_data: SequenceData,
    finetune_user_idx: np.ndarray,
    *,
    batch_size: int,
    softmax_chunk_size: int,
    seed: int,
    epoch: int,
    device: torch.device,
    use_bf16: bool,
) -> tuple[float, float, int]:
    """Run one fine-tuning epoch: one example per user (train history -> validation_token)."""
    model.train()
    rng = np.random.default_rng(seed + epoch)
    shuffled_users = rng.permutation(finetune_user_idx)
    num_users = len(shuffled_users)
    max_len = int(model.max_len)

    loss_weighted_sum = 0.0
    num_steps = 0

    sync_device(device)
    t0 = time.perf_counter()

    for start in range(0, num_users, batch_size):
        end = min(start + batch_size, num_users)
        bsz = end - start
        tokens, ratings, gap_buckets, targets = build_val_task_batch(
            seq_data, shuffled_users[start:end], max_len=max_len
        )
        tokens = tokens.to(device, non_blocking=True)
        ratings = ratings.to(device, non_blocking=True)
        gap_buckets = gap_buckets.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with autocast_ctx(device, use_bf16):
            h_last = model.encode(tokens, ratings, gap_buckets)[:, -1, :]
        step_loss = final_pos_full_softmax_loss_and_backward(
            h_last,
            targets,
            model.item_emb,
            chunk_size=softmax_chunk_size,
        )
        optimizer.step()

        loss_weighted_sum += step_loss * bsz
        num_steps += 1

    sync_device(device)
    elapsed_s = max(time.perf_counter() - t0, 1e-9)
    return loss_weighted_sum / float(num_users), num_users / elapsed_s, num_steps


def run_finetune_arm(
    lr: float,
    args: argparse.Namespace,
    seq_data: SequenceData,
    finetune_user_idx: np.ndarray,
    holdout_user_idx: np.ndarray,
    holdout_eval_inputs: dict[str, np.ndarray],
    epoch0_holdout_metrics: dict[str, float],
    device: torch.device,
) -> dict[str, Any]:
    """Fine-tune one predeclared LR arm for up to max_epochs with patience on holdout NDCG@10."""
    lr_tag = _format_lr_tag(lr)
    ckpt_path = args.output_dir / f"pattern_c_lr{lr_tag}_seed{args.seed}.pt"
    use_bf16 = device.type == "cuda"

    print(
        f"\n[Task 2 | lr={lr_tag}] Starting fine-tune arm "
        f"(train_users={len(finetune_user_idx):,}, holdout_users={len(holdout_user_idx):,}, "
        f"batch_size={args.batch_size}, chunk_size={args.softmax_chunk_size}, "
        f"max_epochs={args.max_epochs}, patience={args.patience}, seed={args.seed})",
        flush=True,
    )
    print(
        f"[Task 2 | lr={lr_tag}] Epoch  0 (unmodified backbone) | "
        f"holdout HR@10={epoch0_holdout_metrics['hr@10']:.6f} "
        f"NDCG@10={epoch0_holdout_metrics['ndcg@10']:.6f} "
        f"MRR@10={epoch0_holdout_metrics['mrr@10']:.6f}",
        flush=True,
    )

    set_seed(args.seed)
    model, _, base_sha256 = load_winning_backbone(
        args.checkpoint_path,
        args.data_dir,
        device,
        expected_sha256=args.expected_sha256 or None,
        trainable=True,
    )
    trainable_params = model.count_trainable_parameters()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=lr,
        fused=(device.type == "cuda"),
    )

    best_holdout: dict[str, float] | None = None
    best_epoch = 0
    epochs_no_improve = 0
    overall_peak_mb = 0.0
    epoch_logs: list[dict[str, Any]] = []
    t_arm0 = time.perf_counter()

    for epoch in range(1, args.max_epochs + 1):
        ep_t0 = time.perf_counter()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        avg_loss, seqs_per_sec, steps = run_finetune_epoch(
            model,
            optimizer,
            seq_data,
            finetune_user_idx,
            batch_size=args.batch_size,
            softmax_chunk_size=args.softmax_chunk_size,
            seed=args.seed,
            epoch=epoch,
            device=device,
            use_bf16=use_bf16,
        )

        # Verify padding row 0 stays exact zero throughout fine-tuning.
        pad_row_max = float(model.item_emb.weight[0].detach().abs().max().item())
        if pad_row_max != 0.0:
            raise AssertionError(
                f"item_emb.weight[0] became non-zero during fine-tuning (max={pad_row_max:.3e})"
            )

        holdout_metrics = evaluate_validation_subset(
            model,
            seq_data,
            holdout_user_idx,
            holdout_eval_inputs,
            device,
            eval_batch_users=args.eval_batch_users,
            k=DEFAULT_EVAL_K,
        )
        sync_device(device)
        ep_peak_mb = peak_gpu_mb(device)
        overall_peak_mb = max(overall_peak_mb, ep_peak_mb)
        ep_s = time.perf_counter() - ep_t0

        improved = (
            best_holdout is None
            or holdout_metrics["ndcg@10"] > best_holdout["ndcg@10"]
        )
        if improved:
            best_holdout = holdout_metrics
            best_epoch = epoch
            epochs_no_improve = 0
            payload = {
                "model_state_dict": model.state_dict(),
                "model_config": model.config_dict(),
                "pattern": "pattern_c_finetune",
                "base_checkpoint_path": str(args.checkpoint_path),
                "base_checkpoint_sha256": base_sha256,
                "lr": float(lr),
                "lr_tag": lr_tag,
                "batch_size": int(args.batch_size),
                "seed": int(args.seed),
                "best_epoch": int(best_epoch),
                "best_holdout_metrics": best_holdout,
                "epoch0_holdout_metrics": epoch0_holdout_metrics,
                "trainable_params": int(trainable_params),
                "num_finetune_users": int(len(finetune_user_idx)),
                "num_holdout_users": int(len(holdout_user_idx)),
            }
            _atomic_save_torch(ckpt_path, payload)
            marker = " *best*"
        else:
            epochs_no_improve += 1
            marker = ""

        delta_vs_e0 = holdout_metrics["ndcg@10"] - epoch0_holdout_metrics["ndcg@10"]
        print(
            f"[Task 2 | lr={lr_tag}] Epoch {epoch:2d}/{args.max_epochs} (steps={steps}) | "
            f"loss={avg_loss:.6f} | holdout HR@10={holdout_metrics['hr@10']:.6f} "
            f"NDCG@10={holdout_metrics['ndcg@10']:.6f} ({delta_vs_e0:+.6f} vs ep0) "
            f"MRR@10={holdout_metrics['mrr@10']:.6f} | {seqs_per_sec:.1f} seq/s | "
            f"peak_gpu={ep_peak_mb:.1f} MiB | {ep_s:.1f}s{marker}",
            flush=True,
        )
        epoch_logs.append(
            {
                "epoch": epoch,
                "steps": steps,
                "train_full_softmax_ce": avg_loss,
                "seqs_per_sec": seqs_per_sec,
                "holdout_metrics": holdout_metrics,
                "delta_holdout_ndcg10_vs_epoch0": delta_vs_e0,
                "peak_gpu_mb": ep_peak_mb,
                "seconds": ep_s,
                "is_best": improved,
            }
        )

        if epochs_no_improve >= args.patience:
            print(
                f"[Task 2 | lr={lr_tag}] Early stopping at epoch {epoch} "
                f"(best epoch {best_epoch}, patience {args.patience}).",
                flush=True,
            )
            break

    arm_runtime_s = time.perf_counter() - t_arm0
    del model, optimizer
    if device.type == "cuda":
        torch.cuda.empty_cache()

    if best_holdout is None or not ckpt_path.is_file():
        raise AssertionError(f"Arm lr={lr_tag} finished without saving best checkpoint at {ckpt_path}")
    return {
        "lr": float(lr),
        "lr_tag": lr_tag,
        "checkpoint_path": str(ckpt_path),
        "best_epoch": best_epoch,
        "stopped_epoch": epoch_logs[-1]["epoch"],
        "early_stopped": epochs_no_improve >= args.patience,
        "best_holdout_metrics": best_holdout,
        "delta_best_ndcg10_vs_epoch0": best_holdout["ndcg@10"] - epoch0_holdout_metrics["ndcg@10"],
        "overall_peak_gpu_mb": overall_peak_mb,
        "runtime_seconds": arm_runtime_s,
        "epoch_logs": epoch_logs,
    }


def _validate_test_input_batch(
    tokens_np: np.ndarray,
    ratings_np: np.ndarray,
    gaps_np: np.ndarray,
    seq_data: SequenceData,
    expected_fresh_counts: np.ndarray,
    start: int,
    end: int,
    max_len: int,
) -> None:
    """Verify per-batch left-padding, appended val event (token/rating/gap), and zero test leak."""
    non_pad = tokens_np != 0
    if not bool(non_pad[:, -1].all()):
        raise AssertionError(f"Test batch [{start}:{end}] has padding at final position")
    if bool((non_pad[:, :-1] & ~non_pad[:, 1:]).any()):
        raise AssertionError(f"Test batch [{start}:{end}] violates left-padding invariant")
    actual_counts = non_pad.sum(axis=1, dtype=np.int32)
    if not np.array_equal(actual_counts, expected_fresh_counts[start:end]):
        raise AssertionError(
            f"Test batch [{start}:{end}] non-pad counts != min(train_len + 1, {max_len})"
        )
    if not np.array_equal(tokens_np[:, -1], seq_data.val_tokens[start:end]):
        raise AssertionError(f"Test batch [{start}:{end}] last token != validation_token")
    if not np.array_equal(ratings_np[:, -1], seq_data.val_ratings[start:end]):
        raise AssertionError(f"Test batch [{start}:{end}] last rating != validation_rating")
    if not np.array_equal(gaps_np[:, -1], seq_data.val_gap_buckets[start:end]):
        raise AssertionError(
            f"Test batch [{start}:{end}] last gap bucket != validation_gap_bucket"
        )
    if bool((tokens_np == seq_data.test_tokens[start:end, None]).any()):
        raise AssertionError(f"Test batch [{start}:{end}] leaked test_token into model input")


@torch.no_grad()
def run_task3_single_test_eval(
    finetuned_model: RecoFoundationTransformerV1,
    seq_data: SequenceData,
    device: torch.device,
    *,
    eval_batch_users: int = DEFAULT_EVAL_BATCH_USERS,
) -> tuple[dict[str, float], float]:
    """Task 3: Single Protocol A full-catalog test evaluation on the selected fine-tuned model."""
    t0 = time.perf_counter()
    finetuned_model.eval()
    use_bf16 = device.type == "cuda"
    max_len = int(finetuned_model.max_len)
    expected_fresh_counts = np.minimum(
        np.diff(seq_data.train_offsets) + 1, max_len
    ).astype(np.int32)
    test_eval_inputs = seq_data.get_eval_inputs("test")

    def test_score_fn(start: int, end: int) -> torch.Tensor:
        tokens, ratings, gap_buckets = seq_data.get_eval_batch(
            start, end, split="test", max_len=max_len
        )
        _validate_test_input_batch(
            tokens.numpy(),
            ratings.numpy(),
            gap_buckets.numpy(),
            seq_data,
            expected_fresh_counts,
            start,
            end,
            max_len,
        )
        with autocast_ctx(device, use_bf16):
            h_last = finetuned_model.encode(
                tokens.to(device, non_blocking=True),
                ratings.to(device, non_blocking=True),
                gap_buckets.to(device, non_blocking=True),
            )[:, -1, :]
        scores = finetuned_model.score_all_items(h_last)
        if not torch.isfinite(scores).all():
            raise AssertionError(f"Non-finite test scores in batch [{start}:{end}]")
        return scores

    test_metrics = evaluate_ranking(
        test_score_fn,
        test_eval_inputs["targets"],
        test_eval_inputs["history_offsets"],
        test_eval_inputs["history_tokens"],
        extra_history_tokens=test_eval_inputs["extra_history_tokens"],
        batch_size=eval_batch_users,
        k=DEFAULT_EVAL_K,
    )
    sync_device(device)
    elapsed_s = time.perf_counter() - t0
    return test_metrics, elapsed_s


def _summarize_ms(samples_ms: list[float]) -> dict[str, float]:
    arr = np.asarray(samples_ms, dtype=np.float64)
    return {
        "p50_ms": float(np.percentile(arr, 50)),
        "p90_ms": float(np.percentile(arr, 90)),
        "p99_ms": float(np.percentile(arr, 99)),
        "mean_ms": float(arr.mean()),
        "min_ms": float(arr.min()),
        "max_ms": float(arr.max()),
    }


def _prebuild_fresh_latency_inputs(
    seq_data: SequenceData,
    sampled_users: np.ndarray,
    *,
    max_len: int,
    device: torch.device,
) -> tuple[
    dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    dict[int, torch.Tensor],
    list[int],
]:
    """Pre-build per-user fresh (train + val) GPU tensors excluded from timed blocks."""
    padded_inputs: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    unpadded_inputs: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    hist_tensors: dict[int, torch.Tensor] = {}
    seq_lens: list[int] = []

    for u_raw in sampled_users:
        u = int(u_raw)
        s = int(seq_data.train_offsets[u])
        e = int(seq_data.train_offsets[u + 1])
        fresh_hist = np.append(seq_data.train_tokens[s:e], seq_data.val_tokens[u])
        hist_tensors[u] = torch.from_numpy(fresh_hist.astype(np.int64)).to(device)

        eff_len = min(e - s + 1, max_len)
        seq_lens.append(eff_len)

        p_toks, p_rats, p_gaps = seq_data.get_eval_batch(
            u, u + 1, split="test", max_len=max_len
        )
        u_toks = p_toks[:, max_len - eff_len :].contiguous()
        u_rats = p_rats[:, max_len - eff_len :].contiguous()
        u_gaps = p_gaps[:, max_len - eff_len :].contiguous()
        if bool((u_toks == 0).any().item()):
            raise AssertionError(f"Unexpected padding token in unpadded fresh input for user {u}")
        if int(u_toks[0, -1].item()) != int(seq_data.val_tokens[u]):
            raise AssertionError(f"Unpadded fresh input last token != val_tokens[{u}]")

        padded_inputs[u] = (p_toks.to(device), p_rats.to(device), p_gaps.to(device))
        unpadded_inputs[u] = (u_toks.to(device), u_rats.to(device), u_gaps.to(device))

    return padded_inputs, unpadded_inputs, hist_tensors, seq_lens


@torch.no_grad()
def benchmark_pattern_c_latency(
    finetuned_model: RecoFoundationTransformerV1,
    e2e_ref_model: RecoFoundationTransformerV1,
    seq_data: SequenceData,
    device: torch.device,
    *,
    warmup_users: int = DEFAULT_LATENCY_WARMUP,
    timed_users: int = DEFAULT_LATENCY_USERS,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Benchmark batch-size-1 GPU latency for Pattern C direct interleaved against E2E ref."""
    if device.type != "cuda":
        raise RuntimeError(f"Latency benchmark requires CUDA GPU, got {device}")
    if timed_users < MIN_LATENCY_USERS:
        raise ValueError(f"timed_users must be at least {MIN_LATENCY_USERS}, got {timed_users}")

    finetuned_model.eval()
    e2e_ref_model.eval()
    max_len = int(finetuned_model.max_len)
    use_bf16 = True
    neg_inf = float("-inf")

    rng = np.random.default_rng(seed)
    sampled_users = rng.choice(
        seq_data.num_users, size=warmup_users + timed_users, replace=False
    )
    warmup_idx = sampled_users[:warmup_users]
    timed_idx = sampled_users[warmup_users:]

    padded_inputs, unpadded_inputs, hist_tensors, seq_lens = _prebuild_fresh_latency_inputs(
        seq_data, sampled_users, max_len=max_len, device=device
    )

    def run_direct_once(
        model: RecoFoundationTransformerV1,
        inputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        hist_idx: torch.Tensor,
        *,
        include_mask_topk: bool,
    ) -> torch.Tensor:
        toks, rats, gaps = inputs
        with autocast_ctx(device, use_bf16):
            h_last = model.encode(toks, rats, gaps)[:, -1, :]
        scores = model.score_all_items(h_last).squeeze(0)
        if include_mask_topk:
            scores[0] = neg_inf
            scores[hist_idx] = neg_inf
            return torch.topk(scores, k=DEFAULT_EVAL_K, largest=True, sorted=True).indices
        return scores

    def time_one(fn) -> float:
        sync_device(device)
        t0 = time.perf_counter()
        _ = fn()
        sync_device(device)
        return (time.perf_counter() - t0) * 1000.0

    # Joint warmup across all code paths so kernels and GPU clocks stabilize together.
    for _ in range(LATENCY_WARMUP_PASSES):
        for u_raw in warmup_idx:
            u = int(u_raw)
            h_idx = hist_tensors[u]
            p_in, u_in = padded_inputs[u], unpadded_inputs[u]
            for mdl in (finetuned_model, e2e_ref_model):
                _ = run_direct_once(mdl, p_in, h_idx, include_mask_topk=True)
                _ = run_direct_once(mdl, p_in, h_idx, include_mask_topk=False)
                _ = run_direct_once(mdl, u_in, h_idx, include_mask_topk=True)
                _ = run_direct_once(mdl, u_in, h_idx, include_mask_topk=False)
    sync_device(device)

    samples: dict[str, list[float]] = {
        "pattern_c_padded_500_with_mask_topk": [],
        "e2e_ref_padded_500_with_mask_topk": [],
        "pattern_c_padded_500_score_only": [],
        "e2e_ref_padded_500_score_only": [],
        "pattern_c_unpadded_with_mask_topk": [],
        "e2e_ref_unpadded_with_mask_topk": [],
        "pattern_c_unpadded_score_only": [],
        "e2e_ref_unpadded_score_only": [],
    }

    for idx_i, u_raw in enumerate(timed_idx):
        u = int(u_raw)
        h_idx = hist_tensors[u]
        p_in, u_in = padded_inputs[u], unpadded_inputs[u]

        # Interleave user-by-user with alternating order (identical to Part 10).
        runs = [
            (
                "pattern_c_padded_500_with_mask_topk",
                lambda: run_direct_once(finetuned_model, p_in, h_idx, include_mask_topk=True),
            ),
            (
                "e2e_ref_padded_500_with_mask_topk",
                lambda: run_direct_once(e2e_ref_model, p_in, h_idx, include_mask_topk=True),
            ),
            (
                "pattern_c_padded_500_score_only",
                lambda: run_direct_once(finetuned_model, p_in, h_idx, include_mask_topk=False),
            ),
            (
                "e2e_ref_padded_500_score_only",
                lambda: run_direct_once(e2e_ref_model, p_in, h_idx, include_mask_topk=False),
            ),
            (
                "pattern_c_unpadded_with_mask_topk",
                lambda: run_direct_once(finetuned_model, u_in, h_idx, include_mask_topk=True),
            ),
            (
                "e2e_ref_unpadded_with_mask_topk",
                lambda: run_direct_once(e2e_ref_model, u_in, h_idx, include_mask_topk=True),
            ),
            (
                "pattern_c_unpadded_score_only",
                lambda: run_direct_once(finetuned_model, u_in, h_idx, include_mask_topk=False),
            ),
            (
                "e2e_ref_unpadded_score_only",
                lambda: run_direct_once(e2e_ref_model, u_in, h_idx, include_mask_topk=False),
            ),
        ]
        if idx_i % 2 == 1:
            runs.reverse()

        for key, fn in runs:
            samples[key].append(time_one(fn))

    del padded_inputs, unpadded_inputs, hist_tensors
    torch.cuda.empty_cache()

    timed_lens = np.asarray(seq_lens[warmup_users:], dtype=np.int64)
    summary: dict[str, Any] = {
        "device_name": torch.cuda.get_device_name(device),
        "torch_version": torch.__version__,
        "warmup_users": warmup_users,
        "warmup_passes": LATENCY_WARMUP_PASSES,
        "timed_users": timed_users,
        "batch_size": 1,
        "timed_fresh_seq_len_stats": {
            "min": int(timed_lens.min()),
            "median": float(np.median(timed_lens)),
            "mean": float(timed_lens.mean()),
            "max": int(timed_lens.max()),
        },
    }
    for key, vals in samples.items():
        summary[key] = _summarize_ms(vals)
    return summary


def print_latency_summary(latency_summary: dict[str, Any], elapsed_s: float) -> None:
    """Print formatted Task 3 latency comparison table in ms."""
    print(
        f"\n=== Task 3: Latency Benchmark (batch_size=1, {latency_summary['timed_users']} users, "
        f"{latency_summary['device_name']}, {elapsed_s:.2f}s) ===",
        flush=True,
    )
    slen = latency_summary["timed_fresh_seq_len_stats"]
    print(
        f"  Fresh sequence lengths (L = min(train + 1, 500)): "
        f"min={slen['min']}, median={slen['median']:.1f}, mean={slen['mean']:.1f}, max={slen['max']}",
        flush=True,
    )
    ordered_keys = (
        "pattern_c_padded_500_with_mask_topk",
        "e2e_ref_padded_500_with_mask_topk",
        "pattern_c_padded_500_score_only",
        "e2e_ref_padded_500_score_only",
        "pattern_c_unpadded_with_mask_topk",
        "e2e_ref_unpadded_with_mask_topk",
        "pattern_c_unpadded_score_only",
        "e2e_ref_unpadded_score_only",
    )
    for key in ordered_keys:
        st = latency_summary[key]
        print(
            f"  {key:38s}: p50={st['p50_ms']:6.3f} ms, p90={st['p90_ms']:6.3f} ms, "
            f"p99={st['p99_ms']:6.3f} ms, mean={st['mean_ms']:6.3f} ms "
            f"(min={st['min_ms']:.3f}, max={st['max_ms']:.3f})",
            flush=True,
        )


def run_smoke_test(
    args: argparse.Namespace,
    seq_data: SequenceData,
    user_ids: np.ndarray,
    finetune_user_idx: np.ndarray,
    holdout_user_idx: np.ndarray,
    device: torch.device,
) -> None:
    """Run fast invariant checks without touching test_token or writing any output files."""
    t0 = time.perf_counter()
    print("[Smoke] Running Pattern C harness invariants (zero test_token access)...", flush=True)

    # 1. User split check matching Part 9.
    if not bool(np.all(user_ids[1:] > user_ids[:-1])):
        raise AssertionError("user_ids must be strictly ascending")
    if len(finetune_user_idx) != 152_541:
        raise AssertionError(f"Expected 152,541 finetune users, got {len(finetune_user_idx)}")
    if len(holdout_user_idx) != 10_000:
        raise AssertionError(f"Expected 10,000 holdout users, got {len(holdout_user_idx)}")
    if len(np.intersect1d(finetune_user_idx, holdout_user_idx)) != 0:
        raise AssertionError("finetune_user_idx and holdout_user_idx overlap")
    if len(seq_data.test_tokens) != 0:
        raise AssertionError("test_tokens must not be loaded in smoke test")
    print(
        f"[Smoke 1] User split verified: {len(finetune_user_idx):,} finetune / "
        f"{len(holdout_user_idx):,} holdout (disjoint, ascending user_ids, zero test access)",
        flush=True,
    )

    # 2. Batch builder bit-for-bit parity vs SequenceData.get_eval_batch(split='val').
    contig_idx = np.arange(0, 128, dtype=np.int64)
    t_a, r_a, g_a, y_a = build_val_task_batch(seq_data, contig_idx, max_len=DEFAULT_MAX_LEN)
    t_b, r_b, g_b = seq_data.get_eval_batch(0, 128, split="val", max_len=DEFAULT_MAX_LEN)
    assert torch.equal(t_a, t_b) and torch.equal(r_a, r_b) and torch.equal(g_a, g_b)
    assert torch.equal(y_a, torch.from_numpy(seq_data.val_tokens[:128].astype(np.int64)))
    print("[Smoke 2] build_val_task_batch matches SequenceData.get_eval_batch bit-for-bit", flush=True)

    # 3. Load winning backbone and check chunked vs unchunked full-softmax loss & grad parity.
    model_direct, _, _ = load_winning_backbone(
        args.checkpoint_path,
        args.data_dir,
        device,
        expected_sha256=args.expected_sha256 or None,
        trainable=True,
    )
    model_chunked, _, _ = load_winning_backbone(
        args.checkpoint_path,
        args.data_dir,
        device,
        expected_sha256=args.expected_sha256 or None,
        trainable=True,
    )
    # Eval mode disables dropout and fp32 disables non-deterministic bf16 SDPA atomics
    # so we test exact mathematical parity of chunked vs unchunked full-softmax loss & grads.
    model_direct.eval()
    model_chunked.eval()
    use_bf16 = device.type == "cuda"

    sample_users = finetune_user_idx[:64]
    toks, rats, gaps, targs = build_val_task_batch(seq_data, sample_users, max_len=DEFAULT_MAX_LEN)
    toks = toks.to(device)
    rats = rats.to(device)
    gaps = gaps.to(device)
    targs = targs.to(device)

    h_direct = model_direct.encode(toks, rats, gaps)[:, -1, :]
    loss_direct = final_pos_full_softmax_loss_and_backward(
        h_direct, targs, model_direct.item_emb, chunk_size=64, validate_targets=True
    )
    h_chunked = model_chunked.encode(toks, rats, gaps)[:, -1, :]
    loss_chunked = final_pos_full_softmax_loss_and_backward(
        h_chunked, targs, model_chunked.item_emb, chunk_size=16, validate_targets=True
    )

    loss_diff = abs(loss_direct - loss_chunked)
    max_grad_diff = 0.0
    for (name, pa), (_, pb) in zip(
        model_direct.named_parameters(), model_chunked.named_parameters()
    ):
        assert pa.grad is not None and pb.grad is not None, f"Missing grad for {name}"
        assert torch.isfinite(pa.grad).all(), f"Non-finite grad for {name}"
        max_grad_diff = max(max_grad_diff, float((pa.grad - pb.grad).abs().max().item()))
    if loss_diff > 1e-5 or max_grad_diff > 1e-5:
        raise AssertionError(
            f"Chunked vs unchunked full-softmax parity failed: "
            f"loss_diff={loss_diff:.3e}, max_grad_diff={max_grad_diff:.3e}"
        )
    print(
        f"[Smoke 3] Final-position full-softmax fp32 loss & grad parity verified "
        f"(loss={loss_direct:.6f}, loss_diff={loss_diff:.2e}, max_grad_diff={max_grad_diff:.2e})",
        flush=True,
    )

    # 4. Run 2 Adam steps in train mode (batch_size=128) and verify weight movement & pad row 0 == 0.
    del model_chunked
    model_direct.train()
    opt = torch.optim.Adam(model_direct.parameters(), lr=1e-4, fused=(device.type == "cuda"))
    before_proj = model_direct.blocks[-1].proj.weight.detach().clone()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for step_i in range(2):
        u_slice = finetune_user_idx[step_i * args.batch_size : (step_i + 1) * args.batch_size]
        stoks, srats, sgaps, stargs = build_val_task_batch(
            seq_data, u_slice, max_len=DEFAULT_MAX_LEN
        )
        opt.zero_grad(set_to_none=True)
        with autocast_ctx(device, use_bf16):
            sh = model_direct.encode(
                stoks.to(device), srats.to(device), sgaps.to(device)
            )[:, -1, :]
        sloss = final_pos_full_softmax_loss_and_backward(
            sh, stargs.to(device), model_direct.item_emb, chunk_size=args.softmax_chunk_size
        )
        opt.step()
        assert math.isfinite(sloss), f"Non-finite step loss at step {step_i}"
    step_peak_mb = peak_gpu_mb(device)
    param_delta = float((model_direct.blocks[-1].proj.weight.detach() - before_proj).abs().max().item())
    pad_max = float(model_direct.item_emb.weight[0].detach().abs().max().item())
    assert param_delta > 0.0, "Parameters did not move after Adam step"
    assert pad_max == 0.0, f"Padding row 0 became non-zero: {pad_max}"
    print(
        f"[Smoke 4] 2 Adam steps (bs={args.batch_size}) succeeded | "
        f"last_loss={sloss:.6f}, max_param_delta={param_delta:.3e}, "
        f"pad_row0_max={pad_max:.1e}, peak_gpu={step_peak_mb:.1f} MiB",
        flush=True,
    )

    # 5. Subset evaluator exact parity vs SequenceData.get_eval_inputs on 512 users.
    contig_512 = np.arange(0, 512, dtype=np.int64)
    sub_inputs = build_subset_val_eval_inputs(seq_data, contig_512)
    sub_metrics = evaluate_validation_subset(
        model_direct, seq_data, contig_512, sub_inputs, device, eval_batch_users=256
    )
    ref_inputs = seq_data.get_eval_inputs("val", num_eval_users=512)
    model_direct.eval()

    def _ref_score_fn(start: int, end: int) -> torch.Tensor:
        rtoks, rrats, rgaps = seq_data.get_eval_batch(
            start, end, split="val", max_len=DEFAULT_MAX_LEN
        )
        with autocast_ctx(device, use_bf16):
            rh = model_direct.encode(
                rtoks.to(device, non_blocking=True),
                rrats.to(device, non_blocking=True),
                rgaps.to(device, non_blocking=True),
            )[:, -1, :]
        return model_direct.score_all_items(rh)

    ref_metrics = evaluate_ranking(
        _ref_score_fn,
        ref_inputs["targets"],
        ref_inputs["history_offsets"],
        ref_inputs["history_tokens"],
        extra_history_tokens=None,
        batch_size=256,
        k=DEFAULT_EVAL_K,
    )
    sub_diff = max(abs(sub_metrics[m] - ref_metrics[m]) for m in METRIC_KEYS)
    if sub_diff > 1e-12:
        raise AssertionError(
            f"Subset evaluator diverged from get_eval_inputs reference: max_diff={sub_diff:.3e}"
        )
    print(
        f"[Smoke 5] Subset evaluator exact parity verified (n=512, max_diff={sub_diff:.2e}): "
        f"HR@10={sub_metrics['hr@10']:.6f}, NDCG@10={sub_metrics['ndcg@10']:.6f}, "
        f"MRR@10={sub_metrics['mrr@10']:.6f}",
        flush=True,
    )
    print(
        f"[Smoke] ALL CHECKS PASSED in {time.perf_counter() - t0:.2f}s "
        "(test_token untouched; no files written).",
        flush=True,
    )


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    t_all0 = time.perf_counter()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(
        f"=== Pattern C Fine-Tuning (Direct Backbone Fine-Tune | "
        f"seed={args.seed}, device={device}, lrs={[_format_lr_tag(x) for x in args.lrs]}, "
        f"smoke_test={args.smoke_test}) ===",
        flush=True,
    )

    t0 = time.perf_counter()
    seq_data, user_ids = load_val_only_data(args.data_dir)
    finetune_user_idx, holdout_user_idx = split_users(
        user_ids,
        num_holdout=NUM_HOLDOUT_USERS,
        seed=args.seed,
    )
    print(
        f"[Init] Loaded train+val data ONLY (test_token NOT read) in {time.perf_counter() - t0:.2f}s | "
        f"users={seq_data.num_users:,} ({len(finetune_user_idx):,} finetune / "
        f"{len(holdout_user_idx):,} holdout), items={seq_data.num_items:,}",
        flush=True,
    )

    if args.smoke_test:
        run_smoke_test(args, seq_data, user_ids, finetune_user_idx, holdout_user_idx, device)
        return

    if args.latency_only:
        summary_path = args.output_dir / f"summary_seed{args.seed}.json"
        if args.selected_checkpoint is not None:
            sel_ckpt_path = args.selected_checkpoint
        elif summary_path.is_file():
            prior_summary = json.loads(summary_path.read_text(encoding="utf-8"))
            sel_ckpt_path = Path(prior_summary["task2_finetune"]["selected_arm"]["checkpoint_path"])
        else:
            raise FileNotFoundError(
                f"Provide --selected-checkpoint or run full experiment first (missing {summary_path})"
            )
        t_lat0 = time.perf_counter()
        sel_model, sel_meta = load_finetuned_checkpoint(sel_ckpt_path, device)
        e2e_ref_model, _, _ = load_winning_backbone(
            args.checkpoint_path,
            args.data_dir,
            device,
            expected_sha256=args.expected_sha256 or None,
            trainable=False,
        )
        print(
            f"[Latency-Only] Loaded Pattern C ({sel_ckpt_path.name}, lr={sel_meta.get('lr_tag')}, "
            f"best_epoch={sel_meta.get('best_epoch')}) and unmodified E2E reference "
            f"(test_token NOT read).",
            flush=True,
        )
        latency_summary = benchmark_pattern_c_latency(
            sel_model,
            e2e_ref_model,
            seq_data,
            device,
            warmup_users=args.latency_warmup,
            timed_users=args.latency_users,
            seed=args.seed,
        )
        lat_elapsed = time.perf_counter() - t_lat0
        print_latency_summary(latency_summary, lat_elapsed)
        lat_out_path = args.output_dir / f"latency_only_seed{args.seed}.json"
        _atomic_save_json(
            lat_out_path,
            {
                "mode": "part_11_pattern_c_latency_only",
                "timestamp": datetime.datetime.now().astimezone().isoformat(),
                "seed": args.seed,
                "selected_checkpoint": str(sel_ckpt_path),
                "base_checkpoint": str(args.checkpoint_path),
                "elapsed_seconds": lat_elapsed,
                "latency": latency_summary,
            },
        )
        print(f"[Latency-Only] Saved standalone latency report to {lat_out_path}", flush=True)
        return

    # ------------------------------------------------------------------
    # Task 1: Load winning checkpoint and run mandatory sanity gate.
    # ------------------------------------------------------------------
    base_model, base_ckpt, base_sha256 = load_winning_backbone(
        args.checkpoint_path,
        args.data_dir,
        device,
        expected_sha256=args.expected_sha256 or None,
        trainable=False,
    )
    gate_info = run_task1_sanity_gate(
        base_model,
        base_ckpt,
        seq_data,
        device,
        eval_batch_users=args.eval_batch_users,
    )

    # Record Epoch 0 unmodified backbone baseline on the 10,000 holdout users.
    holdout_eval_inputs = build_subset_val_eval_inputs(seq_data, holdout_user_idx)
    epoch0_holdout = evaluate_validation_subset(
        base_model,
        seq_data,
        holdout_user_idx,
        holdout_eval_inputs,
        device,
        eval_batch_users=args.eval_batch_users,
        k=DEFAULT_EVAL_K,
    )
    print(
        f"[Task 1] Unmodified backbone on 10,000 holdout users (Epoch 0 baseline): "
        f"HR@10={epoch0_holdout['hr@10']:.6f}, NDCG@10={epoch0_holdout['ndcg@10']:.6f}, "
        f"MRR@10={epoch0_holdout['mrr@10']:.6f}",
        flush=True,
    )
    del base_model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Task 2: Fine-tune both predeclared LR arms (test data NOT read).
    # ------------------------------------------------------------------
    if len(seq_data.test_tokens) != 0:
        raise AssertionError("test_tokens must remain unread during Task 2")
    arm_results: list[dict[str, Any]] = []
    for lr in args.lrs:
        arm_res = run_finetune_arm(
            lr,
            args,
            seq_data,
            finetune_user_idx,
            holdout_user_idx,
            holdout_eval_inputs,
            epoch0_holdout,
            device,
        )
        arm_results.append(arm_res)

    # Select winning arm strictly by best holdout NDCG@10.
    selected_arm = max(arm_results, key=lambda r: r["best_holdout_metrics"]["ndcg@10"])
    print("\n=== Task 2: Holdout Model Selection Summary (10,000 holdout users, val task) ===", flush=True)
    print(
        f"  {'Arm':22s} | {'Best Ep':>7s} | {'Stop Ep':>7s} | "
        f"{'HR@10':>8s} | {'NDCG@10':>8s} | {'MRR@10':>8s} | {'Delta vs Ep0':>12s}",
        flush=True,
    )
    print("  " + "-" * 86, flush=True)
    print(
        f"  {'Epoch 0 (unmodified)':22s} | {'0':>7s} | {'—':>7s} | "
        f"{epoch0_holdout['hr@10']:8.6f} | {epoch0_holdout['ndcg@10']:8.6f} | "
        f"{epoch0_holdout['mrr@10']:8.6f} | {0.0:+12.6f}",
        flush=True,
    )
    for res in arm_results:
        m = res["best_holdout_metrics"]
        tag = f"lr={res['lr_tag']}" + (" [SELECTED]" if res is selected_arm else "")
        print(
            f"  {tag:22s} | {res['best_epoch']:7d} | {res['stopped_epoch']:7d} | "
            f"{m['hr@10']:8.6f} | {m['ndcg@10']:8.6f} | {m['mrr@10']:8.6f} | "
            f"{res['delta_best_ndcg10_vs_epoch0']:+12.6f}",
            flush=True,
        )

    # Reload selected checkpoint from disk and verify exact holdout reproduction before Task 3.
    selected_ckpt_path = Path(selected_arm["checkpoint_path"])
    selected_model, _ = load_finetuned_checkpoint(selected_ckpt_path, device)
    reloaded_holdout = evaluate_validation_subset(
        selected_model,
        seq_data,
        holdout_user_idx,
        holdout_eval_inputs,
        device,
        eval_batch_users=args.eval_batch_users,
        k=DEFAULT_EVAL_K,
    )
    reload_diff = max(
        abs(reloaded_holdout[m] - selected_arm["best_holdout_metrics"][m]) for m in METRIC_KEYS
    )
    if reload_diff > RELOAD_PARITY_TOL:
        raise AssertionError(
            f"Reloaded selected checkpoint holdout mismatch: max_diff={reload_diff:.3e} "
            f"> tol={RELOAD_PARITY_TOL:.1e}"
        )
    print(
        f"[Task 2] Selected checkpoint reloaded & verified from {selected_ckpt_path} "
        f"(max_holdout_diff={reload_diff:.2e} <= {RELOAD_PARITY_TOL:.1e})",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Task 3: Single test evaluation + interleaved batch-1 latency.
    # ------------------------------------------------------------------
    seq_data.test_tokens = load_test_tokens_once(args.data_dir, seq_data, user_ids)
    test_metrics, test_eval_s = run_task3_single_test_eval(
        selected_model,
        seq_data,
        device,
        eval_batch_users=args.eval_batch_users,
    )
    delta_vs_e2e = {m: test_metrics[m] - TRANSFORMER_E2E_TEST_METRICS[m] for m in METRIC_KEYS}
    delta_vs_pa = {m: test_metrics[m] - PATTERN_A_FIXED_MLP_TEST_METRICS[m] for m in METRIC_KEYS}
    delta_vs_pb = {m: test_metrics[m] - PATTERN_B_FIXED_MLP_TEST_METRICS[m] for m in METRIC_KEYS}

    print(
        f"\n=== Task 3: Single Protocol A Test Evaluation (All {seq_data.num_users:,} Users, "
        f"Full Catalog, {test_eval_s:.2f}s) ===",
        flush=True,
    )
    print(
        f"  Selected Pattern C (lr={selected_arm['lr_tag']}, best_epoch={selected_arm['best_epoch']}): "
        f"HR@10={test_metrics['hr@10']:.6f}, NDCG@10={test_metrics['ndcg@10']:.6f}, "
        f"MRR@10={test_metrics['mrr@10']:.6f}",
        flush=True,
    )
    print(
        f"  Delta vs Transformer E2E ({TRANSFORMER_E2E_TEST_METRICS['ndcg@10']:.6f}): "
        f"HR@10={delta_vs_e2e['hr@10']:+.6f}, NDCG@10={delta_vs_e2e['ndcg@10']:+.6f}, "
        f"MRR@10={delta_vs_e2e['mrr@10']:+.6f}",
        flush=True,
    )
    print(
        f"  Delta vs Pattern A fixed ({PATTERN_A_FIXED_MLP_TEST_METRICS['ndcg@10']:.6f}): "
        f"HR@10={delta_vs_pa['hr@10']:+.6f}, NDCG@10={delta_vs_pa['ndcg@10']:+.6f}, "
        f"MRR@10={delta_vs_pa['mrr@10']:+.6f}",
        flush=True,
    )
    print(
        f"  Delta vs Pattern B fixed ({PATTERN_B_FIXED_MLP_TEST_METRICS['ndcg@10']:.6f}): "
        f"HR@10={delta_vs_pb['hr@10']:+.6f}, NDCG@10={delta_vs_pb['ndcg@10']:+.6f}, "
        f"MRR@10={delta_vs_pb['mrr@10']:+.6f}",
        flush=True,
    )

    latency_summary: dict[str, Any] | None = None
    if not args.skip_latency:
        t_lat0 = time.perf_counter()
        e2e_ref_model, _, _ = load_winning_backbone(
            args.checkpoint_path,
            args.data_dir,
            device,
            expected_sha256=args.expected_sha256 or None,
            trainable=False,
        )
        latency_summary = benchmark_pattern_c_latency(
            selected_model,
            e2e_ref_model,
            seq_data,
            device,
            warmup_users=args.latency_warmup,
            timed_users=args.latency_users,
            seed=args.seed,
        )
        print_latency_summary(latency_summary, time.perf_counter() - t_lat0)
        del e2e_ref_model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    total_runtime_s = time.perf_counter() - t_all0
    git_commit, git_dirty = get_git_provenance(_repo_root)
    report = {
        "mode": "part_11_pattern_c_finetune",
        "protocol": (
            "Protocol A (MovieLens 25M, leave-last-2-out by time, 162,541 users, "
            "59,047 items, token 0 padding, full-catalog evaluation via src/metrics.py)"
        ),
        "timestamp": datetime.datetime.now().astimezone().isoformat(),
        "git_commit": git_commit,
        "git_tracked_dirty": git_dirty,
        "seed": args.seed,
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
        "torch_version": torch.__version__,
        "precision": "bf16" if device.type == "cuda" else "fp32",
        "base_checkpoint_path": str(args.checkpoint_path),
        "base_checkpoint_sha256": base_sha256,
        "config": {
            "predeclared_lrs": [float(x) for x in args.lrs],
            "batch_size": args.batch_size,
            "softmax_chunk_size": args.softmax_chunk_size,
            "eval_batch_users": args.eval_batch_users,
            "max_epochs": args.max_epochs,
            "patience": args.patience,
            "num_finetune_users": int(len(finetune_user_idx)),
            "num_holdout_users": int(len(holdout_user_idx)),
            "optimizer": "Adam",
            "loss": f"full_softmax_cross_entropy_tokens_1_to_{seq_data.num_items}_final_position",
        },
        "task1_sanity_gate": gate_info,
        "task2_finetune": {
            "epoch0_holdout_metrics": epoch0_holdout,
            "arms": arm_results,
            "selected_arm": {
                "lr": selected_arm["lr"],
                "lr_tag": selected_arm["lr_tag"],
                "best_epoch": selected_arm["best_epoch"],
                "checkpoint_path": selected_arm["checkpoint_path"],
                "best_holdout_metrics": selected_arm["best_holdout_metrics"],
                "reload_max_abs_diff": reload_diff,
            },
        },
        "task3_test": {
            "pattern_c_test_metrics": test_metrics,
            "delta_vs_transformer_e2e": delta_vs_e2e,
            "delta_vs_pattern_a_fixed_mlp": delta_vs_pa,
            "delta_vs_pattern_b_fixed_mlp": delta_vs_pb,
            "eval_seconds": test_eval_s,
        },
        "task3_latency": latency_summary,
        "total_runtime_seconds": total_runtime_s,
    }
    summary_path = args.output_dir / f"summary_seed{args.seed}.json"
    _atomic_save_json(summary_path, report)
    print(
        f"\n[Done] Saved summary to {summary_path} | Total runtime: {total_runtime_s:.2f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
