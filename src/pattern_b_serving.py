"""Pattern B (Frozen Transformer v1 in the Serving Graph + Fixed MLP Head) on MovieLens 25M.

Evaluates a frozen RecoFoundation Transformer v1 inside the serving graph together with
Part 9.1's fixed MLP scoring head under Protocol A (leave-last-2-out by time, 162,541
users, 59,047 items, token 0 padding):
  - Task 1: Load (or retrain identically on fallback) Part 9.1's fixed MLP head + scaler,
    and verify exact reproduction of Part 9.1's holdout top-500 cascade NDCG@10.
  - Task 2: Run three mandatory fail-fast sanity gates (state fidelity, serving path
    fidelity on fresh train+val states, and fresh Recall@500 ceiling).
  - Task 3: Evaluate Pattern B once on Protocol A test split across all 162,541 users.
  - Task 4: Benchmark batch-size-1 GPU serving latency interleaved with Pattern A cascade.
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
from dataclasses import dataclass  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from src.dataset import (  # noqa: E402
    DEFAULT_DATA_DIR,
    DEFAULT_GENRE_MAP_PATH,
    SequenceData,
)
from src.export_embeddings import (  # noqa: E402
    EXPECTED_WINNING_SETTINGS,
    compute_sha256,
    get_git_provenance,
    validate_checkpoint_settings,
)
from src.metrics import evaluate_ranking  # noqa: E402
from src.model import RecoFoundationTransformerV1  # noqa: E402
from src.pattern_a_ranker import (  # noqa: E402
    DEFAULT_ARTIFACT_DIR,
    DEFAULT_CHECKPOINT_PATH,
    DEFAULT_EVAL_BATCH_USERS,
    DEFAULT_LATENCY_USERS,
    DEFAULT_LATENCY_WARMUP,
    DEFAULT_LR,
    DEFAULT_MAX_EPOCHS,
    DEFAULT_PATIENCE,
    DEFAULT_RETRIEVAL_CHUNK_SIZE,
    DEFAULT_USER_BATCH_SIZE,
    EPSILON,
    EXPECTED_ARTIFACT_VERSION,
    MIN_VALID_CANDIDATE_SCORE,
    MLP_DROPOUT,
    MLP_HIDDEN_1,
    MLP_HIDDEN_2,
    NON_CANDIDATE_SCORE_FLOOR,
    NO_GENRES_LABEL,
    NUM_CANDIDATES,
    NUM_HOLDOUT_USERS,
    NUM_SCALAR_FEATURES,
    SCALAR_FEATURE_NAMES,
    EmbeddingArtifact,
    FeatureScaler,
    FeatureTables,
    MLPRanker,
    build_feature_tables,
    build_full_top_k_training_pool,
    build_genre_matrices,
    compute_batched_mlp_inputs,
    compute_item_log_popularity,
    compute_recall_at_k,
    evaluate_holdout_cascade_top500,
    fit_scalar_scaler_from_pool,
    load_aligned_data,
    load_and_validate_artifact,
    retrieve_top_k_candidates,
    set_seed,
    split_users,
    train_fixed_mlp_ranker,
)
from src.train_v1 import autocast_ctx, sync_device  # noqa: E402

DEFAULT_HEAD_CHECKPOINT_PATH = (
    _repo_root / "artifacts" / "pattern_a" / "mlp_ranker_fixed_seed42.pt"
)
DEFAULT_OUTPUT_DIR = _repo_root / "artifacts" / "pattern_b"
DEFAULT_SEED = 42
DEFAULT_EVAL_K = 10

EXPECTED_HEAD_MODE = "part_9_1_fixed_mlp"
EXPECTED_HEAD_ARCH: dict[str, Any] = {
    "embed_dim": 256,
    "num_scalar_features": NUM_SCALAR_FEATURES,
    "hidden_1": MLP_HIDDEN_1,
    "hidden_2": MLP_HIDDEN_2,
    "dropout": MLP_DROPOUT,
}
EXPECTED_HOLDOUT_NDCG10 = 0.2168831787383055
HEAD_HOLDOUT_NDCG10_TOL = 1e-5

GATE1_BATCHED_USERS = 2048
GATE1_SINGLE_USERS = 1024
GATE1_BATCHED_MEAN_TOL = 1e-3
GATE1_BATCHED_MAX_TOL = 2e-2
GATE1_SINGLE_MEAN_TOL = 2e-3
GATE1_SINGLE_MAX_TOL = 5e-2
GATE1_ITEM_EMB_MAX_TOL = 1e-7

TRANSFORMER_E2E_TEST_METRICS: dict[str, float] = {
    "hr@10": 0.315680,
    "ndcg@10": 0.193148,
    "mrr@10": 0.155590,
}
PATTERN_A_FIXED_MLP_TEST_METRICS: dict[str, float] = {
    "hr@10": 0.25367753366842827,
    "ndcg@10": 0.1450749417093949,
    "mrr@10": 0.11191376573803159,
}
STALE_TEST_RECALL_AT_500 = 0.8415353664613852
PART9_CASCADE_LATENCY_MS: dict[str, float] = {
    "p50_ms": 0.778,
    "p99_ms": 0.990,
}

GATE2_METRIC_TOL = 1e-4
DOT_PARITY_TOL = 1e-4
GENRE_SPOT_CHECK_TOL = 1e-6
HEAD_SINGLE_VS_BATCHED_TOL = 1e-4
PERM_INVARIANCE_TOL = 1e-5
UNPADDED_ENCODE_PARITY_TOL = 2e-2

SMOKE_TEST_EVENT_COUNT_USERS = 1000
SMOKE_TEST_PARITY_USERS = 32
SMOKE_TEST_PERM_USERS = 64
LATENCY_WARMUP_PASSES = 3
MIN_LATENCY_USERS = 300
GENRE_CHUNK_USERS = 8192
METRIC_KEYS: tuple[str, ...] = ("hr@10", "ndcg@10", "mrr@10")


@dataclass(frozen=True)
class ItemServingTables:
    """Static GPU-resident item-side tables used by Pattern B serving (zero user state)."""

    item_emb: torch.Tensor  # (num_items + 1, D), float32 (row 0 = 0)
    item_norm: torch.Tensor  # (num_items + 1,), float32
    item_log_pop: torch.Tensor  # (num_items + 1,), float32
    item_genre_weights: torch.Tensor  # (num_items + 1, num_genres), float32
    item_has_genre: torch.Tensor  # (num_items + 1, num_genres), float32


@dataclass(frozen=True)
class Gate2Output:
    """Outputs captured during Gate 2's single full-catalog fresh-state pass."""

    metrics: dict[str, float]
    diffs_vs_e2e: dict[str, float]
    max_abs_metric_diff: float
    fresh_user_emb: np.ndarray  # (num_users, D), float32
    fresh_top_tokens: np.ndarray  # (num_users, K), int32
    fresh_top_dots: np.ndarray  # (num_users, K), float32
    users_checked: int
    batches_checked: int
    elapsed_seconds: float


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
        help="Path to the winning Transformer v1 checkpoint.",
    )
    parser.add_argument(
        "--head-checkpoint",
        type=Path,
        default=DEFAULT_HEAD_CHECKPOINT_PATH,
        help="Path to Part 9.1's saved fixed MLP checkpoint (falls back to retraining if missing).",
    )
    parser.add_argument(
        "--retrain-head",
        action="store_true",
        help="Force retraining Part 9.1's fixed MLP head instead of loading --head-checkpoint.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for gitignored Pattern B summary JSON.",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--eval-batch-users",
        type=int,
        default=DEFAULT_EVAL_BATCH_USERS,
        help="Batch size in users for transformer encoding and ranking evaluation.",
    )
    parser.add_argument(
        "--retrieval-chunk-size",
        type=int,
        default=DEFAULT_RETRIEVAL_CHUNK_SIZE,
        help="Chunk size for Part 8 validation Stage 1 retrieval in Task 1.",
    )
    parser.add_argument("--lr", type=float, default=DEFAULT_LR)
    parser.add_argument("--user-batch-size", type=int, default=DEFAULT_USER_BATCH_SIZE)
    parser.add_argument("--max-epochs", type=int, default=DEFAULT_MAX_EPOCHS)
    parser.add_argument("--patience", type=int, default=DEFAULT_PATIENCE)
    parser.add_argument("--latency-warmup", type=int, default=DEFAULT_LATENCY_WARMUP)
    parser.add_argument("--latency-users", type=int, default=DEFAULT_LATENCY_USERS)
    parser.add_argument(
        "--skip-latency",
        action="store_true",
        help="Skip Task 4 latency benchmark.",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run fast verification without touching test_tokens or writing results/artifacts.",
    )
    args = parser.parse_args(argv)
    _validate_cli_args(args)
    return args


def _atomic_save_json(path: Path, payload: dict[str, Any]) -> None:
    """Write JSON atomically via a unique sibling temporary file and os.replace."""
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


def _validate_cli_args(args: argparse.Namespace) -> None:
    """Validate numeric bounds and resolve filesystem paths on parsed CLI args."""
    positive_flags = (
        ("--eval-batch-users", args.eval_batch_users),
        ("--retrieval-chunk-size", args.retrieval_chunk_size),
        ("--user-batch-size", args.user_batch_size),
        ("--max-epochs", args.max_epochs),
        ("--patience", args.patience),
    )
    for flag, val in positive_flags:
        if val <= 0:
            raise ValueError(f"{flag} must be positive, got {val}")
    for flag, val in (("--seed", args.seed), ("--latency-warmup", args.latency_warmup)):
        if val < 0:
            raise ValueError(f"{flag} must be non-negative, got {val}")
    if not (math.isfinite(args.lr) and args.lr > 0.0):
        raise ValueError(f"--lr must be finite and positive, got {args.lr}")
    if not args.smoke_test and not args.skip_latency and args.latency_users < MIN_LATENCY_USERS:
        raise ValueError(
            f"--latency-users must be at least {MIN_LATENCY_USERS}, got {args.latency_users}"
        )

    for attr in (
        "artifact_dir",
        "data_dir",
        "genre_map_path",
        "checkpoint_path",
        "head_checkpoint",
        "output_dir",
    ):
        setattr(args, attr, getattr(args, attr).expanduser().resolve())


def load_frozen_transformer(
    checkpoint_path: Path,
    artifact: EmbeddingArtifact,
    data_dir: Path,
    device: torch.device,
    *,
    expected_sha256: str | None = None,
) -> tuple[RecoFoundationTransformerV1, dict[str, Any]]:
    """Verify SHA-256, safe-load, validate winning settings, and freeze Transformer v1."""
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Transformer v1 checkpoint not found: {checkpoint_path}")

    if expected_sha256 is not None:
        actual_sha256 = compute_sha256(checkpoint_path)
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

    transformer = RecoFoundationTransformerV1(**ckpt["model_config"]).to(device)
    transformer.load_state_dict(ckpt["model_state_dict"])
    if transformer.use_genre_profile:
        raise AssertionError("Expected winning Transformer v1 with use_genre_profile=False")
    if (transformer.num_items, transformer.embed_dim) != (artifact.num_items, artifact.embed_dim):
        raise AssertionError(
            f"Transformer shape ({transformer.num_items}, {transformer.embed_dim}) != "
            f"artifact ({artifact.num_items}, {artifact.embed_dim})"
        )

    transformer.eval()
    transformer.requires_grad_(False)
    if transformer.count_trainable_parameters() != 0:
        raise AssertionError(
            f"Transformer must be frozen (0 trainable params), found "
            f"{transformer.count_trainable_parameters()}"
        )
    return transformer, ckpt


def _validate_scaler_dict(scaler_dict: Any) -> None:
    """Validate serialized Part 9.1 FeatureScaler dict entries."""
    if not isinstance(scaler_dict, dict):
        raise ValueError("Head checkpoint scaler must be a dict")
    for fname in SCALAR_FEATURE_NAMES:
        entry = scaler_dict.get(fname)
        if not isinstance(entry, dict) or not {"mean", "std"}.issubset(entry):
            raise ValueError(f"Head checkpoint scaler missing mean/std for {fname!r}")
        mean_v, std_v = float(entry["mean"]), float(entry["std"])
        if not (math.isfinite(mean_v) and math.isfinite(std_v) and std_v > 0.0):
            raise ValueError(
                f"Head checkpoint scaler invalid stats for {fname!r}: mean={mean_v}, std={std_v}"
            )


def _validate_head_checkpoint_payload(
    saved: Any,
    expected_artifact_version: str,
) -> None:
    """Fail fast if a saved Part 9.1 fixed MLP head checkpoint does not match pinned specs."""
    if not isinstance(saved, dict):
        raise ValueError(f"Head checkpoint must be a dict, got {type(saved).__name__}")
    required_keys = ("state_dict", "scaler", "mode", "artifact_version", "feature_names", "arch")
    missing = [k for k in required_keys if k not in saved]
    if missing:
        raise ValueError(f"Head checkpoint missing required key(s): {missing}")

    type_checks: tuple[tuple[str, Any, type | tuple[type, ...]], ...] = (
        ("state_dict", saved["state_dict"], dict),
        ("feature_names", saved["feature_names"], (list, tuple)),
        ("arch", saved["arch"], dict),
    )
    for field_name, val, expected_type in type_checks:
        if not isinstance(val, expected_type):
            raise ValueError(
                f"Head checkpoint {field_name} has invalid type {type(val).__name__}"
            )

    expected_fields: tuple[tuple[str, Any, Any], ...] = (
        ("mode", saved["mode"], EXPECTED_HEAD_MODE),
        ("artifact_version", saved["artifact_version"], expected_artifact_version),
        ("feature_names", list(saved["feature_names"]), list(SCALAR_FEATURE_NAMES)),
        ("arch", dict(saved["arch"]), EXPECTED_HEAD_ARCH),
    )
    for field_name, actual, expected in expected_fields:
        if actual != expected:
            raise ValueError(
                f"Head checkpoint {field_name} {actual!r} != expected {expected!r}"
            )
    _validate_scaler_dict(saved["scaler"])


def _scaler_from_dict(
    scaler_dict: dict[str, dict[str, float]],
    device: torch.device,
) -> FeatureScaler:
    """Reconstruct a GPU/CPU FeatureScaler from a serialized Part 9.1 scaler dict."""
    means = [float(scaler_dict[name]["mean"]) for name in SCALAR_FEATURE_NAMES]
    stds = [float(scaler_dict[name]["std"]) for name in SCALAR_FEATURE_NAMES]
    return FeatureScaler(
        mean=torch.tensor(means, dtype=torch.float32, device=device),
        std=torch.tensor(stds, dtype=torch.float32, device=device),
    )


def _retrain_part9_1_head(
    args: argparse.Namespace,
    train_user_idx: np.ndarray,
    holdout_user_idx: np.ndarray,
    val_top_tokens: np.ndarray,
    val_top_dots: np.ndarray,
    seq_data: SequenceData,
    tables_part8: FeatureTables,
    device: torch.device,
) -> tuple[MLPRanker, FeatureScaler, dict[str, Any]]:
    """Retrain Part 9.1's fixed MLP head identically using imported Pattern A utilities."""
    pool = build_full_top_k_training_pool(
        train_user_idx,
        val_top_tokens,
        seq_data.val_tokens,
        seq_data,
        device=device,
    )
    scaler = fit_scalar_scaler_from_pool(train_user_idx, pool, tables_part8)
    mlp_model, retrain_summary = train_fixed_mlp_ranker(
        train_user_idx,
        holdout_user_idx,
        pool,
        val_top_tokens,
        val_top_dots,
        seq_data.val_tokens,
        tables_part8,
        scaler,
        lr=args.lr,
        user_batch_size=args.user_batch_size,
        max_epochs=args.max_epochs,
        patience=args.patience,
        seed=args.seed,
        eval_batch_users=args.eval_batch_users,
    )
    del pool
    return mlp_model, scaler, retrain_summary


def _verify_head_holdout_cascade(
    mlp_model: MLPRanker,
    scaler: FeatureScaler,
    holdout_user_idx: np.ndarray,
    val_top_tokens: np.ndarray,
    val_top_dots: np.ndarray,
    seq_data: SequenceData,
    tables_part8: FeatureTables,
    *,
    eval_batch_users: int,
    seed: int,
) -> tuple[dict[str, float], float | None, float | None]:
    """Verify frozen head reproduces Part 9.1's holdout cascade NDCG@10 on the default seed."""
    holdout_metrics = evaluate_holdout_cascade_top500(
        mlp_model,
        holdout_user_idx,
        val_top_tokens,
        val_top_dots,
        seq_data.val_tokens,
        tables_part8,
        scaler,
        batch_users=eval_batch_users,
        k=DEFAULT_EVAL_K,
    )
    if seed != DEFAULT_SEED:
        return holdout_metrics, None, None

    ndcg_diff = abs(holdout_metrics["ndcg@10"] - EXPECTED_HOLDOUT_NDCG10)
    if ndcg_diff > HEAD_HOLDOUT_NDCG10_TOL:
        raise AssertionError(
            f"Task 1 head verification failed: holdout cascade NDCG@10="
            f"{holdout_metrics['ndcg@10']:.12f} vs expected {EXPECTED_HOLDOUT_NDCG10:.12f} "
            f"(abs_diff={ndcg_diff:.3e} > tol={HEAD_HOLDOUT_NDCG10_TOL:.1e})"
        )
    return holdout_metrics, EXPECTED_HOLDOUT_NDCG10, ndcg_diff


def load_or_retrain_head(
    args: argparse.Namespace,
    artifact: EmbeddingArtifact,
    seq_data: SequenceData,
    tables_part8: FeatureTables,
    device: torch.device,
) -> tuple[MLPRanker, FeatureScaler, dict[str, Any], np.ndarray, np.ndarray, np.ndarray]:
    """Task 1: Load (or retrain identically on fallback) Part 9.1's fixed MLP head and verify holdout."""
    t0 = time.perf_counter()
    use_loaded = args.head_checkpoint.is_file() and not args.retrain_head
    if use_loaded and args.seed != DEFAULT_SEED:
        raise ValueError(
            f"Loaded Part 9.1 head checkpoint requires --seed {DEFAULT_SEED} for deterministic "
            f"holdout verification, got --seed {args.seed}; pass --retrain-head to train under "
            "a custom seed."
        )

    val_top_tokens, val_top_dots = retrieve_top_k_candidates(
        tables_part8,
        seq_data.train_offsets,
        seq_data.train_tokens,
        extra_mask_tokens=None,
        k=NUM_CANDIDATES,
        chunk_size=args.retrieval_chunk_size,
    )
    train_user_idx, holdout_user_idx = split_users(
        artifact.user_ids,
        num_holdout=NUM_HOLDOUT_USERS,
        seed=args.seed,
    )

    retrain_summary: dict[str, Any] | None = None
    if use_loaded:
        saved = torch.load(args.head_checkpoint, map_location=device, weights_only=True)
        _validate_head_checkpoint_payload(saved, artifact.version)
        mlp_model = MLPRanker(**saved["arch"]).to(device)
        mlp_model.load_state_dict(saved["state_dict"])
        scaler = _scaler_from_dict(saved["scaler"], device)
        head_path = "loaded"
        head_ckpt_record: str | None = str(args.head_checkpoint)
    else:
        reason = "--retrain-head set" if args.retrain_head else f"missing {args.head_checkpoint}"
        print(f"[Task 1] Retraining Part 9.1 fixed MLP head ({reason})...", flush=True)
        mlp_model, scaler, retrain_summary = _retrain_part9_1_head(
            args,
            train_user_idx,
            holdout_user_idx,
            val_top_tokens,
            val_top_dots,
            seq_data,
            tables_part8,
            device,
        )
        head_path = "retrained"
        head_ckpt_record = None

    mlp_model.eval()
    mlp_model.requires_grad_(False)
    trainable = sum(p.numel() for p in mlp_model.parameters() if p.requires_grad)
    if trainable != 0:
        raise AssertionError(f"MLP head must be frozen (0 trainable params), found {trainable}")

    holdout_metrics, expected_ndcg, ndcg_diff = _verify_head_holdout_cascade(
        mlp_model,
        scaler,
        holdout_user_idx,
        val_top_tokens,
        val_top_dots,
        seq_data,
        tables_part8,
        eval_batch_users=args.eval_batch_users,
        seed=args.seed,
    )

    elapsed_s = time.perf_counter() - t0
    diff_note = f"abs_diff={ndcg_diff:.2e}" if ndcg_diff is not None else f"custom_seed={args.seed}"
    print(
        f"[Task 1] Head ready (head_path={head_path}) in {elapsed_s:.2f}s | "
        f"Holdout cascade (10,000 users, val top-{NUM_CANDIDATES}): "
        f"HR@10={holdout_metrics['hr@10']:.6f}, NDCG@10={holdout_metrics['ndcg@10']:.6f}, "
        f"MRR@10={holdout_metrics['mrr@10']:.6f} ({diff_note})",
        flush=True,
    )

    head_info: dict[str, Any] = {
        "head_path": head_path,
        "head_checkpoint": head_ckpt_record,
        "num_params": sum(p.numel() for p in mlp_model.parameters()),
        "trainable_params_after_freeze": trainable,
        "holdout_cascade_metrics": holdout_metrics,
        "expected_holdout_ndcg10": expected_ndcg,
        "holdout_ndcg10_abs_diff": ndcg_diff,
        "scaler": scaler.to_dict(),
        "elapsed_seconds": elapsed_s,
        "retrain_summary": retrain_summary,
    }
    return mlp_model, scaler, head_info, val_top_tokens, val_top_dots, holdout_user_idx


def _build_eval_batch_for_users(
    seq_data: SequenceData,
    user_indices: np.ndarray,
    *,
    split: str,
    max_len: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Assemble left-padded eval tensors for an arbitrary list of user indices."""
    tok_list: list[torch.Tensor] = []
    rat_list: list[torch.Tensor] = []
    gap_list: list[torch.Tensor] = []
    for u_raw in user_indices:
        u = int(u_raw)
        toks, rats, gaps = seq_data.get_eval_batch(u, u + 1, split=split, max_len=max_len)
        tok_list.append(toks)
        rat_list.append(rats)
        gap_list.append(gaps)
    return torch.cat(tok_list, dim=0), torch.cat(rat_list, dim=0), torch.cat(gap_list, dim=0)


@torch.no_grad()
def _encode_batched_val_states(
    transformer: RecoFoundationTransformerV1,
    seq_data: SequenceData,
    sampled_users: np.ndarray,
    device: torch.device,
    *,
    eval_batch_users: int,
) -> np.ndarray:
    """Encode sampled users' train histories in batches (split='val', bf16 on CUDA)."""
    use_bf16 = device.type == "cuda"
    max_len = int(transformer.max_len)
    out = np.empty((len(sampled_users), int(transformer.embed_dim)), dtype=np.float32)
    for start in range(0, len(sampled_users), eval_batch_users):
        end = min(start + eval_batch_users, len(sampled_users))
        toks, rats, gaps = _build_eval_batch_for_users(
            seq_data, sampled_users[start:end], split="val", max_len=max_len
        )
        with autocast_ctx(device, use_bf16):
            h_last = transformer.encode(
                toks.to(device, non_blocking=True),
                rats.to(device, non_blocking=True),
                gaps.to(device, non_blocking=True),
            )[:, -1, :]
        out[start:end] = h_last.float().cpu().numpy()
    return out


@torch.no_grad()
def _encode_single_val_states(
    transformer: RecoFoundationTransformerV1,
    seq_data: SequenceData,
    single_users: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    """Encode sampled users' train histories one user at a time (bs=1, split='val')."""
    use_bf16 = device.type == "cuda"
    max_len = int(transformer.max_len)
    out = np.empty((len(single_users), int(transformer.embed_dim)), dtype=np.float32)
    for i, u_raw in enumerate(single_users):
        u = int(u_raw)
        toks, rats, gaps = seq_data.get_eval_batch(u, u + 1, split="val", max_len=max_len)
        with autocast_ctx(device, use_bf16):
            h_last = transformer.encode(
                toks.to(device, non_blocking=True),
                rats.to(device, non_blocking=True),
                gaps.to(device, non_blocking=True),
            )[:, -1, :]
        out[i] = h_last.float().cpu().numpy()[0]
    return out


def _assert_state_diff_within_tol(
    recomputed: np.ndarray,
    reference: np.ndarray,
    *,
    label: str,
    mean_tol: float,
    max_tol: float,
) -> tuple[float, float]:
    """Compute float64 mean/max abs diff vs reference and fail fast if out of tolerance."""
    if not np.isfinite(recomputed).all():
        raise AssertionError(f"Gate 1 failed ({label}): non-finite values in Transformer states")
    diff = np.abs(recomputed.astype(np.float64) - reference.astype(np.float64))
    mean_diff = float(diff.mean())
    max_diff = float(diff.max())
    if mean_diff > mean_tol or max_diff > max_tol:
        raise AssertionError(
            f"Gate 1 FAILED ({label}): mean_abs_diff={mean_diff:.3e} (tol<={mean_tol:.1e}), "
            f"max_abs_diff={max_diff:.3e} (tol<={max_tol:.1e})"
        )
    return mean_diff, max_diff


@torch.no_grad()
def run_gate1_state_fidelity(
    transformer: RecoFoundationTransformerV1,
    artifact: EmbeddingArtifact,
    seq_data: SequenceData,
    device: torch.device,
    *,
    eval_batch_users: int = DEFAULT_EVAL_BATCH_USERS,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Gate 1: Verify in-graph Transformer train-history states & item embeddings match Part 8."""
    t0 = time.perf_counter()
    transformer.eval()

    rng = np.random.default_rng(seed)
    sampled_users = np.sort(
        rng.choice(seq_data.num_users, size=GATE1_BATCHED_USERS, replace=False)
    ).astype(np.int64)
    single_users = sampled_users[:GATE1_SINGLE_USERS]

    h_batched = _encode_batched_val_states(
        transformer, seq_data, sampled_users, device, eval_batch_users=eval_batch_users
    )
    h_single = _encode_single_val_states(transformer, seq_data, single_users, device)
    ckpt_item_emb = transformer.item_emb.weight[1:].detach().cpu().float().numpy()
    item_emb_max_diff = float(
        np.abs(
            ckpt_item_emb.astype(np.float64) - artifact.item_embeddings.astype(np.float64)
        ).max()
    )
    pad_row_max = float(transformer.item_emb.weight[0].detach().abs().max().item())

    sync_device(device)
    elapsed_s = time.perf_counter() - t0

    batched_mean_diff, batched_max_diff = _assert_state_diff_within_tol(
        h_batched,
        artifact.user_embeddings[sampled_users],
        label="batched",
        mean_tol=GATE1_BATCHED_MEAN_TOL,
        max_tol=GATE1_BATCHED_MAX_TOL,
    )
    single_mean_diff, single_max_diff = _assert_state_diff_within_tol(
        h_single,
        artifact.user_embeddings[single_users],
        label="single-user",
        mean_tol=GATE1_SINGLE_MEAN_TOL,
        max_tol=GATE1_SINGLE_MAX_TOL,
    )

    print(
        f"[Gate 1] State fidelity (zero test access, {elapsed_s:.2f}s):\n"
        f"  Batched (n={GATE1_BATCHED_USERS}, bs={eval_batch_users}): "
        f"mean_abs_diff={batched_mean_diff:.3e} (tol<={GATE1_BATCHED_MEAN_TOL:.1e}), "
        f"max_abs_diff={batched_max_diff:.3e} (tol<={GATE1_BATCHED_MAX_TOL:.1e})\n"
        f"  Single  (n={GATE1_SINGLE_USERS}, bs=1):   "
        f"mean_abs_diff={single_mean_diff:.3e} (tol<={GATE1_SINGLE_MEAN_TOL:.1e}), "
        f"max_abs_diff={single_max_diff:.3e} (tol<={GATE1_SINGLE_MAX_TOL:.1e})\n"
        f"  Item embeddings vs Part 8: max_abs_diff={item_emb_max_diff:.3e} "
        f"(tol<={GATE1_ITEM_EMB_MAX_TOL:.1e}), pad_row0_max={pad_row_max:.3e}",
        flush=True,
    )

    if item_emb_max_diff > GATE1_ITEM_EMB_MAX_TOL:
        raise AssertionError(
            f"Gate 1 FAILED (item embeddings): max_abs_diff={item_emb_max_diff:.3e} "
            f"> tol={GATE1_ITEM_EMB_MAX_TOL:.1e}"
        )

    print("[Gate 1] PASSED.", flush=True)
    return {
        "batched_users": GATE1_BATCHED_USERS,
        "batched_batch_size": eval_batch_users,
        "batched_mean_abs_diff": batched_mean_diff,
        "batched_max_abs_diff": batched_max_diff,
        "single_users": GATE1_SINGLE_USERS,
        "single_mean_abs_diff": single_mean_diff,
        "single_max_abs_diff": single_max_diff,
        "item_emb_max_abs_diff": item_emb_max_diff,
        "item_pad_row0_max_abs": pad_row_max,
        "elapsed_seconds": elapsed_s,
        "passed": True,
    }


def compute_fresh_user_genre_shares(
    train_offsets: np.ndarray,
    train_tokens: np.ndarray,
    val_tokens: np.ndarray,
    item_has_genre: np.ndarray,
    *,
    chunk_users: int = GENRE_CHUNK_USERS,
) -> np.ndarray:
    """Compute share of each user's un-truncated (train + val) events carrying each genre."""
    num_users = len(train_offsets) - 1
    if len(val_tokens) != num_users:
        raise ValueError(
            f"val_tokens length ({len(val_tokens)}) != num_users ({num_users})"
        )
    if float(np.abs(item_has_genre[:, 0]).max()) != 0.0:
        raise ValueError("Expected column 0 ('(no genres listed)') of item_has_genre to be zeroed")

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
        train_sums = np.add.reduceat(
            chunk_indicators.astype(np.float64, copy=False),
            rel_starts,
            axis=0,
        )
        val_indicators = item_has_genre[val_tokens[start:end]].astype(np.float64, copy=False)
        fresh_sums = train_sums + val_indicators
        fresh_lengths = (lengths + 1).astype(np.float64)
        shares[start:end] = (fresh_sums / fresh_lengths[:, None]).astype(np.float32)

    return shares


def _expected_genre_match_from_raw(
    hist_genre_sets: list[set[str]],
    raw_genres: str,
) -> float:
    """Compute reference genre_match directly from raw pipe-separated genre strings."""
    if raw_genres == NO_GENRES_LABEL:
        return 0.0
    listed = raw_genres.split("|")
    hist_len = len(hist_genre_sets)
    per_genre_shares = [
        sum(1 for gset in hist_genre_sets if g in gset) / hist_len for g in listed
    ]
    return sum(per_genre_shares) / len(listed)


def _select_genre_probe_items(genres_list: list[str]) -> list[int]:
    """Select representative probe tokens: no-genre, single-genre, and two multi-genre items."""
    no_genre = [i + 1 for i, g in enumerate(genres_list) if g == NO_GENRES_LABEL]
    multi_genre = [i + 1 for i, g in enumerate(genres_list) if "|" in g]
    single_genre = [
        i + 1 for i, g in enumerate(genres_list) if g != NO_GENRES_LABEL and "|" not in g
    ]
    if not (no_genre and single_genre and multi_genre):
        raise ValueError(
            "Cannot run genre spot-check: missing required genre category "
            f"(no_genre={len(no_genre)}, single={len(single_genre)}, multi={len(multi_genre)})"
        )
    return [no_genre[0], single_genre[0], multi_genre[0], multi_genre[len(multi_genre) // 2]]


def verify_fresh_genre_match_spot_check(
    seq_data: SequenceData,
    items_df: pd.DataFrame,
    fresh_user_genre_shares: np.ndarray,
    item_genre_weights: np.ndarray,
    *,
    seed: int = DEFAULT_SEED,
) -> float:
    """Independently verify fresh (train + val) genre_match against raw items.parquet strings."""
    rng = np.random.default_rng(seed)
    genres_list = items_df["genres"].astype(str).tolist()
    probe_items = _select_genre_probe_items(genres_list)
    probe_users = rng.choice(seq_data.num_users, size=5, replace=False).tolist()

    max_diff = 0.0
    for u in probe_users:
        s = int(seq_data.train_offsets[u])
        e = int(seq_data.train_offsets[u + 1])
        hist_toks = np.append(seq_data.train_tokens[s:e], seq_data.val_tokens[u])
        hist_genre_sets = [
            set() if genres_list[int(t) - 1] == NO_GENRES_LABEL else set(genres_list[int(t) - 1].split("|"))
            for t in hist_toks
        ]
        for item_tok in probe_items:
            raw_g = genres_list[item_tok - 1]
            expected = _expected_genre_match_from_raw(hist_genre_sets, raw_g)
            actual = float(np.dot(fresh_user_genre_shares[u], item_genre_weights[item_tok]))
            diff = abs(actual - expected)
            max_diff = max(max_diff, diff)
            if diff > GENRE_SPOT_CHECK_TOL:
                raise AssertionError(
                    f"Fresh genre_match spot check failed for u={u}, item={item_tok} ({raw_g}): "
                    f"actual={actual:.8f} vs expected={expected:.8f} (diff={diff:.2e})"
                )
            if raw_g == NO_GENRES_LABEL and actual != 0.0:
                raise AssertionError(
                    f"Expected exact 0.0 fresh genre_match for {NO_GENRES_LABEL!r}, got {actual}"
                )
    return max_diff


def build_item_serving_tables(
    transformer: RecoFoundationTransformerV1,
    seq_data: SequenceData,
    item_has_genre: np.ndarray,
    item_genre_weights: np.ndarray,
    device: torch.device,
    *,
    item_log_pop: torch.Tensor | None = None,
) -> ItemServingTables:
    """Build GPU-resident static item-side tables for Pattern B serving (zero user state)."""
    item_emb_all = (
        transformer.item_emb.weight.detach()
        .to(device=device, dtype=torch.float32)
        .clone()
    )
    item_emb_all[0].zero_()

    item_emb_np = item_emb_all[1:].cpu().numpy()
    item_norm_np = np.zeros(seq_data.num_items + 1, dtype=np.float32)
    item_norm_np[1:] = np.linalg.norm(item_emb_np.astype(np.float64), axis=1).astype(np.float32)
    item_log_pop_gpu = (
        item_log_pop.to(device=device, dtype=torch.float32)
        if item_log_pop is not None
        else torch.from_numpy(compute_item_log_popularity(seq_data)).to(device)
    )

    return ItemServingTables(
        item_emb=item_emb_all,
        item_norm=torch.from_numpy(item_norm_np).to(device),
        item_log_pop=item_log_pop_gpu,
        item_genre_weights=torch.from_numpy(item_genre_weights).to(device),
        item_has_genre=torch.from_numpy(item_has_genre).to(device),
    )


def build_fresh_feature_tables(
    fresh_user_emb: np.ndarray,
    fresh_user_genre_shares: np.ndarray,
    seq_data: SequenceData,
    transformer: RecoFoundationTransformerV1,
    item_tables: ItemServingTables,
    device: torch.device,
) -> FeatureTables:
    """Build GPU-resident FeatureTables combining fresh train+val user context with static item tables."""
    fresh_user_norm_np = np.linalg.norm(
        fresh_user_emb.astype(np.float64), axis=1
    ).astype(np.float32)
    fresh_user_event_count_np = np.minimum(
        np.diff(seq_data.train_offsets) + 1, int(transformer.max_len)
    ).astype(np.float32)

    return FeatureTables(
        user_emb=torch.from_numpy(fresh_user_emb).to(device),
        item_emb=item_tables.item_emb,
        user_norm=torch.from_numpy(fresh_user_norm_np).to(device),
        item_norm=item_tables.item_norm,
        item_log_pop=item_tables.item_log_pop,
        user_event_count=torch.from_numpy(fresh_user_event_count_np).to(device),
        user_genre_share=torch.from_numpy(fresh_user_genre_shares).to(device),
        item_genre_weights=item_tables.item_genre_weights,
    )


def score_pattern_b_head_batched(
    mlp_model: MLPRanker,
    u_batch: torch.Tensor,
    cand_tokens: torch.Tensor,
    cand_dots: torch.Tensor | None,
    tables: FeatureTables,
    scaler: FeatureScaler,
) -> tuple[torch.Tensor, float]:
    """Score (bsz, width) candidates with the frozen MLP head and assert dot parity."""
    bsz, width = cand_tokens.shape
    embed_dim = tables.user_emb.shape[1]

    u_e = tables.user_emb[u_batch].unsqueeze(1).expand(bsz, width, embed_dim)
    i_e = tables.item_emb[cand_tokens]
    prod = u_e * i_e
    recomp_dot = prod.sum(dim=-1)

    max_dot_diff = 0.0
    if cand_dots is not None:
        max_dot_diff = float((recomp_dot - cand_dots).abs().max().item())
        if max_dot_diff >= DOT_PARITY_TOL:
            raise AssertionError(
                f"Pattern B dot parity failed: max |recomputed - stage1| = {max_dot_diff:.3e} "
                f">= {DOT_PARITY_TOL:.1e}"
            )
        dot = cand_dots
    else:
        dot = recomp_dot

    u_norm = tables.user_norm[u_batch].unsqueeze(1).expand(bsz, width)
    i_norm = tables.item_norm[cand_tokens]
    cosine = dot / (u_norm * i_norm).clamp_min(EPSILON)
    log_pop = tables.item_log_pop[cand_tokens]
    u_cnt = tables.user_event_count[u_batch].unsqueeze(1).expand(bsz, width)
    genre_match = torch.bmm(
        tables.item_genre_weights[cand_tokens],
        tables.user_genre_share[u_batch].unsqueeze(-1),
    ).squeeze(-1)

    raw_scalars = torch.stack(
        [dot, cosine, log_pop, i_norm, u_norm, u_cnt, genre_match],
        dim=-1,
    )
    scaled_scalars = scaler.transform(raw_scalars)
    mlp_in = torch.cat([u_e, i_e, prod, scaled_scalars], dim=-1).reshape(
        bsz * width, 3 * embed_dim + NUM_SCALAR_FEATURES
    )
    logits = mlp_model(mlp_in).view(bsz, width)
    return logits, max_dot_diff


def encode_pattern_b_user(
    transformer: RecoFoundationTransformerV1,
    inputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    device: torch.device,
    use_bf16: bool,
) -> torch.Tensor:
    """Run single-user in-graph Transformer encode, returning (1, D) final hidden state."""
    toks, rats, gaps = inputs
    with autocast_ctx(device, use_bf16):
        return transformer.encode(toks, rats, gaps)[:, -1, :]


def retrieve_pattern_b_candidates(
    transformer: RecoFoundationTransformerV1,
    h_last: torch.Tensor,
    hist_idx: torch.Tensor,
    *,
    k: int = NUM_CANDIDATES,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Score full catalog in fp32, mask padding + user history, and return top-k dots & tokens."""
    scores = transformer.score_all_items(h_last).squeeze(0)
    neg_inf = float("-inf")
    scores[0] = neg_inf
    scores[hist_idx] = neg_inf
    return torch.topk(scores, k=k, largest=True, sorted=True)


def _score_single_user_candidates(
    mlp_ranker: MLPRanker,
    u_emb: torch.Tensor,
    u_norm: torch.Tensor,
    u_event_count: torch.Tensor,
    u_genre_share: torch.Tensor,
    top_toks: torch.Tensor,
    top_dots: torch.Tensor,
    item_emb: torch.Tensor,
    item_norm: torch.Tensor,
    item_log_pop: torch.Tensor,
    item_genre_weights: torch.Tensor,
    scaler: FeatureScaler,
    *,
    eval_k: int = DEFAULT_EVAL_K,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Assemble single-user Stage 2 features for top-K candidates and score with the MLP head."""
    cand_k = int(top_toks.shape[0])
    cand_emb = item_emb[top_toks]
    u_emb_exp = u_emb.unsqueeze(0).expand(cand_k, -1)
    prod = u_emb_exp * cand_emb
    i_norm = item_norm[top_toks]
    cosine = top_dots / (u_norm * i_norm).clamp_min(EPSILON)
    log_pop = item_log_pop[top_toks]
    u_norm_exp = u_norm.expand(cand_k)
    u_cnt_exp = u_event_count.expand(cand_k)
    genre_match = torch.mv(item_genre_weights[top_toks], u_genre_share)

    raw_scalars = torch.stack(
        [top_dots, cosine, log_pop, i_norm, u_norm_exp, u_cnt_exp, genre_match],
        dim=-1,
    )
    scaled_scalars = (raw_scalars - scaler.mean) / scaler.std
    mlp_in = torch.cat([u_emb_exp, cand_emb, prod, scaled_scalars], dim=-1)
    logits = mlp_ranker(mlp_in)
    top_pos = torch.topk(logits, k=eval_k, largest=True, sorted=True).indices
    return logits, top_toks[top_pos]


def score_pattern_b_head_single_user(
    mlp_ranker: MLPRanker,
    u_emb: torch.Tensor,
    top_toks: torch.Tensor,
    top_dots: torch.Tensor,
    hist_idx: torch.Tensor,
    user_event_count: torch.Tensor,
    item_tables: ItemServingTables,
    scaler: FeatureScaler,
    *,
    eval_k: int = DEFAULT_EVAL_K,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Assemble fresh user features dynamically on GPU and score top-K candidates with the MLP head."""
    u_emb_f32 = u_emb.float()
    u_norm = torch.linalg.vector_norm(u_emb_f32)
    u_genre = item_tables.item_has_genre[hist_idx].mean(dim=0)
    return _score_single_user_candidates(
        mlp_ranker,
        u_emb_f32,
        u_norm,
        user_event_count,
        u_genre,
        top_toks,
        top_dots,
        item_tables.item_emb,
        item_tables.item_norm,
        item_tables.item_log_pop,
        item_tables.item_genre_weights,
        scaler,
        eval_k=eval_k,
    )


def run_pattern_b_once(
    transformer: RecoFoundationTransformerV1,
    mlp_ranker: MLPRanker,
    inputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    hist_idx: torch.Tensor,
    user_event_count: torch.Tensor,
    item_tables: ItemServingTables,
    scaler: FeatureScaler,
    device: torch.device,
    use_bf16: bool,
    *,
    cand_k: int = NUM_CANDIDATES,
    eval_k: int = DEFAULT_EVAL_K,
) -> torch.Tensor:
    """Single-user end-to-end Pattern B serving pass (zero precomputed user state)."""
    h_last = encode_pattern_b_user(transformer, inputs, device, use_bf16)
    top_dots, top_toks = retrieve_pattern_b_candidates(transformer, h_last, hist_idx, k=cand_k)
    _, top10_toks = score_pattern_b_head_single_user(
        mlp_ranker,
        h_last.squeeze(0),
        top_toks,
        top_dots,
        hist_idx,
        user_event_count,
        item_tables,
        scaler,
        eval_k=eval_k,
    )
    return top10_toks


def _validate_gate2_input_batch(
    tokens_np: np.ndarray,
    seq_data: SequenceData,
    expected_fresh_counts: np.ndarray,
    start: int,
    end: int,
    max_len: int,
) -> None:
    """Verify per-batch left-padding, fresh length, appended val_token, and zero test leakage."""
    non_pad_mask = tokens_np != 0
    if not bool(non_pad_mask[:, -1].all()):
        raise AssertionError(f"Gate 2 failed: padding at position -1 in batch [{start}:{end}]")
    if bool((non_pad_mask[:, :-1] & ~non_pad_mask[:, 1:]).any()):
        raise AssertionError(f"Gate 2 failed: non-left-padded input in batch [{start}:{end}]")
    actual_counts = non_pad_mask.sum(axis=1, dtype=np.int32)
    if not np.array_equal(actual_counts, expected_fresh_counts[start:end]):
        raise AssertionError(
            f"Gate 2 failed: non-pad counts != min(train_len + 1, {max_len}) in [{start}:{end}]"
        )
    if not np.array_equal(tokens_np[:, -1], seq_data.val_tokens[start:end]):
        raise AssertionError(
            f"Gate 2 failed: last token != val_tokens in batch [{start}:{end}]"
        )
    if bool((tokens_np == seq_data.test_tokens[start:end, None]).any()):
        raise AssertionError(
            f"Gate 2 failed: test_tokens leaked into model input in batch [{start}:{end}]"
        )


def _mask_and_extract_top_k(
    raw_scores: torch.Tensor,
    seq_data: SequenceData,
    start: int,
    end: int,
    device: torch.device,
    *,
    k: int = NUM_CANDIDATES,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Mask padding + train + val tokens on a clone of raw_scores and extract top-k."""
    bsz = end - start
    neg_inf = float("-inf")
    masked_scores = raw_scores.clone()
    masked_scores[:, 0] = neg_inf

    seg_start = int(seq_data.train_offsets[start])
    seg_end = int(seq_data.train_offsets[end])
    if seg_end > seg_start:
        lengths = seq_data.train_offsets[start + 1 : end + 1] - seq_data.train_offsets[start:end]
        row_ids = np.repeat(np.arange(bsz, dtype=np.int64), lengths)
        tok_ids = seq_data.train_tokens[seg_start:seg_end].astype(np.int64, copy=False)
        masked_scores[
            torch.from_numpy(row_ids).to(device=device, non_blocking=True),
            torch.from_numpy(tok_ids).to(device=device, non_blocking=True),
        ] = neg_inf

    val_toks_dev = torch.from_numpy(
        seq_data.val_tokens[start:end].astype(np.int64, copy=False)
    ).to(device=device, non_blocking=True)
    masked_scores[torch.arange(bsz, device=device, dtype=torch.long), val_toks_dev] = neg_inf

    vals, idxs = torch.topk(masked_scores, k=k, dim=1, largest=True, sorted=True)
    if not torch.isfinite(vals).all() or int(idxs.min().item()) < 1:
        raise AssertionError(f"Gate 2 failed: invalid top-{k} retrieval in batch [{start}:{end}]")
    return vals, idxs


@torch.no_grad()
def run_gate2_serving_fidelity(
    transformer: RecoFoundationTransformerV1,
    seq_data: SequenceData,
    device: torch.device,
    *,
    eval_batch_users: int = DEFAULT_EVAL_BATCH_USERS,
) -> Gate2Output:
    """Gate 2: Encode fresh train+val states once, verify E2E dot-product test metrics, capture top-500."""
    t0 = time.perf_counter()
    transformer.eval()
    use_bf16 = device.type == "cuda"
    num_users = seq_data.num_users
    max_len = int(transformer.max_len)

    fresh_user_emb = np.empty((num_users, int(transformer.embed_dim)), dtype=np.float32)
    fresh_top_tokens = np.empty((num_users, NUM_CANDIDATES), dtype=np.int32)
    fresh_top_dots = np.empty((num_users, NUM_CANDIDATES), dtype=np.float32)
    expected_fresh_counts = np.minimum(np.diff(seq_data.train_offsets) + 1, max_len).astype(np.int32)

    users_seen = 0
    batches_seen = 0

    def gate2_score_fn(start: int, end: int) -> torch.Tensor:
        nonlocal users_seen, batches_seen
        tokens, ratings, gap_buckets = seq_data.get_eval_batch(
            start, end, split="test", max_len=max_len
        )
        _validate_gate2_input_batch(
            tokens.numpy(), seq_data, expected_fresh_counts, start, end, max_len
        )
        with autocast_ctx(device, use_bf16):
            h_last = transformer.encode(
                tokens.to(device, non_blocking=True),
                ratings.to(device, non_blocking=True),
                gap_buckets.to(device, non_blocking=True),
            )[:, -1, :]
        h_last_f32 = h_last.float()
        if not torch.isfinite(h_last_f32).all():
            raise AssertionError(f"Gate 2 failed: non-finite hidden state in batch [{start}:{end}]")

        raw_scores = transformer.score_all_items(h_last_f32)
        vals, idxs = _mask_and_extract_top_k(
            raw_scores, seq_data, start, end, device, k=NUM_CANDIDATES
        )

        fresh_user_emb[start:end] = h_last_f32.cpu().numpy()
        fresh_top_tokens[start:end] = idxs.cpu().numpy().astype(np.int32)
        fresh_top_dots[start:end] = vals.cpu().numpy().astype(np.float32)
        users_seen += end - start
        batches_seen += 1
        return raw_scores

    test_inputs = seq_data.get_eval_inputs("test")
    obtained = evaluate_ranking(
        gate2_score_fn,
        test_inputs["targets"],
        test_inputs["history_offsets"],
        test_inputs["history_tokens"],
        extra_history_tokens=test_inputs["extra_history_tokens"],
        batch_size=eval_batch_users,
        k=DEFAULT_EVAL_K,
    )
    sync_device(device)
    elapsed_s = time.perf_counter() - t0

    if users_seen != num_users:
        raise AssertionError(f"Gate 2 failed: saw {users_seen} users != {num_users}")

    diffs = {m: obtained[m] - TRANSFORMER_E2E_TEST_METRICS[m] for m in METRIC_KEYS}
    max_abs_diff = max(abs(v) for v in diffs.values())

    print(
        f"[Gate 2] Serving path fidelity (Protocol A test, all {num_users:,} users, "
        f"{batches_seen} batches, {elapsed_s:.2f}s):\n"
        f"  Obtained: HR@10={obtained['hr@10']:.6f}, NDCG@10={obtained['ndcg@10']:.6f}, "
        f"MRR@10={obtained['mrr@10']:.6f}\n"
        f"  Expected: HR@10={TRANSFORMER_E2E_TEST_METRICS['hr@10']:.6f}, "
        f"NDCG@10={TRANSFORMER_E2E_TEST_METRICS['ndcg@10']:.6f}, "
        f"MRR@10={TRANSFORMER_E2E_TEST_METRICS['mrr@10']:.6f}\n"
        f"  Diff (obt - exp): HR@10={diffs['hr@10']:+.6e}, NDCG@10={diffs['ndcg@10']:+.6e}, "
        f"MRR@10={diffs['mrr@10']:+.6e} (tol<={GATE2_METRIC_TOL:.1e})",
        flush=True,
    )

    if not math.isfinite(max_abs_diff) or max_abs_diff > GATE2_METRIC_TOL:
        raise AssertionError(
            f"Gate 2 FAILED: serving path diverged from known E2E test metrics "
            f"(max_abs_diff={max_abs_diff:.3e} > tol={GATE2_METRIC_TOL:.1e}). "
            "Aborting before Task 3."
        )

    print("[Gate 2] PASSED.", flush=True)
    return Gate2Output(
        metrics=obtained,
        diffs_vs_e2e=diffs,
        max_abs_metric_diff=max_abs_diff,
        fresh_user_emb=fresh_user_emb,
        fresh_top_tokens=fresh_top_tokens,
        fresh_top_dots=fresh_top_dots,
        users_checked=users_seen,
        batches_checked=batches_seen,
        elapsed_seconds=elapsed_s,
    )


def run_gate3_fresh_recall(
    fresh_top_tokens: np.ndarray,
    seq_data: SequenceData,
) -> dict[str, Any]:
    """Gate 3: Verify fresh top-500 Recall@500 strictly exceeds Part 9's stale 0.841535."""
    if int(fresh_top_tokens.min()) < 1 or int(fresh_top_tokens.max()) > seq_data.num_items:
        raise AssertionError("Gate 3 FAILED: out-of-range tokens in fresh_top_tokens")
    if bool((fresh_top_tokens == seq_data.val_tokens[:, None]).any()):
        raise AssertionError("Gate 3 FAILED: val_tokens leaked into fresh_top_tokens")

    fresh_recall = compute_recall_at_k(fresh_top_tokens, seq_data.test_tokens)
    delta_vs_stale = fresh_recall - STALE_TEST_RECALL_AT_500

    print(
        f"[Gate 3] Fresh Recall@{NUM_CANDIDATES} (Protocol A test, all {seq_data.num_users:,} users): "
        f"{fresh_recall:.6f} vs stale Part 9 {STALE_TEST_RECALL_AT_500:.6f} "
        f"(delta={delta_vs_stale:+.6f})",
        flush=True,
    )

    if not (math.isfinite(fresh_recall) and STALE_TEST_RECALL_AT_500 < fresh_recall < 1.0):
        raise AssertionError(
            f"Gate 3 FAILED: fresh Recall@{NUM_CANDIDATES}={fresh_recall:.6f} must be finite "
            f"and strictly in ({STALE_TEST_RECALL_AT_500:.6f}, 1.0). Aborting before Task 3."
        )

    print("[Gate 3] PASSED.", flush=True)
    return {
        "fresh_recall_at_500": fresh_recall,
        "stale_recall_at_500": STALE_TEST_RECALL_AT_500,
        "delta_vs_stale": delta_vs_stale,
        "passed": True,
    }


@torch.no_grad()
def evaluate_pattern_b_cascade(
    mlp_model: MLPRanker | None,
    cand_tokens: np.ndarray,
    cand_dots: np.ndarray,
    seq_data: SequenceData,
    tables: FeatureTables,
    scaler: FeatureScaler,
    *,
    split: str,
    batch_users: int = DEFAULT_EVAL_BATCH_USERS,
    k: int = DEFAULT_EVAL_K,
) -> tuple[dict[str, float], dict[str, Any]]:
    """Evaluate top-500 cascade through frozen src/metrics.py::evaluate_ranking with full cross-checks."""
    device = tables.user_emb.device
    if mlp_model is not None:
        mlp_model.eval()
    num_items = seq_data.num_items
    eval_inputs = seq_data.get_eval_inputs(split)

    direct_sums = [0.0, 0.0, 0.0]
    tied_top_k_users = 0
    tie_free_mismatches = 0
    global_max_dot_diff = 0.0
    ranks = torch.arange(1, k + 1, device=device, dtype=torch.float64)
    discounts = 1.0 / torch.log2(ranks + 1.0)
    reciprocals = 1.0 / ranks

    def cascade_score_fn(start: int, end: int) -> torch.Tensor:
        nonlocal tied_top_k_users, tie_free_mismatches, global_max_dot_diff
        bsz = end - start
        u_batch = torch.arange(start, end, device=device, dtype=torch.long)
        c_toks = torch.from_numpy(cand_tokens[start:end]).to(device=device, dtype=torch.long)
        c_dots = torch.from_numpy(cand_dots[start:end]).to(device=device, dtype=torch.float32)

        if mlp_model is None:
            cand_logits = c_dots
        else:
            cand_logits, batch_dot_diff = score_pattern_b_head_batched(
                mlp_model, u_batch, c_toks, c_dots, tables, scaler
            )
            global_max_dot_diff = max(global_max_dot_diff, batch_dot_diff)

        if not torch.isfinite(cand_logits).all() or float(cand_logits.min().item()) <= MIN_VALID_CANDIDATE_SCORE:
            raise AssertionError(
                f"Invalid Pattern B logits in batch [{start}:{end}] "
                f"(min={float(cand_logits.min().item())})"
            )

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
        direct_sums[0] += hits.any(dim=1).to(torch.float64).sum().item()
        direct_sums[1] += (hits_f64 * discounts).sum().item()
        direct_sums[2] += (hits_f64 * reciprocals).sum().item()

        full_scores = torch.full(
            (bsz, num_items + 1),
            NON_CANDIDATE_SCORE_FLOOR,
            dtype=torch.float32,
            device=device,
        )
        full_scores.scatter_(1, c_toks, cand_logits)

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
        f"hr@{k}": direct_sums[0] / num_users,
        f"ndcg@{k}": direct_sums[1] / num_users,
        f"mrr@{k}": direct_sums[2] / num_users,
    }
    max_tie_bound = tied_top_k_users / float(num_users) + 1e-12
    for metric_name, val in metrics.items():
        if abs(val - direct_metrics[metric_name]) > max_tie_bound:
            raise AssertionError(
                f"Pattern B evaluate_ranking mismatch for {metric_name}: "
                f"full_catalog={val:.12f} vs direct={direct_metrics[metric_name]:.12f} "
                f"(tied_top_k_users={tied_top_k_users})"
            )

    diag = {
        "direct_metrics": direct_metrics,
        "tied_top_k_users": tied_top_k_users,
        "tie_free_mismatches": tie_free_mismatches,
        "max_dot_diff": global_max_dot_diff,
    }
    return metrics, diag


def print_quality_comparison_table(
    gate2_metrics: dict[str, float],
    fresh_recall_500: float,
    fresh_stage1_dot: dict[str, float],
    pattern_b_metrics: dict[str, float],
) -> None:
    """Print clear side-by-side comparison table naming Protocol A, test split, and candidate sets."""
    print(
        "\n=== Task 3: Protocol A Test Results (MovieLens 25M, all 162,541 users, leave-last-2-out) ===",
        flush=True,
    )
    print(
        f"  Recall@500 ceiling: stale Part 9 = {STALE_TEST_RECALL_AT_500:.6f} | "
        f"fresh Pattern B = {fresh_recall_500:.6f} "
        f"(delta={fresh_recall_500 - STALE_TEST_RECALL_AT_500:+.6f})",
        flush=True,
    )
    header = (
        f"  {'Model':44s} | {'Candidates':18s} | {'HR@10':>8s} | {'NDCG@10':>8s} | {'MRR@10':>8s}"
    )
    print(header, flush=True)
    print("  " + "-" * (len(header) - 2), flush=True)
    rows = [
        ("Transformer v1 E2E (restated)", "Full catalog", TRANSFORMER_E2E_TEST_METRICS),
        ("Transformer v1 E2E (Gate 2 reproduced)", "Full catalog", gate2_metrics),
        ("Pattern A + fixed MLP (Part 9.1, stale)", "Stale top-500", PATTERN_A_FIXED_MLP_TEST_METRICS),
        ("Pattern B Stage 1 dot only (fresh)", "Fresh top-500", fresh_stage1_dot),
        ("Pattern B frozen TF + fixed MLP (fresh)", "Fresh top-500", pattern_b_metrics),
    ]
    for label, cand_desc, m in rows:
        print(
            f"  {label:44s} | {cand_desc:18s} | "
            f"{m['hr@10']:8.6f} | {m['ndcg@10']:8.6f} | {m['mrr@10']:8.6f}",
            flush=True,
        )
    print(
        f"  Delta vs Pattern A fixed MLP: "
        f"HR@10={pattern_b_metrics['hr@10'] - PATTERN_A_FIXED_MLP_TEST_METRICS['hr@10']:+.6f}, "
        f"NDCG@10={pattern_b_metrics['ndcg@10'] - PATTERN_A_FIXED_MLP_TEST_METRICS['ndcg@10']:+.6f}, "
        f"MRR@10={pattern_b_metrics['mrr@10'] - PATTERN_A_FIXED_MLP_TEST_METRICS['mrr@10']:+.6f}",
        flush=True,
    )
    print(
        f"  Delta vs Transformer E2E:     "
        f"HR@10={pattern_b_metrics['hr@10'] - TRANSFORMER_E2E_TEST_METRICS['hr@10']:+.6f}, "
        f"NDCG@10={pattern_b_metrics['ndcg@10'] - TRANSFORMER_E2E_TEST_METRICS['ndcg@10']:+.6f}, "
        f"MRR@10={pattern_b_metrics['mrr@10'] - TRANSFORMER_E2E_TEST_METRICS['mrr@10']:+.6f}",
        flush=True,
    )


def run_task3_quality(
    transformer: RecoFoundationTransformerV1,
    mlp_model: MLPRanker,
    scaler: FeatureScaler,
    seq_data: SequenceData,
    items_df: pd.DataFrame,
    item_tables: ItemServingTables,
    item_has_genre: np.ndarray,
    item_genre_weights: np.ndarray,
    gate2_out: Gate2Output,
    gate3_info: dict[str, Any],
    device: torch.device,
    *,
    eval_batch_users: int,
    seed: int,
) -> dict[str, Any]:
    """Task 3: Build fresh train+val context tables and evaluate Pattern B ONCE on Protocol A test."""
    t3 = time.perf_counter()
    fresh_user_genre_shares = compute_fresh_user_genre_shares(
        seq_data.train_offsets,
        seq_data.train_tokens,
        seq_data.val_tokens,
        item_has_genre,
    )
    genre_spot_max_diff = verify_fresh_genre_match_spot_check(
        seq_data,
        items_df,
        fresh_user_genre_shares,
        item_genre_weights,
        seed=seed,
    )
    print(
        f"[Task 3] Fresh train+val genre_match spot-check passed "
        f"(max_diff={genre_spot_max_diff:.2e} < {GENRE_SPOT_CHECK_TOL:.1e})",
        flush=True,
    )

    fresh_tables = build_fresh_feature_tables(
        gate2_out.fresh_user_emb,
        fresh_user_genre_shares,
        seq_data,
        transformer,
        item_tables,
        device,
    )

    fresh_stage1_dot, stage1_diag = evaluate_pattern_b_cascade(
        None,
        gate2_out.fresh_top_tokens,
        gate2_out.fresh_top_dots,
        seq_data,
        fresh_tables,
        scaler,
        split="test",
        batch_users=eval_batch_users,
        k=DEFAULT_EVAL_K,
    )
    stage1_vs_gate2_max_diff = max(
        abs(fresh_stage1_dot[m] - gate2_out.metrics[m]) for m in METRIC_KEYS
    )
    stage1_tie_bound = stage1_diag["tied_top_k_users"] / float(seq_data.num_users) + 1e-12
    if stage1_vs_gate2_max_diff > stage1_tie_bound:
        raise AssertionError(
            f"Fresh Stage 1 top-500 dot metrics diverged from Gate 2 full-catalog metrics: "
            f"max_diff={stage1_vs_gate2_max_diff:.3e} > tie_bound={stage1_tie_bound:.3e}"
        )
    print(
        f"[Task 3] Fresh Stage 1 dot top-500 vs Gate 2 full-catalog verified: "
        f"max_diff={stage1_vs_gate2_max_diff:.3e} "
        f"(tied_top_k_users={stage1_diag['tied_top_k_users']}, "
        f"tie_free_mismatches={stage1_diag['tie_free_mismatches']})",
        flush=True,
    )

    pattern_b_metrics, pattern_b_diag = evaluate_pattern_b_cascade(
        mlp_model,
        gate2_out.fresh_top_tokens,
        gate2_out.fresh_top_dots,
        seq_data,
        fresh_tables,
        scaler,
        split="test",
        batch_users=eval_batch_users,
        k=DEFAULT_EVAL_K,
    )
    task3_elapsed_s = time.perf_counter() - t3
    print(
        f"[Task 3] Pattern B test evaluation completed in {task3_elapsed_s:.2f}s | "
        f"max_dot_diff={pattern_b_diag['max_dot_diff']:.3e} (<{DOT_PARITY_TOL:.1e}), "
        f"tie_free_mismatches={pattern_b_diag['tie_free_mismatches']}, "
        f"tied_top_k_users={pattern_b_diag['tied_top_k_users']}",
        flush=True,
    )
    print_quality_comparison_table(
        gate2_out.metrics,
        gate3_info["fresh_recall_at_500"],
        fresh_stage1_dot,
        pattern_b_metrics,
    )

    del fresh_tables, fresh_user_genre_shares
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "transformer_e2e_restated": TRANSFORMER_E2E_TEST_METRICS,
        "transformer_e2e_gate2_reproduced": gate2_out.metrics,
        "pattern_a_fixed_mlp_restated": PATTERN_A_FIXED_MLP_TEST_METRICS,
        "pattern_b_fresh_stage1_dot": fresh_stage1_dot,
        "pattern_b_fixed_mlp": pattern_b_metrics,
        "delta_vs_pattern_a_fixed_mlp": {
            m: pattern_b_metrics[m] - PATTERN_A_FIXED_MLP_TEST_METRICS[m] for m in METRIC_KEYS
        },
        "delta_vs_transformer_e2e": {
            m: pattern_b_metrics[m] - TRANSFORMER_E2E_TEST_METRICS[m] for m in METRIC_KEYS
        },
        "diagnostics": {
            "fresh_genre_spot_check_max_diff": genre_spot_max_diff,
            "stage1_vs_gate2_max_diff": stage1_vs_gate2_max_diff,
            "stage1_diag": stage1_diag,
            "pattern_b_diag": pattern_b_diag,
        },
        "eval_seconds": task3_elapsed_s,
    }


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


def _run_pattern_a_cascade_once(
    u: int,
    hist_idx: torch.Tensor,
    tables_part8: FeatureTables,
    mlp_ranker: MLPRanker,
    scaler: FeatureScaler,
    *,
    cand_k: int = NUM_CANDIDATES,
    eval_k: int = DEFAULT_EVAL_K,
) -> torch.Tensor:
    """Single-user Pattern A cascade co-runner (precomputed Part 8 tables + fixed MLP)."""
    neg_inf = float("-inf")
    u_emb = tables_part8.user_emb[u]
    dots = torch.mv(tables_part8.item_emb, u_emb)
    dots[0] = neg_inf
    dots[hist_idx] = neg_inf
    top_dots, top_toks = torch.topk(dots, k=cand_k, largest=True, sorted=True)
    _, top_eval_toks = _score_single_user_candidates(
        mlp_ranker,
        u_emb,
        tables_part8.user_norm[u],
        tables_part8.user_event_count[u],
        tables_part8.user_genre_share[u],
        top_toks,
        top_dots,
        tables_part8.item_emb,
        tables_part8.item_norm,
        tables_part8.item_log_pop,
        tables_part8.item_genre_weights,
        scaler,
        eval_k=eval_k,
    )
    return top_eval_toks


def _prebuild_latency_user_inputs(
    seq_data: SequenceData,
    sampled_users: np.ndarray,
    *,
    max_len: int,
    device: torch.device,
) -> tuple[
    dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    dict[int, torch.Tensor],
    dict[int, torch.Tensor],
    list[int],
]:
    """Pre-build per-user fresh (train + val) GPU tensors excluded from timed blocks."""
    padded_inputs: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    unpadded_inputs: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    hist_tensors: dict[int, torch.Tensor] = {}
    event_count_tensors: dict[int, torch.Tensor] = {}
    seq_lens: list[int] = []

    for u_raw in sampled_users:
        u = int(u_raw)
        s = int(seq_data.train_offsets[u])
        e = int(seq_data.train_offsets[u + 1])
        fresh_hist = np.append(seq_data.train_tokens[s:e], seq_data.val_tokens[u])
        hist_tensors[u] = torch.from_numpy(fresh_hist.astype(np.int64)).to(device)

        eff_len = min(e - s + 1, max_len)
        seq_lens.append(eff_len)
        event_count_tensors[u] = torch.tensor(float(eff_len), dtype=torch.float32, device=device)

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

    return padded_inputs, unpadded_inputs, hist_tensors, event_count_tensors, seq_lens


@torch.no_grad()
def benchmark_pattern_b_latency(
    transformer: RecoFoundationTransformerV1,
    mlp_ranker: MLPRanker,
    seq_data: SequenceData,
    tables_part8: FeatureTables,
    item_tables: ItemServingTables,
    scaler: FeatureScaler,
    *,
    warmup_users: int = DEFAULT_LATENCY_WARMUP,
    timed_users: int = DEFAULT_LATENCY_USERS,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Task 4: Benchmark batch-size-1 GPU serving latency for Pattern B interleaved with Pattern A."""
    device = tables_part8.user_emb.device
    if device.type != "cuda":
        raise RuntimeError(f"Task 4 latency benchmark requires CUDA GPU, got {device}")
    if timed_users < MIN_LATENCY_USERS:
        raise ValueError(f"timed_users must be at least {MIN_LATENCY_USERS}, got {timed_users}")

    transformer.eval()
    mlp_ranker.eval()
    max_len = int(transformer.max_len)
    use_bf16 = True

    rng = np.random.default_rng(seed)
    sampled_users = rng.choice(seq_data.num_users, size=warmup_users + timed_users, replace=False)
    warmup_idx = sampled_users[:warmup_users]
    timed_idx = sampled_users[warmup_users:]

    padded_inputs, unpadded_inputs, hist_tensors, event_count_tensors, seq_lens = (
        _prebuild_latency_user_inputs(seq_data, sampled_users, max_len=max_len, device=device)
    )

    def time_one(fn) -> float:
        sync_device(device)
        t0 = time.perf_counter()
        _ = fn()
        sync_device(device)
        return (time.perf_counter() - t0) * 1000.0

    def run_pattern_b_split_timing(
        inputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        hist_idx: torch.Tensor,
        user_event_count: torch.Tensor,
    ) -> tuple[float, float, float]:
        sync_device(device)
        t0 = time.perf_counter()
        h_last = encode_pattern_b_user(transformer, inputs, device, use_bf16)
        sync_device(device)
        t1 = time.perf_counter()
        top_dots, top_toks = retrieve_pattern_b_candidates(
            transformer, h_last, hist_idx, k=NUM_CANDIDATES
        )
        sync_device(device)
        t2 = time.perf_counter()
        _, _ = score_pattern_b_head_single_user(
            mlp_ranker,
            h_last.squeeze(0),
            top_toks,
            top_dots,
            hist_idx,
            user_event_count,
            item_tables,
            scaler,
            eval_k=DEFAULT_EVAL_K,
        )
        sync_device(device)
        t3 = time.perf_counter()
        return (t1 - t0) * 1000.0, (t2 - t1) * 1000.0, (t3 - t2) * 1000.0

    for _ in range(LATENCY_WARMUP_PASSES):
        for u_raw in warmup_idx:
            u = int(u_raw)
            h_idx, u_cnt = hist_tensors[u], event_count_tensors[u]
            _ = run_pattern_b_once(
                transformer, mlp_ranker, padded_inputs[u], h_idx, u_cnt,
                item_tables, scaler, device, use_bf16,
            )
            _ = run_pattern_b_once(
                transformer, mlp_ranker, unpadded_inputs[u], h_idx, u_cnt,
                item_tables, scaler, device, use_bf16,
            )
            _ = _run_pattern_a_cascade_once(u, h_idx, tables_part8, mlp_ranker, scaler)
    sync_device(device)

    totals: dict[str, list[float]] = {
        "pattern_b_padded_500_total": [],
        "pattern_b_unpadded_total": [],
        "pattern_a_cascade_total_interleaved": [],
    }
    splits: dict[str, tuple[list[float], list[float], list[float]]] = {
        "padded": ([], [], []),
        "unpadded": ([], [], []),
    }

    for idx_i, u_raw in enumerate(timed_idx):
        u = int(u_raw)
        h_idx, u_cnt = hist_tensors[u], event_count_tensors[u]
        p_in, u_in = padded_inputs[u], unpadded_inputs[u]

        total_runs = [
            (
                "pattern_b_padded_500_total",
                lambda: run_pattern_b_once(
                    transformer, mlp_ranker, p_in, h_idx, u_cnt,
                    item_tables, scaler, device, use_bf16,
                ),
            ),
            (
                "pattern_b_unpadded_total",
                lambda: run_pattern_b_once(
                    transformer, mlp_ranker, u_in, h_idx, u_cnt,
                    item_tables, scaler, device, use_bf16,
                ),
            ),
            (
                "pattern_a_cascade_total_interleaved",
                lambda: _run_pattern_a_cascade_once(u, h_idx, tables_part8, mlp_ranker, scaler),
            ),
        ]
        split_runs = [("padded", p_in), ("unpadded", u_in)]
        if idx_i % 2 == 1:
            total_runs.reverse()
            split_runs.reverse()

        for key, fn in total_runs:
            totals[key].append(time_one(fn))
        for split_key, seq_in in split_runs:
            enc_ms, ret_ms, head_ms = run_pattern_b_split_timing(seq_in, h_idx, u_cnt)
            enc_list, ret_list, head_list = splits[split_key]
            enc_list.append(enc_ms)
            ret_list.append(ret_ms)
            head_list.append(head_ms)

    del padded_inputs, unpadded_inputs, hist_tensors, event_count_tensors
    torch.cuda.empty_cache()

    pb_pad_encode_ms, pb_pad_ret_ms, pb_pad_head_ms = splits["padded"]
    pb_unpad_encode_ms, pb_unpad_ret_ms, pb_unpad_head_ms = splits["unpadded"]
    timed_lens = np.asarray(seq_lens[warmup_users:], dtype=np.int64)
    return {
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
        "pattern_b_padded_500_total": _summarize_ms(totals["pattern_b_padded_500_total"]),
        "pattern_b_padded_500_encode_only": _summarize_ms(pb_pad_encode_ms),
        "pattern_b_padded_500_retrieval_top500": _summarize_ms(pb_pad_ret_ms),
        "pattern_b_padded_500_head_only": _summarize_ms(pb_pad_head_ms),
        "pattern_b_unpadded_total": _summarize_ms(totals["pattern_b_unpadded_total"]),
        "pattern_b_unpadded_encode_only": _summarize_ms(pb_unpad_encode_ms),
        "pattern_b_unpadded_retrieval_top500": _summarize_ms(pb_unpad_ret_ms),
        "pattern_b_unpadded_head_only": _summarize_ms(pb_unpad_head_ms),
        "pattern_a_cascade_total_interleaved": _summarize_ms(
            totals["pattern_a_cascade_total_interleaved"]
        ),
        "part9_cascade_restated_ms": PART9_CASCADE_LATENCY_MS,
    }


def print_latency_report(latency_summary: dict[str, Any], elapsed_s: float) -> None:
    """Print formatted Task 4 latency table with p50, p90, p99, mean, min, max in ms."""
    print(
        f"\n=== Task 4: Latency Benchmark (batch_size=1, {latency_summary['timed_users']} users, "
        f"{latency_summary['device_name']}, {elapsed_s:.2f}s) ===",
        flush=True,
    )
    slen = latency_summary["timed_fresh_seq_len_stats"]
    print(
        f"  Fresh sequence lengths (L = min(train + 1, 500)): "
        f"min={slen['min']}, median={slen['median']:.1f}, mean={slen['mean']:.1f}, max={slen['max']}",
        flush=True,
    )
    keys = (
        "pattern_b_padded_500_total",
        "pattern_b_padded_500_encode_only",
        "pattern_b_padded_500_retrieval_top500",
        "pattern_b_padded_500_head_only",
        "pattern_b_unpadded_total",
        "pattern_b_unpadded_encode_only",
        "pattern_b_unpadded_retrieval_top500",
        "pattern_b_unpadded_head_only",
        "pattern_a_cascade_total_interleaved",
    )
    for key in keys:
        st = latency_summary[key]
        print(
            f"  {key:38s}: p50={st['p50_ms']:6.3f} ms, p90={st['p90_ms']:6.3f} ms, "
            f"p99={st['p99_ms']:6.3f} ms, mean={st['mean_ms']:6.3f} ms "
            f"(min={st['min_ms']:.3f}, max={st['max_ms']:.3f})",
            flush=True,
        )
    pb_p50 = latency_summary["pattern_b_padded_500_total"]["p50_ms"]
    enc_p50 = latency_summary["pattern_b_padded_500_encode_only"]["p50_ms"]
    pa_p50 = latency_summary["pattern_a_cascade_total_interleaved"]["p50_ms"]
    print(
        f"  Padded encode share (p50): {enc_p50 / pb_p50 * 100.0:.1f}% | "
        f"Pattern B / Pattern A p50 ratio: {pb_p50 / pa_p50:.2f}x "
        f"(Part 9 restated Pattern A: p50={PART9_CASCADE_LATENCY_MS['p50_ms']:.3f} ms, "
        f"p99={PART9_CASCADE_LATENCY_MS['p99_ms']:.3f} ms)",
        flush=True,
    )


def _smoke_check_fresh_context(
    seq_data: SequenceData,
    items_df: pd.DataFrame,
    item_has_genre: np.ndarray,
    item_genre_weights: np.ndarray,
    *,
    max_len: int,
    seed: int,
) -> None:
    """Smoke 4: Verify fresh train+val event_count, appended val_token, and genre spot-check."""
    fresh_user_genre_shares = compute_fresh_user_genre_shares(
        seq_data.train_offsets,
        seq_data.train_tokens,
        seq_data.val_tokens,
        item_has_genre,
    )
    fresh_user_event_count = np.minimum(
        np.diff(seq_data.train_offsets) + 1, max_len
    ).astype(np.float32)

    rng_cnt = np.random.default_rng(seed + 101)
    check_users = np.sort(
        rng_cnt.choice(seq_data.num_users, size=SMOKE_TEST_EVENT_COUNT_USERS, replace=False)
    )
    for u_raw in check_users:
        u = int(u_raw)
        toks, _, _ = seq_data.get_eval_batch(u, u + 1, split="test", max_len=max_len)
        non_pad = toks.numpy() != 0
        if bool((non_pad[:, :-1] & ~non_pad[:, 1:]).any()):
            raise AssertionError(f"Non-left-padded fresh input for user {u}")
        if int(non_pad.sum()) != int(fresh_user_event_count[u]):
            raise AssertionError(
                f"Fresh event count mismatch for user {u}: "
                f"{int(non_pad.sum())} != {int(fresh_user_event_count[u])}"
            )
        if int(toks[0, -1].item()) != int(seq_data.val_tokens[u]):
            raise AssertionError(
                f"Fresh input last token mismatch for user {u}: "
                f"{int(toks[0, -1].item())} != val_token {int(seq_data.val_tokens[u])}"
            )
    genre_max_diff = verify_fresh_genre_match_spot_check(
        seq_data, items_df, fresh_user_genre_shares, item_genre_weights, seed=seed
    )
    print(
        f"[Smoke 4] Fresh train+val context verified (zero test_tokens access): "
        f"{SMOKE_TEST_EVENT_COUNT_USERS} users event_count & last==val_token exact match; "
        f"fresh genre_match spot-check max_diff={genre_max_diff:.2e} (<{GENRE_SPOT_CHECK_TOL:.1e})",
        flush=True,
    )


@torch.no_grad()
def _smoke_check_head_parity(
    mlp_model: MLPRanker,
    scaler: FeatureScaler,
    seq_data: SequenceData,
    tables_part8: FeatureTables,
    item_tables: ItemServingTables,
    val_top_tokens: np.ndarray,
    val_top_dots: np.ndarray,
    parity_users: np.ndarray,
    *,
    max_len: int,
) -> tuple[float, float, float, int]:
    """Smoke 5a: Compare single-user dynamic Pattern B head vs batched head on identical top-500."""
    device = tables_part8.user_emb.device
    u_batch = torch.from_numpy(parity_users).to(device=device, dtype=torch.long)
    c_toks = torch.from_numpy(val_top_tokens[parity_users]).to(device=device, dtype=torch.long)
    c_dots = torch.from_numpy(val_top_dots[parity_users]).to(device=device, dtype=torch.float32)

    batched_logits, batch_dot_diff = score_pattern_b_head_batched(
        mlp_model, u_batch, c_toks, c_dots, tables_part8, scaler
    )
    ref_in = compute_batched_mlp_inputs(u_batch, c_toks, tables_part8, scaler, dot=c_dots)
    ref_logits = mlp_model(ref_in).view(len(parity_users), NUM_CANDIDATES)
    helper_vs_part9_diff = float((batched_logits - ref_logits).abs().max().item())
    if helper_vs_part9_diff > 1e-6:
        raise AssertionError(
            f"score_pattern_b_head_batched diverged from Part 9 helper: {helper_vs_part9_diff:.3e}"
        )

    max_head_single_diff = 0.0
    exact_top10 = 0
    for row_i, u_raw in enumerate(parity_users):
        u = int(u_raw)
        s, e = int(seq_data.train_offsets[u]), int(seq_data.train_offsets[u + 1])
        hist_idx = torch.from_numpy(seq_data.train_tokens[s:e].astype(np.int64)).to(device)
        u_cnt = torch.tensor(float(min(e - s, max_len)), dtype=torch.float32, device=device)
        single_logits, single_top10 = score_pattern_b_head_single_user(
            mlp_model,
            tables_part8.user_emb[u],
            c_toks[row_i],
            c_dots[row_i],
            hist_idx,
            u_cnt,
            item_tables,
            scaler,
            eval_k=DEFAULT_EVAL_K,
        )
        max_head_single_diff = max(
            max_head_single_diff, float((single_logits - batched_logits[row_i]).abs().max().item())
        )
        batched_top10 = c_toks[row_i, torch.topk(batched_logits[row_i], k=DEFAULT_EVAL_K).indices]
        exact_top10 += int(torch.equal(single_top10, batched_top10))

    if max_head_single_diff >= HEAD_SINGLE_VS_BATCHED_TOL:
        raise AssertionError(
            f"Single-user vs batched MLP head logit diff {max_head_single_diff:.3e} "
            f">= {HEAD_SINGLE_VS_BATCHED_TOL:.1e}"
        )
    return max_head_single_diff, batch_dot_diff, helper_vs_part9_diff, exact_top10


@torch.no_grad()
def _smoke_check_e2e_serving_parity(
    transformer: RecoFoundationTransformerV1,
    mlp_model: MLPRanker,
    scaler: FeatureScaler,
    seq_data: SequenceData,
    item_tables: ItemServingTables,
    parity_users: np.ndarray,
    device: torch.device,
) -> tuple[float, float, float, float]:
    """Smoke 5b: Verify bs=1 run_pattern_b_once vs batched encode & history masking on val split."""
    use_bf16 = device.type == "cuda"
    max_len = int(transformer.max_len)
    b_toks, b_rats, b_gaps = _build_eval_batch_for_users(
        seq_data, parity_users, split="val", max_len=max_len
    )
    with autocast_ctx(device, use_bf16):
        h_batched_val = transformer.encode(
            b_toks.to(device), b_rats.to(device), b_gaps.to(device)
        )[:, -1, :].float()

    h_single_list: list[torch.Tensor] = []
    max_unpadded_diff = 0.0
    total_top10_overlap = 0
    for row_i, u_raw in enumerate(parity_users):
        u = int(u_raw)
        s, e = int(seq_data.train_offsets[u]), int(seq_data.train_offsets[u + 1])
        train_hist_np = seq_data.train_tokens[s:e]
        hist_idx = torch.from_numpy(train_hist_np.astype(np.int64)).to(device)
        eff_len = min(e - s, max_len)
        u_cnt = torch.tensor(float(eff_len), dtype=torch.float32, device=device)

        p_toks, p_rats, p_gaps = seq_data.get_eval_batch(u, u + 1, split="val", max_len=max_len)
        p_in = (p_toks.to(device), p_rats.to(device), p_gaps.to(device))
        u_in = (
            p_toks[:, max_len - eff_len :].contiguous().to(device),
            p_rats[:, max_len - eff_len :].contiguous().to(device),
            p_gaps[:, max_len - eff_len :].contiguous().to(device),
        )
        h_single_u = encode_pattern_b_user(transformer, p_in, device, use_bf16).float()
        h_unpad_u = encode_pattern_b_user(transformer, u_in, device, use_bf16).float()
        max_unpadded_diff = max(
            max_unpadded_diff, float((h_single_u - h_unpad_u).abs().max().item())
        )
        h_single_list.append(h_single_u)

        top10_single = run_pattern_b_once(
            transformer, mlp_model, p_in, hist_idx, u_cnt,
            item_tables, scaler, device, use_bf16,
            cand_k=NUM_CANDIDATES, eval_k=DEFAULT_EVAL_K,
        )
        top10_np = top10_single.cpu().numpy()
        if int(top10_np.min()) < 1 or np.isin(top10_np, train_hist_np).any():
            raise AssertionError(
                f"History masking failed in run_pattern_b_once for user {u}: top10={top10_np.tolist()}"
            )

        b_dots_u, b_toks_u = retrieve_pattern_b_candidates(
            transformer, h_batched_val[row_i : row_i + 1], hist_idx, k=NUM_CANDIDATES
        )
        _, top10_from_batched = score_pattern_b_head_single_user(
            mlp_model, h_batched_val[row_i], b_toks_u, b_dots_u,
            hist_idx, u_cnt, item_tables, scaler, eval_k=DEFAULT_EVAL_K,
        )
        total_top10_overlap += len(
            set(top10_np.tolist()).intersection(set(top10_from_batched.cpu().numpy().tolist()))
        )

    diff = (torch.cat(h_single_list, dim=0) - h_batched_val).abs()
    state_mean, state_max = float(diff.mean().item()), float(diff.max().item())
    if state_mean > GATE1_SINGLE_MEAN_TOL or state_max > GATE1_SINGLE_MAX_TOL:
        raise AssertionError(
            f"Single-user vs batched encode parity failed: mean={state_mean:.3e}, max={state_max:.3e}"
        )
    if max_unpadded_diff > UNPADDED_ENCODE_PARITY_TOL:
        raise AssertionError(
            f"Unpadded vs left-padded single-user encode diverged: max_diff={max_unpadded_diff:.3e}"
        )
    return state_mean, state_max, max_unpadded_diff, total_top10_overlap / float(len(parity_users))


@torch.no_grad()
def _smoke_check_permutation_invariance(
    mlp_model: MLPRanker,
    scaler: FeatureScaler,
    tables_part8: FeatureTables,
    val_top_tokens: np.ndarray,
    val_top_dots: np.ndarray,
    holdout_user_idx: np.ndarray,
    *,
    seed: int,
) -> None:
    """Smoke 6: Verify candidate column-order permutation invariance on 64 users."""
    device = tables_part8.user_emb.device
    rng_perm = np.random.default_rng(seed + 999)
    perm_users = holdout_user_idx[:SMOKE_TEST_PERM_USERS]
    col_perm = rng_perm.permutation(NUM_CANDIDATES)
    u_p = torch.from_numpy(perm_users).to(device=device, dtype=torch.long)
    i_orig = torch.from_numpy(val_top_tokens[perm_users]).to(device=device, dtype=torch.long)
    d_orig = torch.from_numpy(val_top_dots[perm_users]).to(device=device, dtype=torch.float32)
    i_perm = torch.from_numpy(val_top_tokens[perm_users][:, col_perm]).to(
        device=device, dtype=torch.long
    )
    d_perm = torch.from_numpy(val_top_dots[perm_users][:, col_perm]).to(
        device=device, dtype=torch.float32
    )

    s_orig, _ = score_pattern_b_head_batched(mlp_model, u_p, i_orig, d_orig, tables_part8, scaler)
    s_perm, _ = score_pattern_b_head_batched(mlp_model, u_p, i_perm, d_perm, tables_part8, scaler)
    max_perm_diff = float((s_orig[:, col_perm] - s_perm).abs().max().item())
    if max_perm_diff >= PERM_INVARIANCE_TOL:
        raise AssertionError(
            f"Column-order permutation invariance failed: max_diff={max_perm_diff:.3e} "
            f">= {PERM_INVARIANCE_TOL:.1e}"
        )
    print(
        f"[Smoke 6] Candidate column-order permutation invariance verified "
        f"(n={SMOKE_TEST_PERM_USERS}, max_diff={max_perm_diff:.3e} < {PERM_INVARIANCE_TOL:.1e})",
        flush=True,
    )


@torch.no_grad()
def run_smoke_test_checks(
    transformer: RecoFoundationTransformerV1,
    mlp_model: MLPRanker,
    scaler: FeatureScaler,
    seq_data: SequenceData,
    items_df: pd.DataFrame,
    tables_part8: FeatureTables,
    item_tables: ItemServingTables,
    val_top_tokens: np.ndarray,
    val_top_dots: np.ndarray,
    holdout_user_idx: np.ndarray,
    item_has_genre: np.ndarray,
    item_genre_weights: np.ndarray,
    *,
    seed: int = DEFAULT_SEED,
) -> None:
    """Run smoke-test invariants (Steps 4-6) with ZERO access to seq_data.test_tokens."""
    device = tables_part8.user_emb.device
    max_len = int(transformer.max_len)

    _smoke_check_fresh_context(
        seq_data, items_df, item_has_genre, item_genre_weights, max_len=max_len, seed=seed
    )

    rng_par = np.random.default_rng(seed + 202)
    parity_users = np.sort(
        rng_par.choice(seq_data.num_users, size=SMOKE_TEST_PARITY_USERS, replace=False)
    ).astype(np.int64)
    max_head_diff, dot_diff, helper_diff, exact_top10 = _smoke_check_head_parity(
        mlp_model, scaler, seq_data, tables_part8, item_tables,
        val_top_tokens, val_top_dots, parity_users, max_len=max_len,
    )
    e2e_mean, e2e_max, unpad_max, top10_overlap = _smoke_check_e2e_serving_parity(
        transformer, mlp_model, scaler, seq_data, item_tables, parity_users, device
    )
    print(
        f"[Smoke 5] Single-user vs batched Pattern B parity (n={SMOKE_TEST_PARITY_USERS}, split='val'):\n"
        f"  Head on identical top-{NUM_CANDIDATES}: max_logit_diff={max_head_diff:.3e} "
        f"(<{HEAD_SINGLE_VS_BATCHED_TOL:.1e}), dot_diff={dot_diff:.3e}, "
        f"helper_vs_part9={helper_diff:.3e}, top10_exact={exact_top10}/{SMOKE_TEST_PARITY_USERS}\n"
        f"  E2E encode (bs=1 vs bs={SMOKE_TEST_PARITY_USERS}): "
        f"mean_diff={e2e_mean:.3e}, max_diff={e2e_max:.3e}, "
        f"unpadded_vs_padded_max={unpad_max:.3e}, "
        f"mean_top10_overlap={top10_overlap:.2f}/10, history_mask_leaks=0",
        flush=True,
    )

    _smoke_check_permutation_invariance(
        mlp_model, scaler, tables_part8, val_top_tokens, val_top_dots, holdout_user_idx, seed=seed
    )


def _build_summary_report(
    args: argparse.Namespace,
    artifact: EmbeddingArtifact,
    transformer: RecoFoundationTransformerV1,
    device: torch.device,
    head_info: dict[str, Any],
    gate1_info: dict[str, Any],
    gate2_out: Gate2Output,
    gate3_info: dict[str, Any],
    task3_info: dict[str, Any],
    latency_summary: dict[str, Any] | None,
    total_runtime_s: float,
) -> dict[str, Any]:
    """Assemble full provenance and metric JSON payload for artifacts/pattern_b/."""
    git_commit, git_dirty = get_git_provenance(_repo_root)
    return {
        "mode": "part_10_pattern_b_serving",
        "protocol": (
            "Protocol A (MovieLens 25M, leave-last-2-out by time, 162,541 users, "
            "59,047 items, token 0 padding, full-catalog vs top-500 cascade)"
        ),
        "timestamp": datetime.datetime.now().astimezone().isoformat(),
        "git_commit": git_commit,
        "git_tracked_dirty": git_dirty,
        "seed": args.seed,
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
        "torch_version": torch.__version__,
        "precision": "bf16" if device.type == "cuda" else "fp32",
        "artifact_version": artifact.version,
        "checkpoint_path": str(args.checkpoint_path),
        "head_checkpoint_path": head_info["head_checkpoint"],
        "counts": {
            "num_users": artifact.num_users,
            "num_items": artifact.num_items,
            "embed_dim": artifact.embed_dim,
            "max_len": int(transformer.max_len),
            "candidates_per_user": NUM_CANDIDATES,
            "ranker_holdout_users": NUM_HOLDOUT_USERS,
            "transformer_trainable_params_after_freeze": transformer.count_trainable_parameters(),
            "head_trainable_params_after_freeze": head_info["trainable_params_after_freeze"],
        },
        "task1_head": head_info,
        "task2_gates": {
            "gate1_state_fidelity": gate1_info,
            "gate2_serving_fidelity": {
                "obtained_metrics": gate2_out.metrics,
                "expected_e2e_metrics": TRANSFORMER_E2E_TEST_METRICS,
                "diffs_obtained_minus_expected": gate2_out.diffs_vs_e2e,
                "max_abs_metric_diff": gate2_out.max_abs_metric_diff,
                "users_checked": gate2_out.users_checked,
                "batches_checked": gate2_out.batches_checked,
                "elapsed_seconds": gate2_out.elapsed_seconds,
                "passed": True,
            },
            "gate3_fresh_recall": gate3_info,
        },
        "task3_quality": task3_info,
        "task4_latency": latency_summary,
        "total_runtime_seconds": total_runtime_s,
    }


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    t_all0 = time.perf_counter()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"=== Pattern B Serving (Frozen Transformer v1 + Part 9.1 Fixed MLP Head | "
        f"seed={args.seed}, device={device}, smoke_test={args.smoke_test}) ===",
        flush=True,
    )

    t0 = time.perf_counter()
    artifact = load_and_validate_artifact(args.artifact_dir, args.expected_version)
    seq_data, items_df = load_aligned_data(args.data_dir, artifact)
    item_has_genre, item_genre_weights, _ = build_genre_matrices(items_df, args.genre_map_path)
    tables_part8 = build_feature_tables(
        artifact, seq_data, items_df, args.genre_map_path, device, seed=args.seed
    )
    expected_ckpt_sha256 = artifact.manifest.get("checkpoint", {}).get("sha256")
    transformer, ckpt = load_frozen_transformer(
        args.checkpoint_path,
        artifact,
        args.data_dir,
        device,
        expected_sha256=expected_ckpt_sha256,
    )
    item_tables = build_item_serving_tables(
        transformer,
        seq_data,
        item_has_genre,
        item_genre_weights,
        device,
        item_log_pop=tables_part8.item_log_pop,
    )
    print(
        f"[Init]   Validated artifact {artifact.version!r}, Protocol A data "
        f"({artifact.num_users:,} users, {artifact.num_items:,} items), and frozen Transformer v1 "
        f"(epoch={ckpt.get('best_epoch')}, trainable_params={transformer.count_trainable_parameters()}) "
        f"in {time.perf_counter() - t0:.2f}s",
        flush=True,
    )

    mlp_model, scaler, head_info, val_top_tokens, val_top_dots, holdout_user_idx = (
        load_or_retrain_head(args, artifact, seq_data, tables_part8, device)
    )
    gate1_info = run_gate1_state_fidelity(
        transformer, artifact, seq_data, device,
        eval_batch_users=args.eval_batch_users, seed=args.seed,
    )

    if args.smoke_test:
        run_smoke_test_checks(
            transformer, mlp_model, scaler, seq_data, items_df,
            tables_part8, item_tables, val_top_tokens, val_top_dots,
            holdout_user_idx, item_has_genre, item_genre_weights, seed=args.seed,
        )
        print(
            f"\n[Smoke Test] ALL CHECKS PASSED in {time.perf_counter() - t_all0:.2f}s "
            "(test_tokens untouched; Gates 2-3, Task 3, Task 4 skipped; no files written).",
            flush=True,
        )
        return

    del val_top_tokens, val_top_dots

    gate2_out = run_gate2_serving_fidelity(
        transformer, seq_data, device, eval_batch_users=args.eval_batch_users
    )
    gate3_info = run_gate3_fresh_recall(gate2_out.fresh_top_tokens, seq_data)
    task3_info = run_task3_quality(
        transformer, mlp_model, scaler, seq_data, items_df,
        item_tables, item_has_genre, item_genre_weights,
        gate2_out, gate3_info, device,
        eval_batch_users=args.eval_batch_users, seed=args.seed,
    )

    latency_summary: dict[str, Any] | None = None
    if not args.skip_latency:
        t4 = time.perf_counter()
        latency_summary = benchmark_pattern_b_latency(
            transformer, mlp_model, seq_data, tables_part8, item_tables, scaler,
            warmup_users=args.latency_warmup, timed_users=args.latency_users, seed=args.seed,
        )
        print_latency_report(latency_summary, time.perf_counter() - t4)

    total_runtime_s = time.perf_counter() - t_all0
    report = _build_summary_report(
        args, artifact, transformer, device,
        head_info, gate1_info, gate2_out, gate3_info, task3_info,
        latency_summary, total_runtime_s,
    )
    report_path = args.output_dir / f"summary_seed{args.seed}.json"
    _atomic_save_json(report_path, report)
    print(
        f"\nSaved Pattern B summary JSON to {report_path} "
        f"(total runtime: {total_runtime_s:.2f}s).",
        flush=True,
    )


if __name__ == "__main__":
    main()
