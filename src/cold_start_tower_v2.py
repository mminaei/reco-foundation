"""Part 12.1: Cold-Start Tower Fix — Genome Features and Norm Calibration (Protocol A).

Builds directly on Part 12 (src/cold_start_tower.py, frozen) while changing only the loss
function, item content features, and checkpoint selection rule. The item split (seed 42),
evaluation populations, full-catalog history-masked harness (src/metrics.py), frozen
Transformer v1 checkpoint, and frozen Part 8 embeddings remain identical to Part 12.

  - Task 1: Re-run the Part 12 mandatory fail-fast sanity gate (all 162,541 users, full
    catalog; HR@10 0.348687, NDCG@10 0.211680, MRR@10 0.169642 within 1e-6). Build the
    v2 feature matrix: 22-dim Part 12 base features + 1,128 MovieLens Tag Genome scores
    in genome-tags.csv tagId order + 1 binary has-genome flag (total dim 1,151). Report
    genome coverage for warm-train and simulated-cold items.
  - Task 2: Train two arms, one variable apart, with identical MLP architecture
    (hidden 256, hidden 256, dropout 0.1, linear output 256) and optimizer settings
    (Adam lr 1e-3, batch 512, up to 100 epochs, patience 10) under the norm-calibrated
    directional loss:
      L = (1 - cosine_similarity(pred, target)) + (log ||pred|| - log ||target||)^2
    * Arm 1 (loss fix only): 22-dim Part 12 features.
    * Arm 2 (loss fix + genome): 1,151-dim v2 features.
    Checkpoint selection & early stopping use the repaired lexicographic rule:
      (val Row (b) NDCG@10, held-out warm mean cosine, -held-out warm mean abs norm error).
    Save each arm's selected checkpoint under artifacts/cold_start_v2/.
  - Task 3: Validation first, test once. Evaluate both arms on validation, select the
    winning arm using the same lexicographic rule, and run the selected arm once on test.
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
import math  # noqa: E402
import time  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from src.cold_start_tower import (  # noqa: E402
    CONTENT_INPUT_DIM,
    DEFAULT_BATCH_SIZE,
    DEFAULT_ENCODE_BATCH_USERS,
    DEFAULT_EVAL_K,
    DEFAULT_LR,
    DEFAULT_MAX_EPOCHS,
    DEFAULT_MIN_TRAIN_INTERACTIONS,
    DEFAULT_PATIENCE,
    DEFAULT_SCORE_BATCH_USERS,
    DEFAULT_SEED,
    DEFAULT_SIM_COLD_COUNT,
    EMBED_DIM,
    METRIC_KEYS,
    TOWER_DROPOUT,
    TOWER_HIDDEN_1,
    TOWER_HIDDEN_2,
    ColdStartTower,
    EvalSubset,
    ItemSplit,
    build_eval_subset,
    build_item_content_features,
    build_padded_item_matrix,
    evaluate_with_item_matrix,
    make_replaced_item_matrix,
    resolve_movies_csv_path,
    run_task1_sanity_gate,
    run_task3_test_evaluation,
    select_device,
    split_items_cold_start,
)
from src.dataset import DEFAULT_DATA_DIR, DEFAULT_GENRE_MAP_PATH  # noqa: E402
from src.export_embeddings import (  # noqa: E402
    DEFAULT_CHECKPOINT_PATH,
    get_git_provenance,
    load_authoritative_item_mapping,
)
from src.pattern_a_ranker import (  # noqa: E402
    DEFAULT_ARTIFACT_DIR,
    EXPECTED_ARTIFACT_VERSION,
    load_and_validate_artifact,
    set_seed,
)
from src.pattern_c_finetune import (  # noqa: E402
    EXPECTED_WINNING_CHECKPOINT_SHA256,
    RELOAD_PARITY_TOL,
    _atomic_save_json,
    _atomic_save_torch,
    load_val_only_data,
)
from src.train_v1 import sync_device  # noqa: E402

DEFAULT_V2_OUTPUT_DIR = _repo_root / "artifacts" / "cold_start_v2"
DEFAULT_GENOME_SCORES_CSV = Path("~/data/movielens/ml-25m/genome-scores.csv")
DEFAULT_GENOME_TAGS_CSV = Path("~/data/movielens/ml-25m/genome-tags.csv")

NUM_GENOME_TAGS = 1128
V2_CONTENT_INPUT_DIM = CONTENT_INPUT_DIM + NUM_GENOME_TAGS + 1  # 22 + 1128 + 1 = 1151
LOSS_NORM_EPS = 1e-8

ARM1_NAME = "arm1_loss_only"
ARM2_NAME = "arm2_loss_plus_genome"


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
        "--genome-tags-csv",
        type=Path,
        default=DEFAULT_GENOME_TAGS_CSV,
        help="Path to MovieLens ml-25m genome-tags.csv.",
    )
    parser.add_argument(
        "--genome-scores-csv",
        type=Path,
        default=DEFAULT_GENOME_SCORES_CSV,
        help="Path to MovieLens ml-25m genome-scores.csv.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_V2_OUTPUT_DIR,
        help="Output directory for v2 cold-start checkpoints and JSON summary.",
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
    args.genome_tags_csv = args.genome_tags_csv.expanduser().resolve()
    args.genome_scores_csv = args.genome_scores_csv.expanduser().resolve()
    args.output_dir = args.output_dir.expanduser().resolve()


def build_v2_content_features(
    base_features: np.ndarray,
    items_df: pd.DataFrame,
    genome_tags_csv: Path,
    genome_scores_csv: Path,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Build 1,151-dim v2 item feature matrix aligned with token IDs 0..num_items.

    Columns:
      - 0..21:   identical Part 12 base content features (20 genres + norm year + has_year)
      - 22..1149: 1,128 tag genome relevance scores in genome-tags.csv tagId order (0..1)
      - 1150:    has_genome binary flag (1.0 if movie appears in genome-scores.csv, else 0.0)

    Padding token 0 stays exact zeros. Does not mutate base_features.
    """
    if not genome_tags_csv.is_file():
        raise FileNotFoundError(f"genome-tags.csv not found: {genome_tags_csv}")
    if not genome_scores_csv.is_file():
        raise FileNotFoundError(f"genome-scores.csv not found: {genome_scores_csv}")

    num_items = len(items_df)
    if base_features.shape != (num_items + 1, CONTENT_INPUT_DIM):
        raise ValueError(
            f"Expected base_features shape {(num_items + 1, CONTENT_INPUT_DIM)}, "
            f"got {base_features.shape}"
        )

    t0 = time.perf_counter()
    tags_df = pd.read_csv(genome_tags_csv, usecols=["tagId", "tag"])
    if tags_df["tagId"].isna().any() or tags_df["tagId"].duplicated().any():
        raise ValueError(f"genome-tags.csv has null or duplicate tagId values: {genome_tags_csv}")
    tag_ids_ordered = tags_df["tagId"].to_numpy(dtype=np.int64)
    if len(tag_ids_ordered) != NUM_GENOME_TAGS:
        raise ValueError(
            f"Expected {NUM_GENOME_TAGS} tags in {genome_tags_csv}, got {len(tag_ids_ordered)}"
        )

    max_tag_id = int(tag_ids_ordered.max())
    if int(tag_ids_ordered.min()) < 0:
        raise ValueError(f"Negative tagId found in {genome_tags_csv}")
    tag_id_to_col = np.full(max_tag_id + 1, -1, dtype=np.int32)
    tag_id_to_col[tag_ids_ordered] = np.arange(NUM_GENOME_TAGS, dtype=np.int32)

    scores_df = pd.read_csv(
        genome_scores_csv,
        usecols=["movieId", "tagId", "relevance"],
        dtype={"movieId": np.int64, "tagId": np.int32, "relevance": np.float32},
    )
    if scores_df.isna().any().any():
        raise ValueError(f"Null values encountered in {genome_scores_csv}")

    raw_tag_ids = scores_df["tagId"].to_numpy(dtype=np.int64, copy=False)
    if int(raw_tag_ids.min()) < 0 or int(raw_tag_ids.max()) > max_tag_id:
        raise ValueError(f"Out-of-range tagId in {genome_scores_csv}")
    score_cols = tag_id_to_col[raw_tag_ids]
    if bool((score_cols < 0).any()):
        raise ValueError(f"Unknown tagId in {genome_scores_csv} absent from {genome_tags_csv}")

    raw_rel = scores_df["relevance"].to_numpy(dtype=np.float32, copy=False)
    if not np.isfinite(raw_rel).all():
        raise ValueError(f"Non-finite relevance values in {genome_scores_csv}")
    rel_min = float(raw_rel.min())
    rel_max = float(raw_rel.max())
    if rel_min < 0.0 or rel_max > 1.0:
        raise ValueError(
            f"Genome relevance out of [0, 1] bounds: min={rel_min}, max={rel_max}"
        )

    # Map movieId -> token_id (1..num_items) via dense lookup array.
    item_movie_ids = items_df["movieId"].to_numpy(dtype=np.int64)
    item_token_ids = items_df["token_id"].to_numpy(dtype=np.int64)
    max_catalog_movie_id = int(item_movie_ids.max())
    movie_id_to_token = np.zeros(max_catalog_movie_id + 1, dtype=np.int32)
    movie_id_to_token[item_movie_ids] = item_token_ids.astype(np.int32)

    raw_movie_ids = scores_df["movieId"].to_numpy(dtype=np.int64, copy=False)
    in_bounds = (raw_movie_ids >= 0) & (raw_movie_ids <= max_catalog_movie_id)
    mapped_tokens = np.zeros(len(raw_movie_ids), dtype=np.int32)
    mapped_tokens[in_bounds] = movie_id_to_token[raw_movie_ids[in_bounds]]
    catalog_mask = mapped_tokens > 0

    matched_tokens = mapped_tokens[catalog_mask]
    matched_cols = score_cols[catalog_mask]
    matched_rel = raw_rel[catalog_mask]

    # Verify every matched catalog movie has an exact complete set of 1,128 unique tags.
    per_token_counts = np.bincount(matched_tokens, minlength=num_items + 1)
    has_genome_mask = per_token_counts > 0
    if bool(has_genome_mask[0]):
        raise AssertionError("Padding token 0 unexpectedly matched genome scores")
    present_counts = per_token_counts[has_genome_mask]
    if bool((present_counts != NUM_GENOME_TAGS).any()):
        raise AssertionError(
            f"Partial or duplicate genome rows detected: counts in "
            f"[{int(present_counts.min())}, {int(present_counts.max())}], expected {NUM_GENOME_TAGS}"
        )

    # Guard against duplicate (token, col) entries within a movie.
    filled = np.zeros((num_items + 1, NUM_GENOME_TAGS), dtype=np.bool_)
    filled[matched_tokens, matched_cols] = True
    if int(filled.sum()) != len(matched_tokens):
        raise AssertionError("Duplicate (movieId, tagId) pair found in genome-scores.csv")

    v2_features = np.zeros((num_items + 1, V2_CONTENT_INPUT_DIM), dtype=np.float32)
    v2_features[:, :CONTENT_INPUT_DIM] = base_features
    genome_view = v2_features[:, CONTENT_INPUT_DIM : CONTENT_INPUT_DIM + NUM_GENOME_TAGS]
    genome_view[matched_tokens, matched_cols] = matched_rel
    v2_features[has_genome_mask, CONTENT_INPUT_DIM + NUM_GENOME_TAGS] = 1.0

    # Strict post-construction invariants.
    if not np.isfinite(v2_features).all():
        raise AssertionError("Non-finite value encountered in v2 content features")
    if float(np.abs(v2_features[0]).max()) != 0.0:
        raise AssertionError("Padding row 0 must remain exact zeros in v2 content features")
    if not np.array_equal(v2_features[:, :CONTENT_INPUT_DIM], base_features):
        raise AssertionError("Base feature prefix mismatch in v2 content features")
    missing_mask = ~has_genome_mask
    if float(np.abs(genome_view[missing_mask]).max()) != 0.0:
        raise AssertionError("Items without genome rows must have exact zero genome vectors")

    elapsed_s = time.perf_counter() - t0
    catalog_with_genome = int(has_genome_mask[1:].sum())
    stats = {
        "input_dim": V2_CONTENT_INPUT_DIM,
        "base_dim": CONTENT_INPUT_DIM,
        "genome_dim": NUM_GENOME_TAGS,
        "has_genome_flag_dim": 1,
        "genome_tags_csv": str(genome_tags_csv),
        "genome_scores_csv": str(genome_scores_csv),
        "genome_scores_total_rows": int(len(scores_df)),
        "genome_scores_unique_movies": int(scores_df["movieId"].nunique()),
        "catalog_items_with_genome": catalog_with_genome,
        "catalog_items_total": num_items,
        "catalog_coverage_pct": float(100.0 * catalog_with_genome / num_items),
        "relevance_min": rel_min,
        "relevance_max": rel_max,
        "load_elapsed_s": float(elapsed_s),
    }
    return v2_features, has_genome_mask, stats


def compute_genome_coverage_by_partition(
    has_genome_mask: np.ndarray,
    item_split: ItemSplit,
) -> dict[str, dict[str, Any]]:
    """Compute exact genome coverage counts and percentages across all item partitions."""

    def _summarize(tokens: np.ndarray) -> dict[str, Any]:
        total = int(len(tokens))
        covered = int(has_genome_mask[tokens].sum())
        missing = total - covered
        return {
            "covered": covered,
            "missing": missing,
            "total": total,
            "coverage_pct": float(100.0 * covered / total) if total > 0 else 0.0,
        }

    all_tokens = np.arange(1, item_split.num_items + 1, dtype=np.int32)
    return {
        "warm_train": _summarize(item_split.warm_train_tokens),
        "simulated_cold": _summarize(item_split.sim_cold_tokens),
        "eligible": _summarize(item_split.eligible_tokens),
        "other": _summarize(item_split.other_tokens),
        "total_catalog": _summarize(all_tokens),
    }


def cosine_log_norm_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    *,
    eps: float = LOSS_NORM_EPS,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-item norm-calibrated directional loss, averaged over the batch.

    L = mean_i [ (1 - cos(pred_i, target_i)) + (log ||pred_i|| - log ||target_i||)^2 ]
    """
    if pred.shape != target.shape or pred.ndim != 2:
        raise ValueError(f"Expected matching 2D tensors, got {pred.shape} vs {target.shape}")
    pred_norm = torch.linalg.vector_norm(pred, dim=-1).clamp_min(eps)
    target_norm = torch.linalg.vector_norm(target, dim=-1).clamp_min(eps)
    cos_sim = F.cosine_similarity(pred, target, dim=-1, eps=eps)
    cos_term = 1.0 - cos_sim
    log_norm_term = (torch.log(pred_norm) - torch.log(target_norm)).pow(2)
    total = (cos_term + log_norm_term).mean()
    return total, cos_term.mean(), log_norm_term.mean()


@torch.no_grad()
def compute_v2_embedding_diagnostics(
    pred: torch.Tensor,
    target: torch.Tensor,
) -> dict[str, float]:
    """Compute float64 v2 loss, directional alignment, MSE, and detailed L2 norm stats."""
    if pred.shape != target.shape or pred.ndim != 2:
        raise ValueError(f"Expected matching 2D tensors, got {pred.shape} vs {target.shape}")
    pred_f64 = pred.detach().to(dtype=torch.float64)
    targ_f64 = target.detach().to(dtype=torch.float64)

    total_loss, cos_loss, log_norm_loss = cosine_log_norm_loss(pred_f64, targ_f64, eps=1e-12)
    mse = float(F.mse_loss(pred_f64, targ_f64, reduction="mean").item())
    cos = float(F.cosine_similarity(pred_f64, targ_f64, dim=-1, eps=1e-12).mean().item())

    pred_norms = torch.linalg.vector_norm(pred_f64, dim=-1)
    targ_norms = torch.linalg.vector_norm(targ_f64, dim=-1)

    pred_mean = float(pred_norms.mean().item())
    pred_std = float(pred_norms.std(unbiased=False).item())
    pred_min = float(pred_norms.min().item())
    pred_max = float(pred_norms.max().item())
    targ_mean = float(targ_norms.mean().item())
    targ_std = float(targ_norms.std(unbiased=False).item())

    mean_abs_norm_error = float((pred_norms - targ_norms).abs().mean().item())
    mean_abs_log_norm_error = float(
        (torch.log(pred_norms.clamp_min(1e-12)) - torch.log(targ_norms.clamp_min(1e-12)))
        .abs()
        .mean()
        .item()
    )
    abs_mean_norm_diff = abs(pred_mean - targ_mean)
    norm_ratio = pred_mean / targ_mean if targ_mean > 0.0 else float("nan")

    return {
        "total_loss": float(total_loss.item()),
        "cos_loss": float(cos_loss.item()),
        "log_norm_loss": float(log_norm_loss.item()),
        "mse": mse,
        "mean_cosine": cos,
        "pred_mean_l2_norm": pred_mean,
        "pred_std_l2_norm": pred_std,
        "pred_min_l2_norm": pred_min,
        "pred_max_l2_norm": pred_max,
        "target_mean_l2_norm": targ_mean,
        "target_std_l2_norm": targ_std,
        "pred_to_target_norm_ratio": float(norm_ratio),
        "mean_abs_norm_error": mean_abs_norm_error,
        "mean_abs_log_norm_error": mean_abs_log_norm_error,
        "abs_mean_norm_diff": float(abs_mean_norm_diff),
    }


def selection_key(
    val_metrics: dict[str, float],
    heldout_diag: dict[str, float],
) -> tuple[float, float, float]:
    """Repaired lexicographic selection key (higher is better).

    1. Primary:   validation Row (b) NDCG@10
    2. Tie-break: held-out warm mean cosine similarity (handles ties including all-zero NDCG)
    3. Tie-break: negative held-out warm mean absolute L2 norm error (smaller error wins)
    """
    return (
        float(val_metrics["ndcg@10"]),
        float(heldout_diag["mean_cosine"]),
        -float(heldout_diag["mean_abs_norm_error"]),
    )


def compute_gap_closed_pct(
    oracle: dict[str, float],
    tower: dict[str, float],
    no_info: dict[str, float],
) -> dict[str, float]:
    """Compute 100 * (Tower - Floor) / (Oracle - Floor) for each ranking metric."""
    out: dict[str, float] = {}
    for m in METRIC_KEYS:
        denom = oracle[m] - no_info[m]
        if abs(denom) < 1e-15:
            out[m] = 0.0
        else:
            out[m] = float(100.0 * (tower[m] - no_info[m]) / denom)
    return out


def train_arm_v2(
    arm_name: str,
    features: np.ndarray,
    learned_item_matrix: torch.Tensor,
    item_split: ItemSplit,
    val_subset: EvalSubset,
    val_user_emb_subset: torch.Tensor,
    val_oracle: dict[str, float],
    val_no_info: dict[str, float],
    no_info_diag: dict[str, float],
    has_genome_mask: np.ndarray,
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
    """Train one v2 cold-start arm with cosine + log-norm loss and repaired selection."""
    t0 = time.perf_counter()
    set_seed(seed)

    if np.intersect1d(item_split.warm_train_tokens, item_split.sim_cold_tokens).size != 0:
        raise AssertionError("warm_train_tokens and sim_cold_tokens must be disjoint")

    input_dim = int(features.shape[1])
    warm_idx_dev = torch.from_numpy(item_split.warm_train_tokens.astype(np.int64)).to(device)
    cold_idx_dev = torch.from_numpy(item_split.sim_cold_tokens.astype(np.int64)).to(device)
    features_dev = torch.from_numpy(features).to(device=device, dtype=torch.float32)

    x_train = features_dev[warm_idx_dev]
    y_train = learned_item_matrix[warm_idx_dev].detach()
    x_cold = features_dev[cold_idx_dev]
    y_cold = learned_item_matrix[cold_idx_dev].detach()

    tower = ColdStartTower(
        input_dim=input_dim,
        hidden_1=TOWER_HIDDEN_1,
        hidden_2=TOWER_HIDDEN_2,
        output_dim=EMBED_DIM,
        dropout=TOWER_DROPOUT,
    ).to(device)
    optimizer = torch.optim.Adam(tower.parameters(), lr=lr)

    num_train_items = x_train.shape[0]
    best_checkpoint_path = output_dir / f"{arm_name}_seed{seed}.pt"

    print(
        f"\n[Task 2 | {arm_name}] input_dim={input_dim}, params={tower.count_trainable_parameters():,}, "
        f"train_items={num_train_items:,}, sim_cold={len(item_split.sim_cold_tokens):,}",
        flush=True,
    )

    best_key: tuple[float, float, float] = (-1.0, float("-inf"), float("-inf"))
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

        running_total_sum = 0.0
        running_cos_sum = 0.0
        running_norm_sum = 0.0
        seen_items = 0

        for start in range(0, num_train_items, batch_size):
            idx = perm[start : start + batch_size]
            bx = x_train[idx]
            by = y_train[idx]
            optimizer.zero_grad(set_to_none=True)
            pred = tower(bx)
            loss, cos_l, norm_l = cosine_log_norm_loss(pred, by)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite training loss in {arm_name} at epoch {epoch}")
            loss.backward()
            optimizer.step()
            bsz = bx.shape[0]
            running_total_sum += float(loss.item()) * bsz
            running_cos_sum += float(cos_l.item()) * bsz
            running_norm_sum += float(norm_l.item()) * bsz
            seen_items += bsz

        train_step_loss = running_total_sum / seen_items
        train_step_cos_loss = running_cos_sum / seen_items
        train_step_norm_loss = running_norm_sum / seen_items

        tower.eval()
        with torch.no_grad():
            pred_train_eval = tower(x_train)
            pred_cold_eval = tower(x_cold)
            train_diag = compute_v2_embedding_diagnostics(pred_train_eval, y_train)
            heldout_diag = compute_v2_embedding_diagnostics(pred_cold_eval, y_cold)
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

        cur_key = selection_key(val_tower, heldout_diag)
        improved = cur_key > best_key
        if improved:
            best_key = cur_key
            best_epoch = epoch
            best_val_metrics = dict(val_tower)
            best_heldout_diag = dict(heldout_diag)
            best_train_diag = dict(train_diag)
            epochs_without_improvement = 0
            _atomic_save_torch(
                best_checkpoint_path,
                {
                    "arm_name": arm_name,
                    "state_dict": {k: v.detach().cpu() for k, v in tower.state_dict().items()},
                    "arch": tower.arch_config(),
                    "loss": "cosine_plus_log_norm_sq",
                    "seed": seed,
                    "lr": lr,
                    "batch_size": batch_size,
                    "best_epoch": best_epoch,
                    "selection_key": list(best_key),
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
            "train_step_loss": float(train_step_loss),
            "train_step_cos_loss": float(train_step_cos_loss),
            "train_step_log_norm_loss": float(train_step_norm_loss),
            "train_eval_loss": train_diag["total_loss"],
            "train_eval_cosine": train_diag["mean_cosine"],
            "train_pred_l2_norm": train_diag["pred_mean_l2_norm"],
            "heldout_warm_loss": heldout_diag["total_loss"],
            "heldout_warm_mse": heldout_diag["mse"],
            "heldout_warm_cosine": heldout_diag["mean_cosine"],
            "heldout_pred_l2_norm": heldout_diag["pred_mean_l2_norm"],
            "heldout_mean_abs_norm_error": heldout_diag["mean_abs_norm_error"],
            "val_hr@10": val_tower["hr@10"],
            "val_ndcg@10": val_tower["ndcg@10"],
            "val_mrr@10": val_tower["mrr@10"],
            "improved": improved,
            "elapsed_s": float(ep_elapsed),
        }
        epoch_history.append(record)

        marker = " *BEST*" if improved else ""
        if (
            epoch == 1
            or improved
            or epoch % 10 == 0
            or epoch == max_epochs
            or epochs_without_improvement >= patience
        ):
            print(
                f"  [{arm_name} Ep {epoch:3d}/{max_epochs}] loss={train_step_loss:.4f} "
                f"cold_cos={heldout_diag['mean_cosine']:.4f} "
                f"cold_norm={heldout_diag['pred_mean_l2_norm']:.3f}/{heldout_diag['target_mean_l2_norm']:.3f} "
                f"val_HR@10={val_tower['hr@10']:.6f} val_NDCG@10={val_tower['ndcg@10']:.6f} "
                f"val_MRR@10={val_tower['mrr@10']:.6f} ({ep_elapsed:.2f}s){marker}",
                flush=True,
            )

        if epochs_without_improvement >= patience:
            stopped_early = True
            print(
                f"  [{arm_name}] Early stopping at epoch {epoch} (patience={patience}; "
                f"best_epoch={best_epoch}, best_val_NDCG@10={best_key[0]:.6f}, "
                f"best_cold_cos={best_key[1]:.6f})",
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
        # Stratify held-out warm diagnostics by genome presence (purely descriptive).
        cold_has_genome = has_genome_mask[item_split.sim_cold_tokens]
        has_g_t = torch.from_numpy(cold_has_genome).to(device)
        heldout_by_genome: dict[str, Any] = {}
        if bool(has_g_t.any()):
            heldout_by_genome["with_genome"] = {
                "count": int(cold_has_genome.sum()),
                **compute_v2_embedding_diagnostics(reloaded_cold_pred[has_g_t], y_cold[has_g_t]),
            }
        if bool((~has_g_t).any()):
            heldout_by_genome["without_genome"] = {
                "count": int((~cold_has_genome).sum()),
                **compute_v2_embedding_diagnostics(
                    reloaded_cold_pred[~has_g_t], y_cold[~has_g_t]
                ),
            }

    reload_max_diff = max(
        abs(reloaded_val_metrics[m] - best_val_metrics[m]) for m in METRIC_KEYS
    )
    if reload_max_diff > RELOAD_PARITY_TOL:
        raise AssertionError(
            f"[{arm_name}] Reloaded tower validation parity failed: max_abs_diff={reload_max_diff:.3e}"
        )

    total_train_s = time.perf_counter() - t0
    val_gap_closed = compute_gap_closed_pct(val_oracle, best_val_metrics, val_no_info)
    beats_floor_on_val = best_val_metrics["ndcg@10"] > val_no_info["ndcg@10"]

    print(
        f"[Task 2 | {arm_name} Complete] epochs_run={len(epoch_history)}, best_epoch={best_epoch}, "
        f"reload_max_diff={reload_max_diff:.2e}, beats_floor={beats_floor_on_val}, "
        f"val_NDCG@10={best_val_metrics['ndcg@10']:.6f} (gap_closed={val_gap_closed['ndcg@10']:.2f}%), "
        f"pred_norm={best_heldout_diag['pred_mean_l2_norm']:.4f} vs target={best_heldout_diag['target_mean_l2_norm']:.4f}, "
        f"elapsed={total_train_s:.2f}s",
        flush=True,
    )

    summary: dict[str, Any] = {
        "arm_name": arm_name,
        "checkpoint_path": str(best_checkpoint_path),
        "trainable_params": reloaded.count_trainable_parameters(),
        "arch": reloaded.arch_config(),
        "loss": "cosine_plus_log_norm_sq",
        "optimizer": "Adam",
        "lr": lr,
        "batch_size": batch_size,
        "max_epochs": max_epochs,
        "patience": patience,
        "epochs_run": len(epoch_history),
        "stopped_early": stopped_early,
        "best_epoch": best_epoch,
        "selection_key": {
            "val_ndcg@10": best_key[0],
            "heldout_mean_cosine": best_key[1],
            "neg_heldout_mean_abs_norm_error": best_key[2],
        },
        "best_train_warm_diagnostics": best_train_diag,
        "best_heldout_warm_diagnostics": best_heldout_diag,
        "best_heldout_warm_by_genome": heldout_by_genome,
        "no_info_heldout_warm_diagnostics": no_info_diag,
        "reload_max_abs_diff": float(reload_max_diff),
        "beats_floor_on_val": beats_floor_on_val,
        "elapsed_s": float(total_train_s),
        "validation_results": {
            "eval_population_users": int(len(val_subset.user_indices)),
            "oracle": val_oracle,
            "tower": best_val_metrics,
            "no_information": val_no_info,
            "gap_closed_pct": val_gap_closed,
        },
        "epoch_history": epoch_history,
    }
    return reloaded, summary


def run_smoke_test(args: argparse.Namespace, device: torch.device) -> None:
    """Fast deterministic self-checks for v2 loss, selection key, genome features, and arms."""
    t0 = time.perf_counter()
    print("[Smoke Test] Starting cold-start tower v2 verification...", flush=True)

    # 1. Exact analytical checks for cosine_log_norm_loss.
    v = torch.tensor([[3.0, 4.0], [0.0, 2.0]], dtype=torch.float64)
    l_same, c_same, n_same = cosine_log_norm_loss(v, v)
    assert abs(float(l_same)) < 1e-12 and abs(float(c_same)) < 1e-12 and abs(float(n_same)) < 1e-12

    l_scaled, c_scaled, n_scaled = cosine_log_norm_loss(v * math.e, v)
    assert abs(float(c_scaled)) < 1e-12 and abs(float(n_scaled) - 1.0) < 1e-12
    assert abs(float(l_scaled) - 1.0) < 1e-12

    v_orth = torch.tensor([[-4.0, 3.0], [2.0, 0.0]], dtype=torch.float64)
    l_orth, c_orth, n_orth = cosine_log_norm_loss(v_orth, v)
    assert abs(float(c_orth) - 1.0) < 1e-12 and abs(float(n_orth)) < 1e-12
    assert abs(float(l_orth) - 1.0) < 1e-12

    v_opp = -v
    l_opp, c_opp, n_opp = cosine_log_norm_loss(v_opp, v)
    assert abs(float(c_opp) - 2.0) < 1e-12 and abs(float(n_opp)) < 1e-12

    # Finite gradient even at exact zero predictions.
    z = torch.zeros((4, 8), dtype=torch.float32, requires_grad=True)
    t_rand = torch.randn((4, 8), dtype=torch.float32)
    lz, _, _ = cosine_log_norm_loss(z, t_rand)
    lz.backward()
    assert torch.isfinite(lz) and z.grad is not None and torch.isfinite(z.grad).all()
    print("[Smoke 1] cosine_log_norm_loss analytical & gradient checks passed", flush=True)

    # 2. Selection key lexicographic tie-breaking (NDCG > cosine > -norm_error).
    k_zero_low_cos = selection_key({"ndcg@10": 0.0}, {"mean_cosine": 0.30, "mean_abs_norm_error": 0.1})
    k_zero_hi_cos = selection_key({"ndcg@10": 0.0}, {"mean_cosine": 0.45, "mean_abs_norm_error": 1.0})
    k_zero_hi_cos_better_norm = selection_key(
        {"ndcg@10": 0.0}, {"mean_cosine": 0.45, "mean_abs_norm_error": 0.2}
    )
    k_pos_ndcg = selection_key({"ndcg@10": 1e-5}, {"mean_cosine": 0.10, "mean_abs_norm_error": 5.0})
    assert k_zero_low_cos < k_zero_hi_cos < k_zero_hi_cos_better_norm < k_pos_ndcg
    print("[Smoke 2] Repaired lexicographic selection_key checks passed", flush=True)

    # 3. Build base + v2 genome features on real Protocol A data (no test_token read).
    seq_data, user_ids = load_val_only_data(args.data_dir)
    items_df = load_authoritative_item_mapping(args.data_dir / "items.parquet")
    movies_csv = resolve_movies_csv_path(args.movies_csv)
    base_features, _ = build_item_content_features(items_df, args.genre_map_path, movies_csv)
    v2_features, has_genome_mask, v2_stats = build_v2_content_features(
        base_features, items_df, args.genome_tags_csv, args.genome_scores_csv
    )
    assert v2_features.shape == (seq_data.num_items + 1, V2_CONTENT_INPUT_DIM)
    assert v2_features.dtype == np.float32
    assert float(v2_features[1, CONTENT_INPUT_DIM + NUM_GENOME_TAGS]) == 1.0  # Toy Story has genome
    # Verify Toy Story (movieId=1, token_id=1) tagId=1 relevance == 0.02875.
    assert abs(float(v2_features[1, CONTENT_INPUT_DIM + 0]) - 0.02875) < 1e-6

    split, _ = split_items_cold_start(
        seq_data.train_tokens,
        seq_data.num_items,
        seed=args.seed,
        min_train_interactions=args.min_train_interactions,
        sim_cold_count=args.sim_cold_count,
    )
    assert len(split.warm_train_tokens) == 5282 and len(split.sim_cold_tokens) == 5000
    cov = compute_genome_coverage_by_partition(has_genome_mask, split)
    print(
        f"[Smoke 3] v2 features verified: shape={v2_features.shape}, "
        f"warm_train_cov={cov['warm_train']['covered']}/{cov['warm_train']['total']} "
        f"({cov['warm_train']['coverage_pct']:.2f}%), "
        f"sim_cold_cov={cov['simulated_cold']['covered']}/{cov['simulated_cold']['total']} "
        f"({cov['simulated_cold']['coverage_pct']:.2f}%), "
        f"load={v2_stats['load_elapsed_s']:.2f}s",
        flush=True,
    )

    # 4. Both arm architectures forward + 5-step loss decrease under cosine_log_norm_loss.
    for arm_label, feat_mat in ((ARM1_NAME, base_features), (ARM2_NAME, v2_features)):
        set_seed(args.seed)
        tower = ColdStartTower(input_dim=feat_mat.shape[1]).to(device)
        bx = torch.from_numpy(feat_mat[split.warm_train_tokens[:64]]).to(device)
        by = torch.randn((64, EMBED_DIM), device=device) * (5.0 / math.sqrt(EMBED_DIM))
        opt = torch.optim.Adam(tower.parameters(), lr=args.lr)
        l0 = float(cosine_log_norm_loss(tower(bx), by)[0].item())
        for _ in range(5):
            opt.zero_grad(set_to_none=True)
            loss, _, _ = cosine_log_norm_loss(tower(bx), by)
            loss.backward()
            opt.step()
        l5 = float(cosine_log_norm_loss(tower(bx), by)[0].item())
        assert l5 < l0, f"{arm_label}: expected loss decrease, got {l0} -> {l5}"

    # 5. Part 8 artifact alignment.
    artifact = load_and_validate_artifact(args.artifact_dir)
    assert np.array_equal(artifact.user_ids, user_ids)
    assert np.array_equal(artifact.item_ids, items_df["movieId"].to_numpy(dtype=np.int32))
    print(f"[Smoke 4] Both arm gradient updates & artifact alignment passed ({time.perf_counter() - t0:.2f}s)", flush=True)


def main(argv: list[str] | None = None) -> None:
    overall_t0 = time.perf_counter()
    args = parse_args(argv)
    _validate_args(args)
    device = select_device(args.device)

    if args.smoke_test:
        run_smoke_test(args, device)
        return

    print(
        f"=== Part 12.1: Cold-Start Tower v2 (Loss Fix & Genome Features) ===\n"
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

    # Task 1a: Mandatory fail-fast sanity gate over all 162,541 users (unchanged harness).
    gate_summary = run_task1_sanity_gate(
        artifact.user_embeddings,
        learned_item_matrix,
        seq_data,
        score_batch_users=args.score_batch_users,
        device=device,
    )

    # Task 1b: Build Part 12 base features (22-dim) and v2 genome features (1,151-dim),
    # plus identical seed-42 item split.
    base_features, base_feat_stats = build_item_content_features(
        items_df, args.genre_map_path, movies_csv_path
    )
    v2_features, has_genome_mask, v2_feat_stats = build_v2_content_features(
        base_features, items_df, args.genome_tags_csv, args.genome_scores_csv
    )
    item_split, train_counts = split_items_cold_start(
        seq_data.train_tokens,
        seq_data.num_items,
        seed=args.seed,
        min_train_interactions=args.min_train_interactions,
        sim_cold_count=args.sim_cold_count,
    )
    genome_coverage = compute_genome_coverage_by_partition(has_genome_mask, item_split)

    print(
        f"[Item Split (seed={args.seed})] total={item_split.num_items:,}, "
        f"eligible(>={item_split.min_train_interactions})={len(item_split.eligible_tokens):,}, "
        f"warm_train={len(item_split.warm_train_tokens):,}, "
        f"sim_cold={len(item_split.sim_cold_tokens):,}, "
        f"other(<{item_split.min_train_interactions})={len(item_split.other_tokens):,}",
        flush=True,
    )
    print(
        f"[Genome Coverage (dim={V2_CONTENT_INPUT_DIM}, load={v2_feat_stats['load_elapsed_s']:.2f}s)]\n"
        f"  warm_train:     {genome_coverage['warm_train']['covered']:,} / "
        f"{genome_coverage['warm_train']['total']:,} "
        f"({genome_coverage['warm_train']['coverage_pct']:.2f}%)\n"
        f"  simulated_cold: {genome_coverage['simulated_cold']['covered']:,} / "
        f"{genome_coverage['simulated_cold']['total']:,} "
        f"({genome_coverage['simulated_cold']['coverage_pct']:.2f}%)\n"
        f"  other (<100):   {genome_coverage['other']['covered']:,} / "
        f"{genome_coverage['other']['total']:,} "
        f"({genome_coverage['other']['coverage_pct']:.2f}%)\n"
        f"  total_catalog:  {genome_coverage['total_catalog']['covered']:,} / "
        f"{genome_coverage['total_catalog']['total']:,} "
        f"({genome_coverage['total_catalog']['coverage_pct']:.2f}%)",
        flush=True,
    )

    # Build validation evaluation subset (identical to Part 12: users targeting a sim-cold item).
    val_subset = build_eval_subset(
        seq_data,
        seq_data.val_tokens,
        item_split.sim_cold_mask,
        include_val_in_history=False,
    )
    val_user_emb_subset = torch.from_numpy(
        artifact.user_embeddings[val_subset.user_indices]
    ).to(device=device, dtype=torch.float32)

    # Precompute static validation Row (a) Oracle and Row (c) No information once.
    cold_idx_dev = torch.from_numpy(item_split.sim_cold_tokens.astype(np.int64)).to(device)
    y_cold = learned_item_matrix[cold_idx_dev].detach()
    mean_learned_emb = learned_item_matrix[1:].mean(dim=0)
    mean_cold_rep = mean_learned_emb.unsqueeze(0).expand(len(item_split.sim_cold_tokens), -1)

    val_oracle = evaluate_with_item_matrix(
        val_user_emb_subset,
        learned_item_matrix,
        val_subset.targets,
        val_subset.history_offsets,
        val_subset.history_tokens,
        extra_history_tokens=val_subset.extra_history_tokens,
        batch_size=args.score_batch_users,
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
        batch_size=args.score_batch_users,
        k=DEFAULT_EVAL_K,
    )
    no_info_diag = compute_v2_embedding_diagnostics(mean_cold_rep, y_cold)

    print(
        f"[Validation Baselines] Eval population: {len(val_subset.user_indices):,} / "
        f"{seq_data.num_users:,} users ({100.0 * len(val_subset.user_indices) / seq_data.num_users:.2f}%)\n"
        f"  Val Row (a) Oracle:         HR@10={val_oracle['hr@10']:.6f}, "
        f"NDCG@10={val_oracle['ndcg@10']:.6f}, MRR@10={val_oracle['mrr@10']:.6f}\n"
        f"  Val Row (c) No information: HR@10={val_no_info['hr@10']:.6f}, "
        f"NDCG@10={val_no_info['ndcg@10']:.6f}, MRR@10={val_no_info['mrr@10']:.6f} "
        f"(cold cos={no_info_diag['mean_cosine']:.4f}, norm={no_info_diag['pred_mean_l2_norm']:.4f}"
        f"/{no_info_diag['target_mean_l2_norm']:.4f})",
        flush=True,
    )

    # Task 2: Train both arms, one variable apart.
    arm1_tower, arm1_summary = train_arm_v2(
        ARM1_NAME,
        base_features,
        learned_item_matrix,
        item_split,
        val_subset,
        val_user_emb_subset,
        val_oracle,
        val_no_info,
        no_info_diag,
        has_genome_mask,
        output_dir=args.output_dir,
        seed=args.seed,
        lr=args.lr,
        batch_size=args.batch_size,
        max_epochs=args.max_epochs,
        patience=args.patience,
        score_batch_users=args.score_batch_users,
        device=device,
    )
    arm1_summary["validation_results"]["total_users"] = int(seq_data.num_users)

    arm2_tower, arm2_summary = train_arm_v2(
        ARM2_NAME,
        v2_features,
        learned_item_matrix,
        item_split,
        val_subset,
        val_user_emb_subset,
        val_oracle,
        val_no_info,
        no_info_diag,
        has_genome_mask,
        output_dir=args.output_dir,
        seed=args.seed,
        lr=args.lr,
        batch_size=args.batch_size,
        max_epochs=args.max_epochs,
        patience=args.patience,
        score_batch_users=args.score_batch_users,
        device=device,
    )
    arm2_summary["validation_results"]["total_users"] = int(seq_data.num_users)

    del val_user_emb_subset
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Task 3a: Select winning arm strictly on validation using the repaired lexicographic rule.
    arm1_key = selection_key(
        arm1_summary["validation_results"]["tower"],
        arm1_summary["best_heldout_warm_diagnostics"],
    )
    arm2_key = selection_key(
        arm2_summary["validation_results"]["tower"],
        arm2_summary["best_heldout_warm_diagnostics"],
    )
    if arm2_key > arm1_key:
        selected_arm_name = ARM2_NAME
        selected_tower = arm2_tower
        selected_features = v2_features
        selected_arm_summary = arm2_summary
        del arm1_tower
    else:
        selected_arm_name = ARM1_NAME
        selected_tower = arm1_tower
        selected_features = base_features
        selected_arm_summary = arm1_summary
        del arm2_tower

    if arm1_key[0] != arm2_key[0]:
        selection_reason = "primary_val_ndcg@10"
    elif arm1_key[1] != arm2_key[1]:
        selection_reason = "tie_break_heldout_mean_cosine"
    else:
        selection_reason = "tie_break_heldout_mean_abs_norm_error"

    print(
        f"\n[Task 3 Arm Selection (Validation Only)]\n"
        f"  {ARM1_NAME}: val_NDCG@10={arm1_key[0]:.6f}, cold_cos={arm1_key[1]:.6f}, "
        f"cold_abs_norm_err={-arm1_key[2]:.6f}\n"
        f"  {ARM2_NAME}: val_NDCG@10={arm2_key[0]:.6f}, cold_cos={arm2_key[1]:.6f}, "
        f"cold_abs_norm_err={-arm2_key[2]:.6f}\n"
        f"  Selected arm: {selected_arm_name} (reason={selection_reason})",
        flush=True,
    )

    # Task 3b: Single test evaluation on the selected arm ONLY (reads test_token once).
    test_summary = run_task3_test_evaluation(
        selected_tower,
        selected_features,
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
    test_gap_closed = compute_gap_closed_pct(
        test_summary["oracle"],
        test_summary["tower"],
        test_summary["no_information"],
    )
    test_summary["selected_arm"] = selected_arm_name
    test_summary["selected_best_epoch"] = selected_arm_summary["best_epoch"]
    test_summary["gap_closed_pct"] = test_gap_closed

    print(
        f"[Task 3 Test Gap Closed ({selected_arm_name})] "
        f"HR@10={test_gap_closed['hr@10']:.2f}%, "
        f"NDCG@10={test_gap_closed['ndcg@10']:.2f}%, "
        f"MRR@10={test_gap_closed['mrr@10']:.2f}%",
        flush=True,
    )

    total_runtime_s = time.perf_counter() - overall_t0
    git_commit, git_dirty = get_git_provenance(_repo_root)
    payload: dict[str, Any] = {
        "created_at": datetime.datetime.now().astimezone().isoformat(),
        "script": "src/cold_start_tower_v2.py",
        "git_commit": git_commit,
        "git_tracked_dirty": git_dirty,
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "torch_version": torch.__version__,
        "artifact_version": EXPECTED_ARTIFACT_VERSION,
        "seed": args.seed,
        "task1_sanity_gate": gate_summary,
        "base_content_features": base_feat_stats,
        "v2_content_features": v2_feat_stats,
        "genome_coverage": genome_coverage,
        "item_split": {
            "seed": item_split.seed,
            "min_train_interactions": item_split.min_train_interactions,
            "total_items": item_split.num_items,
            "eligible_items": int(len(item_split.eligible_tokens)),
            "warm_train_items": int(len(item_split.warm_train_tokens)),
            "simulated_cold_items": int(len(item_split.sim_cold_tokens)),
            "other_items": int(len(item_split.other_tokens)),
        },
        "task2_arms": {
            ARM1_NAME: arm1_summary,
            ARM2_NAME: arm2_summary,
        },
        "arm_selection": {
            "selected_arm": selected_arm_name,
            "reason": selection_reason,
            "arm1_key": list(arm1_key),
            "arm2_key": list(arm2_key),
        },
        "task3_test": test_summary,
        "total_runtime_s": float(total_runtime_s),
    }
    summary_path = args.output_dir / f"summary_seed{args.seed}.json"
    _atomic_save_json(summary_path, payload)
    print(
        f"=== Part 12.1 Complete in {total_runtime_s:.2f}s ===\n"
        f"  Arm 1 checkpoint: {arm1_summary['checkpoint_path']}\n"
        f"  Arm 2 checkpoint: {arm2_summary['checkpoint_path']}\n"
        f"  Selected arm:     {selected_arm_name}\n"
        f"  Saved summary:    {summary_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
