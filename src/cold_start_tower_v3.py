"""Part 12.2: Cold-Start Tower — Selection Repair and Full Training (Protocol A).

Builds directly on Part 12 (src/cold_start_tower.py, frozen) and Part 12.1
(src/cold_start_tower_v2.py, frozen) while changing ONLY the checkpoint selection rule,
early-stopping rule, and maximum training length. Features, two-arm ablation, loss
function, MLP architecture, optimizer, seed, item split, evaluation populations,
full-catalog history-masked harness (src/metrics.py), frozen Transformer v1 checkpoint,
and frozen Part 8 embeddings remain identical to Part 12.1.

  - Task 1: Re-run the unchanged Part 12 mandatory fail-fast sanity gate (all 162,541
    users, full catalog; HR@10 0.348687, NDCG@10 0.211680, MRR@10 0.169642 within 1e-6).
  - Task 2: Train both identical Part 12.1 arms under the repaired rules:
      * Arm 1 (arm1_loss_only): 22-dim Part 12 base features.
      * Arm 2 (arm2_loss_plus_genome): 1,151-dim v2 features (base + 1,128 Tag Genome + flag).
      * Loss: L = (1 - cosine_similarity(pred, target)) + (log ||pred|| - log ||target||)^2.
      * Optimizer: Adam lr 1e-3 (constant, no schedule), batch 512, seed 42.
      * Repaired stopping: max 200 epochs, early-stopping patience 20 driven by held-out
        warm v2 loss (continuous loss on the 5,000 simulated-cold items), NOT by NDCG.
      * Repaired selection: checkpoint is ELIGIBLE only if epoch >= 5 AND held-out mean
        absolute norm error <= 0.75. Among eligible checkpoints, select by validation
        Row (b) NDCG@10; break ties (including all-zero) by held-out mean cosine, then
        by smaller held-out mean absolute norm error.
    Save each arm's selected checkpoint under artifacts/cold_start_v3/.
  - Task 3: Validation first, test once. Evaluate both arms' selected checkpoints on
    validation, select the winning arm by validation Tower NDCG@10 (tie-break: held-out
    mean cosine; if still tied, prefer Arm 2), and evaluate the winning arm ONCE on test.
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
import torch  # noqa: E402

from src.cold_start_tower import (  # noqa: E402
    CONTENT_INPUT_DIM,
    DEFAULT_BATCH_SIZE,
    DEFAULT_ENCODE_BATCH_USERS,
    DEFAULT_EVAL_K,
    DEFAULT_LR,
    DEFAULT_MIN_TRAIN_INTERACTIONS,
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
from src.cold_start_tower_v2 import (  # noqa: E402
    ARM1_NAME,
    ARM2_NAME,
    DEFAULT_GENOME_SCORES_CSV,
    DEFAULT_GENOME_TAGS_CSV,
    NUM_GENOME_TAGS,
    V2_CONTENT_INPUT_DIM,
    build_v2_content_features,
    compute_gap_closed_pct,
    compute_genome_coverage_by_partition,
    compute_v2_embedding_diagnostics,
    cosine_log_norm_loss,
    selection_key,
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

DEFAULT_V3_OUTPUT_DIR = _repo_root / "artifacts" / "cold_start_v3"
DEFAULT_V3_MAX_EPOCHS = 200
DEFAULT_V3_PATIENCE = 20
DEFAULT_MIN_ELIGIBLE_EPOCH = 5
DEFAULT_MAX_ELIGIBLE_NORM_ERROR = 0.75

# Part 12.1 100-epoch validation-only diagnostic references (used for trajectory verification only).
PART12_1_DIAG_VAL_NDCG: dict[str, float] = {
    ARM1_NAME: 0.007246,
    ARM2_NAME: 0.064197,
}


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
        default=DEFAULT_V3_OUTPUT_DIR,
        help="Output directory for v3 cold-start checkpoints and JSON summary.",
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
    parser.add_argument("--max-epochs", type=int, default=DEFAULT_V3_MAX_EPOCHS)
    parser.add_argument("--patience", type=int, default=DEFAULT_V3_PATIENCE)
    parser.add_argument("--min-eligible-epoch", type=int, default=DEFAULT_MIN_ELIGIBLE_EPOCH)
    parser.add_argument(
        "--max-eligible-norm-error",
        type=float,
        default=DEFAULT_MAX_ELIGIBLE_NORM_ERROR,
    )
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
    if args.min_eligible_epoch < 1 or args.min_eligible_epoch > args.max_epochs:
        raise ValueError(
            f"--min-eligible-epoch must be in [1, {args.max_epochs}], got {args.min_eligible_epoch}"
        )
    if not (math.isfinite(args.max_eligible_norm_error) and args.max_eligible_norm_error > 0.0):
        raise ValueError(
            f"--max-eligible-norm-error must be finite and positive, got {args.max_eligible_norm_error}"
        )
    if args.score_batch_users < 1 or args.encode_batch_users < 1:
        raise ValueError("Batch user sizes must be >= 1")

    args.data_dir = args.data_dir.expanduser().resolve()
    args.artifact_dir = args.artifact_dir.expanduser().resolve()
    args.checkpoint_path = args.checkpoint_path.expanduser().resolve()
    args.genre_map_path = args.genre_map_path.expanduser().resolve()
    args.genome_tags_csv = args.genome_tags_csv.expanduser().resolve()
    args.genome_scores_csv = args.genome_scores_csv.expanduser().resolve()
    args.output_dir = args.output_dir.expanduser().resolve()


def is_checkpoint_eligible(
    epoch: int,
    heldout_diag: dict[str, float],
    *,
    min_eligible_epoch: int = DEFAULT_MIN_ELIGIBLE_EPOCH,
    max_eligible_norm_error: float = DEFAULT_MAX_ELIGIBLE_NORM_ERROR,
) -> bool:
    """Return True iff epoch >= min_eligible_epoch and held-out mean abs norm error <= threshold."""
    norm_err = float(heldout_diag["mean_abs_norm_error"])
    return (
        epoch >= min_eligible_epoch
        and math.isfinite(norm_err)
        and norm_err <= max_eligible_norm_error
    )


def select_winning_arm(
    arm1_val_metrics: dict[str, float],
    arm1_heldout_diag: dict[str, float],
    arm2_val_metrics: dict[str, float],
    arm2_heldout_diag: dict[str, float],
) -> tuple[str, str]:
    """Select winning arm strictly on validation Tower NDCG@10.

    Tie-break 1: held-out warm mean cosine similarity.
    Tie-break 2 (guardrail): if tied on both validation NDCG and held-out cosine, prefer Arm 2.
    """
    ndcg1 = float(arm1_val_metrics["ndcg@10"])
    ndcg2 = float(arm2_val_metrics["ndcg@10"])
    cos1 = float(arm1_heldout_diag["mean_cosine"])
    cos2 = float(arm2_heldout_diag["mean_cosine"])

    if ndcg2 > ndcg1:
        return ARM2_NAME, "primary_val_ndcg@10"
    if ndcg1 > ndcg2:
        return ARM1_NAME, "primary_val_ndcg@10"
    if cos2 > cos1:
        return ARM2_NAME, "tie_break_heldout_mean_cosine"
    if cos1 > cos2:
        return ARM1_NAME, "tie_break_heldout_mean_cosine"
    return ARM2_NAME, "tie_break_prefer_arm2_more_features"


def train_arm_v3(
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
    min_eligible_epoch: int,
    max_eligible_norm_error: float,
    score_batch_users: int,
    device: torch.device,
) -> tuple[ColdStartTower, dict[str, Any]]:
    """Train one cold-start arm under Part 12.2 repaired stopping and eligibility selection."""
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
        f"train_items={num_train_items:,}, sim_cold={len(item_split.sim_cold_tokens):,}, "
        f"max_epochs={max_epochs}, loss_patience={patience}, "
        f"eligible=(epoch>={min_eligible_epoch} & norm_err<={max_eligible_norm_error:.2f})",
        flush=True,
    )

    # Stopping state: strictly driven by continuous held-out warm v2 loss (NOT NDCG).
    best_heldout_loss = float("inf")
    best_heldout_loss_epoch = 0
    epochs_without_loss_improvement = 0
    stopped_early = False

    # Selection state: strictly over ELIGIBLE checkpoints by (val NDCG@10, cosine, -norm_err).
    first_eligible_epoch: int | None = None
    best_key: tuple[float, float, float] = (-1.0, float("-inf"), float("-inf"))
    selected_epoch = 0
    best_val_metrics: dict[str, float] | None = None
    best_heldout_diag: dict[str, float] | None = None
    best_train_diag: dict[str, float] | None = None

    epoch_history: list[dict[str, Any]] = []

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

        # 1. Early-stopping update driven by continuous held-out warm v2 loss.
        cur_heldout_loss = float(heldout_diag["total_loss"])
        if not math.isfinite(cur_heldout_loss):
            raise RuntimeError(f"Non-finite held-out loss in {arm_name} at epoch {epoch}")
        loss_improved = cur_heldout_loss < best_heldout_loss
        if loss_improved:
            best_heldout_loss = cur_heldout_loss
            best_heldout_loss_epoch = epoch
            epochs_without_loss_improvement = 0
        else:
            epochs_without_loss_improvement += 1

        # 2. Eligibility-gated checkpoint selection update.
        eligible = is_checkpoint_eligible(
            epoch,
            heldout_diag,
            min_eligible_epoch=min_eligible_epoch,
            max_eligible_norm_error=max_eligible_norm_error,
        )
        if eligible and first_eligible_epoch is None:
            first_eligible_epoch = epoch

        cur_key = selection_key(val_tower, heldout_diag)
        selection_improved = eligible and (cur_key > best_key)
        if selection_improved:
            best_key = cur_key
            selected_epoch = epoch
            best_val_metrics = dict(val_tower)
            best_heldout_diag = dict(heldout_diag)
            best_train_diag = dict(train_diag)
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
                    "selected_epoch": selected_epoch,
                    "first_eligible_epoch": first_eligible_epoch,
                    "min_eligible_epoch": min_eligible_epoch,
                    "max_eligible_norm_error": max_eligible_norm_error,
                    "selection_key": list(best_key),
                    "val_metrics": best_val_metrics,
                    "heldout_warm_diagnostics": best_heldout_diag,
                    "train_warm_diagnostics": best_train_diag,
                    "artifact_version": EXPECTED_ARTIFACT_VERSION,
                    "min_train_interactions": item_split.min_train_interactions,
                    "sim_cold_count": len(item_split.sim_cold_tokens),
                },
            )

        record = {
            "epoch": epoch,
            "train_step_loss": float(train_step_loss),
            "train_step_cos_loss": float(train_step_cos_loss),
            "train_step_log_norm_loss": float(train_step_norm_loss),
            "train_eval_loss": train_diag["total_loss"],
            "train_eval_cosine": train_diag["mean_cosine"],
            "train_pred_l2_norm": train_diag["pred_mean_l2_norm"],
            "heldout_warm_loss": heldout_diag["total_loss"],
            "heldout_warm_cos_loss": heldout_diag["cos_loss"],
            "heldout_warm_log_norm_loss": heldout_diag["log_norm_loss"],
            "heldout_warm_mse": heldout_diag["mse"],
            "heldout_warm_cosine": heldout_diag["mean_cosine"],
            "heldout_pred_l2_norm": heldout_diag["pred_mean_l2_norm"],
            "heldout_mean_abs_norm_error": heldout_diag["mean_abs_norm_error"],
            "val_hr@10": val_tower["hr@10"],
            "val_ndcg@10": val_tower["ndcg@10"],
            "val_mrr@10": val_tower["mrr@10"],
            "eligible": eligible,
            "loss_improved": loss_improved,
            "selection_improved": selection_improved,
            "epochs_without_loss_improvement": epochs_without_loss_improvement,
            "elapsed_s": float(ep_elapsed),
        }
        epoch_history.append(record)

        tags = []
        if not eligible:
            tags.append("INELIG")
        if selection_improved:
            tags.append("*SEL*")
        if loss_improved:
            tags.append("*LOSS*")
        marker = (" " + " ".join(tags)) if tags else ""

        if (
            epoch <= 5
            or epoch == first_eligible_epoch
            or epoch % 10 == 0
            or epoch == max_epochs
            or epochs_without_loss_improvement >= patience
        ):
            print(
                f"  [{arm_name} Ep {epoch:3d}/{max_epochs}] "
                f"cold_loss={heldout_diag['total_loss']:.5f} "
                f"cold_cos={heldout_diag['mean_cosine']:.4f} "
                f"norm={heldout_diag['pred_mean_l2_norm']:.3f}/{heldout_diag['target_mean_l2_norm']:.3f} "
                f"(err={heldout_diag['mean_abs_norm_error']:.3f}) "
                f"val_HR@10={val_tower['hr@10']:.6f} val_NDCG@10={val_tower['ndcg@10']:.6f} "
                f"pat={epochs_without_loss_improvement:2d}/{patience} ({ep_elapsed:.2f}s){marker}",
                flush=True,
            )

        if epochs_without_loss_improvement >= patience:
            stopped_early = True
            print(
                f"  [{arm_name}] Early stopping on held-out loss at epoch {epoch} "
                f"(patience={patience}; best_loss={best_heldout_loss:.6f} at ep {best_heldout_loss_epoch}; "
                f"selected_ep={selected_epoch}, selected_val_NDCG@10={best_key[0]:.6f})",
                flush=True,
            )
            break

    if (
        selected_epoch == 0
        or first_eligible_epoch is None
        or best_val_metrics is None
        or best_heldout_diag is None
        or best_train_diag is None
    ):
        raise RuntimeError(
            f"[{arm_name}] No eligible checkpoint found across {len(epoch_history)} epochs "
            f"(min_eligible_epoch={min_eligible_epoch}, max_eligible_norm_error={max_eligible_norm_error})"
        )

    # Reload selected checkpoint into a fresh model and verify exact validation parity.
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

    # Trajectory verification against Part 12.1's 100-epoch validation-only diagnostic.
    diag_ref_ndcg = PART12_1_DIAG_VAL_NDCG.get(arm_name)
    eligible_le_100 = [r for r in epoch_history if r["eligible"] and r["epoch"] <= 100]
    best_le_100 = (
        max(
            eligible_le_100,
            key=lambda r: (
                r["val_ndcg@10"],
                r["heldout_warm_cosine"],
                -r["heldout_mean_abs_norm_error"],
            ),
        )
        if eligible_le_100
        else None
    )
    ep100_rec = next((r for r in epoch_history if r["epoch"] == 100), None)
    trajectory_check: dict[str, Any] = {
        "part12_1_diag_100ep_val_ndcg@10": diag_ref_ndcg,
        "selected_val_ndcg@10": float(best_val_metrics["ndcg@10"]),
        "selected_minus_part12_1_diag": (
            float(best_val_metrics["ndcg@10"] - diag_ref_ndcg)
            if diag_ref_ndcg is not None
            else None
        ),
        "best_eligible_le_100_epoch": int(best_le_100["epoch"]) if best_le_100 else None,
        "best_eligible_le_100_val_ndcg@10": (
            float(best_le_100["val_ndcg@10"]) if best_le_100 else None
        ),
        "epoch_100_val_ndcg@10": float(ep100_rec["val_ndcg@10"]) if ep100_rec else None,
    }

    print(
        f"[Task 2 | {arm_name} Complete] epochs_run={len(epoch_history)} "
        f"(stopped_early={stopped_early}, best_loss={best_heldout_loss:.6f}@ep{best_heldout_loss_epoch}), "
        f"first_eligible_ep={first_eligible_epoch}, selected_ep={selected_epoch}, "
        f"reload_max_diff={reload_max_diff:.2e}, beats_floor={beats_floor_on_val}, "
        f"val_NDCG@10={best_val_metrics['ndcg@10']:.6f} (gap_closed={val_gap_closed['ndcg@10']:.2f}%), "
        f"cold_loss={best_heldout_diag['total_loss']:.6f}, cold_cos={best_heldout_diag['mean_cosine']:.6f}, "
        f"norm_err={best_heldout_diag['mean_abs_norm_error']:.6f}, "
        f"pred_norm={best_heldout_diag['pred_mean_l2_norm']:.4f}/{best_heldout_diag['target_mean_l2_norm']:.4f}, "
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
        "stopping_metric": "heldout_warm_v2_loss",
        "min_eligible_epoch": min_eligible_epoch,
        "max_eligible_norm_error": max_eligible_norm_error,
        "epochs_run": len(epoch_history),
        "stopped_early": stopped_early,
        "best_heldout_loss": float(best_heldout_loss),
        "best_heldout_loss_epoch": best_heldout_loss_epoch,
        "first_eligible_epoch": first_eligible_epoch,
        "selected_epoch": selected_epoch,
        "selection_key": {
            "val_ndcg@10": best_key[0],
            "heldout_mean_cosine": best_key[1],
            "neg_heldout_mean_abs_norm_error": best_key[2],
        },
        "best_train_warm_diagnostics": best_train_diag,
        "best_heldout_warm_diagnostics": best_heldout_diag,
        "best_heldout_warm_by_genome": heldout_by_genome,
        "no_info_heldout_warm_diagnostics": no_info_diag,
        "trajectory_comparison": trajectory_check,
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
    """Fast deterministic self-checks for v3 eligibility, stopping, arm selection, and features."""
    t0 = time.perf_counter()
    print("[Smoke Test] Starting cold-start tower v3 verification...", flush=True)

    # 1. Eligibility rule checks.
    assert not is_checkpoint_eligible(1, {"mean_abs_norm_error": 3.22})
    assert not is_checkpoint_eligible(1, {"mean_abs_norm_error": 0.50})
    assert not is_checkpoint_eligible(4, {"mean_abs_norm_error": 0.40})
    assert not is_checkpoint_eligible(5, {"mean_abs_norm_error": 0.7501})
    assert not is_checkpoint_eligible(10, {"mean_abs_norm_error": float("nan")})
    assert is_checkpoint_eligible(5, {"mean_abs_norm_error": 0.75})
    assert is_checkpoint_eligible(5, {"mean_abs_norm_error": 0.52})
    assert is_checkpoint_eligible(100, {"mean_abs_norm_error": 0.43})
    print("[Smoke 1] Checkpoint eligibility boundary checks passed", flush=True)

    # 2. Selection key & winning-arm tie-break checks (including guardrail: prefer Arm 2 on tie).
    k_zero_low = selection_key({"ndcg@10": 0.0}, {"mean_cosine": 0.30, "mean_abs_norm_error": 0.50})
    k_zero_hi = selection_key({"ndcg@10": 0.0}, {"mean_cosine": 0.45, "mean_abs_norm_error": 0.60})
    k_zero_hi_tight = selection_key(
        {"ndcg@10": 0.0}, {"mean_cosine": 0.45, "mean_abs_norm_error": 0.45}
    )
    k_pos = selection_key({"ndcg@10": 0.001}, {"mean_cosine": 0.20, "mean_abs_norm_error": 0.70})
    assert k_zero_low < k_zero_hi < k_zero_hi_tight < k_pos

    assert select_winning_arm(
        {"ndcg@10": 0.01}, {"mean_cosine": 0.50}, {"ndcg@10": 0.06}, {"mean_cosine": 0.40}
    ) == (ARM2_NAME, "primary_val_ndcg@10")
    assert select_winning_arm(
        {"ndcg@10": 0.07}, {"mean_cosine": 0.40}, {"ndcg@10": 0.06}, {"mean_cosine": 0.55}
    ) == (ARM1_NAME, "primary_val_ndcg@10")
    assert select_winning_arm(
        {"ndcg@10": 0.05}, {"mean_cosine": 0.40}, {"ndcg@10": 0.05}, {"mean_cosine": 0.55}
    ) == (ARM2_NAME, "tie_break_heldout_mean_cosine")
    assert select_winning_arm(
        {"ndcg@10": 0.05}, {"mean_cosine": 0.55}, {"ndcg@10": 0.05}, {"mean_cosine": 0.40}
    ) == (ARM1_NAME, "tie_break_heldout_mean_cosine")
    assert select_winning_arm(
        {"ndcg@10": 0.05}, {"mean_cosine": 0.55}, {"ndcg@10": 0.05}, {"mean_cosine": 0.55}
    ) == (ARM2_NAME, "tie_break_prefer_arm2_more_features")
    print("[Smoke 2] Selection key & arm-selection guardrail checks passed", flush=True)

    # 3. Synthetic Part 12.1 overshoot scenario: epoch 1 has accidental nonzero NDCG & norm err 3.22,
    #    epochs 2-11 have NDCG=0 & decreasing loss & norm err 0.55, epoch 13 has real NDCG=0.001.
    synthetic_epochs = [
        (1, 1.30, 0.04, 3.22, 0.000024),
        (2, 0.90, 0.20, 0.59, 0.0),
        (3, 0.85, 0.25, 0.58, 0.0),
        (4, 0.80, 0.27, 0.57, 0.0),
        (5, 0.76, 0.28, 0.56, 0.0),
        (6, 0.72, 0.30, 0.55, 0.0),
        (13, 0.65, 0.35, 0.52, 0.000386),
    ]
    sim_best_key: tuple[float, float, float] = (-1.0, float("-inf"), float("-inf"))
    sim_sel_ep = 0
    sim_first_elig = None
    for ep, _loss, cos, nerr, ndcg in synthetic_epochs:
        diag = {"mean_cosine": cos, "mean_abs_norm_error": nerr}
        if is_checkpoint_eligible(ep, diag):
            if sim_first_elig is None:
                sim_first_elig = ep
            k = selection_key({"ndcg@10": ndcg}, diag)
            if k > sim_best_key:
                sim_best_key = k
                sim_sel_ep = ep
    assert sim_first_elig == 5, f"Expected first eligible epoch 5, got {sim_first_elig}"
    assert sim_sel_ep == 13, f"Expected selected epoch 13 (ignoring ep 1 overshoot), got {sim_sel_ep}"
    print("[Smoke 3] Overshoot-rejection trajectory check passed", flush=True)

    # 4. Real Protocol A data alignment & both arm gradient updates (no test_token read).
    seq_data, user_ids = load_val_only_data(args.data_dir)
    items_df = load_authoritative_item_mapping(args.data_dir / "items.parquet")
    movies_csv = resolve_movies_csv_path(args.movies_csv)
    base_features, _ = build_item_content_features(items_df, args.genre_map_path, movies_csv)
    v2_features, has_genome_mask, v2_stats = build_v2_content_features(
        base_features, items_df, args.genome_tags_csv, args.genome_scores_csv
    )
    assert base_features.shape == (seq_data.num_items + 1, CONTENT_INPUT_DIM)
    assert v2_features.shape == (seq_data.num_items + 1, V2_CONTENT_INPUT_DIM)
    assert float(v2_features[1, CONTENT_INPUT_DIM + NUM_GENOME_TAGS]) == 1.0

    split, _ = split_items_cold_start(
        seq_data.train_tokens,
        seq_data.num_items,
        seed=args.seed,
        min_train_interactions=args.min_train_interactions,
        sim_cold_count=args.sim_cold_count,
    )
    assert len(split.warm_train_tokens) == 5282 and len(split.sim_cold_tokens) == 5000
    cov = compute_genome_coverage_by_partition(has_genome_mask, split)
    assert cov["warm_train"]["coverage_pct"] == 100.0
    assert cov["simulated_cold"]["coverage_pct"] == 100.0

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

    artifact = load_and_validate_artifact(args.artifact_dir)
    assert np.array_equal(artifact.user_ids, user_ids)
    assert np.array_equal(artifact.item_ids, items_df["movieId"].to_numpy(dtype=np.int32))
    print(
        f"[Smoke 4] Features, split, both arms & artifact alignment passed "
        f"(genome load={v2_stats['load_elapsed_s']:.2f}s, total={time.perf_counter() - t0:.2f}s)",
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
        f"=== Part 12.2: Cold-Start Tower v3 (Selection Repair & Full Training) ===\n"
        f"  device={device}, seed={args.seed}, lr={args.lr}, batch_size={args.batch_size}, "
        f"max_epochs={args.max_epochs}, loss_patience={args.patience}, "
        f"min_eligible_epoch={args.min_eligible_epoch}, "
        f"max_eligible_norm_error={args.max_eligible_norm_error}",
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

    # Task 1: Mandatory fail-fast sanity gate over all 162,541 users (unchanged harness).
    gate_summary = run_task1_sanity_gate(
        artifact.user_embeddings,
        learned_item_matrix,
        seq_data,
        score_batch_users=args.score_batch_users,
        device=device,
    )

    # Build identical Part 12.1 feature matrices and seed-42 item split.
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
        f"[Genome Coverage (dim={V2_CONTENT_INPUT_DIM}, load={v2_feat_stats['load_elapsed_s']:.2f}s)] "
        f"warm_train={genome_coverage['warm_train']['coverage_pct']:.2f}%, "
        f"sim_cold={genome_coverage['simulated_cold']['coverage_pct']:.2f}%, "
        f"other(<100)={genome_coverage['other']['coverage_pct']:.2f}%, "
        f"total={genome_coverage['total_catalog']['coverage_pct']:.2f}%",
        flush=True,
    )

    # Build identical validation evaluation subset (users targeting a simulated-cold item).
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
        f"NDCG@10={val_no_info['ndcg@10']:.6f}, MRR@10={val_no_info['mrr@10']:.6f}",
        flush=True,
    )

    # Task 2: Train both arms under the repaired stopping and eligibility rules.
    arm1_tower, arm1_summary = train_arm_v3(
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
        min_eligible_epoch=args.min_eligible_epoch,
        max_eligible_norm_error=args.max_eligible_norm_error,
        score_batch_users=args.score_batch_users,
        device=device,
    )
    arm1_summary["validation_results"]["total_users"] = int(seq_data.num_users)

    arm2_tower, arm2_summary = train_arm_v3(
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
        min_eligible_epoch=args.min_eligible_epoch,
        max_eligible_norm_error=args.max_eligible_norm_error,
        score_batch_users=args.score_batch_users,
        device=device,
    )
    arm2_summary["validation_results"]["total_users"] = int(seq_data.num_users)

    del val_user_emb_subset
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Task 3a: Compare against Part 12.1 100-epoch diagnostic and select winning arm on validation.
    for arm_s in (arm1_summary, arm2_summary):
        tc = arm_s["trajectory_comparison"]
        print(
            f"[Trajectory Check | {arm_s['arm_name']}] "
            f"selected_ep={arm_s['selected_epoch']} val_NDCG@10={tc['selected_val_ndcg@10']:.6f} "
            f"(Part 12.1 100-ep diag={tc['part12_1_diag_100ep_val_ndcg@10']:.6f}, "
            f"best_le_100={tc['best_eligible_le_100_val_ndcg@10']}@ep{tc['best_eligible_le_100_epoch']}, "
            f"ep100={tc['epoch_100_val_ndcg@10']})",
            flush=True,
        )

    selected_arm_name, selection_reason = select_winning_arm(
        arm1_summary["validation_results"]["tower"],
        arm1_summary["best_heldout_warm_diagnostics"],
        arm2_summary["validation_results"]["tower"],
        arm2_summary["best_heldout_warm_diagnostics"],
    )
    if selected_arm_name == ARM2_NAME:
        selected_tower = arm2_tower
        selected_features = v2_features
        selected_arm_summary = arm2_summary
        del arm1_tower
    else:
        selected_tower = arm1_tower
        selected_features = base_features
        selected_arm_summary = arm1_summary
        del arm2_tower

    arm1_val_ndcg = arm1_summary["validation_results"]["tower"]["ndcg@10"]
    arm1_cos = arm1_summary["best_heldout_warm_diagnostics"]["mean_cosine"]
    arm2_val_ndcg = arm2_summary["validation_results"]["tower"]["ndcg@10"]
    arm2_cos = arm2_summary["best_heldout_warm_diagnostics"]["mean_cosine"]

    print(
        f"\n[Task 3 Arm Selection (Validation Only)]\n"
        f"  {ARM1_NAME} (ep {arm1_summary['selected_epoch']}): "
        f"val_NDCG@10={arm1_val_ndcg:.6f}, cold_cos={arm1_cos:.6f}, "
        f"gap_closed={arm1_summary['validation_results']['gap_closed_pct']['ndcg@10']:.2f}%\n"
        f"  {ARM2_NAME} (ep {arm2_summary['selected_epoch']}): "
        f"val_NDCG@10={arm2_val_ndcg:.6f}, cold_cos={arm2_cos:.6f}, "
        f"gap_closed={arm2_summary['validation_results']['gap_closed_pct']['ndcg@10']:.2f}%\n"
        f"  Selected arm: {selected_arm_name} (reason={selection_reason})",
        flush=True,
    )

    # Task 3b: Single test evaluation on the winning arm's selected checkpoint ONLY.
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
    test_summary["selected_epoch"] = selected_arm_summary["selected_epoch"]
    test_summary["gap_closed_pct"] = test_gap_closed

    print(
        f"[Task 3 Test Gap Closed ({selected_arm_name}, ep {selected_arm_summary['selected_epoch']})] "
        f"HR@10={test_gap_closed['hr@10']:.2f}%, "
        f"NDCG@10={test_gap_closed['ndcg@10']:.2f}%, "
        f"MRR@10={test_gap_closed['mrr@10']:.2f}%",
        flush=True,
    )

    total_runtime_s = time.perf_counter() - overall_t0
    git_commit, git_dirty = get_git_provenance(_repo_root)
    payload: dict[str, Any] = {
        "created_at": datetime.datetime.now().astimezone().isoformat(),
        "script": "src/cold_start_tower_v3.py",
        "git_commit": git_commit,
        "git_tracked_dirty": git_dirty,
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "torch_version": torch.__version__,
        "artifact_version": EXPECTED_ARTIFACT_VERSION,
        "seed": args.seed,
        "repaired_rules": {
            "max_epochs": args.max_epochs,
            "patience": args.patience,
            "stopping_metric": "heldout_warm_v2_loss",
            "min_eligible_epoch": args.min_eligible_epoch,
            "max_eligible_norm_error": args.max_eligible_norm_error,
            "checkpoint_selection_order": [
                "val_ndcg@10",
                "heldout_mean_cosine",
                "-heldout_mean_abs_norm_error",
            ],
            "arm_selection_order": [
                "val_ndcg@10",
                "heldout_mean_cosine",
                "prefer_arm2_more_features",
            ],
        },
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
            "arm1_val_ndcg@10": float(arm1_val_ndcg),
            "arm1_heldout_mean_cosine": float(arm1_cos),
            "arm2_val_ndcg@10": float(arm2_val_ndcg),
            "arm2_heldout_mean_cosine": float(arm2_cos),
        },
        "task3_test": test_summary,
        "total_runtime_s": float(total_runtime_s),
    }
    summary_path = args.output_dir / f"summary_seed{args.seed}.json"
    _atomic_save_json(summary_path, payload)
    print(
        f"=== Part 12.2 Complete in {total_runtime_s:.2f}s ===\n"
        f"  Arm 1 checkpoint: {arm1_summary['checkpoint_path']} (ep {arm1_summary['selected_epoch']})\n"
        f"  Arm 2 checkpoint: {arm2_summary['checkpoint_path']} (ep {arm2_summary['selected_epoch']})\n"
        f"  Selected arm:     {selected_arm_name}\n"
        f"  Saved summary:    {summary_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
