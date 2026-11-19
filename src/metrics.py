"""Frozen full-catalog top-K ranking evaluation module for reco-foundation."""

from __future__ import annotations

import sys
from collections.abc import Callable
from pathlib import Path

_script_dir = Path(__file__).resolve().parent
_repo_root = _script_dir.parent
sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != _script_dir]
if str(_repo_root) not in sys.path:
    sys.path.insert(0, str(_repo_root))

import numpy as np  # noqa: E402
import torch  # noqa: E402


def _batch_metric_sums(
    scores: torch.Tensor,
    targets: torch.Tensor,
    k: int = 10,
) -> tuple[float, float, float]:
    """Return summed (HR@k, NDCG@k, MRR@k) over a batch of already-masked score rows."""
    if scores.ndim != 2:
        raise ValueError(f"Expected 2D scores tensor, got shape {tuple(scores.shape)}")
    if targets.ndim != 1 or targets.shape[0] != scores.shape[0]:
        raise ValueError(
            f"Expected 1D targets matching batch size {scores.shape[0]}, "
            f"got shape {tuple(targets.shape)}"
        )
    if k < 1 or k > scores.shape[1]:
        raise ValueError(f"k must be in [1, {scores.shape[1]}], got {k}")

    device = scores.device
    targets = targets.to(device=device, dtype=torch.long)

    top_indices = torch.topk(scores, k=k, dim=1, largest=True, sorted=True).indices
    hits = top_indices == targets.unsqueeze(1)

    hr_sum = hits.any(dim=1).to(torch.float64).sum().item()

    ranks = torch.arange(1, k + 1, device=device, dtype=torch.float64)
    discounts = 1.0 / torch.log2(ranks + 1.0)
    reciprocals = 1.0 / ranks

    hits_f64 = hits.to(torch.float64)
    ndcg_sum = (hits_f64 * discounts).sum().item()
    mrr_sum = (hits_f64 * reciprocals).sum().item()
    return hr_sum, ndcg_sum, mrr_sum


def compute_batch_metrics(
    scores: torch.Tensor,
    targets: torch.Tensor,
    k: int = 10,
) -> dict[str, float]:
    """Compute mean HR@k, NDCG@k, and MRR@k for a batch of masked score rows."""
    batch_size = scores.shape[0]
    if batch_size == 0:
        raise ValueError("Cannot compute metrics on an empty batch")
    hr_sum, ndcg_sum, mrr_sum = _batch_metric_sums(scores, targets, k=k)
    return {
        f"hr@{k}": hr_sum / batch_size,
        f"ndcg@{k}": ndcg_sum / batch_size,
        f"mrr@{k}": mrr_sum / batch_size,
    }


@torch.no_grad()
def evaluate_ranking(
    score_fn: Callable[[int, int], torch.Tensor],
    targets: np.ndarray,
    history_offsets: np.ndarray,
    history_tokens: np.ndarray,
    *,
    extra_history_tokens: np.ndarray | None = None,
    batch_size: int = 512,
    k: int = 10,
) -> dict[str, float]:
    """Evaluate full-catalog ranking across all users in batches with history masking.

    Args:
        score_fn: Callable taking (start_idx, end_idx) and returning a float tensor of
            shape (end_idx - start_idx, num_items + 1), where column 0 is padding and
            columns 1..num_items correspond to item tokens 1..N.
        targets: 1D numpy array of true target token IDs (shape: [num_users]).
        history_offsets: CSR offsets array of shape [num_users + 1] into history_tokens.
        history_tokens: Flat 1D numpy array of historical token IDs to mask per user.
        extra_history_tokens: Optional 1D numpy array of shape [num_users] with one
            additional historical token per user to mask (for example, validation_token
            during test evaluation).
        batch_size: Number of users to score per batch.
        k: Cutoff rank (default 10).

    Returns:
        Dict with keys f"hr@{k}", f"ndcg@{k}", and f"mrr@{k}".
    """
    num_users = len(targets)
    if num_users == 0:
        raise ValueError("Cannot evaluate on zero users")
    if len(history_offsets) != num_users + 1:
        raise ValueError(
            f"history_offsets length ({len(history_offsets)}) must equal "
            f"num_users + 1 ({num_users + 1})"
        )
    if extra_history_tokens is not None and len(extra_history_tokens) != num_users:
        raise ValueError(
            f"extra_history_tokens length ({len(extra_history_tokens)}) must equal "
            f"num_users ({num_users})"
        )

    total_hr = 0.0
    total_ndcg = 0.0
    total_mrr = 0.0
    neg_inf = float("-inf")

    for start in range(0, num_users, batch_size):
        end = min(start + batch_size, num_users)
        bsz = end - start

        scores = score_fn(start, end)
        if scores.ndim != 2 or scores.shape[0] != bsz:
            raise ValueError(
                f"score_fn({start}, {end}) returned shape {tuple(scores.shape)}, "
                f"expected ({bsz}, num_items + 1)"
            )
        device = scores.device
        # Work on a cloned/mutable float buffer if needed; score_fn returns fresh tensors.
        scores = scores.clone()

        # Token 0 is reserved for padding and is never a real item.
        scores[:, 0] = neg_inf

        # Mask all tokens from the user's base history.
        seg_start = int(history_offsets[start])
        seg_end = int(history_offsets[end])
        if seg_end > seg_start:
            lengths = history_offsets[start + 1 : end + 1] - history_offsets[start:end]
            row_ids = np.repeat(np.arange(bsz, dtype=np.int64), lengths)
            tok_ids = history_tokens[seg_start:seg_end].astype(np.int64, copy=False)
            scores[
                torch.from_numpy(row_ids).to(device=device, non_blocking=True),
                torch.from_numpy(tok_ids).to(device=device, non_blocking=True),
            ] = neg_inf

        # Mask optional extra history token (e.g., validation token at test time).
        if extra_history_tokens is not None:
            extra_toks = torch.from_numpy(
                extra_history_tokens[start:end].astype(np.int64, copy=False)
            ).to(device=device, non_blocking=True)
            row_arange = torch.arange(bsz, device=device, dtype=torch.long)
            scores[row_arange, extra_toks] = neg_inf

        batch_targets = torch.from_numpy(
            targets[start:end].astype(np.int64, copy=False)
        ).to(device=device, non_blocking=True)

        # Verify targets were not masked out and have finite scores.
        target_scores = scores[
            torch.arange(bsz, device=device, dtype=torch.long), batch_targets
        ]
        if not torch.isfinite(target_scores).all():
            raise ValueError(
                f"Non-finite score for target token in batch [{start}:{end}]. "
                "Target may have leaked into masked history or model produced NaN/Inf."
            )

        hr_sum, ndcg_sum, mrr_sum = _batch_metric_sums(scores, batch_targets, k=k)
        total_hr += hr_sum
        total_ndcg += ndcg_sum
        total_mrr += mrr_sum

    return {
        f"hr@{k}": total_hr / num_users,
        f"ndcg@{k}": total_ndcg / num_users,
        f"mrr@{k}": total_mrr / num_users,
    }
