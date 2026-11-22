"""Baseline 1: BPR Matrix Factorization trained on MovieLens 25M sequences."""

from __future__ import annotations

import argparse
import datetime
import random
import sys
import time
from pathlib import Path

_script_dir = Path(__file__).resolve().parent
_repo_root = _script_dir.parent
sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != _script_dir]
if str(_repo_root) not in sys.path:
    sys.path.insert(0, str(_repo_root))

import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from src.metrics import evaluate_ranking  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("~/data/movielens/processed").expanduser(),
        help="Directory containing items.parquet and sequences.parquet.",
    )
    parser.add_argument(
        "--save-embeddings",
        type=Path,
        default=None,
        help="Path to save best-checkpoint item embeddings (default: <data-dir>/mf_item_embeddings.npy).",
    )
    parser.add_argument("--embed-dim", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--eval-batch-size", type=int, default=512)
    parser.add_argument("--max-epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    args.data_dir = args.data_dir.expanduser()
    if args.save_embeddings is None:
        args.save_embeddings = args.data_dir / "mf_item_embeddings.npy"
    else:
        args.save_embeddings = args.save_embeddings.expanduser()
    return args


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_data(data_dir: Path):
    items_table = pq.read_table(data_dir / "items.parquet", columns=["token_id"])
    num_items = items_table.num_rows

    seq_table = pq.read_table(
        data_dir / "sequences.parquet",
        columns=["train_tokens", "validation_token", "test_token"],
    )
    num_users = seq_table.num_rows

    train_list = seq_table["train_tokens"].combine_chunks()
    train_offsets = np.array(
        train_list.offsets.to_numpy(zero_copy_only=False), dtype=np.int64, copy=True
    )
    train_tokens = np.array(
        train_list.values.to_numpy(zero_copy_only=False), dtype=np.int32, copy=True
    )
    val_tokens = np.array(
        seq_table["validation_token"].to_numpy(zero_copy_only=False),
        dtype=np.int32,
        copy=True,
    )
    test_tokens = np.array(
        seq_table["test_token"].to_numpy(zero_copy_only=False),
        dtype=np.int32,
        copy=True,
    )
    return num_users, num_items, train_offsets, train_tokens, val_tokens, test_tokens


def build_sorted_history(
    num_users: int,
    train_offsets: np.ndarray,
    train_tokens: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return pair_users (int32) and per-user sorted train_tokens (int32) for binary search."""
    lengths = np.diff(train_offsets)
    pair_users = np.repeat(np.arange(num_users, dtype=np.int32), lengths)
    order = np.lexsort((train_tokens, pair_users))
    sorted_tokens = train_tokens[order]
    return pair_users, sorted_tokens


@torch.no_grad()
def _in_sorted_history(
    users: torch.Tensor,
    candidates: torch.Tensor,
    offsets_gpu: torch.Tensor,
    sorted_tokens_gpu: torch.Tensor,
    max_search_steps: int,
) -> torch.Tensor:
    """Vectorized GPU binary search checking if candidates[i] is in user[i]'s sorted history."""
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
def sample_negatives_gpu(
    users: torch.Tensor,
    num_items: int,
    offsets_gpu: torch.Tensor,
    sorted_tokens_gpu: torch.Tensor,
    max_search_steps: int,
) -> torch.Tensor:
    """Uniformly sample 1 negative token in [1, num_items] not in each user's training history."""
    neg = torch.randint(
        1, num_items + 1, (users.numel(),), device=users.device, dtype=torch.int32
    )
    colliding = _in_sorted_history(
        users, neg, offsets_gpu, sorted_tokens_gpu, max_search_steps
    )
    while colliding.any():
        idx = torch.nonzero(colliding, as_tuple=True)[0]
        resamp = torch.randint(
            1, num_items + 1, (idx.numel(),), device=users.device, dtype=torch.int32
        )
        neg[idx] = resamp
        still_bad = _in_sorted_history(
            users[idx], resamp, offsets_gpu, sorted_tokens_gpu, max_search_steps
        )
        colliding = torch.zeros_like(colliding)
        colliding[idx] = still_bad
    return neg


class BPRMatrixFactorization(nn.Module):
    def __init__(self, num_users: int, num_items: int, embed_dim: int) -> None:
        super().__init__()
        self.user_emb = nn.Embedding(num_users, embed_dim)
        self.item_emb = nn.Embedding(num_items + 1, embed_dim, padding_idx=0)
        nn.init.normal_(self.user_emb.weight, mean=0.0, std=0.01)
        nn.init.normal_(self.item_emb.weight, mean=0.0, std=0.01)
        with torch.no_grad():
            self.item_emb.weight[0].zero_()

    def forward(
        self, users: torch.Tensor, pos_items: torch.Tensor, neg_items: torch.Tensor
    ) -> torch.Tensor:
        u = self.user_emb(users)
        pos = self.item_emb(pos_items)
        neg = self.item_emb(neg_items)
        pos_scores = (u * pos).sum(dim=-1)
        neg_scores = (u * neg).sum(dim=-1)
        return F.softplus(-(pos_scores - neg_scores)).mean()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    t_start = time.perf_counter()
    num_users, num_items, train_offsets, train_tokens, val_tokens, test_tokens = (
        load_data(args.data_dir)
    )
    pair_users_np, sorted_tokens_np = build_sorted_history(
        num_users, train_offsets, train_tokens
    )
    num_pairs = len(train_tokens)
    max_hist_len = int(np.diff(train_offsets).max())
    max_search_steps = max_hist_len.bit_length()

    print(
        f"Loaded {num_users:,} users, {num_items:,} items, {num_pairs:,} train pairs "
        f"(max_hist_len={max_hist_len}, search_steps={max_search_steps}, device={device})",
        flush=True,
    )

    pair_users_gpu = torch.from_numpy(pair_users_np).to(device)
    pair_items_gpu = torch.from_numpy(train_tokens).to(device)
    offsets_gpu = torch.from_numpy(train_offsets).to(device)
    sorted_tokens_gpu = torch.from_numpy(sorted_tokens_np).to(device)

    model = BPRMatrixFactorization(num_users, num_items, args.embed_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    @torch.no_grad()
    def score_fn(start: int, end: int) -> torch.Tensor:
        u_emb = model.user_emb.weight[start:end]
        return u_emb @ model.item_emb.weight.T

    best_val_metrics: dict[str, float] | None = None
    best_epoch = 0
    best_user_weight: torch.Tensor | None = None
    best_item_weight: torch.Tensor | None = None
    epochs_no_improve = 0

    for epoch in range(1, args.max_epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        perm = torch.randperm(num_pairs, device=device)

        total_loss = torch.zeros((), device=device, dtype=torch.float64)
        num_batches = 0
        chunk_size = args.batch_size * 128
        for chunk_start in range(0, num_pairs, chunk_size):
            chunk_idx = perm[chunk_start : chunk_start + chunk_size]
            u_chunk = pair_users_gpu[chunk_idx]
            pos_chunk = pair_items_gpu[chunk_idx]
            neg_chunk = sample_negatives_gpu(
                u_chunk, num_items, offsets_gpu, sorted_tokens_gpu, max_search_steps
            )
            u_chunk_long = u_chunk.long()
            pos_chunk_long = pos_chunk.long()
            neg_chunk_long = neg_chunk.long()

            chunk_len = u_chunk.numel()
            for start in range(0, chunk_len, args.batch_size):
                end = start + args.batch_size
                optimizer.zero_grad(set_to_none=True)
                loss = model(
                    u_chunk_long[start:end],
                    pos_chunk_long[start:end],
                    neg_chunk_long[start:end],
                )
                loss.backward()
                optimizer.step()

                total_loss += loss.detach()
                num_batches += 1

        model.eval()
        val_metrics = evaluate_ranking(
            score_fn,
            val_tokens,
            train_offsets,
            train_tokens,
            batch_size=args.eval_batch_size,
            k=10,
        )
        ep_time = time.perf_counter() - ep_t0
        avg_loss = (total_loss / num_batches).item()

        improved = (
            best_val_metrics is None
            or val_metrics["ndcg@10"] > best_val_metrics["ndcg@10"]
        )
        if improved:
            best_val_metrics = val_metrics
            best_epoch = epoch
            best_user_weight = model.user_emb.weight.detach().cpu().clone()
            best_item_weight = model.item_emb.weight.detach().cpu().clone()
            epochs_no_improve = 0
            marker = " *best*"
        else:
            epochs_no_improve += 1
            marker = ""

        print(
            f"Epoch {epoch:3d}/{args.max_epochs} | loss={avg_loss:.4f} | "
            f"val HR@10={val_metrics['hr@10']:.5f} NDCG@10={val_metrics['ndcg@10']:.5f} "
            f"MRR@10={val_metrics['mrr@10']:.5f} | {ep_time:.1f}s{marker}",
            flush=True,
        )

        if epochs_no_improve >= args.patience:
            print(
                f"Early stopping at epoch {epoch} (best epoch {best_epoch}, "
                f"patience {args.patience}).",
                flush=True,
            )
            break

    assert best_user_weight is not None and best_item_weight is not None
    assert best_val_metrics is not None

    with torch.no_grad():
        model.user_emb.weight.copy_(best_user_weight.to(device))
        model.item_emb.weight.copy_(best_item_weight.to(device))
        model.item_emb.weight[0].zero_()

    args.save_embeddings.parent.mkdir(parents=True, exist_ok=True)
    item_emb_np = model.item_emb.weight.detach().cpu().numpy().astype(np.float32)
    np.save(args.save_embeddings, item_emb_np)
    print(
        f"Saved item embeddings {item_emb_np.shape} to {args.save_embeddings}",
        flush=True,
    )

    model.eval()
    test_metrics = evaluate_ranking(
        score_fn,
        test_tokens,
        train_offsets,
        train_tokens,
        extra_history_tokens=val_tokens,
        batch_size=args.eval_batch_size,
        k=10,
    )
    total_runtime = time.perf_counter() - t_start

    print("\n=== Baseline 1 (BPR-MF) Summary ===")
    print(f"Date: {datetime.date.today().isoformat()}")
    print(
        f"Settings: dim={args.embed_dim}, lr={args.lr}, batch_size={args.batch_size}, "
        f"max_epochs={args.max_epochs}, patience={args.patience}, seed={args.seed}, "
        f"best_epoch={best_epoch}"
    )
    print(
        f"Validation: HR@10={best_val_metrics['hr@10']:.6f}, "
        f"NDCG@10={best_val_metrics['ndcg@10']:.6f}, "
        f"MRR@10={best_val_metrics['mrr@10']:.6f}"
    )
    print(
        f"Test:       HR@10={test_metrics['hr@10']:.6f}, "
        f"NDCG@10={test_metrics['ndcg@10']:.6f}, "
        f"MRR@10={test_metrics['mrr@10']:.6f}"
    )
    print(f"Runtime:    {total_runtime:.1f}s")


if __name__ == "__main__":
    main()
