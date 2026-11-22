"""Baseline 2: SASRec-style sequential recommendation model."""

from __future__ import annotations

import argparse
import copy
import datetime
import math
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
    parser.add_argument("--embed-dim", type=int, default=64)
    parser.add_argument("--max-len", type=int, default=200)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--num-heads", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--eval-batch-size", type=int, default=512)
    parser.add_argument("--max-epochs", type=int, default=60)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    args.data_dir = args.data_dir.expanduser()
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
) -> np.ndarray:
    """Return per-user sorted train_tokens (int32) aligned with train_offsets."""
    lengths = np.diff(train_offsets)
    pair_users = np.repeat(np.arange(num_users, dtype=np.int32), lengths)
    order = np.lexsort((train_tokens, pair_users))
    return train_tokens[order]


def build_padded_sequences(
    num_users: int,
    train_offsets: np.ndarray,
    train_tokens: np.ndarray,
    val_tokens: np.ndarray,
    max_len: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build left-padded (num_users, max_len) int32 arrays for train, val, and test."""
    train_inp = np.zeros((num_users, max_len), dtype=np.int32)
    train_pos = np.zeros((num_users, max_len), dtype=np.int32)
    val_inp = np.zeros((num_users, max_len), dtype=np.int32)

    for u in range(num_users):
        s = int(train_offsets[u])
        e = int(train_offsets[u + 1])
        seq = train_tokens[s:e]
        seq_len = e - s

        # Validation input: last max_len tokens of train_tokens, left-padded with 0.
        v_take = min(seq_len, max_len)
        val_inp[u, max_len - v_take :] = seq[seq_len - v_take :]

        # Training input/target: shifted by 1 on the last (max_len + 1) tokens of train_tokens.
        if seq_len >= 2:
            t_take = min(seq_len - 1, max_len)
            sub = seq[seq_len - (t_take + 1) :]
            train_inp[u, max_len - t_take :] = sub[:-1]
            train_pos[u, max_len - t_take :] = sub[1:]

    # Test input: train_tokens plus validation_token appended at the end, last max_len tokens.
    test_inp = np.empty_like(val_inp)
    test_inp[:, :-1] = val_inp[:, 1:]
    test_inp[:, -1] = val_tokens
    return train_inp, train_pos, val_inp, test_inp


@torch.no_grad()
def _in_sorted_history(
    users: torch.Tensor,
    candidates: torch.Tensor,
    offsets_gpu: torch.Tensor,
    sorted_tokens_gpu: torch.Tensor,
    max_search_steps: int,
) -> torch.Tensor:
    """Vectorized GPU binary search checking if candidates[i] is in users[i]'s sorted history."""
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


class CausalTransformerBlock(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int, dropout: float) -> None:
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError(
                f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})"
            )
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.dropout = dropout

        self.norm1 = nn.LayerNorm(embed_dim)
        self.qkv = nn.Linear(embed_dim, 3 * embed_dim)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.resid_drop = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, 4 * embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * embed_dim, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, allow_mask: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, dim = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(bsz, seq_len, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        attn_out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=allow_mask,
            dropout_p=self.dropout if self.training else 0.0,
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, dim)
        x = x + self.resid_drop(self.proj(attn_out))
        x = x + self.ffn(self.norm2(x))
        return x


class SASRec(nn.Module):
    def __init__(
        self,
        num_items: int,
        embed_dim: int = 64,
        max_len: int = 200,
        num_layers: int = 2,
        num_heads: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.max_len = max_len

        self.item_emb = nn.Embedding(num_items + 1, embed_dim, padding_idx=0)
        self.pos_emb = nn.Embedding(max_len, embed_dim)
        self.emb_drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [
                CausalTransformerBlock(embed_dim, num_heads, dropout)
                for _ in range(num_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(embed_dim)

        self.register_buffer(
            "causal_allow",
            torch.tril(torch.ones((max_len, max_len), dtype=torch.bool)),
            persistent=False,
        )
        self.register_buffer(
            "positions",
            torch.arange(max_len, dtype=torch.long),
            persistent=False,
        )

        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.normal_(self.item_emb.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.pos_emb.weight, mean=0.0, std=0.02)
        with torch.no_grad():
            self.item_emb.weight[0].zero_()
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def encode(self, seq: torch.Tensor) -> torch.Tensor:
        """Encode left-padded token sequences of shape (B, T) -> (B, T, D)."""
        pad_mask = seq == 0  # (B, T), True at padding positions
        x = self.item_emb(seq) * math.sqrt(self.embed_dim)
        x = x + self.pos_emb(self.positions[: seq.shape[1]]).unsqueeze(0)
        x = self.emb_drop(x)
        non_pad = (~pad_mask).unsqueeze(-1).to(x.dtype)
        x = x * non_pad

        # Non-padding queries attend only to non-padding keys <= query.
        # Padding queries attend causally to themselves so softmax never sees all-False.
        causal = self.causal_allow[: seq.shape[1], : seq.shape[1]].unsqueeze(0)
        key_is_pad = pad_mask.unsqueeze(1)
        query_is_non_pad = (~pad_mask).unsqueeze(2)
        blocked_pad_key = key_is_pad & query_is_non_pad
        allow_mask = (causal & ~blocked_pad_key).unsqueeze(1)  # (B, 1, T, T)

        for block in self.blocks:
            x = block(x, allow_mask)
            x = x * non_pad

        return self.final_norm(x)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    t_start = time.perf_counter()
    num_users, num_items, train_offsets, train_tokens, val_tokens, test_tokens = (
        load_data(args.data_dir)
    )
    sorted_tokens_np = build_sorted_history(num_users, train_offsets, train_tokens)
    train_inp_np, train_pos_np, val_inp_np, test_inp_np = build_padded_sequences(
        num_users, train_offsets, train_tokens, val_tokens, args.max_len
    )

    max_hist_len = int(np.diff(train_offsets).max())
    max_search_steps = max_hist_len.bit_length()
    print(
        f"Loaded {num_users:,} users, {num_items:,} items, max_len={args.max_len}, "
        f"device={device}",
        flush=True,
    )

    train_inp_gpu = torch.from_numpy(train_inp_np).to(device)
    train_pos_gpu = torch.from_numpy(train_pos_np).to(device)
    val_inp_gpu = torch.from_numpy(val_inp_np).to(device)
    test_inp_gpu = torch.from_numpy(test_inp_np).to(device)
    offsets_gpu = torch.from_numpy(train_offsets).to(device)
    sorted_tokens_gpu = torch.from_numpy(sorted_tokens_np).to(device)

    model = SASRec(
        num_items=num_items,
        embed_dim=args.embed_dim,
        max_len=args.max_len,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        dropout=args.dropout,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    @torch.no_grad()
    def make_score_fn(seq_tensor: torch.Tensor):
        def score_fn(start: int, end: int) -> torch.Tensor:
            seq = seq_tensor[start:end].long()
            h_last = model.encode(seq)[:, -1, :]
            return h_last @ model.item_emb.weight.T

        return score_fn

    val_score_fn = make_score_fn(val_inp_gpu)
    test_score_fn = make_score_fn(test_inp_gpu)

    best_val_metrics: dict[str, float] | None = None
    best_epoch = 0
    best_state_dict: dict[str, torch.Tensor] | None = None
    epochs_no_improve = 0

    for epoch in range(1, args.max_epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        perm = torch.randperm(num_users, device=device)

        total_loss = torch.zeros((), device=device, dtype=torch.float64)
        num_batches = 0
        user_chunk_size = args.batch_size * 32
        for chunk_start in range(0, num_users, user_chunk_size):
            chunk_users = perm[chunk_start : chunk_start + user_chunk_size]
            chunk_inp = train_inp_gpu[chunk_users]
            chunk_pos = train_pos_gpu[chunk_users]
            chunk_valid = chunk_pos != 0
            chunk_valid_counts = chunk_valid.sum(dim=1)
            chunk_users_flat = torch.repeat_interleave(chunk_users, chunk_valid_counts)
            chunk_neg_flat = sample_negatives_gpu(
                chunk_users_flat,
                num_items,
                offsets_gpu,
                sorted_tokens_gpu,
                max_search_steps,
            )
            chunk_neg = torch.zeros_like(chunk_pos)
            chunk_neg[chunk_valid] = chunk_neg_flat

            chunk_len = chunk_users.numel()
            for start in range(0, chunk_len, args.batch_size):
                end = start + args.batch_size
                inp = chunk_inp[start:end].long()
                pos = chunk_pos[start:end].long()
                neg = chunk_neg[start:end].long()
                valid = pos != 0
                if not valid.any():
                    continue

                h = model.encode(inp)
                h_valid = h[valid]
                pos_valid = pos[valid]
                neg_valid = neg[valid]

                pos_logits = (h_valid * model.item_emb(pos_valid)).sum(dim=-1)
                neg_logits = (h_valid * model.item_emb(neg_valid)).sum(dim=-1)

                loss = F.softplus(-pos_logits).mean() + F.softplus(neg_logits).mean()

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

                total_loss += loss.detach()
                num_batches += 1

        model.eval()
        val_metrics = evaluate_ranking(
            val_score_fn,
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
            best_state_dict = copy.deepcopy(model.state_dict())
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

    assert best_state_dict is not None and best_val_metrics is not None
    model.load_state_dict(best_state_dict)
    model.eval()

    test_metrics = evaluate_ranking(
        test_score_fn,
        test_tokens,
        train_offsets,
        train_tokens,
        extra_history_tokens=val_tokens,
        batch_size=args.eval_batch_size,
        k=10,
    )
    total_runtime = time.perf_counter() - t_start

    print("\n=== Baseline 2 (SASRec) Summary ===")
    print(f"Date: {datetime.date.today().isoformat()}")
    print(
        f"Settings: dim={args.embed_dim}, max_len={args.max_len}, "
        f"layers={args.num_layers}, heads={args.num_heads}, dropout={args.dropout}, "
        f"lr={args.lr}, batch_size={args.batch_size}, max_epochs={args.max_epochs}, "
        f"patience={args.patience}, seed={args.seed}, best_epoch={best_epoch}"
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
