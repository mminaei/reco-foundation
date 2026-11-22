"""Baseline 0: Poor Man's Inversion (recency-weighted average of MF item embeddings)."""

from __future__ import annotations

import argparse
import datetime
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

from src.metrics import evaluate_ranking  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("~/data/movielens/processed").expanduser(),
        help="Directory containing sequences.parquet (and default mf_item_embeddings.npy).",
    )
    parser.add_argument(
        "--embeddings-path",
        type=Path,
        default=None,
        help="Path to MF item embeddings .npy file (default: <data-dir>/mf_item_embeddings.npy).",
    )
    parser.add_argument(
        "--decays",
        type=float,
        nargs="+",
        default=[1.0, 0.9],
        help="Recency decay factors to evaluate (most recent token has weight 1.0).",
    )
    parser.add_argument("--eval-batch-size", type=int, default=512)
    args = parser.parse_args()
    args.data_dir = args.data_dir.expanduser()
    if args.embeddings_path is None:
        args.embeddings_path = args.data_dir / "mf_item_embeddings.npy"
    else:
        args.embeddings_path = args.embeddings_path.expanduser()
    return args


def load_data(data_dir: Path):
    seq_table = pq.read_table(
        data_dir / "sequences.parquet",
        columns=["train_tokens", "validation_token", "test_token"],
    )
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
    return train_offsets, train_tokens, val_tokens, test_tokens


@torch.no_grad()
def compute_batch_user_vectors(
    start: int,
    end: int,
    train_offsets: np.ndarray,
    train_tokens: np.ndarray,
    item_emb: torch.Tensor,
    decay: float,
    extra_tokens: np.ndarray | None = None,
) -> torch.Tensor:
    """Compute recency-weighted average item embeddings for users [start:end]."""
    device = item_emb.device
    bsz = end - start
    dim = item_emb.shape[1]

    seg_start = int(train_offsets[start])
    seg_end = int(train_offsets[end])
    lengths = train_offsets[start + 1 : end + 1] - train_offsets[start:end]
    total_len = seg_end - seg_start

    row_ids_np = np.repeat(np.arange(bsz, dtype=np.int64), lengths)
    local_starts = train_offsets[start:end] - seg_start
    pos_in_user = np.arange(total_len, dtype=np.int64) - np.repeat(
        local_starts, lengths
    )
    ages = np.repeat(lengths - 1, lengths) - pos_in_user
    if extra_tokens is not None:
        ages = ages + 1

    if decay == 1.0:
        weights_np = np.ones(total_len, dtype=np.float32)
    else:
        weights_np = np.power(decay, ages, dtype=np.float64).astype(np.float32)

    row_ids = torch.from_numpy(row_ids_np).to(device=device, non_blocking=True)
    tok_ids = torch.from_numpy(
        train_tokens[seg_start:seg_end].astype(np.int64, copy=False)
    ).to(device=device, non_blocking=True)
    weights = torch.from_numpy(weights_np).to(device=device, non_blocking=True)

    weighted_emb = item_emb[tok_ids] * weights.unsqueeze(1)
    user_sum = torch.zeros((bsz, dim), dtype=torch.float32, device=device)
    user_sum.index_add_(0, row_ids, weighted_emb)

    weight_sum = torch.zeros(bsz, dtype=torch.float32, device=device)
    weight_sum.index_add_(0, row_ids, weights)

    if extra_tokens is not None:
        extra_ids = torch.from_numpy(
            extra_tokens[start:end].astype(np.int64, copy=False)
        ).to(device=device, non_blocking=True)
        user_sum = user_sum + item_emb[extra_ids]
        weight_sum = weight_sum + 1.0

    return user_sum / weight_sum.unsqueeze(1)


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if not args.embeddings_path.is_file():
        raise FileNotFoundError(
            f"Item embeddings not found at {args.embeddings_path}. "
            "Run src/train_mf.py first."
        )

    item_emb_np = np.load(args.embeddings_path).astype(np.float32, copy=False)
    item_emb = torch.from_numpy(item_emb_np).to(device)
    train_offsets, train_tokens, val_tokens, test_tokens = load_data(args.data_dir)

    print(
        f"Loaded item embeddings {tuple(item_emb.shape)} and "
        f"{len(val_tokens):,} users on {device}.",
        flush=True,
    )

    for decay in args.decays:
        t0 = time.perf_counter()

        @torch.no_grad()
        def val_score_fn(start: int, end: int, d: float = decay) -> torch.Tensor:
            u = compute_batch_user_vectors(
                start, end, train_offsets, train_tokens, item_emb, d, extra_tokens=None
            )
            return u @ item_emb.T

        @torch.no_grad()
        def test_score_fn(start: int, end: int, d: float = decay) -> torch.Tensor:
            u = compute_batch_user_vectors(
                start,
                end,
                train_offsets,
                train_tokens,
                item_emb,
                d,
                extra_tokens=val_tokens,
            )
            return u @ item_emb.T

        val_metrics = evaluate_ranking(
            val_score_fn,
            val_tokens,
            train_offsets,
            train_tokens,
            batch_size=args.eval_batch_size,
            k=10,
        )
        test_metrics = evaluate_ranking(
            test_score_fn,
            test_tokens,
            train_offsets,
            train_tokens,
            extra_history_tokens=val_tokens,
            batch_size=args.eval_batch_size,
            k=10,
        )
        runtime = time.perf_counter() - t0

        variant = "plain average" if decay == 1.0 else "recency weighted"
        print(f"\n=== Baseline 0 (Poor Man's Inversion, decay={decay}, {variant}) ===")
        print(f"Date: {datetime.date.today().isoformat()}")
        print(
            f"Settings: decay={decay}, dim={item_emb.shape[1]}, "
            f"eval_batch_size={args.eval_batch_size}, seed=N/A (deterministic)"
        )
        print(
            f"Validation: HR@10={val_metrics['hr@10']:.6f}, "
            f"NDCG@10={val_metrics['ndcg@10']:.6f}, "
            f"MRR@10={val_metrics['mrr@10']:.6f}"
        )
        print(
            f"Test:       HR@10={test_metrics['hr@10']:.6f}, "
            f"NDCG@10={test_metrics['ndcg@10']:.6f}, "
            f"MRR@10={test_metrics['mrr@10']:.6f}"
        )
        print(f"Runtime:    {runtime:.1f}s")


if __name__ == "__main__":
    main()
