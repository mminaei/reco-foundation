"""Train and evaluate RecoFoundation Transformer v1 (direct and multiscale arms)."""

from __future__ import annotations

import argparse
import contextlib
import datetime
import os
import random
import re
import sys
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
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from src.dataset import (  # noqa: E402
    DEFAULT_DATA_DIR,
    DEFAULT_GENRE_MAP_PATH,
    DEFAULT_MAX_LEN,
    DEFAULT_TOKEN_GENRES_PATH,
    SequenceData,
    build_train_loader,
    load_genre_mapping,
)
from src.metrics import evaluate_ranking  # noqa: E402
from src.model import (  # noqa: E402
    DEFAULT_DROPOUT,
    DEFAULT_EMBED_DIM,
    DEFAULT_NUM_HEADS,
    DEFAULT_NUM_LAYERS,
    DEFAULT_WINDOW_SIZE,
    NUM_GENRES,
    RecoFoundationTransformerV1,
)

SASREC_TEST_NDCG10 = 0.069309
DEFAULT_FULL_SOFTMAX_CHUNK_SIZE = 4096
RUN_TAG_PATTERN = re.compile(r"^[A-Za-z0-9._-]+$")
DEFAULT_CHECKPOINT_DIR = DEFAULT_DATA_DIR / "checkpoints"
DEFAULT_RESULTS_PATH = _repo_root / "results" / "transformer_v1.md"


def normalize_data_dir(data_dir: Path) -> Path:
    """Expand user home (~) and resolve data_dir to a canonical path."""
    return Path(data_dir).expanduser().resolve()


def is_default_data_dir(data_dir: Path) -> bool:
    """Return True when data_dir resolves to the default Protocol A data directory."""
    return normalize_data_dir(data_dir) == DEFAULT_DATA_DIR.resolve()


def validate_run_tag(raw_tag: str) -> str:
    """Validate and normalize an optional --run-tag string."""
    tag = raw_tag.strip()
    if not tag:
        return ""
    if not RUN_TAG_PATTERN.fullmatch(tag) or ".." in tag:
        raise ValueError(
            f"Invalid --run-tag {raw_tag!r}: only [A-Za-z0-9._-] without '..' is allowed."
        )
    return tag


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        type=str,
        required=True,
        choices=["direct", "multiscale"],
        help="Training arm: direct item prediction or two-stage multiscale.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Directory containing items.parquet and sequences.parquet (default: ~/data/movielens/processed).",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=None,
        help="Directory for checkpoints (default: <data-dir>/checkpoints).",
    )
    parser.add_argument(
        "--checkpoint-name",
        type=str,
        default=None,
        help="Optional checkpoint filename override inside --checkpoint-dir.",
    )
    parser.add_argument(
        "--run-tag",
        type=str,
        default="",
        help="Optional tag added to checkpoint filenames and results table keying.",
    )
    parser.add_argument(
        "--genre-map-path",
        type=Path,
        default=None,
        help="Optional path to genre_map.json (defaults to src/genre_map.json for default data-dir, otherwise derived from <data-dir>/items.parquet).",
    )
    parser.add_argument(
        "--token-genres-path",
        type=Path,
        default=None,
        help="Optional path to token_genres.npy (defaults to src/token_genres.npy for default data-dir, otherwise derived from <data-dir>/items.parquet).",
    )
    parser.add_argument(
        "--results-file",
        "--results-path",
        dest="results_file",
        type=Path,
        default=None,
        help="Markdown results file to create or update (default: results/transformer_v1.md).",
    )
    parser.add_argument(
        "--no-write-results",
        action="store_true",
        help="Do not create or update the results markdown file after training.",
    )

    # Model hyperparameters
    parser.add_argument("--embed-dim", type=int, default=DEFAULT_EMBED_DIM)
    parser.add_argument("--max-len", type=int, default=DEFAULT_MAX_LEN)
    parser.add_argument("--num-layers", type=int, default=DEFAULT_NUM_LAYERS)
    parser.add_argument("--num-heads", type=int, default=DEFAULT_NUM_HEADS)
    parser.add_argument(
        "--window",
        "--window-size",
        dest="window",
        type=int,
        default=DEFAULT_WINDOW_SIZE,
        help="Sliding attention window size (0 = full causal attention, default 128).",
    )
    parser.add_argument(
        "--genre-profile",
        action="store_true",
        help="Add per-event cumulative genre background profile projection to event inputs.",
    )
    parser.add_argument("--dropout", type=float, default=DEFAULT_DROPOUT)

    # Training hyperparameters
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--eval-batch-size", type=int, default=512)
    parser.add_argument("--num-negatives", type=int, default=256)
    parser.add_argument(
        "--full-softmax",
        action="store_true",
        help="Use exact full-catalog cross-entropy over tokens 1..N instead of sampled softmax.",
    )
    parser.add_argument(
        "--softmax-chunk-size",
        type=int,
        default=DEFAULT_FULL_SOFTMAX_CHUNK_SIZE,
        help="Chunk size (positions) for float32 full-softmax projection and loss.",
    )
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--stage1-epochs", type=int, default=5)
    parser.add_argument("--stage2-epochs", type=int, default=25)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--precision",
        type=str,
        choices=["bf16", "fp32"],
        default="bf16",
        help="Compute precision on CUDA (bf16 autocast with fp32 weights/loss, or fp32).",
    )

    # Smoke-test / subset options (None means full dataset and full epochs)
    parser.add_argument(
        "--train-user-frac",
        type=float,
        default=None,
        help="Optional fraction of users in (0, 1] to uniformly subsample (default: None = all users).",
    )
    parser.add_argument(
        "--frac-seed",
        type=int,
        default=42,
        help="Random seed for --train-user-frac user subsampling (default: 42).",
    )
    parser.add_argument(
        "--max-users",
        type=int,
        default=None,
        help="Optional cap on loaded users for smoke testing.",
    )
    parser.add_argument(
        "--eval-users",
        type=int,
        default=None,
        help="Optional cap on evaluated users for smoke testing.",
    )
    parser.add_argument(
        "--max-steps-per-epoch",
        type=int,
        default=None,
        help="Optional cap on optimizer steps per epoch for smoke testing.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from the matching _last checkpoint file if present.",
    )
    parser.add_argument(
        "--skip-test-eval",
        action="store_true",
        help="Skip final test-set evaluation (for smoke tests only).",
    )
    parser.add_argument(
        "--verify-reload",
        action="store_true",
        help="Re-run validation after reloading best checkpoint from disk to verify match.",
    )
    args = parser.parse_args(argv)

    args.data_dir = args.data_dir.expanduser()
    default_data = is_default_data_dir(args.data_dir)
    args.is_default_data_dir = default_data

    if args.checkpoint_dir is None:
        args.checkpoint_dir = args.data_dir / "checkpoints"
    else:
        args.checkpoint_dir = args.checkpoint_dir.expanduser()

    if args.genre_map_path is None:
        if default_data:
            args.genre_map_path = DEFAULT_GENRE_MAP_PATH
        else:
            candidate = args.data_dir / "genre_map.json"
            args.genre_map_path = candidate if candidate.is_file() else None
    else:
        args.genre_map_path = args.genre_map_path.expanduser()

    if args.token_genres_path is None:
        if default_data:
            args.token_genres_path = DEFAULT_TOKEN_GENRES_PATH
        else:
            candidate = args.data_dir / "token_genres.npy"
            args.token_genres_path = candidate if candidate.is_file() else None
    else:
        args.token_genres_path = args.token_genres_path.expanduser()

    args.results_file_explicit = args.results_file is not None
    if args.results_file is None:
        args.results_file = DEFAULT_RESULTS_PATH
    else:
        args.results_file = args.results_file.expanduser()
    args.results_path = args.results_file
    return args


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def autocast_ctx(device: torch.device, use_bf16: bool):
    if device.type == "cuda" and use_bf16:
        return torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def peak_gpu_mb(device: torch.device) -> float:
    if device.type != "cuda":
        return 0.0
    return torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)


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
def sample_user_negatives_gpu(
    user_ids: torch.Tensor,
    num_negatives: int,
    num_items: int,
    offsets_gpu: torch.Tensor,
    sorted_tokens_gpu: torch.Tensor,
    max_search_steps: int,
) -> torch.Tensor:
    """Sample num_negatives tokens in [1, num_items] per user not in that user's training history."""
    bsz = user_ids.numel()
    users_flat = user_ids.unsqueeze(1).expand(bsz, num_negatives).reshape(-1)
    neg = torch.randint(
        1,
        num_items + 1,
        (users_flat.numel(),),
        device=user_ids.device,
        dtype=torch.int32,
    )
    colliding = _in_sorted_history(
        users_flat, neg, offsets_gpu, sorted_tokens_gpu, max_search_steps
    )
    while colliding.any():
        idx = torch.nonzero(colliding, as_tuple=True)[0]
        resamp = torch.randint(
            1,
            num_items + 1,
            (idx.numel(),),
            device=user_ids.device,
            dtype=torch.int32,
        )
        neg[idx] = resamp
        still_bad = _in_sorted_history(
            users_flat[idx], resamp, offsets_gpu, sorted_tokens_gpu, max_search_steps
        )
        colliding = torch.zeros_like(colliding)
        colliding[idx] = still_bad
    return neg.view(bsz, num_negatives).long()


def compute_sampled_softmax_loss(
    hidden: torch.Tensor,
    targets: torch.Tensor,
    neg_ids: torch.Tensor,
    item_emb: nn.Embedding,
) -> torch.Tensor:
    """Sampled softmax cross-entropy over 1 positive + K negatives at all non-padding positions."""
    valid = targets != 0
    neg_embs = item_emb(neg_ids)  # (B, K, D)
    neg_logits = torch.bmm(hidden.float(), neg_embs.float().transpose(1, 2))  # (B, T, K)

    h_valid = hidden[valid].float()  # (N_valid, D)
    pos_valid = targets[valid].long()  # (N_valid,)
    pos_embs = item_emb(pos_valid).float()  # (N_valid, D)
    pos_logits = (h_valid * pos_embs).sum(dim=-1, keepdim=True)  # (N_valid, 1)
    neg_logits_valid = neg_logits[valid]  # (N_valid, K)

    logits = torch.cat([pos_logits, neg_logits_valid], dim=1)  # (N_valid, K + 1)
    labels = torch.zeros(logits.shape[0], dtype=torch.long, device=logits.device)
    return F.cross_entropy(logits, labels)


def full_softmax_loss_and_backward(
    hidden: torch.Tensor,
    targets: torch.Tensor,
    item_emb: nn.Embedding,
    *,
    chunk_size: int = DEFAULT_FULL_SOFTMAX_CHUNK_SIZE,
) -> float:
    """Compute exact full-catalog cross-entropy over tokens 1..N in chunks and run backward.

    Candidates are tokens 1..num_items (padding row 0 is excluded), matching the
    evaluation candidate set. Hidden states and tied item embeddings are projected
    and scored in float32 per chunk, with chunked backward so only one
    (chunk_size, num_items) logits tensor is live in GPU memory at a time.
    Returns the mean cross-entropy over all non-padding target positions.
    """
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    valid = targets != 0
    h_valid = hidden[valid]  # (N_valid, D)
    t_valid = targets[valid].long() - 1  # Tokens 1..num_items -> classes 0..num_items-1
    num_positions = int(t_valid.numel())
    if num_positions == 0:
        return 0.0

    loss_sum = torch.zeros((), device=hidden.device, dtype=torch.float64)
    counted_positions = 0
    grad_enabled = torch.is_grad_enabled()
    h_grad = (
        torch.empty(h_valid.shape, device=h_valid.device, dtype=torch.float32)
        if grad_enabled
        else None
    )

    for start in range(0, num_positions, chunk_size):
        end = min(start + chunk_size, num_positions)
        t_chunk = t_valid[start:end]
        if grad_enabled:
            h_chunk = h_valid[start:end].detach().float().requires_grad_(True)
        else:
            h_chunk = h_valid[start:end].float()
        weight_items = item_emb.weight[1:].float()
        logits = F.linear(h_chunk, weight_items)
        chunk_loss_sum = F.cross_entropy(logits, t_chunk, reduction="sum")
        loss_sum = loss_sum + chunk_loss_sum.detach().to(torch.float64)
        counted_positions += end - start
        if grad_enabled:
            (chunk_loss_sum / num_positions).backward()
            assert h_chunk.grad is not None and h_grad is not None
            h_grad[start:end] = h_chunk.grad
        del logits, chunk_loss_sum, h_chunk, weight_items

    if grad_enabled:
        assert h_grad is not None
        h_valid.backward(h_grad.to(h_valid.dtype))

    return float((loss_sum / counted_positions).item())


def compute_genre_loss(
    hidden: torch.Tensor,
    targets: torch.Tensor,
    token_genres_gpu: torch.Tensor,
    genre_head: nn.Linear,
) -> torch.Tensor:
    """Cross-entropy loss predicting next-movie primary genre at all non-padding positions."""
    valid = targets != 0
    h_valid = hidden[valid]
    genre_targets = token_genres_gpu[targets[valid].long()]
    genre_logits = genre_head(h_valid).float()
    return F.cross_entropy(genre_logits, genre_targets)


def make_item_score_fn(
    model: RecoFoundationTransformerV1,
    data: SequenceData,
    *,
    split: str,
    max_len: int,
    device: torch.device,
    use_bf16: bool,
):
    @torch.no_grad()
    def score_fn(start: int, end: int) -> torch.Tensor:
        if model.use_genre_profile:
            tokens, ratings, gap_buckets, genre_profiles = data.get_eval_batch(
                start, end, split=split, max_len=max_len, include_genre_profiles=True
            )
            genre_profiles = genre_profiles.to(device, non_blocking=True)
        else:
            tokens, ratings, gap_buckets = data.get_eval_batch(
                start, end, split=split, max_len=max_len
            )
            genre_profiles = None
        tokens = tokens.to(device, non_blocking=True)
        ratings = ratings.to(device, non_blocking=True)
        gap_buckets = gap_buckets.to(device, non_blocking=True)
        with autocast_ctx(device, use_bf16):
            h_last = model.encode(
                tokens, ratings, gap_buckets, genre_profiles=genre_profiles
            )[:, -1, :]
        return model.score_all_items(h_last)

    return score_fn


@torch.no_grad()
def evaluate_val_genre_accuracy(
    model: RecoFoundationTransformerV1,
    genre_head: nn.Linear,
    data: SequenceData,
    token_genres_gpu: torch.Tensor,
    *,
    max_len: int,
    device: torch.device,
    use_bf16: bool,
    batch_size: int,
    num_eval_users: int | None,
) -> float:
    """Compute top-1 accuracy of predicting validation_token's primary genre."""
    n = data.num_users if num_eval_users is None else min(num_eval_users, data.num_users)
    correct = 0
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        if model.use_genre_profile:
            tokens, ratings, gap_buckets, genre_profiles = data.get_eval_batch(
                start, end, split="val", max_len=max_len, include_genre_profiles=True
            )
            genre_profiles = genre_profiles.to(device, non_blocking=True)
        else:
            tokens, ratings, gap_buckets = data.get_eval_batch(
                start, end, split="val", max_len=max_len
            )
            genre_profiles = None
        tokens = tokens.to(device, non_blocking=True)
        ratings = ratings.to(device, non_blocking=True)
        gap_buckets = gap_buckets.to(device, non_blocking=True)
        with autocast_ctx(device, use_bf16):
            h_last = model.encode(
                tokens, ratings, gap_buckets, genre_profiles=genre_profiles
            )[:, -1, :]
        logits = genre_head(h_last.float())
        preds = logits.argmax(dim=-1)
        val_toks = torch.from_numpy(
            data.val_tokens[start:end].astype(np.int64, copy=False)
        ).to(device=device, non_blocking=True)
        targets = token_genres_gpu[val_toks]
        correct += int((preds == targets).sum().item())
    return correct / n


def get_last_checkpoint_path(checkpoint_path: Path) -> Path:
    """Return the _last checkpoint path next to checkpoint_path."""
    return checkpoint_path.with_name(
        f"{checkpoint_path.stem}_last{checkpoint_path.suffix}"
    )


def capture_rng_states() -> dict[str, Any]:
    """Capture Python, NumPy, and PyTorch (CPU and CUDA) random states."""
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": (
            torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        ),
    }


def restore_rng_states(states: dict[str, Any]) -> None:
    """Restore Python, NumPy, and PyTorch (CPU and CUDA) random states."""
    if states.get("python") is not None:
        random.setstate(states["python"])
    if states.get("numpy") is not None:
        np.random.set_state(states["numpy"])
    if states.get("torch_cpu") is not None:
        cpu_state = states["torch_cpu"]
        if isinstance(cpu_state, torch.Tensor):
            cpu_state = cpu_state.to(device="cpu", dtype=torch.uint8)
        torch.set_rng_state(cpu_state)
    if torch.cuda.is_available() and states.get("torch_cuda") is not None:
        cuda_states = [
            s.to(device="cpu", dtype=torch.uint8) if isinstance(s, torch.Tensor) else s
            for s in states["torch_cuda"]
        ]
        torch.cuda.set_rng_state_all(cuda_states)


def save_last_checkpoint(
    last_checkpoint_path: Path,
    model: RecoFoundationTransformerV1,
    optimizer: torch.optim.Optimizer,
    *,
    mode: str,
    seed: int,
    stage: str,
    stage_epoch: int,
    global_epoch: int,
    best_epoch: int,
    best_val_metrics: dict[str, float] | None,
    epochs_no_improve: int,
    early_stopped: bool,
    overall_peak_mb: float,
    elapsed_runtime_s: float,
    trainable_params: int,
    full_softmax: bool = False,
    genre_profile: bool = False,
    run_tag: str = "",
    data_dir: str | Path = DEFAULT_DATA_DIR,
    genre_head: nn.Linear | None = None,
) -> None:
    """Atomically save full resumable training state after an epoch."""
    last_checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state_dict": model.state_dict(),
        "model_config": model.config_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "genre_head_state_dict": (
            genre_head.state_dict() if genre_head is not None else None
        ),
        "mode": mode,
        "seed": seed,
        "full_softmax": full_softmax,
        "genre_profile": genre_profile,
        "run_tag": run_tag,
        "data_dir": str(normalize_data_dir(Path(data_dir))),
        "stage": stage,
        "stage_epoch": stage_epoch,
        "global_epoch": global_epoch,
        "best_epoch": best_epoch,
        "best_val_metrics": best_val_metrics,
        "epochs_no_improve": epochs_no_improve,
        "early_stopped": early_stopped,
        "overall_peak_mb": overall_peak_mb,
        "elapsed_runtime_s": elapsed_runtime_s,
        "trainable_params": trainable_params,
        "rng_states": capture_rng_states(),
    }
    tmp_path = last_checkpoint_path.with_suffix(last_checkpoint_path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, last_checkpoint_path)


def load_last_checkpoint(last_checkpoint_path: Path) -> dict[str, Any]:
    """Load a resumable _last checkpoint onto CPU so RNG ByteTensors stay on CPU."""
    return torch.load(last_checkpoint_path, map_location="cpu", weights_only=False)


def validate_resume_data_dir(
    resume_ckpt: dict[str, Any],
    current_data_dir: Path,
) -> None:
    """Verify that a resumed checkpoint matches current_data_dir."""
    expected = str(normalize_data_dir(current_data_dir))
    ckpt_raw = resume_ckpt.get("data_dir")
    if ckpt_raw is None:
        # Checkpoints saved before data_dir recording belonged to DEFAULT_DATA_DIR.
        ckpt_resolved = str(DEFAULT_DATA_DIR.resolve())
    else:
        ckpt_resolved = str(normalize_data_dir(Path(str(ckpt_raw))))
    if ckpt_resolved != expected:
        raise ValueError(
            f"Resume checkpoint data_dir {ckpt_resolved!r} "
            f"does not match --data-dir {expected!r}"
        )


def save_checkpoint(
    checkpoint_path: Path,
    model: RecoFoundationTransformerV1,
    *,
    mode: str,
    seed: int,
    best_epoch: int,
    best_val_metrics: dict[str, float],
    trainable_params: int,
    full_softmax: bool = False,
    genre_profile: bool = False,
    run_tag: str = "",
    data_dir: str | Path = DEFAULT_DATA_DIR,
) -> None:
    """Atomically save model weights and metadata to checkpoint_path."""
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state_dict": model.state_dict(),
        "model_config": model.config_dict(),
        "mode": mode,
        "seed": seed,
        "full_softmax": full_softmax,
        "genre_profile": genre_profile,
        "run_tag": run_tag,
        "data_dir": str(normalize_data_dir(Path(data_dir))),
        "best_epoch": best_epoch,
        "best_val_metrics": best_val_metrics,
        "trainable_params": trainable_params,
    }
    tmp_path = checkpoint_path.with_suffix(checkpoint_path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, checkpoint_path)


def load_checkpoint(
    checkpoint_path: Path,
    device: torch.device,
) -> tuple[RecoFoundationTransformerV1, dict[str, Any]]:
    """Reload a Transformer v1 model and metadata from disk."""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = RecoFoundationTransformerV1(**ckpt["model_config"]).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, ckpt


def run_item_epoch(
    model: RecoFoundationTransformerV1,
    optimizer: torch.optim.Optimizer,
    data: SequenceData,
    offsets_gpu: torch.Tensor | None,
    sorted_tokens_gpu: torch.Tensor | None,
    *,
    batch_size: int,
    max_len: int,
    num_negatives: int,
    full_softmax: bool,
    full_softmax_chunk_size: int,
    seed: int,
    epoch_seed_offset: int,
    device: torch.device,
    use_bf16: bool,
    max_steps: int | None,
) -> tuple[float, float, int]:
    """Run one training epoch of item prediction (sampled softmax or exact full softmax)."""
    model.train()
    loader = build_train_loader(
        data,
        batch_size=batch_size,
        max_len=max_len,
        shuffle=True,
        seed=seed,
        epoch=epoch_seed_offset,
        pin_memory=(device.type == "cuda"),
    )

    total_loss = 0.0
    num_steps = 0
    num_seqs = 0

    sync_device(device)
    t0 = time.perf_counter()

    for batch in loader:
        tokens = batch["tokens"].to(device, non_blocking=True)
        ratings = batch["ratings"].to(device, non_blocking=True)
        gap_buckets = batch["gap_buckets"].to(device, non_blocking=True)
        targets = batch["targets"].to(device, non_blocking=True)
        genre_profiles = (
            batch["genre_profiles"].to(device, non_blocking=True)
            if model.use_genre_profile
            else None
        )

        if not (targets != 0).any():
            continue

        optimizer.zero_grad(set_to_none=True)
        if full_softmax:
            with autocast_ctx(device, use_bf16):
                hidden = model.encode(
                    tokens, ratings, gap_buckets, genre_profiles=genre_profiles
                )
            step_loss = full_softmax_loss_and_backward(
                hidden,
                targets,
                model.item_emb,
                chunk_size=full_softmax_chunk_size,
            )
            optimizer.step()
        else:
            assert offsets_gpu is not None and sorted_tokens_gpu is not None
            user_ids = batch["user_ids"].to(device, non_blocking=True)
            neg_ids = sample_user_negatives_gpu(
                user_ids,
                num_negatives,
                data.num_items,
                offsets_gpu,
                sorted_tokens_gpu,
                data.max_search_steps,
            )
            with autocast_ctx(device, use_bf16):
                hidden = model.encode(
                    tokens, ratings, gap_buckets, genre_profiles=genre_profiles
                )
            loss = compute_sampled_softmax_loss(hidden, targets, neg_ids, model.item_emb)
            loss.backward()
            optimizer.step()
            step_loss = float(loss.detach().item())

        total_loss += step_loss
        num_steps += 1
        num_seqs += int(tokens.shape[0])

        if max_steps is not None and num_steps >= max_steps:
            break

    sync_device(device)
    elapsed = max(time.perf_counter() - t0, 1e-9)
    return total_loss / max(num_steps, 1), num_seqs / elapsed, num_steps


def run_genre_epoch(
    model: RecoFoundationTransformerV1,
    genre_head: nn.Linear,
    optimizer: torch.optim.Optimizer,
    data: SequenceData,
    token_genres_gpu: torch.Tensor,
    *,
    batch_size: int,
    max_len: int,
    seed: int,
    epoch_seed_offset: int,
    device: torch.device,
    use_bf16: bool,
    max_steps: int | None,
) -> tuple[float, float, int]:
    """Run one Stage 1 training epoch of next-movie primary genre prediction."""
    model.train()
    genre_head.train()
    loader = build_train_loader(
        data,
        batch_size=batch_size,
        max_len=max_len,
        shuffle=True,
        seed=seed,
        epoch=epoch_seed_offset,
        pin_memory=(device.type == "cuda"),
    )

    total_loss = 0.0
    num_steps = 0
    num_seqs = 0

    sync_device(device)
    t0 = time.perf_counter()

    for batch in loader:
        tokens = batch["tokens"].to(device, non_blocking=True)
        ratings = batch["ratings"].to(device, non_blocking=True)
        gap_buckets = batch["gap_buckets"].to(device, non_blocking=True)
        targets = batch["targets"].to(device, non_blocking=True)
        genre_profiles = (
            batch["genre_profiles"].to(device, non_blocking=True)
            if model.use_genre_profile
            else None
        )

        if not (targets != 0).any():
            continue

        optimizer.zero_grad(set_to_none=True)
        with autocast_ctx(device, use_bf16):
            hidden = model.encode(
                tokens, ratings, gap_buckets, genre_profiles=genre_profiles
            )
        loss = compute_genre_loss(hidden, targets, token_genres_gpu, genre_head)
        loss.backward()
        optimizer.step()

        total_loss += float(loss.detach().item())
        num_steps += 1
        num_seqs += int(tokens.shape[0])

        if max_steps is not None and num_steps >= max_steps:
            break

    sync_device(device)
    elapsed = max(time.perf_counter() - t0, 1e-9)
    return total_loss / max(num_steps, 1), num_seqs / elapsed, num_steps


def _extract_tag_from_settings(settings_str: str) -> str:
    """Extract optional run tag from a Key Settings cell, returning '' when absent."""
    for token in settings_str.split(","):
        part = token.strip()
        if part.startswith("tag="):
            return part[len("tag=") :].strip()
    return ""


def _format_metric(val: float | None) -> str:
    """Format a ranking metric as 6 decimals or 'N/A' when skipped."""
    if val is None:
        return "N/A"
    return f"{val:.6f}"


def build_key_settings(
    args: argparse.Namespace,
    *,
    use_bf16: bool,
    run_tag: str,
) -> str:
    """Build Key Settings summary string, appending data_dir only when non-default."""
    loss_str = "full_softmax" if args.full_softmax else f"sampled{args.num_negatives}"
    genre_profile_str = "on" if args.genre_profile else "off"
    if args.mode == "direct":
        schedule_str = f"epochs={args.epochs}"
    else:
        schedule_str = f"stage1={args.stage1_epochs}, stage2={args.stage2_epochs}"
    settings_parts = [
        f"dim={args.embed_dim}",
        f"max_len={args.max_len}",
        f"layers={args.num_layers}",
        f"heads={args.num_heads}",
        f"window={args.window}",
        f"genre_profile={genre_profile_str}",
        f"dropout={args.dropout}",
        f"lr={args.lr}",
        f"batch_size={args.batch_size}",
        f"loss={loss_str}",
        schedule_str,
        f"patience={args.patience}",
        f"prec={'bf16' if use_bf16 else 'fp32'}",
    ]
    if run_tag:
        settings_parts.append(f"tag={run_tag}")
    if getattr(args, "train_user_frac", None) is not None:
        settings_parts.append(
            f"train_user_frac={args.train_user_frac:g}, frac_seed={args.frac_seed}"
        )
    if not is_default_data_dir(args.data_dir):
        settings_parts.append(f"data_dir={normalize_data_dir(args.data_dir)}")
    return ", ".join(settings_parts)


def _parse_existing_results_table(
    results_path: Path,
) -> dict[tuple[str, int, str], dict[str, str]]:
    """Parse existing (mode, seed, tag) rows from a results markdown file if present."""
    if not results_path.is_file():
        return {}
    rows: dict[tuple[str, int, str], dict[str, str]] = {}
    for line in results_path.read_text(encoding="utf-8").splitlines():
        if not line.startswith("| "):
            continue
        parts = [p.strip() for p in line.strip("|").split("|")]
        if len(parts) != 14 or parts[0] in ("Mode", "---"):
            continue
        mode = parts[0]
        seed = int(parts[1])
        tag = _extract_tag_from_settings(parts[2])
        rows[(mode, seed, tag)] = {
            "line": line,
            "test_ndcg10": parts[9],
        }
    return rows


def update_results_markdown(
    results_path: Path,
    row: dict[str, Any],
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
    num_users: int = 162_541,
    num_items: int = 59_047,
) -> None:
    """Create or update a results markdown file with one row per (mode, seed, tag)."""
    file_existed = results_path.is_file()
    existing_text = results_path.read_text(encoding="utf-8") if file_existed else ""
    existing_has_data_dir = any(
        line.startswith("- Data directory:") for line in existing_text.splitlines()
    )
    existing = _parse_existing_results_table(results_path)

    resolved_data_dir = normalize_data_dir(data_dir)
    default_data = is_default_data_dir(resolved_data_dir)

    test_hr10_str = _format_metric(row.get("test_hr10"))
    test_ndcg10_str = _format_metric(row.get("test_ndcg10"))
    test_mrr10_str = _format_metric(row.get("test_mrr10"))

    formatted_line = (
        f"| {row['mode']} | {row['seed']} | {row['key_settings']} | {row['trainable_params']:,} | "
        f"{row['best_epoch']} | {row['val_hr10']:.6f} | {row['val_ndcg10']:.6f} | {row['val_mrr10']:.6f} | "
        f"{test_hr10_str} | {test_ndcg10_str} | {test_mrr10_str} | "
        f"{row['runtime_s']:.1f}s | {row['peak_gpu_mb']:.1f} MiB | `{row['checkpoint_path']}` |"
    )
    tag = str(row.get("run_tag", "")).strip()
    key = (str(row["mode"]), int(row["seed"]), tag)
    existing[key] = {
        "line": formatted_line,
        "test_ndcg10": test_ndcg10_str,
    }

    gpu_name = (
        torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    )
    mode_rank = {"direct": 0, "multiscale": 1}
    ordered_keys = sorted(
        existing,
        key=lambda item: (
            item[1],
            mode_rank.get(item[0], 2),
            item[0],
            item[2] != "",
            item[2],
        ),
    )

    heading = "# Part 3 Transformer v1 Results" if default_data else "# Transformer v1 Results"
    lines = [
        heading,
        "",
        (
            f"Full-catalog ranking evaluation on MovieLens 25M "
            f"({num_users:,} users, {num_items:,} item tokens, token 0 reserved for padding)."
        ),
        "All runs use the frozen evaluation module in `src/metrics.py` with history masking.",
        "",
        f"- Date: {datetime.date.today().isoformat()}",
        f"- PyTorch: `{torch.__version__}`",
        f"- GPU: `{gpu_name}`",
    ]
    if (not file_existed) or existing_has_data_dir or (not default_data):
        lines.append(f"- Data directory: `{resolved_data_dir}`")
    if default_data:
        lines.append(
            f"- Baseline to beat (SASRec test NDCG@10): `{SASREC_TEST_NDCG10:.6f}`"
        )
    lines.extend(
        [
            "",
            "## Results Table",
            "",
            "| Mode | Seed | Key Settings | Params | Best Epoch | Val HR@10 | Val NDCG@10 | Val MRR@10 | Test HR@10 | Test NDCG@10 | Test MRR@10 | Runtime | Peak GPU Mem | Checkpoint Path |",
            "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
    )

    for k in ordered_keys:
        lines.append(existing[k]["line"])

    if default_data:
        lines.extend(["", "## Comparison Against SASRec Baseline", ""])
        for mode, seed, tag in ordered_keys:
            test_ndcg_raw = existing[(mode, seed, tag)]["test_ndcg10"]
            run_label = f"seed {seed}, tag `{tag}`" if tag else f"seed {seed}"
            if test_ndcg_raw == "N/A":
                lines.append(
                    f"- The `{mode}` arm ({run_label}) skipped test evaluation (`--skip-test-eval`)."
                )
                continue
            test_ndcg = float(test_ndcg_raw)
            diff = test_ndcg - SASREC_TEST_NDCG10
            verdict = "beat" if test_ndcg > SASREC_TEST_NDCG10 else "did not beat"
            lines.append(
                f"- The `{mode}` arm ({run_label}) {verdict} the SASRec baseline "
                f"(test NDCG@10 {test_ndcg:.6f} vs {SASREC_TEST_NDCG10:.6f}, delta {diff:+.6f})."
            )

    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    run_tag = validate_run_tag(args.run_tag)
    if args.window < 0:
        raise ValueError(f"--window must be non-negative, got {args.window}")
    if args.softmax_chunk_size < 1:
        raise ValueError(
            f"--softmax-chunk-size must be positive, got {args.softmax_chunk_size}"
        )
    if args.train_user_frac is not None and not (0.0 < args.train_user_frac <= 1.0):
        raise ValueError(
            f"--train-user-frac must be in (0.0, 1.0], got {args.train_user_frac}"
        )
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = (
        device.type == "cuda"
        and args.precision == "bf16"
        and torch.cuda.is_bf16_supported()
    )
    if device.type == "cuda" and not use_bf16:
        torch.set_float32_matmul_precision("high")

    t_start = time.perf_counter()
    resolved_data_dir = normalize_data_dir(args.data_dir)
    default_data = is_default_data_dir(resolved_data_dir)
    data = SequenceData.load(
        resolved_data_dir,
        max_users=args.max_users,
        train_user_frac=args.train_user_frac,
        frac_seed=args.frac_seed,
        include_genre_profiles=args.genre_profile,
        genre_map_path=args.genre_map_path,
    )
    num_eval_users = (
        data.num_users
        if args.eval_users is None
        else min(args.eval_users, data.num_users)
    )

    if args.full_softmax:
        offsets_gpu = None
        sorted_tokens_gpu = None
    else:
        offsets_gpu = torch.from_numpy(data.train_offsets).to(device)
        sorted_tokens_gpu = torch.from_numpy(data.sorted_history_tokens).to(device)

    model = RecoFoundationTransformerV1(
        num_items=data.num_items,
        embed_dim=args.embed_dim,
        max_len=args.max_len,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        window_size=args.window,
        dropout=args.dropout,
        use_genre_profile=args.genre_profile,
        num_genres=data.num_genres if args.genre_profile else NUM_GENRES,
    ).to(device)
    trainable_params = model.count_trainable_parameters()

    if args.checkpoint_name is not None:
        ckpt_filename = args.checkpoint_name
    elif run_tag:
        ckpt_filename = f"transformer_v1_{args.mode}_seed{args.seed}_{run_tag}.pt"
    else:
        ckpt_filename = f"transformer_v1_{args.mode}_seed{args.seed}.pt"
    checkpoint_path = args.checkpoint_dir / ckpt_filename
    last_checkpoint_path = get_last_checkpoint_path(checkpoint_path)

    val_eval_inputs = data.get_eval_inputs("val", num_eval_users=num_eval_users)
    test_eval_inputs = (
        None
        if args.skip_test_eval
        else data.get_eval_inputs("test", num_eval_users=num_eval_users)
    )

    loss_str = "full_softmax" if args.full_softmax else f"sampled{args.num_negatives}"
    chunk_info = (
        f", chunk_size={args.softmax_chunk_size}" if args.full_softmax else ""
    )
    genre_profile_str = "on" if args.genre_profile else "off"
    tag_info = f", tag={run_tag}" if run_tag else ""
    data_dir_info = "" if default_data else f", data_dir={resolved_data_dir}"
    print(
        f"Mode={args.mode} | device={device} | precision={'bf16' if use_bf16 else 'fp32'} | "
        f"users={data.num_users:,} (eval={num_eval_users:,}) | items={data.num_items:,} | "
        f"trainable_params={trainable_params:,}",
        flush=True,
    )
    print(
        f"Config: dim={args.embed_dim}, max_len={args.max_len}, layers={args.num_layers}, "
        f"heads={args.num_heads}, window={args.window}, genre_profile={genre_profile_str}, "
        f"dropout={args.dropout}, lr={args.lr}, batch_size={args.batch_size}, "
        f"loss={loss_str}{chunk_info}, patience={args.patience}, seed={args.seed}"
        f"{tag_info}{data_dir_info}",
        flush=True,
    )
    print(f"Data directory:       {resolved_data_dir}", flush=True)
    print(f"Best checkpoint path: {checkpoint_path}", flush=True)
    print(f"Last checkpoint path: {last_checkpoint_path}", flush=True)

    overall_peak_mb = 0.0
    prior_elapsed_s = 0.0
    best_val_metrics: dict[str, float] | None = None
    best_epoch = 0
    epochs_no_improve = 0
    global_epoch = 0

    resume_ckpt: dict[str, Any] | None = None
    resumed_stage: str | None = None
    resumed_stage_epoch = 0
    resumed_early_stopped = False

    if args.resume:
        if last_checkpoint_path.is_file():
            resume_ckpt = load_last_checkpoint(last_checkpoint_path)
            validate_resume_data_dir(resume_ckpt, resolved_data_dir)
            if resume_ckpt.get("mode") != args.mode:
                raise ValueError(
                    f"Resume checkpoint mode {resume_ckpt.get('mode')!r} "
                    f"does not match --mode {args.mode!r}"
                )
            if int(resume_ckpt.get("seed", -1)) != args.seed:
                raise ValueError(
                    f"Resume checkpoint seed {resume_ckpt.get('seed')} "
                    f"does not match --seed {args.seed}"
                )
            if bool(resume_ckpt.get("full_softmax", False)) != args.full_softmax:
                raise ValueError(
                    f"Resume checkpoint full_softmax={resume_ckpt.get('full_softmax', False)} "
                    f"does not match --full-softmax={args.full_softmax}"
                )
            if bool(resume_ckpt.get("genre_profile", False)) != args.genre_profile:
                raise ValueError(
                    f"Resume checkpoint genre_profile={resume_ckpt.get('genre_profile', False)} "
                    f"does not match --genre-profile={args.genre_profile}"
                )
            if str(resume_ckpt.get("run_tag", "")) != run_tag:
                raise ValueError(
                    f"Resume checkpoint run_tag={resume_ckpt.get('run_tag', '')!r} "
                    f"does not match --run-tag={run_tag!r}"
                )
            if resume_ckpt.get("model_config") != model.config_dict():
                raise ValueError(
                    f"Resume checkpoint model_config {resume_ckpt.get('model_config')} "
                    f"does not match current model config {model.config_dict()}"
                )
            model.load_state_dict(resume_ckpt["model_state_dict"])
            resumed_stage = str(resume_ckpt["stage"])
            resumed_stage_epoch = int(resume_ckpt["stage_epoch"])
            global_epoch = int(resume_ckpt["global_epoch"])
            best_epoch = int(resume_ckpt["best_epoch"])
            best_val_metrics = resume_ckpt["best_val_metrics"]
            epochs_no_improve = int(resume_ckpt["epochs_no_improve"])
            resumed_early_stopped = bool(resume_ckpt.get("early_stopped", False))
            overall_peak_mb = float(resume_ckpt.get("overall_peak_mb", 0.0))
            prior_elapsed_s = float(resume_ckpt.get("elapsed_runtime_s", 0.0))
            print(
                f"Resumed from {last_checkpoint_path}: stage={resumed_stage}, "
                f"completed epoch={resumed_stage_epoch} (global={global_epoch}), "
                f"best_epoch={best_epoch}, patience={epochs_no_improve}/{args.patience}.",
                flush=True,
            )
        else:
            print(
                f"No resume file found at {last_checkpoint_path}; starting fresh.",
                flush=True,
            )

    if args.mode == "multiscale":
        if resumed_stage == "stage2":
            stage1_start_epoch = args.stage1_epochs + 1
        elif resumed_stage == "stage1":
            stage1_start_epoch = resumed_stage_epoch + 1
        else:
            stage1_start_epoch = 1

        if stage1_start_epoch <= args.stage1_epochs:
            genre_map, token_genres_np = load_genre_mapping(
                genre_map_path=args.genre_map_path,
                token_genres_path=args.token_genres_path,
                items_path=resolved_data_dir / "items.parquet",
            )
            if len(token_genres_np) != data.num_items + 1:
                raise ValueError(
                    f"token_genres length {len(token_genres_np)} does not match "
                    f"data.num_items + 1 ({data.num_items + 1}) for {resolved_data_dir}"
                )
            num_genres = int(genre_map["num_genres"])
            token_genres_gpu = torch.from_numpy(token_genres_np.astype(np.int64)).to(
                device
            )

            genre_head = nn.Linear(args.embed_dim, num_genres).to(device)
            nn.init.normal_(genre_head.weight, mean=0.0, std=0.02)
            nn.init.zeros_(genre_head.bias)
            stage1_params = sum(
                p.numel() for p in genre_head.parameters() if p.requires_grad
            )
            print(
                f"Stage 1 (genre prediction): epochs={stage1_start_epoch}..{args.stage1_epochs}, "
                f"num_genres={num_genres}, temp_genre_head_params={stage1_params:,}",
                flush=True,
            )

            stage1_optimizer = torch.optim.Adam(
                list(model.parameters()) + list(genre_head.parameters()),
                lr=args.lr,
                fused=(device.type == "cuda"),
            )
            if resume_ckpt is not None and resumed_stage == "stage1":
                if resume_ckpt.get("genre_head_state_dict") is None:
                    raise ValueError(
                        "Stage 1 resume checkpoint is missing genre_head_state_dict"
                    )
                genre_head.load_state_dict(resume_ckpt["genre_head_state_dict"])
                stage1_optimizer.load_state_dict(resume_ckpt["optimizer_state_dict"])
                restore_rng_states(resume_ckpt["rng_states"])

            val_score_fn = make_item_score_fn(
                model,
                data,
                split="val",
                max_len=args.max_len,
                device=device,
                use_bf16=use_bf16,
            )

            val_metrics: dict[str, float] | None = None
            for s1_epoch in range(stage1_start_epoch, args.stage1_epochs + 1):
                global_epoch += 1
                ep_t0 = time.perf_counter()
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)

                avg_loss, seqs_per_sec, steps_run = run_genre_epoch(
                    model,
                    genre_head,
                    stage1_optimizer,
                    data,
                    token_genres_gpu,
                    batch_size=args.batch_size,
                    max_len=args.max_len,
                    seed=args.seed,
                    epoch_seed_offset=global_epoch,
                    device=device,
                    use_bf16=use_bf16,
                    max_steps=args.max_steps_per_epoch,
                )

                model.eval()
                genre_head.eval()
                val_genre_acc = evaluate_val_genre_accuracy(
                    model,
                    genre_head,
                    data,
                    token_genres_gpu,
                    max_len=args.max_len,
                    device=device,
                    use_bf16=use_bf16,
                    batch_size=args.eval_batch_size,
                    num_eval_users=num_eval_users,
                )
                val_metrics = evaluate_ranking(
                    val_score_fn,
                    val_eval_inputs["targets"],
                    val_eval_inputs["history_offsets"],
                    val_eval_inputs["history_tokens"],
                    batch_size=args.eval_batch_size,
                    k=10,
                )

                ep_peak_mb = peak_gpu_mb(device)
                overall_peak_mb = max(overall_peak_mb, ep_peak_mb)
                ep_time = time.perf_counter() - ep_t0

                save_last_checkpoint(
                    last_checkpoint_path,
                    model,
                    stage1_optimizer,
                    mode=args.mode,
                    seed=args.seed,
                    stage="stage1",
                    stage_epoch=s1_epoch,
                    global_epoch=global_epoch,
                    best_epoch=best_epoch,
                    best_val_metrics=best_val_metrics,
                    epochs_no_improve=epochs_no_improve,
                    early_stopped=False,
                    overall_peak_mb=overall_peak_mb,
                    elapsed_runtime_s=prior_elapsed_s + (time.perf_counter() - t_start),
                    trainable_params=trainable_params,
                    full_softmax=args.full_softmax,
                    genre_profile=args.genre_profile,
                    run_tag=run_tag,
                    data_dir=resolved_data_dir,
                    genre_head=genre_head,
                )

                print(
                    f"Stage 1 Epoch {s1_epoch:2d}/{args.stage1_epochs} (steps={steps_run}) | "
                    f"genre_loss={avg_loss:.4f} | val_genre_acc={val_genre_acc:.4f} | "
                    f"val HR@10={val_metrics['hr@10']:.5f} NDCG@10={val_metrics['ndcg@10']:.5f} "
                    f"MRR@10={val_metrics['mrr@10']:.5f} | {seqs_per_sec:.1f} seq/s | "
                    f"peak_gpu={ep_peak_mb:.1f} MiB | {ep_time:.1f}s",
                    flush=True,
                )

            # Remove the temporary genre head before Stage 2; shared trunk keeps its Stage 1 weights.
            del genre_head
            del stage1_optimizer
            if args.stage2_epochs == 0 and val_metrics is not None:
                best_val_metrics = val_metrics
                best_epoch = global_epoch
                save_checkpoint(
                    checkpoint_path,
                    model,
                    mode=args.mode,
                    seed=args.seed,
                    best_epoch=best_epoch,
                    best_val_metrics=best_val_metrics,
                    trainable_params=trainable_params,
                    full_softmax=args.full_softmax,
                    genre_profile=args.genre_profile,
                    run_tag=run_tag,
                    data_dir=resolved_data_dir,
                )
        elif resume_ckpt is not None and resumed_stage == "stage1":
            # Stage 1 had already completed; restore RNG state before starting Stage 2 fresh.
            restore_rng_states(resume_ckpt["rng_states"])

    item_epochs = args.epochs if args.mode == "direct" else args.stage2_epochs
    stage_key = "direct" if args.mode == "direct" else "stage2"
    stage_label = "Direct" if args.mode == "direct" else "Stage 2"
    if resumed_stage == stage_key:
        item_start_epoch = resumed_stage_epoch + 1
    else:
        item_start_epoch = 1

    if item_epochs > 0 and not resumed_early_stopped and item_start_epoch <= item_epochs:
        print(
            f"{stage_label} (item prediction): epochs={item_start_epoch}..{item_epochs}, "
            f"patience={args.patience}",
            flush=True,
        )
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=args.lr,
            fused=(device.type == "cuda"),
        )
        if resume_ckpt is not None and resumed_stage == stage_key:
            optimizer.load_state_dict(resume_ckpt["optimizer_state_dict"])
            restore_rng_states(resume_ckpt["rng_states"])

        val_score_fn = make_item_score_fn(
            model, data, split="val", max_len=args.max_len, device=device, use_bf16=use_bf16
        )

        for ep in range(item_start_epoch, item_epochs + 1):
            global_epoch += 1
            ep_t0 = time.perf_counter()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)

            avg_loss, seqs_per_sec, steps_run = run_item_epoch(
                model,
                optimizer,
                data,
                offsets_gpu,
                sorted_tokens_gpu,
                batch_size=args.batch_size,
                max_len=args.max_len,
                num_negatives=args.num_negatives,
                full_softmax=args.full_softmax,
                full_softmax_chunk_size=args.softmax_chunk_size,
                seed=args.seed,
                epoch_seed_offset=global_epoch,
                device=device,
                use_bf16=use_bf16,
                max_steps=args.max_steps_per_epoch,
            )

            model.eval()
            val_metrics = evaluate_ranking(
                val_score_fn,
                val_eval_inputs["targets"],
                val_eval_inputs["history_offsets"],
                val_eval_inputs["history_tokens"],
                batch_size=args.eval_batch_size,
                k=10,
            )

            ep_peak_mb = peak_gpu_mb(device)
            overall_peak_mb = max(overall_peak_mb, ep_peak_mb)
            ep_time = time.perf_counter() - ep_t0

            improved = (
                best_val_metrics is None
                or val_metrics["ndcg@10"] > best_val_metrics["ndcg@10"]
            )
            if improved:
                best_val_metrics = val_metrics
                best_epoch = global_epoch
                epochs_no_improve = 0
                save_checkpoint(
                    checkpoint_path,
                    model,
                    mode=args.mode,
                    seed=args.seed,
                    best_epoch=best_epoch,
                    best_val_metrics=best_val_metrics,
                    trainable_params=trainable_params,
                    full_softmax=args.full_softmax,
                    genre_profile=args.genre_profile,
                    run_tag=run_tag,
                    data_dir=resolved_data_dir,
                )
                marker = " *best*"
            else:
                epochs_no_improve += 1
                marker = ""

            early_stopped = epochs_no_improve >= args.patience
            save_last_checkpoint(
                last_checkpoint_path,
                model,
                optimizer,
                mode=args.mode,
                seed=args.seed,
                stage=stage_key,
                stage_epoch=ep,
                global_epoch=global_epoch,
                best_epoch=best_epoch,
                best_val_metrics=best_val_metrics,
                epochs_no_improve=epochs_no_improve,
                early_stopped=early_stopped,
                overall_peak_mb=overall_peak_mb,
                elapsed_runtime_s=prior_elapsed_s + (time.perf_counter() - t_start),
                trainable_params=trainable_params,
                full_softmax=args.full_softmax,
                genre_profile=args.genre_profile,
                run_tag=run_tag,
                data_dir=resolved_data_dir,
            )

            print(
                f"{stage_label} Epoch {ep:2d}/{item_epochs} (global={global_epoch:2d}, steps={steps_run}) | "
                f"loss={avg_loss:.4f} | val HR@10={val_metrics['hr@10']:.5f} "
                f"NDCG@10={val_metrics['ndcg@10']:.5f} MRR@10={val_metrics['mrr@10']:.5f} | "
                f"{seqs_per_sec:.1f} seq/s | peak_gpu={ep_peak_mb:.1f} MiB | "
                f"{ep_time:.1f}s{marker}",
                flush=True,
            )

            if early_stopped:
                print(
                    f"Early stopping at {stage_label} epoch {ep} "
                    f"(best global epoch {best_epoch}, patience {args.patience}).",
                    flush=True,
                )
                break

    if best_val_metrics is None or not checkpoint_path.is_file():
        raise RuntimeError("Training finished without producing a checkpoint.")

    # Reload best checkpoint from disk into a fresh model instance for final evaluation.
    reloaded_model, ckpt = load_checkpoint(checkpoint_path, device)
    print(
        f"Reloaded best checkpoint from {checkpoint_path} "
        f"(best_epoch={ckpt['best_epoch']}, params={ckpt['trainable_params']:,}).",
        flush=True,
    )

    if args.verify_reload:
        reload_val_score_fn = make_item_score_fn(
            reloaded_model,
            data,
            split="val",
            max_len=args.max_len,
            device=device,
            use_bf16=use_bf16,
        )
        reload_val_metrics = evaluate_ranking(
            reload_val_score_fn,
            val_eval_inputs["targets"],
            val_eval_inputs["history_offsets"],
            val_eval_inputs["history_tokens"],
            batch_size=args.eval_batch_size,
            k=10,
        )
        ndcg_diff = abs(reload_val_metrics["ndcg@10"] - best_val_metrics["ndcg@10"])
        if ndcg_diff > 1e-6:
            raise AssertionError(
                f"Reloaded validation NDCG@10 mismatch: "
                f"{reload_val_metrics['ndcg@10']:.8f} vs {best_val_metrics['ndcg@10']:.8f}"
            )
        print(
            f"Reload verification passed: val NDCG@10={reload_val_metrics['ndcg@10']:.6f} "
            f"(diff={ndcg_diff:.2e}).",
            flush=True,
        )

    test_metrics: dict[str, float] | None = None
    if not args.skip_test_eval:
        assert test_eval_inputs is not None
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        test_score_fn = make_item_score_fn(
            reloaded_model,
            data,
            split="test",
            max_len=args.max_len,
            device=device,
            use_bf16=use_bf16,
        )
        test_metrics = evaluate_ranking(
            test_score_fn,
            test_eval_inputs["targets"],
            test_eval_inputs["history_offsets"],
            test_eval_inputs["history_tokens"],
            extra_history_tokens=test_eval_inputs["extra_history_tokens"],
            batch_size=args.eval_batch_size,
            k=10,
        )
        overall_peak_mb = max(overall_peak_mb, peak_gpu_mb(device))

    total_runtime = prior_elapsed_s + (time.perf_counter() - t_start)

    is_full_run = (
        args.max_users is None
        and args.eval_users is None
        and args.max_steps_per_epoch is None
        and args.train_user_frac is None
    )
    key_settings = build_key_settings(args, use_bf16=use_bf16, run_tag=run_tag)

    print(f"\n=== Transformer v1 ({args.mode}) Summary ===", flush=True)
    print(f"Date:             {datetime.date.today().isoformat()}")
    print(f"Trainable params: {trainable_params:,}")
    print(f"Key settings:     {key_settings}")
    print(f"Best epoch:       {best_epoch}")
    print(
        f"Validation:       HR@10={best_val_metrics['hr@10']:.6f}, "
        f"NDCG@10={best_val_metrics['ndcg@10']:.6f}, "
        f"MRR@10={best_val_metrics['mrr@10']:.6f}"
    )
    if test_metrics is not None:
        print(
            f"Test:             HR@10={test_metrics['hr@10']:.6f}, "
            f"NDCG@10={test_metrics['ndcg@10']:.6f}, "
            f"MRR@10={test_metrics['mrr@10']:.6f}"
        )
    else:
        print("Test:             skipped (--skip-test-eval)")
    print(f"Runtime:          {total_runtime:.1f}s")
    print(f"Peak GPU memory:  {overall_peak_mb:.1f} MiB ({overall_peak_mb / 1024.0:.2f} GiB)")
    print(f"Checkpoint:       {checkpoint_path}")

    is_custom_results_file = (
        args.results_file_explicit
        and args.results_file.resolve() != DEFAULT_RESULTS_PATH.resolve()
    )
    should_write_results = (not args.no_write_results) and (
        (is_full_run and test_metrics is not None) or is_custom_results_file
    )
    if should_write_results:
        row = {
            "mode": args.mode,
            "seed": args.seed,
            "run_tag": run_tag,
            "key_settings": key_settings,
            "trainable_params": trainable_params,
            "best_epoch": best_epoch,
            "val_hr10": best_val_metrics["hr@10"],
            "val_ndcg10": best_val_metrics["ndcg@10"],
            "val_mrr10": best_val_metrics["mrr@10"],
            "test_hr10": test_metrics["hr@10"] if test_metrics is not None else None,
            "test_ndcg10": test_metrics["ndcg@10"] if test_metrics is not None else None,
            "test_mrr10": test_metrics["mrr@10"] if test_metrics is not None else None,
            "runtime_s": total_runtime,
            "peak_gpu_mb": overall_peak_mb,
            "checkpoint_path": str(checkpoint_path),
        }
        update_results_markdown(
            args.results_file,
            row,
            data_dir=resolved_data_dir,
            num_users=data.num_users,
            num_items=data.num_items,
        )
        print(f"Updated results table at {args.results_file}", flush=True)


if __name__ == "__main__":
    main()
