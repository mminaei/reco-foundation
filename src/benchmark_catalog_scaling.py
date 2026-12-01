"""Part 17 Axis 1: Catalog scaling benchmark for brute-force GPU retrieval.

Measures batch-size-1 GPU retrieval latency (dot product + top-10 selection,
history masking excluded) and embedding table memory footprint across catalog
sizes 59,047 (real Part 8 embeddings), 250,000, 1,000,000, and 5,000,000 items.

Methodology matches Part 9 Stage 1:
- 500 randomly sampled timed users + 50 separate warmup users (seed=42)
- 3 joint warmup passes over warmup users across all catalog sizes
- Interleaved user-by-user execution with alternating size order
- torch.cuda.synchronize() bracketing each timed call with time.perf_counter()
- Reports p50, p90, p99, and mean latency in ms, plus memory footprint
"""

from __future__ import annotations

import argparse
import json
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

DEFAULT_ARTIFACT_DIR = (
    Path(__file__).resolve().parent.parent
    / "artifacts"
    / "embeddings"
    / "fullattn_fullsoftmax_seed43_20261124"
)
DEFAULT_CATALOG_SIZES = (59_047, 250_000, 1_000_000, 5_000_000)
DEFAULT_WARMUP_USERS = 50
DEFAULT_TIMED_USERS = 500
DEFAULT_WARMUP_PASSES = 3
DEFAULT_SEED = 42
DEFAULT_NOISE_STD = 1e-3
DEFAULT_TOP_K = 10
CROSSOVER_TARGET_MS = 10.0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--artifact-dir",
        type=Path,
        default=DEFAULT_ARTIFACT_DIR,
        help="Path to Part 8 embedding artifact directory.",
    )
    parser.add_argument(
        "--catalog-sizes",
        type=int,
        nargs="+",
        default=list(DEFAULT_CATALOG_SIZES),
        help="Catalog sizes to benchmark (default: 59047 250000 1000000 5000000).",
    )
    parser.add_argument(
        "--warmup-users",
        type=int,
        default=DEFAULT_WARMUP_USERS,
        help="Number of separate warmup users (default: 50).",
    )
    parser.add_argument(
        "--timed-users",
        type=int,
        default=DEFAULT_TIMED_USERS,
        help="Number of timed users (default: 500).",
    )
    parser.add_argument(
        "--warmup-passes",
        type=int,
        default=DEFAULT_WARMUP_PASSES,
        help="Number of joint warmup passes over warmup users (default: 3).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="Random seed for user sampling and synthetic catalog noise (default: 42).",
    )
    parser.add_argument(
        "--noise-std",
        type=float,
        default=DEFAULT_NOISE_STD,
        help="Gaussian noise std added to tiled synthetic catalogs (default: 1e-3).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        help="Top-K selection size (default: 10).",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to write full benchmark results as JSON.",
    )
    return parser.parse_args(argv)


def build_catalog_tensor(
    base_item_emb: np.ndarray,
    target_size: int,
    *,
    device: torch.device,
    noise_std: float,
    seed: int,
) -> torch.Tensor:
    """Build a (target_size, dim) float32 GPU tensor from real item embeddings.

    When target_size == len(base_item_emb), returns the exact unmodified Part 8
    embeddings. For larger sizes, tiles the real embeddings to target_size and
    adds small Gaussian noise N(0, noise_std^2) in float32 so no exact
    duplicate rows exist.
    """
    real_n, dim = base_item_emb.shape
    if target_size < 1:
        raise ValueError(f"target_size must be positive, got {target_size}")
    if target_size == real_n:
        return torch.from_numpy(np.ascontiguousarray(base_item_emb, dtype=np.float32)).to(
            device
        )

    repeats = (target_size + real_n - 1) // real_n
    base_t = torch.from_numpy(np.ascontiguousarray(base_item_emb, dtype=np.float32)).to(
        device
    )
    tiled = base_t.repeat(repeats, 1)[:target_size].contiguous()
    del base_t

    gen = torch.Generator(device=device)
    gen.manual_seed(seed + target_size)
    noise = torch.empty_like(tiled)
    noise.normal_(mean=0.0, std=noise_std, generator=gen)
    tiled.add_(noise)
    del noise
    return tiled


def summarize_ms(samples_ms: list[float]) -> dict[str, float]:
    arr = np.asarray(samples_ms, dtype=np.float64)
    return {
        "p50_ms": float(np.percentile(arr, 50)),
        "p90_ms": float(np.percentile(arr, 90)),
        "p99_ms": float(np.percentile(arr, 99)),
        "mean_ms": float(arr.mean()),
        "min_ms": float(arr.min()),
        "max_ms": float(arr.max()),
    }


def estimate_crossover(
    sizes: list[int],
    p50s: list[float],
    target_ms: float = CROSSOVER_TARGET_MS,
) -> dict[str, Any]:
    """Estimate catalog size where p50 crosses target_ms.

    Uses piecewise linear interpolation if bracketed by measured points, or
    linear extrapolation from the largest two measured points if target_ms lies
    above the largest measured p50.
    """
    pairs = sorted(zip(sizes, p50s), key=lambda x: x[0])
    for i in range(len(pairs) - 1):
        n0, t0 = pairs[i]
        n1, t1 = pairs[i + 1]
        if t0 <= target_ms <= t1 and t1 > t0:
            frac = (target_ms - t0) / (t1 - t0)
            est_n = n0 + frac * (n1 - n0)
            return {
                "method": "linear_interpolation",
                "bracket_sizes": [n0, n1],
                "bracket_p50_ms": [t0, t1],
                "target_ms": target_ms,
                "estimated_catalog_size": float(est_n),
            }

    # Extrapolate from largest two points if above max measured latency
    (n0, t0), (n1, t1) = pairs[-2], pairs[-1]
    slope = (t1 - t0) / (n1 - n0)
    if slope <= 0:
        return {
            "method": "indeterminate",
            "target_ms": target_ms,
            "estimated_catalog_size": None,
        }
    est_n = n1 + (target_ms - t1) / slope
    return {
        "method": "linear_extrapolation",
        "bracket_sizes": [n0, n1],
        "bracket_p50_ms": [t0, t1],
        "target_ms": target_ms,
        "estimated_catalog_size": float(est_n),
    }


@torch.no_grad()
def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for Axis 1 catalog scaling benchmark.")
    device = torch.device("cuda")

    artifact_dir = Path(args.artifact_dir).expanduser().resolve()
    item_emb_path = artifact_dir / "item_embeddings.npy"
    user_emb_path = artifact_dir / "user_embeddings.npy"
    if not item_emb_path.is_file() or not user_emb_path.is_file():
        raise FileNotFoundError(
            f"Expected item_embeddings.npy and user_embeddings.npy in {artifact_dir}"
        )

    item_emb_np = np.load(item_emb_path)
    user_emb_np = np.load(user_emb_path)
    if item_emb_np.dtype != np.float32 or user_emb_np.dtype != np.float32:
        raise ValueError(
            f"Expected float32 embeddings, got item={item_emb_np.dtype}, user={user_emb_np.dtype}"
        )
    num_real_items, dim = item_emb_np.shape
    num_users, u_dim = user_emb_np.shape
    if u_dim != dim:
        raise ValueError(f"Dimension mismatch: item={dim}, user={u_dim}")

    total_needed = args.warmup_users + args.timed_users
    rng = np.random.default_rng(args.seed)
    sampled_users = rng.choice(num_users, size=total_needed, replace=False)
    warmup_users = torch.from_numpy(
        np.ascontiguousarray(user_emb_np[sampled_users[: args.warmup_users]], dtype=np.float32)
    ).to(device)
    timed_users = torch.from_numpy(
        np.ascontiguousarray(user_emb_np[sampled_users[args.warmup_users :]], dtype=np.float32)
    ).to(device)

    catalog_sizes = [int(n) for n in args.catalog_sizes]
    catalogs: dict[int, torch.Tensor] = {}
    memory_stats: dict[int, dict[str, Any]] = {}

    for n in catalog_sizes:
        tensor = build_catalog_tensor(
            item_emb_np,
            n,
            device=device,
            noise_std=args.noise_std,
            seed=args.seed,
        )
        catalogs[n] = tensor
        size_bytes = int(tensor.numel() * tensor.element_size())
        memory_stats[n] = {
            "num_items": n,
            "embed_dim": dim,
            "dtype": "float32",
            "bytes": size_bytes,
            "mib": size_bytes / (1024.0 ** 2),
            "gib": size_bytes / (1024.0 ** 3),
            "gb_decimal": size_bytes / 1e9,
            "synthetic": n != num_real_items,
        }

    torch.cuda.synchronize(device)

    def retrieve_topk(table: torch.Tensor, u_vec: torch.Tensor) -> torch.Tensor:
        dots = torch.mv(table, u_vec)
        return torch.topk(dots, k=args.top_k, largest=True, sorted=True).indices

    # Joint warmup across all catalog sizes so kernels and GPU clocks stabilize together.
    for _ in range(args.warmup_passes):
        for i in range(args.warmup_users):
            u_vec = warmup_users[i]
            for n in catalog_sizes:
                _ = retrieve_topk(catalogs[n], u_vec)
    torch.cuda.synchronize(device)

    # Interleaved timed measurement with alternating order across users.
    timings_ms: dict[int, list[float]] = {n: [] for n in catalog_sizes}
    forward_order = list(catalog_sizes)
    reverse_order = list(reversed(catalog_sizes))

    for i in range(args.timed_users):
        u_vec = timed_users[i]
        order = forward_order if (i % 2 == 0) else reverse_order
        for n in order:
            table = catalogs[n]
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            _ = retrieve_topk(table, u_vec)
            torch.cuda.synchronize(device)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            timings_ms[n].append(elapsed_ms)

    rows: list[dict[str, Any]] = []
    for n in catalog_sizes:
        stats = summarize_ms(timings_ms[n])
        rows.append(
            {
                **memory_stats[n],
                **stats,
            }
        )

    crossover = estimate_crossover(
        [r["num_items"] for r in rows],
        [r["p50_ms"] for r in rows],
        target_ms=CROSSOVER_TARGET_MS,
    )

    result: dict[str, Any] = {
        "device_name": torch.cuda.get_device_name(device),
        "torch_version": torch.__version__,
        "python_version": sys.version.split()[0],
        "artifact_dir": str(artifact_dir),
        "real_catalog_size": num_real_items,
        "embed_dim": dim,
        "dtype": "float32",
        "top_k": args.top_k,
        "history_masking_included": False,
        "batch_size": 1,
        "warmup_users": args.warmup_users,
        "warmup_passes": args.warmup_passes,
        "timed_users": args.timed_users,
        "seed": args.seed,
        "noise_std": args.noise_std,
        "rows": rows,
        "crossover_10ms_p50": crossover,
    }
    return result


def main() -> None:
    args = parse_args()
    result = run_benchmark(args)

    print(
        f"Device: {result['device_name']} | PyTorch: {result['torch_version']} | "
        f"dim={result['embed_dim']}, dtype={result['dtype']}, top_k={result['top_k']}, "
        f"batch_size=1, warmup={result['warmup_users']}x{result['warmup_passes']}, "
        f"timed={result['timed_users']}, history_masking=False",
        flush=True,
    )
    print(
        f"{'Catalog Size':>12} | {'Mem (MiB)':>10} | {'Mem (GiB)':>9} | "
        f"{'p50 (ms)':>9} | {'p90 (ms)':>9} | {'p99 (ms)':>9} | {'Mean (ms)':>9} | Source",
        flush=True,
    )
    print("-" * 96, flush=True)
    for r in result["rows"]:
        src = f"tiled+N(0,{result['noise_std']})" if r["synthetic"] else "real Part 8"
        print(
            f"{r['num_items']:>12,} | {r['mib']:>10.2f} | {r['gib']:>9.3f} | "
            f"{r['p50_ms']:>9.3f} | {r['p90_ms']:>9.3f} | {r['p99_ms']:>9.3f} | "
            f"{r['mean_ms']:>9.3f} | {src}",
            flush=True,
        )

    co = result["crossover_10ms_p50"]
    print(
        f"\n10 ms p50 crossover ({co['method']}): "
        f"{co['estimated_catalog_size']:,.0f} items "
        f"(bracket={co.get('bracket_sizes')}, p50={co.get('bracket_p50_ms')})",
        flush=True,
    )

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote JSON results to {args.json_out}", flush=True)


if __name__ == "__main__":
    main()
