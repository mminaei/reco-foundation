# Part 17: Scaling Study (Catalog Size and Training Data)

Scaling analysis of the winning RecoFoundation configuration (`fullattn_fullsoftmax`, direct mode, seed `43`, 20,777,216 trainable parameters) under frozen **Protocol A** on MovieLens 25M (`59,047` real items, `162,541` total users, `src/metrics.py` full-catalog evaluation).

- **Date:** 2026-12-01
- **Hardware / Software:** `NVIDIA GeForce RTX 5080 Laptop GPU` (16 GiB VRAM), PyTorch `2.11.0+cu128`, Python `3.12.16`
- **Axis 1 Script:** [`src/benchmark_catalog_scaling.py`](../src/benchmark_catalog_scaling.py)
- **Axis 2 Scripts:** [`src/dataset.py`](../src/dataset.py), [`src/train_v1.py`](../src/train_v1.py)
- **Reference Part 8 Artifact:** `artifacts/embeddings/fullattn_fullsoftmax_seed43_20261124/` (`item_embeddings.npy`, `user_embeddings.npy`)
- **Reference 100% Run (reused, not retrained):** [`results/transformer_v1.md`](transformer_v1.md) (rung 2, `transformer_v1_direct_seed43_fullattn_fullsoftmax.pt`)

---

## Axis 1: Catalog Size Scaling of Brute-Force Retrieval

### Methodology & Synthetic Catalog Construction

Batch-size-1 GPU retrieval latency (`torch.mv(item_table, user_vec)` + `torch.topk(scores, k=10, largest=True, sorted=True)`, **history masking excluded**, `float32`, `dim=256`) was measured following Part 9 Stage 1's protocol:

- **Users:** `500` randomly sampled timed users + `50` separate warmup users (`seed=42`, sampled without replacement from `162,541` Part 8 `user_embeddings.npy` rows).
- **Warmup & interleaving:** All four catalog tables (`6.02 GiB` combined) remained resident in GPU VRAM simultaneously. After `3` joint warmup passes over the `50` warmup users across all four catalog sizes, timed calls were interleaved user-by-user with alternating catalog order (`[59,047 -> 5M]` on even users, `[5M -> 59,047]` on odd users) so every size ran under the same GPU boost clock and thermal regime.
- **Timing:** Each call was bracketed by `torch.cuda.synchronize()` and timed with `time.perf_counter()`.
- **Synthetic catalog construction:** The `59,047` point uses the exact unmodified Part 8 `item_embeddings.npy` (`float32`, `(59047, 256)`). The `250,000`, `1,000,000`, and `5,000,000` catalogs were constructed by tiling the real Part 8 item embeddings to the target row count and adding independent Gaussian noise `N(0, 1e-3^2)` in `float32` (`seed = 42 + N`) so that no exact duplicate rows exist. Quality metrics are not involved in Axis 1.

### Latency and Memory Footprint Table

| Catalog Size (Items) | Source | Table Memory (MiB) | Table Memory (GiB) | Latency p50 (ms) | Latency p90 (ms) | Latency p99 (ms) | Latency Mean (ms) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `59,047` | Real Part 8 embeddings | `57.66` | `0.056` | `0.332` | `0.373` | `0.425` | `0.339` |
| `250,000` | Tiled + `N(0, 1e-3^2)` | `244.14` | `0.238` | `0.625` | `0.670` | `0.719` | `0.629` |
| `1,000,000` | Tiled + `N(0, 1e-3^2)` | `976.56` | `0.954` | `1.716` | `1.766` | `1.832` | `1.716` |
| `5,000,000` | Tiled + `N(0, 1e-3^2)` | `4,882.81` | `4.768` | `7.443` | `7.552` | `7.653` | `7.429` |

### 10 ms p50 Crossover Statement

Between `1,000,000` and `5,000,000` items, batch-1 brute-force GPU retrieval is firmly in the linear memory-bandwidth-bound regime (`+5.727 ms` for `+4,000,000` items, or `1.432 ms` per million `float32` dim-256 items, corresponding to `~715 GB/s` effective read bandwidth on the RTX 5080 Laptop GPU). Linearly extrapolating this measured linear regime (`p50 = 1.716 ms` at `1M` and `7.443 ms` at `5M`) places the **10 ms p50 crossover at `~6.79M` items (`6,786,019` items)**, where the raw `float32` embedding table alone also occupies **`6.47 GiB`** (`6,627 MiB`) of VRAM.

**Implication:** On a single GPU, exact brute-force dot-product retrieval is sub-millisecond at MovieLens scale (`0.332 ms` p50 at `59k`, `0.625 ms` at `250k`) and remains practical at `1M` items (`1.716 ms` p50). Around **`~6.8M` items** (and even earlier if history masking, multi-tenant batching, CPU serving, or stricter tail-latency SLOs are included), brute-force scanning crosses `10 ms` p50—**the point where an approximate nearest neighbor (ANN) index (e.g., HNSW, IVF-PQ, or ScaNN) stops being optional** and becomes mandatory to keep Stage 1 retrieval within interactive serving budgets.

---

## Axis 2: Training Data Scaling (25%, 50%, 100%)

### No-Op Flag Verification

Added default-off `--train-user-frac` (default `None`) and `--frac-seed` (default `42`) to [`src/dataset.py`](../src/dataset.py) (`SequenceData.load`) and [`src/train_v1.py`](../src/train_v1.py). When `--train-user-frac` is omitted, the subsampling branch is skipped completely (zero RNG calls, zero table slicing) and `is_full_run` requires `train_user_frac is None` so subsampled runs never overwrite `results/transformer_v1.md`.

Verified directly on Protocol A (`~/data/movielens/processed`):
- `parse_args(["--mode", "direct"]).train_user_frac is None` and `frac_seed == 42`.
- Default `SequenceData.load()` (flag absent) loaded all **`162,541` users**, **`59,047` items**, and **`24,675,013` train events**, matching `train_user_frac=1.0` byte-for-byte across all 9 arrays (`train_offsets`, `train_tokens`, `train_ratings`, `train_gap_buckets`, `val_tokens`, `val_ratings`, `val_gap_buckets`, `test_tokens`, `sorted_history_tokens`; `sha256` prefix `569dbd388fbd711e`).
- Subsampled loads kept exact user counts (`40,635` users / `6,176,127` train events at `0.25`; `81,270` users / `12,257,854` train events at `0.50`) with full `59,047`-item catalog and byte-identical per-user train sequences, validation targets, and test targets.
- All `16 / 16` existing tests in [`tests/test_serve.py`](../tests/test_serve.py) pass.

### Training Setup & Results Table

Both new runs used the exact winning rung-2 configuration from [`results/transformer_v1.md`](transformer_v1.md) (`mode=direct`, `seed=43`, `dim=256`, `max_len=500`, `layers=7`, `heads=8`, `window=0`, `genre_profile=off`, `dropout=0.2`, `lr=0.001`, `batch_size=64`, `loss=full_softmax`, `epochs=50`, `patience=6`, `precision=bf16`, `20,777,216` trainable parameters), evaluated over the full `59,047`-item catalog with frozen [`src/metrics.py`](../src/metrics.py). The `100%` point is **reused from [`results/transformer_v1.md`](transformer_v1.md), not retrained**.

| Data Fraction | Users | Train Events | Best Epoch | Runtime | Val HR@10 | Val NDCG@10 | Val MRR@10 | Test HR@10 | Test NDCG@10 | Test MRR@10 | Source / Notes |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `25%` (`0.25`) | `40,635` | `6,176,127` | `41` (ES @ `47`) | `4,839.8s` | `0.302695` | `0.181899` | `0.144957` | `0.274148` | **`0.166163`** | `0.133179` | New run (`frac_seed=42`, `fullattn_fullsoftmax_frac025`) |
| `50%` (`0.50`) | `81,270` | `12,257,854` | `49` | `10,130.1s` | `0.331352` | `0.200549` | `0.160462` | `0.298339` | **`0.182255`** | `0.146717` | New run (`frac_seed=42`, `fullattn_fullsoftmax_frac050`) |
| `100%` (`1.00`) | `162,541` | `24,675,013` | `50` | `19,895.1s` | `0.348687` | `0.211680` | `0.169642` | `0.315680` | **`0.193148`** | `0.155590` | **Reused, not retrained** (`results/transformer_v1.md`, rung 2) |

- **Checkpoints (local data dir):**
  - `25%`: `~/data/movielens/processed/checkpoints/transformer_v1_direct_seed43_fullattn_fullsoftmax_frac025.pt` (`peak_gpu = 6660.4 MiB`)
  - `50%`: `~/data/movielens/processed/checkpoints/transformer_v1_direct_seed43_fullattn_fullsoftmax_frac050.pt` (`peak_gpu = 6658.3 MiB`)
- **Population disclosure caveat:** Each fraction is evaluated on the validation and test items of the users it trained on (`40,635`, `81,270`, and `162,541` users respectively), so the evaluated user populations differ across points. This curve measures quality versus training data for **in-sample users** (matching how the `100%` Protocol A point was produced), rather than zero-shot generalization to a fixed held-out user set.

---

## Findings

1. **What the last doubling of data bought (diminishing, but still strong returns):** Doubling users from `25% -> 50%` (`40,635 -> 81,270`) lifted test NDCG@10 by **`+0.016092`** (`0.166163 -> 0.182255`, `+9.68%` relative). The last doubling from `50% -> 100%` (`81,270 -> 162,541`) lifted test NDCG@10 by **`+0.010893`** (`0.182255 -> 0.193148`, `+5.98%` relative; `HR@10 +0.017341`, `MRR@10 +0.008873`)—retaining `67.7%` of the prior doubling's absolute gain at `~2x` wall-clock cost (`10,130.1s -> 19,895.1s`). The `25%` run early-stopped at epoch `47` (best epoch `41`), whereas `50%` and `100%` were still reaching new validation highs at epochs `49` and `50`, indicating the 20.8M-parameter backbone is **not yet data-saturated** at full MovieLens 25M scale.
2. **When retrieval architecture must change:** Brute-force GPU dot-product retrieval scales cleanly and linearly with catalog size (`0.332 ms` at `59k`, `0.625 ms` at `250k`, `1.716 ms` at `1M`, `7.443 ms` at `5M` p50), crossing **`10 ms` p50 at `~6.79M` items** (`~6.47 GiB` `float32` embedding table). Exact GPU scans are therefore simpler and faster than ANN for MovieLens-scale and mid-size catalogs up to a few million items, but beyond **`~6.8M` items** (and earlier under CPU serving, multi-request load, or tighter latency SLOs) an ANN index becomes a hard architectural requirement rather than an optional optimization.
