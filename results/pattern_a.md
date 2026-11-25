# Part 9: Pattern A (Embeddings as Features in a Downstream Ranker)

Two-stage cascade evaluation of Netflix integration Pattern 1 (Pattern A) on MovieLens 25M under **Protocol A** (162,541 users, 59,047 item tokens, token 0 reserved for padding, leave-one-out by time, frozen `src/metrics.py` full-catalog evaluation with history masking).

- **Date:** 2026-11-25
- **Script:** `src/pattern_a_ranker.py`
- **Embedding Artifact (sole feature source):** `artifacts/embeddings/fullattn_fullsoftmax_seed43_20261124/` (manifest version `fullattn_fullsoftmax_seed43_20261124`, shapes, dtypes, finiteness, and ID alignment verified before use; Transformer checkpoint never loaded for retrieval, feature generation, or ranker training)
- **Seed:** `42` everywhere
- **Hardware / Software:** `NVIDIA GeForce RTX 5080 Laptop GPU` (16 GB VRAM), PyTorch `2.11.0+cu128`, Python `3.12.16`
- **Test-set discipline:** `test_tokens` touched once, in the final Protocol A evaluation after model selection froze on holdout validation.
- **Total Runtime:** `202.4s` (~3.4 minutes for full Tasks 1–5; standalone interleaved latency verification `9.4s`; well under the 10-minute tmux threshold so no tmux session was required)

## Quality and Latency Comparison (Protocol A, Test, All 162,541 Users)

| Model / Serving Path | Test Recall@500 (Ceiling) | Test HR@10 | Test NDCG@10 | Test MRR@10 | Delta NDCG@10 vs E2E | Latency p50 (ms) | Latency p99 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Transformer end-to-end (restated, sees `train + val`) | — | 0.315680 | 0.193148 | 0.155590 | 0.000000 | 2.899 (3.270*) | 3.274 (3.911*) |
| Stage 1 dot product only (frozen `train`-only embeddings) | 0.841535 | 0.249106 | 0.141367 | 0.108540 | -0.051781 (-26.8%) | 0.475 | 0.618 |
| Cascade + linear ranker (top-500 + 7 scalar features) | 0.841535 | 0.247390 | 0.140473 | 0.107881 | -0.052675 (-27.3%) | — | — |
| Cascade + MLP ranker (top-500 + 768 emb + 7 scalars) | 0.841535 | 0.090353 | 0.059895 | 0.050376 | -0.133253 (-69.0%) | 0.778 | 0.990 |

*Transformer end-to-end test quality is restated from `results/transformer_v1.md` (`transformer_v1_direct_seed43_fullattn_fullsoftmax.pt`, seed 43). Latency columns show batch-size-1 GPU serving latency over 500 users: `2.899 / 3.274 ms` is transformer forward + full-catalog scoring (padded `max_len=500`), while `(3.270* / 3.911* ms)` adds history masking + top-10 selection for an exact output-equivalent comparison against `Cascade + MLP ranker` (`0.778 / 0.990 ms`, which includes Stage 1 dot-product scoring, history masking, top-500 selection, Stage 2 feature assembly/standardization, MLP forward on 500 candidates, and top-10 selection).*

### Stage 1 Retriever Recall@500 Ceiling

Frozen dot product (`user_embeddings @ item_embeddings.T`) over all 59,047 items in chunks of 4,096 users, history masked:

| Split | Masked History | Target | Retriever Recall@500 | Notes |
| --- | --- | --- | ---: | --- |
| Validation | `train_tokens` + padding `0` | `validation_token` | **0.891160** | Stage 1 full-catalog val metrics match manifest (`HR@10=0.348687`, `NDCG@10=0.211680`, `MRR@10=0.169642`); `Val Recall@199 = 0.795018` |
| Test | `train_tokens` + `validation_token` + padding `0` | `test_token` | **0.841535** | Hard upper bound on cascade `HR@10`; drops `4.96` percentage points vs validation due to 1-event embedding staleness |

## Learned Linear Ranker Coefficients

Fit by exact float64 Newton-Raphson (IRLS) logistic regression in PyTorch on the `39,203,037` standardized ranker-train pairs (`9` iterations, `3.04s`, converged to `grad_norm = 1.50e-15`, `train_bce = 0.023333`, `8` parameters):

| Feature | Standardized Coef | Ranker-Train Mean | Ranker-Train Std | Interpretation |
| --- | ---: | ---: | ---: | --- |
| `dot` | **+3.796008** | 2.57566 | 7.00422 | Dominant signal; raw foundation-model inner product |
| `cosine` | **-0.832175** | 0.09370 | 0.15449 | Negative partial adjustment controlling for `dot` (since `dot = cosine * user_norm * item_norm`) |
| `item_log_popularity` | **+0.409183** | 7.31203 | 2.99380 | Strong positive prior separating positives from tail random negatives |
| `item_norm` | **+0.151574** | 5.00006 | 1.15439 | Modest positive weight on item embedding magnitude |
| `user_norm` | **-0.697706** | 7.92141 | 1.24023 | User-constant calibration term across users (cancels within a user's candidate list) |
| `user_event_count` | **+0.163039** | 126.65009 | 135.43442 | User-constant calibration term across users (cancels within a user's candidate list) |
| `genre_match` | **+0.061268** | 0.29151 | 0.14628 | Small residual positive signal beyond what embeddings already capture |
| `intercept` | **-7.132147** | — | — | Reflects `1:256` positive-to-negative class prior |

On the 10,000 holdout users, the linear ranker achieves `HR@10 = 0.342400`, `NDCG@10 = 0.210683`, `MRR@10 = 0.170191` on both the 257-item holdout set and top-500 validation candidates (vs raw dot `0.353700 / 0.216347 / 0.174140`), and on full-catalog test it preserves `99.4%` of Stage 1 NDCG@10 (`0.140473` vs `0.141367`). The small `-0.000894` dip relative to raw dot product arises because pointwise BCE with 57 tail random negatives upweights `item_log_popularity` (`+0.409`) to separate positives from random tail items, slightly nudging popular hard negatives above more personalized top-10 matches.

## Feature List

All 7 scalar features are computed strictly from the Part 8 artifact and `train`-split metadata (never `validation_token` or `test_token`), and standardized using mean and standard deviation fit exclusively on the `39,203,037` ranker-train pairs:

1. **`dot`**: `user_emb · item_emb` (raw `float32` inner product from the Part 8 artifact).
2. **`cosine`**: `dot / max(||user_emb||_2 * ||item_emb||_2, 1e-12)`.
3. **`item_log_popularity`**: `log(1 + count_train_users(item))`, natural log (`log1p`) of the number of users having the item in `train_tokens` (verified zero per-user duplicate tokens; 115 items unseen in train receive `0.0`).
4. **`item_norm`**: `||item_emb||_2` (computed in `float64`, stored `float32`).
5. **`user_norm`**: `||user_emb||_2` (computed in `float64`, stored `float32`).
6. **`user_event_count`**: `user_event_counts.npy` from the Part 8 artifact (`min(len(train_tokens), 500)`).
7. **`genre_match`**: Mean over the candidate item's pipe-separated genres in `items.parquet` (validated against `src/genre_map.json`, 20 genres) of the user's train genre share (fraction of the user's `train_tokens` whose movie carries that genre); items labeled `"(no genres listed)"` score `0.0`. Independently spot-checked against raw `items.parquet` strings to `< 1e-6`.

- **Linear ranker input:** the 7 standardized scalar features (`Linear(7, 1)`, 8 parameters).
- **MLP ranker input:** `[user_emb, item_emb, user_emb * item_emb]` (`768` raw embedding dims) concatenated with the `7` standardized scalar features (`775` dims total) -> `Linear(775, 256) -> ReLU -> Dropout(0.1) -> Linear(256, 64) -> ReLU -> Dropout(0.1) -> Linear(64, 1)` (`215,169` parameters).

## Split, Masking, and Negative Sampling Rules

- **User split:** Deterministic `np.random.default_rng(42)` permutation of ascending `user_ids.npy` (`162,541` users) into **152,541 ranker-train users** (`39,203,037` pairs) and **10,000 ranker-holdout users** (`2,570,000` pairs) used strictly for early stopping and model selection.
- **Training signal:** `validation_token` is the positive (`label = 1`), matching the exact next item after the `train`-only history encoded in `user_embeddings.npy`.
- **Scored set construction (257 distinct items per user, identical for train and holdout):**
  - `1` positive: `validation_token`.
  - `199` hard negatives: top `199` Stage 1 validation dot-product candidates excluding `validation_token` and all of the user's un-truncated `train_tokens`.
  - `57` random negatives: uniformly sampled without replacement from `[1, 59047]` excluding the user's un-truncated `train_tokens`, `validation_token`, and the `199` hard negatives (verified exhaustively across all 162,541 users: zero duplicates, zero train-history collisions, zero positive collisions).
- **Protocol A masking clarification (deviation noted explicitly):** The brief's Task 1 wording casually wrote "mask items in each user's full history (train + validation + test)", which would mask out the held-out targets themselves and yield `Recall@500 = 0.0` and fail `src/metrics.py`'s finite-target check. Following Protocol A (`src/metrics.py`) and zero-leakage rules, Stage 1 masks `train_tokens` (+ token `0`) for validation retrieval and `train_tokens + validation_token` (+ token `0`) for test retrieval; Task 2 negative sampling excludes `train_tokens + validation_token` without peeking at `test_tokens`, preserving the rule that `test_tokens` is touched only once in final evaluation.
- **MLP training & selection:** Binary cross-entropy (`BCEWithLogitsLoss`), `Adam(lr=0.001)`, batch size `8,192` pairs, max `30` epochs, patience `5` on holdout NDCG@10 within each holdout user's 257-item scored set. Best epoch `4` (`train_bce = 0.020241`, holdout 257-set `HR@10 = 0.475500`, `NDCG@10 = 0.306249`, `MRR@10 = 0.253947`), early stopped at epoch `9` (`136.2s` total).

## Diagnostic: Why Cascade + MLP Collapsed on Top-500 Despite Strong Holdout 257-Set NDCG@10

Although the MLP beat raw dot product dramatically on the **257-item holdout set** (`NDCG@10 = 0.306249` vs `0.216347`), it collapsed on **top-500 cascade serving** — both on the test-free **10,000-user holdout validation top-500** (`NDCG@10 = 0.098501` vs raw dot `0.216347`) and on **test top-500** (`NDCG@10 = 0.059895` vs raw dot `0.141367`). This is a classic two-stage negative-sampling distribution shift (training-serving skew):

- `Val Recall@199 = 0.795018`: for `20.5%` of users (`9.6%` inside ranks `200–500`), the positive `validation_token` lies **beyond** rank 199.
- In the Task 2 training distribution, every item at Stage 1 ranks `1–199` is sampled as a negative at **100%** rate, whereas items at ranks `200–59,047` are sampled as negatives at only `57 / ~58,700 ≈ 0.097%` (**~1,030x lower**), while positives past rank 199 remain at **100%** rate.
- Under unweighted BCE, the Bayes-optimal log-odds therefore exhibits a steep discontinuity right past rank 199. The linear model cannot fit a non-monotone U-shape in `dot`, so it stays strictly decreasing with rank; the MLP learns the exact U-shaped discontinuity and pushes ranks `200–500` above ranks `1–10`:

| Stage-1 Retrieval Rank Bucket | Mean Raw `dot` | Mean Linear Logit | Mean MLP Logit |
| --- | ---: | ---: | ---: |
| Ranks `1–10` | +8.949 | -4.351 | -4.057 |
| Ranks `11–50` | +7.305 | -5.032 | -5.463 |
| Ranks `51–100` | +6.138 | -5.509 | -6.545 |
| Ranks `101–180` | +5.244 | -5.874 | -7.192 |
| Ranks `181–199` | +4.754 | -6.076 | -7.005 |
| Ranks `200–210` | +4.629 | -6.126 | **-6.744** |
| Ranks `211–300` | +4.263 | -6.278 | **-5.480** |
| Ranks `301–500` | +3.448 | -6.615 | **-3.370** |

*Measured on the 10,000 holdout users' validation top-500 candidates (zero test involvement). On the 257-item holdout set (which shares the same rank-199 cutoff), any missed positive in ranks 200–500 is the only item in that dead zone and jumps to rank #1; on real top-500 serving, all 301 items in ranks 200–500 flood into the top-10. Fixing this in production requires sampling ranker negatives across the full Stage 1 serving pool (`1..500`) with importance weighting (or listwise loss over the top-500) and early stopping on top-500 cascade NDCG@10 rather than the biased 257-item pool.*

## Latency Benchmark (Task 5)

**Method:** Measured on `NVIDIA GeForce RTX 5080 Laptop GPU` (PyTorch `2.11.0+cu128`), `batch_size = 1`, across **500 randomly sampled individual users** (seed `42`, train sequence lengths `min=18`, `median=61.5`, `mean=128.9`, `max=500`) after **3 full joint warmup passes over 50 separate warmup users** (`150` warmup calls per path). Both models stay resident in VRAM (`< 500 MB` total) and execute **interleaved user-by-user with alternating order** (`[Transformer, Cascade]` on even users, `[Cascade, Transformer]` on odd users) so both paths share the exact same GPU boost clock and thermal state. Each request is bracketed by `torch.cuda.synchronize()` and timed with `time.perf_counter()`.

- **Included in timed blocks:** GPU forward passes (`bf16` autocast `model.encode` + `fp32` `score_all_items` for Transformer; `fp32` full-catalog `torch.mv` + history masking + `topk(500)` + dynamic Stage 2 feature assembly/standardization + MLP forward on 500 candidates + `topk(10)` for Cascade).
- **Excluded from timed blocks:** One-time disk loading (parquet files, `.npy` artifacts, `.pt` checkpoint) and initial host-to-device tensor transfer of resident embedding tables and per-user input tensors.

| Serving Path (`batch_size=1`, 500 users) | p50 (ms) | p90 (ms) | p99 (ms) | Mean (ms) | Speedup vs E2E (p50 / p99) |
| --- | ---: | ---: | ---: | ---: | ---: |
| End-to-end Transformer (padded `max_len=500`, encode + score full catalog) | 2.899 | 3.087 | 3.274 | 2.834 | 1.00x / 1.00x |
| End-to-end Transformer (padded `max_len=500`, + history mask & top-10) | 3.270 | 3.466 | 3.911 | 3.217 | 1.00x / 1.00x (output-equiv) |
| End-to-end Transformer (unpadded `L <= 500`, encode + score full catalog) | 2.861 | 3.096 | 3.459 | 2.807 | — |
| End-to-end Transformer (unpadded `L <= 500`, + history mask & top-10) | 3.234 | 3.466 | 3.718 | 3.169 | — |
| **Pattern A Cascade total (Stage 1 top-500 + Stage 2 MLP + top-10)** | **0.778** | **0.886** | **0.990** | **0.776** | **3.73x / 3.31x** (4.20x / 3.95x*) |
| — Cascade Stage 1 only (dot product + mask + top-500) | 0.475 | 0.537 | 0.618 | 0.478 | — |
| — Cascade Stage 2 only (features + standardization + MLP on 500 + top-10) | 0.379 | 0.457 | 0.532 | 0.387 | — |

*(`4.20x / 3.95x` is relative to output-equivalent Transformer with history masking and top-10 extraction; Stage 1 + Stage 2 sum slightly above single-sync Cascade total due to the extra mid-pipeline `cuda.synchronize()` barrier).*

## Staleness: The Core Cost of Pattern A

The single largest quality loss in this entire experiment happens before any downstream ranker runs: simply freezing the foundation model's user state at the end of `train` history and scoring `test_token` one event later (without observing `validation_token`) drops full-catalog `NDCG@10` from `0.193148` to `0.141367` (`-26.8%`), `HR@10` from `0.315680` to `0.249106` (`-21.1%`), and `Recall@500` from `0.891160` on validation to `0.841535` on test (`-4.96` percentage points). That is the exact drawback Netflix flags for integration Pattern 1 (batch-published embeddings consumed as features): because user embeddings are materialized offline on a periodic cadence, they are inherently a stale snapshot of historical taste that lags behind the user's most recent actions. In production, where batch refreshes run hourly or daily rather than after every event, a user's live session — the genre pivot they started five minutes ago, the movie they just finished or abandoned, or the search they just ran — is completely invisible to the frozen embedding, leaving both Stage 1 recall and Stage 2 personalization permanently behind real-time intent. Pattern A buys sub-millisecond serving (`0.78 ms` p50, `0.99 ms` p99, `3.7x–4.2x` faster than running even our modest 7-layer transformer online) and clean organizational decoupling between the foundation-model team and downstream product rankers, but in production it only works well for slowly evolving long-term preferences unless paired with fresh real-time session features or an online/incremental user-state update path.
