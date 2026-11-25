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

---

## Part 9.1: Fixing the Pattern A MLP (Training-Serving Skew)

Retrained **only** the Stage 2 MLP ranker so that training matches top-500 cascade serving, using the exact same Part 8 embedding artifact, user split, features, and MLP architecture as Part 9.

- **Date:** 2026-11-25
- **Script & Mode:** `src/pattern_a_ranker.py --fixed-mlp --seed 42 --user-batch-size 64 --lr 0.001 --max-epochs 30 --patience 5` (Part 9's default code path left completely unchanged)
- **Embedding Artifact (sole source):** `artifacts/embeddings/fullattn_fullsoftmax_seed43_20261124/` (identical manifest verification; Transformer checkpoint never loaded)
- **Seed:** `42`
- **Hardware / Software:** `NVIDIA GeForce RTX 5080 Laptop GPU` (16 GB VRAM), PyTorch `2.11.0+cu128`, Python `3.12.16`
- **Total Runtime:** `97.2s` (~1.6 minutes; well under the 10-minute tmux threshold so no tmux session was required)
- **Test-set discipline (explicit note):** This is the **second test evaluation** for Pattern A (after Part 9). All design changes below were **frozen beforehand solely from Part 9's test-free holdout diagnostic** (`results/pattern_a.md` above); `test_tokens` was evaluated once on the selected epoch-4 checkpoint with zero post-test tuning or retries.

### Changed Variables vs Part 9

Everything outside these three variables stayed identical to Part 9 (same `152,541` train / `10,000` holdout user split with seed `42`, same 7 scalar features + `[user_emb, item_emb, user_emb * item_emb]` 775-dim input, same `775 -> 256 -> 64 -> 1` ReLU + `Dropout(0.1)` MLP with `215,169` parameters, `Adam(lr=0.001)`, max `30` epochs, patience `5`):

| Variable | Part 9 (Broken MLP) | Part 9.1 (Fixed MLP) |
| --- | --- | --- |
| **Training pool** | 257 items/user: 1 positive + 199 hard negatives (`ranks 1–199`) + 57 uniform random negatives | Full Stage 1 top-500 validation candidates (`train` history masked); positive `validation_token` appended at slot 500 only when outside top-500. No random negatives, no separate hard negative mining. |
| **Loss & batching** | Pointwise unweighted `BCEWithLogitsLoss`, `8,192` pairs/step | Listwise softmax cross-entropy (`F.cross_entropy` over each user's 500- or 501-item pool with padding masked to `-inf`), `64` users/step |
| **Model selection metric** | Holdout `NDCG@10` on the biased 257-item scored set | Holdout **TRUE top-500 cascade** `NDCG@10` on validation (no appending; missed targets score `0`) |

*Preprocessing note:* As in Part 9, the 7-feature standardization scaler (`FeatureScaler`) is fit strictly on the ranker-train pool (`76,287,070` valid pairs; never touching holdout or test). Because random tail items are removed from the training pool, ranker-train feature stats shift to the serving distribution (`dot`: mean `4.65813`, std `1.87056`; `cosine`: `0.13110 / 0.04837`; `item_log_popularity`: `8.36724 / 1.57602`; `item_norm`: `4.53313 / 0.56722`; `user_norm`: `7.92129 / 1.24026`; `user_event_count`: `126.66600 / 135.44727`; `genre_match`: `0.30126 / 0.13678`).

### Appended-Positive Count (Task 1)

- **Ranker-train users (`152,541` total):** **`16,570`** users (**`10.86%`**) had `validation_token` outside their Stage 1 top-500 candidates and had it appended at slot 500 (`pool_size = 501`), while `135,971` users (`89.14%`) already contained their positive inside top-500 (`pool_size = 500`). Total valid ranker-train pairs: `76,287,070` (`152,541 * 500 + 16,570`), verified zero duplicates and zero train-history collisions across all users.
- **Ranker-holdout users (`10,000` total):** `1,121` users (`11.21%`) had `validation_token` outside top-500 and were **never appended** (they score `0.0` at evaluation time, keeping the `Val Recall@500 = 0.891160` ceiling honest; `16,570 + 1,121 = 17,691 = 162,541 * (1 - 0.891160)`).

### Holdout Cascade Curve Summary (Task 2)

Evaluated after every epoch on the `10,000` holdout users as a true Stage 1 top-500 validation cascade (no appending). Stage 1 raw dot baseline on these exact holdout users: `HR@10 = 0.353700`, `NDCG@10 = 0.216347`, `MRR@10 = 0.174140` (Part 9 linear: `0.210683`; Part 9 broken MLP: `0.098501`).

- **Best epoch:** **Epoch 4** (early stopped at **Epoch 9**, patience `5`, `76.5s` training time)
- **Best holdout cascade metrics (Epoch 4):** `HR@10 = 0.350100`, **`NDCG@10 = 0.216883`** (`+0.000536` over Stage 1 dot), `MRR@10 = 0.175903` (`+0.001763` over Stage 1 dot)

| Epoch | Train Listwise CE | Holdout Cascade HR@10 | Holdout Cascade NDCG@10 | Holdout Cascade MRR@10 | Epoch Time (s) | Note |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 4.540217 | 0.347800 | 0.213639 | 0.172379 | 8.73 | best |
| 2 | 4.401525 | 0.350400 | 0.215788 | 0.174458 | 8.43 | best |
| 3 | 4.357081 | 0.350900 | 0.216529 | 0.175184 | 8.44 | best |
| **4** | **4.317764** | **0.350100** | **0.216883** | **0.175903** | **8.46** | **selected best** |
| 5 | 4.279187 | 0.350800 | 0.215983 | 0.174518 | 8.49 | |
| 6 | 4.238713 | 0.350000 | 0.214182 | 0.172489 | 8.47 | |
| 7 | 4.204541 | 0.345800 | 0.212621 | 0.171605 | 8.50 | |
| 8 | 4.166802 | 0.344100 | 0.211043 | 0.170191 | 8.46 | |
| 9 | 4.131954 | 0.340700 | 0.208904 | 0.168447 | 8.50 | early stop |

### Verification: Stage 1 Rank-Bucket Logit Diagnostic (Task 3)

Measured on the `10,000` holdout users' unmodified validation top-500 candidates (zero test involvement). The U-shaped jump after rank 199 is **completely eliminated**: mean fixed-MLP logits decrease **strictly monotonically** across all 8 Stage 1 rank buckets, with a smooth `-0.121` step across the `181–199` to `200–210` boundary (`-5.974 -> -6.095`), closely tracking the raw `dot` step (`+4.754 -> +4.629`, `-0.125`).

| Stage-1 Retrieval Rank Bucket | Mean Raw `dot` | Part 9 Linear Logit | Part 9 Broken MLP Logit | **Part 9.1 Fixed MLP Logit** |
| --- | ---: | ---: | ---: | ---: |
| Ranks `1–10` | +8.949 | -4.351 | -4.057 | **-2.003** |
| Ranks `11–50` | +7.305 | -5.032 | -5.463 | **-3.530** |
| Ranks `51–100` | +6.138 | -5.509 | -6.545 | **-4.638** |
| Ranks `101–180` | +5.244 | -5.874 | -7.192 | **-5.501** |
| Ranks `181–199` | +4.754 | -6.076 | -7.005 | **-5.974** |
| Ranks `200–210` | +4.629 | -6.126 | -6.744 | **-6.095** |
| Ranks `211–300` | +4.263 | -6.278 | -5.480 | **-6.439** |
| Ranks `301–500` | +3.448 | -6.615 | -3.370 | **-6.893** |

### Final Protocol A Test Results (Task 4, All 162,541 Users)

Evaluated once on Protocol A test (`train_tokens + validation_token` masked, frozen `src/metrics.py::evaluate_ranking`, verified `0` mismatches on tie-free users vs direct candidate-set metrics). **Latency is unchanged** (identical MLP architecture and top-500 candidate pool); Part 9's measured cascade latency (`p50 = 0.778 ms`, `p99 = 0.990 ms`) stands and was not remeasured.

| Model / Serving Path | Test Recall@500 (Ceiling) | Test HR@10 | Test NDCG@10 | Test MRR@10 | Delta NDCG@10 vs E2E | Delta NDCG@10 vs Stage 1 | Latency p50 / p99 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Transformer end-to-end (restated, sees `train + val`) | — | 0.315680 | 0.193148 | 0.155590 | 0.000000 | +0.051781 (+36.6%) | 2.899 / 3.274 (3.270* / 3.911*) |
| Stage 1 dot product only (frozen `train`-only embeddings) | 0.841535 | 0.249106 | 0.141367 | 0.108540 | -0.051781 (-26.8%) | 0.000000 (0.0%) | 0.475 / 0.618 |
| Cascade + linear ranker (Part 9, top-500 + 7 scalars) | 0.841535 | 0.247390 | 0.140473 | 0.107881 | -0.052675 (-27.3%) | -0.000894 (-0.6%) | — |
| Cascade + broken MLP (Part 9, 257-set BCE) | 0.841535 | 0.090353 | 0.059895 | 0.050376 | -0.133253 (-69.0%) | -0.081472 (-57.6%) | 0.778 / 0.990 |
| **Cascade + fixed MLP (Part 9.1, top-500 listwise CE)** | **0.841535** | **0.253678** | **0.145075** | **0.111914** | **-0.048073 (-24.9%)** | **+0.003708 (+2.6%)** | **0.778 / 0.990 (Part 9 stands)** |

- **Takeaway:** Matching the training pool and listwise objective to top-500 cascade serving completely fixes the training-serving skew (`0.059895 -> 0.145075` Test NDCG@10, `2.42x` recovery) and enables the MLP ranker to **beat** both Stage 1 dot product (`+0.003708` NDCG@10 / `+2.6%`, `+0.004571` HR@10 / `+1.8%`, `+0.003374` MRR@10 / `+3.1%`) and Part 9's linear ranker (`+0.004602` NDCG@10) using only the frozen Part 8 artifact and `train`-split metadata. At the same time, the remaining `-0.048073` (`-24.9%`) gap to the end-to-end Transformer confirms Part 9's core conclusion: the dominant structural cost of Pattern A is **embedding staleness** (not seeing `validation_token` and capping recall at `0.841535`), not downstream MLP reranking capacity.
