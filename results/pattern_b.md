# Part 10: Pattern B (Transformer Inside the Serving Graph)

Serving-graph evaluation of Netflix integration Pattern 2 (**Pattern B**: frozen foundation Transformer inside the request-time serving graph paired with a lightweight ranking head) on MovieLens 25M under **Protocol A** (`162,541` users, `59,047` item tokens, token `0` reserved for padding, leave-one-out by time `train -> val -> test`, frozen `src/metrics.py` full-catalog evaluation with history masking).

- **Date:** 2026-11-25
- **Script:** `src/pattern_b_serving.py`
- **Frozen Encoder Checkpoint:** `~/data/movielens/processed/checkpoints/transformer_v1_direct_seed43_fullattn_fullsoftmax.pt` (best epoch `50`, `0` trainable parameters after freeze)
- **Part 8 Reference Artifact:** `artifacts/embeddings/fullattn_fullsoftmax_seed43_20261124/` (`artifact_version = fullattn_fullsoftmax_seed43_20261124`)
- **Seed:** `42`
- **Hardware / Software:** `NVIDIA GeForce RTX 5080 Laptop GPU`, PyTorch `2.11.0+cu128`, Python `3.12.16`, `bf16` autocast for Transformer `encode` + `fp32` full-catalog scoring and MLP head
- **Test-set discipline:** `test_tokens` was evaluated **once**, strictly after Task 1 head verification and all three Task 2 sanity gates passed (`84.36s` total runtime, well under the 10-minute tmux threshold so no tmux session was required).

## Task 1: Head Path Taken & Verification

- **`head_path = loaded`** from `artifacts/pattern_a/mlp_ranker_fixed_seed42.pt` (both Part 9.1's `state_dict` and `FeatureScaler` were present on disk and passed validation on `mode == "part_9_1_fixed_mlp"`, `artifact_version == "fullattn_fullsoftmax_seed43_20261124"`, `feature_names`, and `arch` (`775 -> 256 -> 64 -> 1`, `215,169` parameters, `0` trainable parameters after freeze); no retraining was required, `elapsed = 1.72s`).
- **Holdout verification (`10,000` holdout users, `seed=42`, validation top-500 cascade, zero test involvement):** Reloading the saved head and scaler reproduced Part 9.1's holdout validation cascade metrics identically:
  - `HR@10 = 0.350100`
  - `NDCG@10 = 0.216883` (`abs_diff = 0.00e+00` vs Part 9.1's `0.2168831787383055`)
  - `MRR@10 = 0.175903`

## Task 2: Three Sanity Gates (All Passed Before Task 3)

| Gate | Scope & Precision | Key Measured Values | Threshold / Reference | Status |
| --- | --- | --- | --- | --- |
| **Gate 1: State fidelity** | `train` history only, `bf16`, `eval` mode; batched (`n=2048, bs=512`), single (`n=1024, bs=1`), and item table (`4.00s`) | Batched `mean_abs_diff = 0.000e+00`, `max_abs_diff = 0.000e+00`; Single-user `mean_abs_diff = 0.000e+00`, `max_abs_diff = 0.000e+00`; Item embeddings vs Part 8 `max_abs_diff = 0.000e+00`, `pad_row0_max = 0.000e+00` | Batched `<= 1e-3 / 2e-2`; Single `<= 2e-3 / 5e-2`; Item `<= 1e-7` | **PASSED** |
| **Gate 2: Serving path fidelity** | Fresh `train + val` states (`bs=512`, `318` batches), full-catalog dot product on test (`162,541` users, `52.05s`) | Obtained `HR@10 = 0.315680` (`0.31568035`), `NDCG@10 = 0.193148` (`0.19314792`), `MRR@10 = 0.155590` (`0.15558966`); signed diffs `+3.51e-07`, `-8.02e-08`, `-3.43e-07` | Known E2E `0.315680 / 0.193148 / 0.155590`; `max_abs_diff = 3.51e-07 <= 1e-4` | **PASSED** |
| **Gate 3: Fresh recall ceiling** | Fresh `train + val` top-500 test candidates (`train + val` + `0` masked, `162,541` users) | Fresh test `Recall@500 = 0.869104` (`delta = +0.027568`, `+2.76` pp) | Strictly above stale Part 9 `0.841535` | **PASSED** |

## Task 3: Quality Comparison (Protocol A, Test, All 162,541 Users)

| Model / Serving Path | Test Recall@500 (Ceiling) | Test HR@10 | Test NDCG@10 | Test MRR@10 | Delta NDCG@10 vs E2E | Latency p50 / p99 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Transformer end-to-end (restated, sees `train + val`) | — | 0.315680 | 0.193148 | 0.155590 | 0.000000 | 3.270 / 3.911* |
| Pattern A cascade + fixed MLP (Part 9.1, stale `train`-only embeddings) | 0.841535 | 0.253678 | 0.145075 | 0.111914 | -0.048073 (-24.9%) | 0.778 / 0.990 |
| Pattern B Stage 1 dot only (fresh `train + val` in-graph state, top-500) | 0.869104 | 0.315680 | 0.193148 | 0.155590 | 0.000000 | — |
| **Pattern B frozen Transformer + fixed MLP (fresh `train + val`, top-500)** | **0.869104** | **0.317132** | **0.194962** | **0.157495** | **+0.001814 (+0.94%)** | **3.639 / 4.219** |

*\*End-to-end Transformer quality is restated from `results/transformer_v1.md` and output-equivalent latency (`3.270 / 3.911 ms`, including history masking and top-10 selection) is restated from `results/pattern_a.md`. Pattern B + fixed MLP gains `+0.063455` HR@10, `+0.049887` NDCG@10 (`+34.4%`), and `+0.045581` MRR@10 over Pattern A + fixed MLP, and `+0.001452` HR@10, `+0.001814` NDCG@10 (`+0.94%`), and `+0.001905` MRR@10 over the end-to-end Transformer.*

- **Fresh-context feature verification:** Pattern B computes fresh `dot` (`max_dot_diff = 1.72e-05` vs Stage 1), fresh `cosine`, fresh `user_norm = ||h_fresh||_2`, `user_event_count = min(len(train + val), 500)`, and un-truncated `train + val` `genre_match` (spot-checked against raw `items.parquet` genre strings to `max_diff = 1.32e-08 < 1e-6`), while keeping item features (`item_log_popularity`, `item_norm`, `item_genre_weights`) and Part 9.1's `FeatureScaler` unchanged. Frozen `src/metrics.py::evaluate_ranking` agreed with direct candidate-set top-10 with `0` tie-free mismatches (`43` tied top-k users for Pattern B, `5` for Stage 1 dot; `8.90s` evaluation time).

## Task 4: Latency Benchmark Breakdown (`batch_size = 1`, 500 Users)

Measured on `NVIDIA GeForce RTX 5080 Laptop GPU` (PyTorch `2.11.0+cu128`) across **500 randomly sampled individual users** (`seed = 42`, fresh `train + val` sequence lengths `min = 19`, `median = 62.5`, `mean = 129.8`, `max = 500`) after **3 joint warmup passes over 50 separate warmup users**, interleaved user-by-user with alternating order against the Part 9 Pattern A cascade co-runner:

| Serving Path / Component (`batch_size = 1`) | p50 (ms) | p90 (ms) | p99 (ms) | Mean (ms) | Notes |
| --- | ---: | ---: | ---: | ---: | --- |
| **Pattern B total (padded `max_len=500`, single-sync)** | **3.639** | **3.942** | **4.219** | **3.579** | Encode + full-catalog score + mask + top-500 + head + top-10 |
| — Pattern B encode only (padded `max_len=500`) | 2.758 | 3.025 | 3.277 | 2.721 | `75.8%` of total padded p50 (`bf16` autocast) |
| — Pattern B retrieval (padded `max_len=500`) | 0.486 | 0.581 | 0.647 | 0.497 | `fp32` full-catalog scoring + history mask + top-500 |
| — Pattern B head only (padded `max_len=500`) | 0.415 | 0.491 | 0.596 | 0.419 | Dynamic `u_norm` & `u_genre` + standardization + MLP on 500 + top-10 |
| Pattern B unpadded total (`L <= 500`, single-sync) | 3.584 | 3.924 | 4.339 | 3.530 | Encode `2.695 / 3.271`, retrieval `0.496 / 0.678`, head `0.414 / 0.610` ms (p50 / p99) |
| Pattern A cascade (Part 9 restated) | 0.778 | 0.886 | 0.990 | 0.776 | Interleaved co-runner here: `0.779 / 0.896 / 1.013 / 0.778 ms` |
| Transformer E2E output-equiv (Part 9 restated, padded) | 3.270 | 3.466 | 3.911 | 3.217 | Encode + full-catalog scoring + history mask + top-10 |

- **Method & scope notes:** Pattern B precomputes **zero user state**—`u_norm` and `u_genre` are computed dynamically on-the-fly from `h_fresh` and `hist_idx` inside the request graph, and `head_only` includes top-10 extraction to match Part 9's Stage 2 convention. In the split breakdown (`encode_only + retrieval + head_only`), two extra `torch.cuda.synchronize()` barriers cause the component sum to slightly exceed the single-sync `total`. The interleaved Pattern A co-runner measured `0.779 / 1.013 ms` (p50 / p99) vs Part 9's restated `0.778 / 0.990 ms`, confirming an identical GPU clock and thermal regime (`Pattern B / Pattern A` = `4.68x` at p50 and `4.26x` at p99 vs Part 9).

## What Pattern B Buys and What It Costs

Moving the frozen foundation Transformer into the serving graph completely eliminates the staleness tax that capped Pattern A: fresh `train + val` context lifts top-500 test `Recall@500` by `+2.76` percentage points (`0.841535 -> 0.869104`), refunds the entire `-0.048073` NDCG@10 staleness deficit (`0.145075 -> 0.194962`, `+34.4%` over Pattern A + fixed MLP), and even edges past the standalone end-to-end Transformer (`0.193148 -> 0.194962`, `+0.001814` NDCG@10 / `+0.94%`) because Part 9.1's unchanged fixed MLP head continues to add positive reranking signal from `item_log_popularity`, fresh `genre_match`, norms, and elementwise interactions without any retraining. That accuracy gain is paid for directly in compute on every request: the online `bf16` Transformer forward pass takes `2.758 ms` at p50 (`3.277 ms` at p99)—`75.8%` of Pattern B's `3.639 ms` p50 (`4.219 ms` p99) total latency—making Pattern B `4.68x` slower at p50 (`4.26x` at p99) than Pattern A's `0.778 / 0.990 ms` cascade, which is why Netflix restricts integration Pattern 2 to high-impact surfaces and executes the foundation-model subgraph once per member per request so its forward-pass cost is amortized across all candidate titles scored in that request.
