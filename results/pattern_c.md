# Part 11: Pattern C (Fine-Tune the Foundation Backbone and Use It Directly)

Direct fine-tuning evaluation of Netflix integration Pattern 3 (**Pattern C**: fine-tune the foundation Transformer directly on the target next-item task and serve the fine-tuned model directly) on MovieLens 25M under **Protocol A** (`162,541` users, `59,047` item tokens, token `0` reserved for padding, leave-last-2-out by time `train -> val -> test`, frozen `src/metrics.py` full-catalog evaluation with history masking).

- **Date:** 2026-11-26
- **Script:** `src/pattern_c_finetune.py`
- **Base Backbone Checkpoint:** `~/data/movielens/processed/checkpoints/transformer_v1_direct_seed43_fullattn_fullsoftmax.pt` (seed `43`, full causal attention `window_size=0`, full softmax, best epoch `50`, `20,777,216` trainable parameters, SHA-256 `9fd00d0f81153d48aa55a5d3ec728f5fbbb8a45a6110d103743038024340ad5d`)
- **Fine-Tuning Protocol:** One example per user (`context` = train history with recorded ratings and gap buckets, left-padded/truncated to last `500` events; `target` = `validation_token`; `loss` = exact full-softmax cross-entropy over tokens `1..59,047` at the final position, `batch_size = 128`, `Adam`, `bf16` autocast encode + `fp32` weights/logits/loss). User split identical to Part 9 (`seed = 42`): `152,541` fine-tune users / `10,000` holdout users. Predeclared arms: `lr = 1e-4` and `lr = 2e-5`, max `5` epochs each, patience `2` on holdout validation-task `NDCG@10`.
- **Hardware / Software:** `NVIDIA GeForce RTX 5080 Laptop GPU` (16 GB VRAM), PyTorch `2.11.0+cu128`, Python `3.12.16`
- **Test-Set Discipline:** `test_token` was structurally excluded from parquet reads during Tasks 1–2 and loaded **once** in Task 3 strictly after model selection froze on holdout validation (`2,270.22s` total end-to-end runtime; standalone `--latency-only` verification `37.11s`).

## Task 1: Harness Verification & Sanity Gate

Evaluated the unmodified winning checkpoint on the full validation task (`162,541` users, context = `train` history, target = `validation_token`, full catalog, `train` history + padding token `0` masked via `src/metrics.py::evaluate_ranking`, `bs = 512`, `132.17s`):

| Metric | Obtained | Spec Target | Signed Diff vs Spec | Signed Diff vs Ckpt Metadata | Tolerance | Status |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **HR@10** | `0.348687` (`0.3486874081`) | `0.348687` | `+4.081e-07` | `+0.000e+00` | `<= 1.0e-06` | **PASSED** |
| **NDCG@10** | `0.211680` (`0.2116804249`) | `0.211680` | `+4.249e-07` | `+0.000e+00` | `<= 1.0e-06` | **PASSED** |
| **MRR@10** | `0.169642` (`0.1696420625`) | `0.169642` | `+6.247e-08` | `+0.000e+00` | `<= 1.0e-06` | **PASSED** |

- **Unmodified Epoch 0 Holdout Baseline (`10,000` holdout users, validation task, full catalog):** `HR@10 = 0.353700`, `NDCG@10 = 0.216347`, `MRR@10 = 0.174140` (matches Part 9's Stage 1 raw dot holdout baseline identically).

## Task 2: Per-Arm Holdout Results & Model Selection

Both predeclared arms started from a fresh copy of the unmodified winning checkpoint (`seed = 42`, identical per-epoch user shuffles, `1,192` steps/epoch, peak GPU memory `5,917.9 MiB`, `item_emb.weight[0]` verified exact `0.0` every epoch). Model selection used holdout validation-task `NDCG@10` exclusively (`test_token` unread).

### Arm Summary (10,000 Holdout Users, Validation Task, Full Catalog)

| Arm | Best Epoch | Stopped Epoch | Holdout HR@10 | Holdout NDCG@10 | Holdout MRR@10 | Delta NDCG@10 vs Ep 0 | Saved Checkpoint | Selection |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| Epoch 0 (unmodified backbone) | 0 | — | 0.353700 | 0.216347 | 0.174140 | `0.000000` | — | Reference |
| **`lr = 1e-4` (Adam)** | **1** | **3** | **0.356900** | **0.219587** | **0.177426** | **`+0.003240`** | `artifacts/pattern_c/pattern_c_lr1e-4_seed42.pt` | **SELECTED** |
| `lr = 2e-5` (Adam) | 2 | 4 | 0.359000 | 0.219547 | 0.176816 | `+0.003200` | `artifacts/pattern_c/pattern_c_lr2e-5_seed42.pt` | Not selected |

- **Selected arm:** `lr = 1e-4`, best epoch `1` (`holdout NDCG@10 = 0.219587`, edging `lr = 2e-5` best epoch `2` at `0.219547` by `+0.000040`). Reloading `artifacts/pattern_c/pattern_c_lr1e-4_seed42.pt` into a fresh `RecoFoundationTransformerV1` reproduced holdout metrics with `max_abs_diff = 0.00e+00 <= 1.0e-06`.

### Epoch-by-Epoch Holdout Curves

| Arm | Epoch | Train Full-Softmax CE | Holdout HR@10 | Holdout NDCG@10 | Delta vs Ep 0 | Holdout MRR@10 | Throughput (seq/s) | Time (s) | Note |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `lr = 1e-4` | **1** | **5.623289** | **0.356900** | **0.219587** | **`+0.003240`** | **0.177426** | 341.4 | 455.7 | **best (selected)** |
| `lr = 1e-4` | 2 | 5.518788 | 0.358000 | 0.219330 | `+0.002983` | 0.176801 | 341.5 | 454.6 | |
| `lr = 1e-4` | 3 | 5.444033 | 0.354100 | 0.217485 | `+0.001138` | 0.175539 | 418.5 | 367.8 | early stop (patience 2) |
| `lr = 2e-5` | 1 | 5.643409 | 0.356900 | 0.219404 | `+0.003057` | 0.177270 | 880.5 | 176.5 | best |
| `lr = 2e-5` | **2** | **5.599460** | **0.359000** | **0.219547** | **`+0.003200`** | **0.176816** | 846.6 | 183.5 | **arm best** |
| `lr = 2e-5` | 3 | 5.572973 | 0.357400 | 0.219255 | `+0.002909` | 0.176891 | 834.6 | 186.1 | |
| `lr = 2e-5` | 4 | 5.548771 | 0.358200 | 0.219473 | `+0.003127` | 0.176924 | 832.2 | 186.6 | early stop (patience 2) |

*(Note: GPU throughput on the laptop RTX 5080 was lower during the first arm due to host power/thermal state and rose to ~830–880 seq/s during the second arm; identical batch sizes and `5,917.6–5,917.9 MiB` peak GPU memory applied to both arms.)*

## Task 3: Week 2 Comparison (Protocol A, Test, All 162,541 Users)

Single Protocol A test evaluation on the selected `lr = 1e-4` Epoch 1 checkpoint (`context = train + validation_token` with recorded `validation_rating` and `validation_gap_bucket`, `target = test_token`, full catalog `1..59,047`, `train + val + 0` masked via frozen `src/metrics.py`, `54.14s`; per-batch assertions confirmed left-padding, exact appended `val` token/rating/gap, and zero `test_token` input leakage):

| Model / Integration Pattern | Context Seen at Test | Candidate Set | Test HR@10 | Test NDCG@10 | Test MRR@10 | Delta NDCG@10 vs E2E | Latency p50 / p99 (ms) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Transformer end-to-end (restated, unmodified) | Fresh `train + val` | Full catalog | 0.315680 | 0.193148 | 0.155590 | `0.000000` | 3.270 / 3.911* (3.499 / 35.291†) |
| Pattern A cascade + fixed MLP (Part 9.1) | Stale `train`-only emb | Top-500 | 0.253678 | 0.145075 | 0.111914 | `-0.048073` (`-24.9%`) | 0.778 / 0.990 |
| Pattern B frozen Transformer + fixed MLP (Part 10) | Fresh `train + val` | Top-500 | 0.317132 | 0.194962 | 0.157495 | `+0.001814` (`+0.94%`) | 3.639 / 4.219 |
| **Pattern C fine-tuned Transformer direct (Part 11, `lr=1e-4` ep 1)** | **Fresh `train + val`** | **Full catalog** | **0.322165** | **0.198051** | **0.159969** | **`+0.004903` (`+2.54%`)** | **3.497 / 35.047† (3.441 / 25.979‡)** |

*\*Restated output-equivalent latency from Part 9 (`results/pattern_a.md`, padded `max_len=500`, encode + full-catalog score + history mask + top-10). †Measured interleaved user-by-user in this run (`summary_seed42.json`, same 500 users); see Latency Benchmark below. ‡Standalone `--latency-only` verification on cooled GPU (`latency_only_seed42.json`, interleaved E2E reference `3.456 / 23.791 ms`). Pattern C beats the unmodified end-to-end Transformer by `+0.006485` HR@10, `+0.004903` NDCG@10 (`+2.54%`), and `+0.004379` MRR@10, and beats Pattern B by `+0.005033` HR@10, `+0.003089` NDCG@10 (`+1.58%`), and `+0.002474` MRR@10.*

## Batch-1 Latency Benchmark (Interleaved vs End-to-End Reference)

Measured on `NVIDIA GeForce RTX 5080 Laptop GPU` (PyTorch `2.11.0+cu128`), `batch_size = 1`, across the same **500 randomly sampled users** (`seed = 42`, fresh `train + val` sequence lengths `min = 19`, `median = 62.5`, `mean = 129.8`, `max = 500`) after **3 joint warmup passes over 50 separate warmup users**, interleaved user-by-user with alternating execution order (`even`: Pattern C first; `odd`: E2E reference first), bracketed by `torch.cuda.synchronize()` and timed with `time.perf_counter()`.

| Serving Path (`batch_size = 1`, 500 users) | In-Run p50 (ms) | In-Run p99 (ms) | Standalone p50 (ms) | Standalone p99 (ms) | Pattern C / E2E Ratio (p50) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Pattern C direct (padded `max_len=500`, + mask & top-10)** | **3.497** | **35.047** | **3.441** | **25.979** | **`1.000x` (`0.996x` standalone)** |
| E2E reference (padded `max_len=500`, + mask & top-10) | 3.499 | 35.291 | 3.456 | 23.791 | `1.000x` (co-runner) |
| Pattern C direct (padded `max_len=500`, score only) | 3.121 | 44.048 | 3.054 | 22.142 | `0.999x` (`0.993x` standalone) |
| E2E reference (padded `max_len=500`, score only) | 3.125 | 30.968 | 3.075 | 23.340 | `1.000x` (co-runner) |
| Pattern C direct (unpadded `L <= 500`, + mask & top-10) | 3.507 | 31.872 | 3.360 | 26.703 | `1.003x` (`1.001x` standalone) |
| E2E reference (unpadded `L <= 500`, + mask & top-10) | 3.495 | 36.327 | 3.355 | 23.045 | `1.000x` (co-runner) |
| Pattern C direct (unpadded `L <= 500`, score only) | 3.096 | 43.303 | 2.969 | 22.004 | `0.998x` (`0.994x` standalone) |
| E2E reference (unpadded `L <= 500`, score only) | 3.101 | 30.247 | 2.987 | 22.407 | `1.000x` (co-runner) |

- **Latency interpretation:** Pattern C uses the identical `20,777,216`-parameter `RecoFoundationTransformerV1` architecture with zero additional ranking head, so its interleaved latency matches the unmodified end-to-end reference identically (`3.497` vs `3.499 ms` p50 in-run; `3.441` vs `3.456 ms` p50 standalone — zero serving overhead, and structurally cheaper than Pattern B's `3.639 ms` by avoiding the top-500 feature-assembly and MLP reranking pass). Absolute p99 values in this WSL2 session (`25–35 ms`, versus `3.9–4.2 ms` in Parts 9–10) reflect Windows laptop GPU host preemption / thermal throttling affecting both interleaved paths equally (`35.047` vs `35.291 ms` in-run; `25.979` vs `23.791 ms` standalone).

## What Fine-Tuning on One New Label per User Did

Fine-tuning the pretrained backbone on just one newest labeled event per user (`train -> val`) delivered the strongest test performance across all Week 2 patterns—lifting full-catalog test `NDCG@10` from `0.193148` to `0.198051` (`+0.004903`, `+2.54%`) and beating Pattern B (`0.194962`) by `+0.003089` (`+1.58%`) with zero added serving latency relative to the end-to-end Transformer. Two effects explain why a single pass over one label per user helped so noticeably: first, pretraining weighted every sequence position equally (letting long historical sequences dominate the gradient across older eras of MovieLens), whereas fine-tuning at the final position weights every user equally and aligns the model strictly to the endpoint next-item serving objective; second, `validation_token` is each user's second-most-recent movie, so adapting to it shifts item embeddings and representations toward the latest temporal and popularity distribution immediately preceding `test_token`. Crucially, the gain is not merely user memorization: on the `10,000` held-out users whose validation items were never trained on, holdout `NDCG@10` still rose `+0.003240` (`0.216347 -> 0.219587`), and both learning rates peaked at virtually the same plateau (`0.219587` at `lr=1e-4` epoch 1 vs `0.219547` at `lr=2e-5` epoch 2). At the same time, the holdout curves expose the fragility of fine-tuning a `20.8M`-parameter model on `152,541` single-label targets: at `lr=1e-4`, quality peaked after a single epoch and degraded sharply by epoch 3 (`0.219587 -> 0.217485`) as training loss kept falling (`5.623 -> 5.444`), showing fast overfitting without tight early stopping. Under Protocol A, `152,541` of the `162,541` test users also had their `validation_token` seen as a fine-tuning target before appearing in test context—which legitimately mirrors production continual adaptation on the newest labels before predicting the next interaction, rather than test leakage (`test_token` was never seen). Operationally, Pattern C confirms Netflix's core tradeoff for Pattern 3: it maximizes task accuracy without adding a serving-time ranking head, at the cost of running the Transformer online per request and owning a forked, task-specific model copy that must be re-fine-tuned whenever the upstream foundation backbone changes.
