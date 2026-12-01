# RecoFoundation

**RecoFoundation** is a miniature recommendation foundation model (20.8M-parameter Transformer) trained and honestly evaluated on MovieLens 25M under a frozen full-catalog protocol, built to compare Netflix's three foundation-model integration patterns on one backbone.

---

## Headline Results (Protocol A, Test Set)

All numbers below are evaluated on **MovieLens 25M** across all **162,541 users** and the full **59,047-item catalog** (leave-last-2-out by time, history masked, zero negative-sampled evaluation) using the frozen evaluator in [`src/metrics.py`](src/metrics.py).

| Model / Integration Pattern | Test HR@10 | Test NDCG@10 | Test MRR@10 | Latency p50 (ms) | Source |
| --- | ---: | ---: | ---: | ---: | --- |
| Poor Man's Inversion (recency-weighted, `decay=0.9`) | `0.065220` | `0.033653` | `0.024148` | — | [baselines.md](results/baselines.md) |
| BPR-MF (`dim=64`, `neg=1`) | `0.081346` | `0.040741` | `0.028577` | — | [baselines.md](results/baselines.md) |
| SASRec (`dim=64`, `max_len=200`, 2L/2H) | `0.137510` | `0.069309` | `0.048854` | — | [baselines.md](results/baselines.md) |
| Transformer v1 best (`sampled256`, multiscale, 100 ep) | `0.286248` | `0.164726` | `0.127682` | — | [transformer_v1.md](results/transformer_v1.md) |
| Winning configuration (full attention + full softmax, 50 ep) | `0.315680` | `0.193148` | `0.155590` | `3.27`* | [transformer_v1.md](results/transformer_v1.md) |
| **Pattern A** — frozen embeddings + fixed MLP cascade (top-500) | `0.253678` | `0.145075` | `0.111914` | **`0.78`** | [pattern_a.md](results/pattern_a.md) |
| **Pattern B** — frozen Transformer in serving graph + fixed MLP | `0.317132` | `0.194962` | `0.157495` | **`3.64`** | [pattern_b.md](results/pattern_b.md) |
| **Pattern C** — fine-tuned Transformer served directly | `0.322165` | `0.198051` | `0.159969` | **`3.50`** | [pattern_c.md](results/pattern_c.md) |

*\*Latency is batch-size-1 GPU serving p50 over 500 sampled users (including history masking and top-10 selection, padded `max_len=500`): exact p50 measurements are `3.270 ms` for the end-to-end Transformer (`2.899 ms` score-only), `0.778 ms` (`0.78 ms`) for Pattern A, `3.639 ms` (`3.64 ms`) for Pattern B, and `3.497 ms` (`3.50 ms`; `3.441 ms` standalone cooled) for Pattern C.*

**Scaling Study ([`results/scaling_study.md`](results/scaling_study.md)):**
- **Catalog scaling:** Batch-1 GPU brute-force retrieval (dot product + top-10, `float32`, `dim=256`, no history masking) scales linearly from `0.332 ms` p50 (`57.66 MiB`) at `59,047` items to `1.716 ms` at `1M` and `7.443 ms` (`4.768 GiB`) at `5M`, crossing `10 ms` p50 at `~6.79M` items—where an ANN index stops being optional.
- **Training data scaling:** Subsampling Protocol A users with the winning rung-2 setup (`seed=43`, `full_softmax`) yields test NDCG@10 of `0.166163` at `25%` (`40,635` users) and `0.182255` at `50%` (`81,270` users) alongside the reused `100%` point (`0.193148`, `162,541` users); the last doubling still buys `+0.010893` (`+5.98%`), showing diminishing but unsaturated returns (in-sample user populations per fraction).

---

## The Story

### Evaluation Protocol (Protocol A)

Every main experiment runs on **MovieLens 25M** (`25,000,095` interactions, `162,541` users, `59,047` rated movies mapped to tokens `1..59,047` with token `0` reserved for padding), tokenized in [`src/tokenize.py`](src/tokenize.py) with chronological **leave-last-2-out** splitting per user: all interactions before the last two form `train_tokens` (`24,675,013` interactions), the second-to-last is `validation_token` (`162,541` targets), and the final interaction is `test_token` (`162,541` targets). Evaluation is frozen in [`src/metrics.py`](src/metrics.py) (`evaluate_ranking`): every model scores all **59,047 items**, masks padding token `0` and the user's prior history (`train_tokens` on validation; `train_tokens + validation_token` on test), and computes **HR@10**, **NDCG@10**, and **MRR@10**.

Sampled evaluation (ranking one positive against 99 or 100 random negatives) is intentionally forbidden here. Sampled top-10 metrics inflate scores dramatically and routinely invert model orderings compared to full-catalog retrieval, because random negatives almost never test whether a model can separate the true next item from hundreds of closely related catalog confusers.

### Baselines

Three baselines establish the Protocol A reference ladder ([`results/baselines.md`](results/baselines.md)):

- **Baseline 0 — Poor Man's Inversion** (`src/poor_mans.py`, averaging BPR-MF `dim=64` item embeddings): plain average (`decay=1.0`) reaches test NDCG@10 `0.024121` (`HR@10 0.048886`), while recency-weighted averaging (`decay=0.9`) reaches **`0.033653`** (`HR@10 0.065220`, `MRR@10 0.024148`).
- **Baseline 1 — BPR Matrix Factorization** (`src/train_mf.py`, `dim=64`, `batch_size=8192`, `neg=1`, best epoch 78): test NDCG@10 **`0.040741`** (`HR@10 0.081346`, `MRR@10 0.028577`).
- **Baseline 2 — SASRec** (`src/train_sasrec.py`, `dim=64`, `max_len=200`, 2 layers, 2 heads, `neg=1` BCE, best epoch 52): test NDCG@10 **`0.069309`** (`HR@10 0.137510`, `MRR@10 0.048854`).

### Direct vs. Multiscale Matrix (Transformer v1)

The RecoFoundation Transformer v1 backbone (`src/model.py`, `src/train_v1.py`) is a **20,777,216-parameter** causal Transformer (`dim=256`, `max_len=500`, 7 layers, 8 heads, multi-signal inputs combining item token, rating, and discretized time-gap bucket). Under sliding-window attention (`window=128`) and 256-negative sampled softmax (`sampled256`), we ran a 2 × 3 matrix comparing **direct** next-item training against a **multiscale** two-stage curriculum (5 epochs coarse next-genre prediction followed by next-item training) across three epoch budgets ([`results/transformer_v1.md`](results/transformer_v1.md)):

| Budget (Seed) | Direct Test NDCG@10 (Best Ep) | Multiscale Test NDCG@10 (Best Ep) | Delta (Multiscale − Direct) |
| --- | ---: | ---: | ---: |
| 30 epochs (seed 42) | `0.143507` (ep 30) | `0.142055` (ep 28) | `-0.001452` |
| 50 epochs (seed 43) | `0.153847` (ep 50) | `0.154738` (ep 50) | `+0.000891` |
| 100 epochs (seed 44) | `0.160404` (ep 70) | `0.164726` (ep 94) | `+0.004322` |

**Verdict:** training budget dominates (`0.143 -> 0.154 -> 0.160/0.165`), while direct vs. multiscale is effectively indistinguishable at matched epochs (even the 100-epoch difference mainly reflects earlier stopping at epoch 70 vs. 94 rather than a curriculum advantage). Every Transformer v1 arm more than doubled SASRec (`0.069309`).

### The v2 Ablation Ladder

Holding seed (`43`), mode (`direct`), and budget (`50` epochs) fixed from the `0.153847` baseline, we climbed a one-variable-at-a-time ladder ([`results/transformer_v1.md`](results/transformer_v1.md)):

| Rung | Change | Params | Val NDCG@10 | Test NDCG@10 | Delta vs. Prev Rung |
| --- | --- | ---: | ---: | ---: | ---: |
| Base (`direct`, seed 43) | `window=128`, `sampled256` | 20,777,216 | `0.165985` | `0.153847` | — |
| Rung 1: `fullattn` | Full causal attention (`window=0`) | 20,777,216 | `0.165484` | `0.153180` | `-0.000667` (null) |
| Rung 2: `fullattn_fullsoftmax` | Exact full softmax over all 59,047 items | 20,777,216 | `0.211680` | **`0.193148`** | **`+0.039968` (`+26.1%`)** |
| Rung 3: `genreprofile` | Add dynamic user genre-profile input | 20,782,336 | `0.211577` | `0.192969` | `-0.000179` (null) |

**The training objective (exact full softmax across the catalog), not the architectural tweaks (full attention or genre profile), was the lever.**

### Protocol B (Rating-Filtered Implicit Feedback)

Protocol B is a strictly separate evaluation protocol—never mixed with Protocol A—that drops ratings strictly below `3.5` before splitting (`--min-rating 3.5`, removing `9,369,966` interactions and `266` short users with `<3` surviving interactions), leaving **162,148 users**, **15,629,703 interactions**, and a smaller **47,396-item catalog** ([`results/baselines_protocol_b.md`](results/baselines_protocol_b.md), [`results/transformer_protocol_b.md`](results/transformer_protocol_b.md)). On Protocol B, test NDCG@10 progresses from Poor Man's Inversion (`0.038904` plain / `0.049493` recency-weighted) and BPR-MF (`0.042155`) to SASRec (`0.071300`) and the winning Transformer configuration (`full_softmax`, full attention, seed 42, 50 epochs, `17,794,560` params) at **`0.170420`** (`HR@10 0.288496`, `MRR@10 0.134351`), confirming that the same hierarchy holds under positive-only filtering without conflating numbers across catalogs.

### The Three Foundation-Model Integration Patterns

Using the winning Protocol A backbone (`fullattn_fullsoftmax`, seed 43, test NDCG@10 `0.193148`), we first exported a versioned embedding artifact (`fullattn_fullsoftmax_seed43_20261124`) containing raw `float32` item embeddings `(59047, 256)` and `train`-only user embeddings `(162541, 256)` with zero leakage and `0.00e+00` validation parity ([`results/embedding_export.md`](results/embedding_export.md)). We then implemented and compared all three Netflix integration patterns on the same backbone:

- **Pattern A — Frozen Embeddings as Downstream Ranker Features ([`results/pattern_a.md`](results/pattern_a.md)):** Two-stage cascade using Stage 1 dot product over frozen `train`-only embeddings (`Test Recall@500 = 0.841535`, `Test NDCG@10 = 0.141367` at `0.475 ms` p50) followed by a Stage 2 ranker over the top-500 candidates plus 7 `train`-only scalar features. Part 9's initial MLP trained on a biased 257-item pool (top-199 hard negatives + 57 random negatives, pointwise BCE) collapsed to `0.059895` because a 1,030× negative-sampling discontinuity past rank 199 taught the MLP to push ranks `200–500` above ranks `1–10`. Part 9.1 fixed this training-serving skew with listwise softmax cross-entropy over the full top-500 candidate pool and true top-500 validation selection, recovering to **`0.145075`** test NDCG@10 (`+2.6%` over Stage 1 dot) at **`0.78 ms`** p50 (`0.778 ms`, p99 `0.990 ms` — `3.7×–4.2×` faster than the end-to-end Transformer). **Why Pattern A still trails E2E by `-24.9%` (`-0.048073`):** the core cost is **embedding staleness**, not ranker capacity. Freezing user embeddings after `train` misses just one recent interaction (`validation_token`), dropping `Recall@500` by `4.96` percentage points (`0.891160 -> 0.841535`) and Stage 1 `NDCG@10` by `-26.8%` (`0.193148 -> 0.141367`) before the ranker even runs.
- **Pattern B — Frozen Transformer Inside the Serving Graph ([`results/pattern_b.md`](results/pattern_b.md)):** Runs the frozen Transformer online over fresh `train + val` context, retrieves top-500 candidates (`Test Recall@500 = 0.869104`, `+2.76` pp over Pattern A), and scores them with Part 9.1's unchanged fixed MLP head (zero retraining). Fresh context refunds the entire staleness penalty and reaches **`0.194962`** test NDCG@10 (`+34.4%` over Pattern A, `+0.94%` over standalone E2E Transformer), at a batch-1 serving cost of **`3.64 ms`** p50 (`3.639 ms`, p99 `4.219 ms`), of which `2.758 ms` (`75.8%`) is the online Transformer forward pass.
- **Pattern C — Fine-Tune the Backbone and Serve Directly ([`results/pattern_c.md`](results/pattern_c.md)):** Fine-tunes all 20.8M backbone parameters on one newest label per user (`train -> val`, `152,541` fine-tune / `10,000` holdout users, full-softmax CE; `lr=1e-4` selected at epoch 1 on holdout NDCG@10 `0.219587` vs. `0.216347` epoch 0, with fast overfitting by epoch 3). Served directly without an auxiliary ranking head, Pattern C achieves the highest test NDCG@10 at **`0.198051`** (`+2.54%` over unmodified E2E, `+1.58%` over Pattern B) at **`3.50 ms`** p50 (`3.497 ms` in-run, `3.441 ms` standalone cooled; `1.000×` E2E latency), trading away organizational decoupling for a forked, task-specific model copy.

### The Cold-Start Arc

Because MovieLens 25M is interaction-dense (only `0.40%` of test targets have `<10` train interactions), we evaluated an offline cold-start item tower by holding out `5,000` warm items (`>=100` train interactions; `75,556` test users, oracle test NDCG@10 `0.198507`, catalog-mean floor `0.000000`) and training on the remaining `5,282` warm items across three disciplined iterations. **Part 12** ([`results/cold_start.md`](results/cold_start.md)) produced a clean null (`0.000000` test NDCG@10, `0.0%` oracle gap closed): MSE regression from 22-dim genre+year features shrank predicted L2 norms to `1.52–2.08` versus `5.09` warm targets, pricing cold items out of unnormalized full-catalog dot-product competition while discrete `NDCG@10` patience stopped training on the zero plateau. **Part 12.1** ([`results/cold_start_v2.md`](results/cold_start_v2.md)) replaced MSE with a norm-calibrated cosine + log-norm loss and added `1,128` MovieLens Tag Genome features (`1,151` dims), yet still failed at the test gate (`0.000017` test NDCG@10, `0.01%` gap closed) due to a checkpoint-selection failure: an Epoch-1 radial norm overshoot (`8.30` / `7.29`) created accidental non-zero top-10 hits (`0.000024`), locking selection onto Epoch 1 and triggering early stopping at Epoch 11 one epoch before real calibrated hits turned on. **Part 12.2** ([`results/cold_start_v3.md`](results/cold_start_v3.md)) repaired only stopping (continuous held-out loss, `max_epochs=200`, `patience=20`) and eligibility (`epoch >= 5` and mean absolute norm error `<= 0.75`), lifting the Tag Genome tower (Epoch 149) to **`0.063247`** test NDCG@10 (`HR@10 0.125774`, `MRR@10 0.044479`) and closing **`31.86%`** of the oracle gap (`39.01%` HR@10, `27.71%` MRR@10) versus `3.97%` validation gap closed from genre+year alone. **Tag Genome coverage caveat:** MovieLens Tag Genome is community-derived and covers `100.00%` (`10,282 / 10,282`) of `>=100`-interaction movies but only `7.25%` (`3,534 / 48,765`) of `<100`-interaction items (`23.40%` of the catalog overall), so truly zero-interaction catalog launches still require pre-launch multimodal content features.

### Serving

[`src/serve.py`](src/serve.py) implements a FastAPI Pattern A serving layer over the versioned embedding artifact (`fullattn_fullsoftmax_seed43_20261124`) with fail-fast startup validation against `manifest.json` (`0.242 s` boot time, zero model runtime required, `sequences.parquet` read strictly for `train_tokens`). It exposes `GET /health` and `POST /recommend` for both known `user_id` lookups (`source="user_embedding"`) and ad-hoc `history` lists (`source="history_mean"`, Baseline 0 recency-weighted mean with `decay=0.9`), verified with **`100 / 100`** exact top-10 scoring parity against independent NumPy across 100 sampled users (seed 42), **`16 / 16`** passing tests in [`tests/test_serve.py`](tests/test_serve.py), and **`1.62 ms`** (`1.617 ms`) p50 (`5.177 ms` p99) in-process `TestClient` latency (`0.315 ms` p50 CPU NumPy core; excludes network/socket overhead) ([`results/serving.md`](results/serving.md)).

### RecBole External Cross-Check

To verify that our split, history masking, and frozen full-catalog evaluator were not quietly wrong, we cross-checked Part 2 against unmodified **RecBole 1.2.1** on the exact Protocol A split (`24,675,013` train / `162,541` val / `162,541` test, full catalog over `59,047` items, zero sampled evaluation) ([`results/recbole_crosscheck.md`](results/recbole_crosscheck.md)). **BPR achieved `strict` agreement:** RecBole landed at Test `NDCG@10 = 0.040476` versus our `0.040741` (**`-0.65%`**; `MRR@10 0.028718` vs. `0.028577`, `HR@10 0.079703` vs. `0.081346`), well within initialization and RNG variance. **SASRec was classified `not comparable`** in unmodified RecBole 1.2.1 at full ML-25M scale due to four compounding blockers: `SequentialDataset` rejects 3-column benchmark files (`AttributeError: item_id_list_field`), length-200 prefix materialization requires `37.01–55.52 GiB` for dense tensors alone (exceeding 23.59 GiB host RAM), single-target-per-row forward passes require `>=42` GPU-only hours for 60 epochs, and `repeatable=False` raises `ValueError` so Protocol A history masking cannot be enabled natively.

---

## Findings

1. **Full softmax over the catalog—not architectural tweaks—drove the biggest backbone gain:** switching from 256-negative sampled softmax to exact full softmax jumped test NDCG@10 by `+26.1%` (`0.153180 -> 0.193148`), whereas full causal attention and dynamic genre profiles were both null ([`results/transformer_v1.md`](results/transformer_v1.md)).
2. **Training budget dominated curriculum design in the direct vs. multiscale matrix:** scaling epochs from 30 to 100 moved test NDCG@10 by `+0.017` to `+0.023`, while coarse-to-fine genre pretraining was indistinguishable from direct training at matched budgets ([`results/transformer_v1.md`](results/transformer_v1.md)).
3. **Pattern A's dominant cost is user-embedding staleness, not ranker capacity:** freezing user embeddings one event before test dropped full-catalog NDCG@10 by `-26.8%` (`0.193148 -> 0.141367`) and `Recall@500` by `4.96` pp before any Stage 2 reranker ran, trading accuracy for `0.78 ms` p50 serving ([`results/pattern_a.md`](results/pattern_a.md)).
4. **Two-stage rankers collapse silently under training-serving negative-sampling skew:** training a downstream MLP on top-199 hard negatives plus 57 random negatives dropped test NDCG@10 to `0.059895` despite strong 257-set holdout scores, and matching the full top-500 pool with listwise cross-entropy recovered `2.42×` to `0.145075` ([`results/pattern_a.md`](results/pattern_a.md)).
5. **Pattern B eliminates staleness at the direct cost of online Transformer compute:** computing fresh `train + val` states in the serving graph lifted test NDCG@10 by `+34.4%` over Pattern A (`0.145075 -> 0.194962`), with the online encoder accounting for `75.8%` (`2.758 ms`) of the `3.64 ms` p50 latency ([`results/pattern_b.md`](results/pattern_b.md)).
6. **Pattern C achieves the top quality with zero extra serving head, but overfits quickly and forks the backbone:** fine-tuning on one newest label per user reached `0.198051` test NDCG@10 at `3.50 ms` p50 (`1.000×` E2E latency), peaking at epoch 1 (`lr=1e-4`) before degrading by epoch 3 ([`results/pattern_c.md`](results/pattern_c.md)).
7. **Cold-start item towers fail silently under MSE due to norm shrinkage and require both directional+norm calibration and guarded checkpoint selection:** MSE collapsed predicted L2 norms to `1.52–2.08` vs. `5.09` targets (`0.0%` gap closed), an unguarded Epoch-1 norm overshoot broke early stopping (`0.01%`), and repairing both with Tag Genome features closed `31.86%` of the test oracle gap—subject to Tag Genome's `7.25%` coverage on `<100`-interaction items ([`results/cold_start.md`](results/cold_start.md), [`results/cold_start_v2.md`](results/cold_start_v2.md), [`results/cold_start_v3.md`](results/cold_start_v3.md)).
8. **External framework cross-checking validates the evaluation harness without compromising protocol rigor:** unmodified RecBole 1.2.1 reproduced BPR-MF within `-0.65%` on the exact full-catalog Protocol A split, while refusing to downsample or use sampled eval honestly surfaced four full-scale blockers for RecBole SASRec ([`results/recbole_crosscheck.md`](results/recbole_crosscheck.md)).

---

## Reproduction

### Environment Setup

- **Python:** 3.12 (tested on Python `3.12.16`)
- **Core packages:** PyTorch (CUDA GPU recommended for training; tested on `2.11.0+cu128`), `numpy`, `pandas`, `pyarrow`
- **Serving & test packages:** install pinned versions from [`requirements-serve.txt`](requirements-serve.txt):

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch numpy pandas pyarrow
pip install -r requirements-serve.txt
```

### Data Download and Tokenization

1. Download **MovieLens 25M** (`ml-25m.zip`) from [GroupLens](https://grouplens.org/datasets/movielens/25m/) and extract it so `ratings.csv`, `movies.csv`, `genome-scores.csv`, and `genome-tags.csv` live under a data directory (all scripts default to `~/data/movielens/ml-25m` for raw files and `~/data/movielens/processed` for processed parquet files, and accept explicit path flags).
2. Run the tokenizer from the repository root to build `sequences.parquet` and `items.parquet` for Protocol A (and optionally Protocol B):

```bash
# Protocol A (full MovieLens 25M)
python src/tokenize.py \
  --input-dir ~/data/movielens/ml-25m \
  --output-dir ~/data/movielens/processed

# Protocol B (ratings >= 3.5, strictly separate protocol)
python src/tokenize.py \
  --input-dir ~/data/movielens/ml-25m \
  --output-dir ~/data/movielens/processed_b \
  --min-rating 3.5
```

3. Run the FastAPI serving test suite (after exporting the Part 8 embedding artifact):

```bash
python -m pytest -v tests/test_serve.py
```

### Metaflow Baseline Pipeline Example

[`examples/metaflow/reco_flow.py`](examples/metaflow/reco_flow.py) packages the Project 1 Protocol A baseline pipeline (data verification + SHA-256 fingerprinting, parallel `foreach` evaluation of Poor Man's Inversion at `decay=1.0` and `0.9`, BPR-MF training via unmodified `src/train_mf.py`, and report assembly) as a local Metaflow `FlowSpec` (`RecoFlow`). With `metaflow` installed, run it end to end from the repository root:

```bash
python examples/metaflow/reco_flow.py run
```

See [`results/metaflow_example.md`](results/metaflow_example.md) for the recorded run id, verified dataset fingerprints, and side-by-side comparison against the frozen Part 2 numbers.

### Part-to-Script and Results Map

| Part | Description | Script(s) / Module(s) | Results Note |
| --- | --- | --- | --- |
| Part 1 | MovieLens 25M tokenization & chronological leave-last-2-out split | [`src/tokenize.py`](src/tokenize.py) | [baselines.md](results/baselines.md) |
| Part 2 | Frozen full-catalog evaluator & baselines (Poor Man's, BPR-MF, SASRec) | [`src/metrics.py`](src/metrics.py), [`src/poor_mans.py`](src/poor_mans.py), [`src/train_mf.py`](src/train_mf.py), [`src/train_sasrec.py`](src/train_sasrec.py) | [baselines.md](results/baselines.md) |
| Parts 3–6 | Transformer v1, direct vs. multiscale matrix, and v2 ablation ladder | [`src/dataset.py`](src/dataset.py), [`src/model.py`](src/model.py), [`src/train_v1.py`](src/train_v1.py), [`src/genre_map.json`](src/genre_map.json) | [transformer_v1.md](results/transformer_v1.md) |
| Part 7 | Protocol B (`--min-rating 3.5`) baselines & Transformer check | [`src/tokenize.py`](src/tokenize.py), [`src/poor_mans.py`](src/poor_mans.py), [`src/train_mf.py`](src/train_mf.py), [`src/train_sasrec.py`](src/train_sasrec.py), [`src/train_v1.py`](src/train_v1.py) | [baselines_protocol_b.md](results/baselines_protocol_b.md), [transformer_protocol_b.md](results/transformer_protocol_b.md) |
| Part 8 | Versioned embedding export & provenance manifest | [`src/export_embeddings.py`](src/export_embeddings.py), [`manifest.json`](artifacts/embeddings/fullattn_fullsoftmax_seed43_20261124/manifest.json) | [embedding_export.md](results/embedding_export.md) |
| Parts 9–9.1 | Pattern A cascade retrieval, downstream rankers & fixed listwise MLP | [`src/pattern_a_ranker.py`](src/pattern_a_ranker.py) | [pattern_a.md](results/pattern_a.md) |
| Part 10 | Pattern B frozen Transformer in serving graph + fixed MLP head | [`src/pattern_b_serving.py`](src/pattern_b_serving.py) | [pattern_b.md](results/pattern_b.md) |
| Part 11 | Pattern C direct backbone fine-tuning | [`src/pattern_c_finetune.py`](src/pattern_c_finetune.py) | [pattern_c.md](results/pattern_c.md) |
| Part 12 | Cold-start item tower v1 (MSE + genre/year) | [`src/cold_start_tower.py`](src/cold_start_tower.py) | [cold_start.md](results/cold_start.md) |
| Part 12.1 | Cold-start item tower v2 (cosine+log-norm + Tag Genome) | [`src/cold_start_tower_v2.py`](src/cold_start_tower_v2.py) | [cold_start_v2.md](results/cold_start_v2.md) |
| Part 12.2 | Cold-start item tower v3 (repaired stopping & selection gate) | [`src/cold_start_tower_v3.py`](src/cold_start_tower_v3.py) | [cold_start_v3.md](results/cold_start_v3.md) |
| Part 13 | FastAPI serving service, parity check & API test suite | [`src/serve.py`](src/serve.py), [`tests/test_serve.py`](tests/test_serve.py), [`requirements-serve.txt`](requirements-serve.txt) | [serving.md](results/serving.md) |
| Part 14 | External RecBole 1.2.1 cross-check (isolated Python 3.11 venv) | [`crosscheck/recbole/prepare_data.py`](crosscheck/recbole/prepare_data.py), [`verify_history_semantics.py`](crosscheck/recbole/verify_history_semantics.py), [`run_recbole.py`](crosscheck/recbole/run_recbole.py), [`probe_sasrec_blocker.py`](crosscheck/recbole/probe_sasrec_blocker.py), [`bpr_ml25m.yaml`](crosscheck/recbole/bpr_ml25m.yaml), [`sasrec_ml25m.yaml`](crosscheck/recbole/sasrec_ml25m.yaml) | [recbole_crosscheck.md](results/recbole_crosscheck.md) |
| Part 15 | README, license, repo hygiene & release checklist | [`README.md`](README.md), [`LICENSE`](LICENSE) | [release_prep.md](results/release_prep.md) |
| Part 17 | Scaling study: catalog-size retrieval latency & training-data scaling | [`src/benchmark_catalog_scaling.py`](src/benchmark_catalog_scaling.py), [`src/dataset.py`](src/dataset.py), [`src/train_v1.py`](src/train_v1.py) | [scaling_study.md](results/scaling_study.md) |

---

## Evidence Index

Every claim and metric above traces directly to a note in `results/`:

- [results/baselines.md](results/baselines.md) — Part 2 Protocol A baselines (Poor Man's Inversion, BPR-MF, SASRec)
- [results/baselines_protocol_b.md](results/baselines_protocol_b.md) — Protocol B (`rating >= 3.5`) dataset fingerprint and baselines
- [results/transformer_v1.md](results/transformer_v1.md) — Transformer v1 direct vs. multiscale matrix and v2 ablation ladder
- [results/transformer_protocol_b.md](results/transformer_protocol_b.md) — Protocol B Transformer v1 (`full_softmax`) result
- [results/embedding_export.md](results/embedding_export.md) — Part 8 versioned embedding artifact provenance and verification
- [results/pattern_a.md](results/pattern_a.md) — Parts 9 & 9.1 Pattern A cascade ranker, skew diagnostic, fixed MLP, and latency
- [results/pattern_b.md](results/pattern_b.md) — Part 10 Pattern B serving-graph Transformer quality, sanity gates, and latency
- [results/pattern_c.md](results/pattern_c.md) — Part 11 Pattern C direct fine-tuning curves, quality, and latency
- [results/cold_start.md](results/cold_start.md) — Part 12 cold-start tower v1 (MSE null and norm-shrinkage analysis)
- [results/cold_start_v2.md](results/cold_start_v2.md) — Part 12.1 cold-start tower v2 (cosine+log-norm, Tag Genome, selection failure)
- [results/cold_start_v3.md](results/cold_start_v3.md) — Part 12.2 cold-start tower v3 (repaired stopping/selection, 31.86% oracle gap closed)
- [results/serving.md](results/serving.md) — Part 13 FastAPI serving contract, 100/100 parity, tests, and latency
- [results/recbole_crosscheck.md](results/recbole_crosscheck.md) — Part 14 RecBole 1.2.1 external cross-check (BPR strict agreement, SASRec blockers)
- [results/release_prep.md](results/release_prep.md) — Part 15 release preparation audit, hygiene report, and release checklist
- [results/scaling_study.md](results/scaling_study.md) — Part 17 scaling study (catalog-size GPU retrieval latency/memory and 25%/50%/100% training data curve)

## License

Released under the [MIT License](LICENSE).
