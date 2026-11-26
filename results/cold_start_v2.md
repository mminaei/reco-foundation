# Part 12.1: Cold-Start Tower Fix — Genome Features & Norm Calibration

Targeted follow-up to Part 12 (`results/cold_start.md`, untouched) under the identical **Protocol A** MovieLens 25M evaluation setup (`162,541` users, `59,047` item tokens, token `0` reserved for padding, leave-last-2-out by time `train -> val -> test`, frozen `src/metrics.py` full-catalog history-masked ranking, identical seed-42 item split of `5,282` warm-train and `5,000` simulated-cold items, and frozen Part 8 embeddings / winning Transformer v1 checkpoint).

Only three variables change relative to Part 12:
1. **Loss function (norm-calibrated directional loss):** $L = \frac{1}{N}\sum_i \left[\left(1 - \cos(\hat{e}_i, e_i)\right) + \left(\log \|\hat{e}_i\|_2 - \log \|e_i\|_2\right)^2\right]$.
2. **Features (two-arm ablation, one variable apart):** Arm 1 keeps Part 12's `22`-dim base content features (`20` genre multi-hot + normalized release year + `has_year`); Arm 2 appends all `1,128` MovieLens Tag Genome relevance scores plus a `has_genome` binary flag (`1,151` dims total).
3. **Repaired selection rule:** primary validation Row (b) `NDCG@10`, breaking ties (including all-zero) by held-out warm mean cosine similarity, then smaller held-out mean absolute L2 norm error.

- **Date:** 2026-11-26
- **Script:** `src/cold_start_tower_v2.py` (`src/cold_start_tower.py` and `results/cold_start.md` untouched)
- **Frozen Embeddings & Backbone:** `artifacts/embeddings/fullattn_fullsoftmax_seed43_20261124/` and `~/data/movielens/processed/checkpoints/transformer_v1_direct_seed43_fullattn_fullsoftmax.pt` (SHA-256 `9fd00d0f81153d48aa55a5d3ec728f5fbbb8a45a6110d103743038024340ad5d`; item embedding parity `max_abs_diff = 0.00e+00`)
- **Saved Checkpoints (gitignored):**
  - Arm 1 (`arm1_loss_only`): `artifacts/cold_start_v2/arm1_loss_only_seed42.pt`
  - Arm 2 (`arm2_loss_plus_genome`): `artifacts/cold_start_v2/arm2_loss_plus_genome_seed42.pt`
  - Full JSON summary: `artifacts/cold_start_v2/summary_seed42.json`
- **Hardware / Software:** `NVIDIA GeForce RTX 5080 Laptop GPU`, PyTorch `2.11.0+cu128`, total end-to-end runtime **`136.06s`**
- **Test-Set Discipline:** `test_token` was unread during Tasks 1–2 and evaluated **strictly once**, on the validation-selected arm (`arm1_loss_only`) only.

## Task 1: Sanity Gate & Genome Feature Coverage

### Mandatory Fail-Fast Sanity Gate (`162,541` users, full catalog, `2.54s`)

Re-ran the unchanged Part 12 full-catalog validation gate using all `59,047` frozen learned item embeddings:

| Metric | Obtained | Spec Target | Signed Diff | Tolerance | Status |
| --- | ---: | ---: | ---: | ---: | --- |
| **HR@10** | `0.348687` (`0.3486874081`) | `0.348687` | `+4.081e-07` | `<= 1.0e-06` | **PASSED** |
| **NDCG@10** | `0.211680` (`0.2116804249`) | `0.211680` | `+4.249e-07` | `<= 1.0e-06` | **PASSED** |
| **MRR@10** | `0.169642` (`0.1696420625`) | `0.169642` | `+6.247e-08` | `<= 1.0e-06` | **PASSED** |

### v2 Feature Matrix & Genome Coverage (`seed = 42` split, identical to Part 12)

- **Base features (`22` dims):** identical to Part 12 (`20` genre multi-hot + clipped normalized release year + `has_year`).
- **Tag Genome features (`1,128` + `1` = `1,129` dims; total `1,151` dims):** loaded `15,584,448` rows (`13,816` movies × `1,128` tags, relevance range `[0.00025, 1.0]`, zero nulls) from `~/data/movielens/ml-25m/genome-scores.csv` in `genome-tags.csv` `tagId` order (`1..1,128`), values used as given, plus a `has_genome` binary flag (`0.0` with exact zero genome vector when absent; `1.0` when present).

| Item Partition (`seed = 42`) | With Genome | Missing Genome | Total Items | Genome Coverage |
| --- | ---: | ---: | ---: | ---: |
| **Warm-train items (`>= 100` train)** | **`5,282`** | `0` | **`5,282`** | **`100.00%`** |
| **Simulated-cold items (`>= 100` train)** | **`5,000`** | `0` | **`5,000`** | **`100.00%`** |
| Eligible pool (`warm_train + sim_cold`) | `10,282` | `0` | `10,282` | `100.00%` |
| Other items (`< 100` train) | `3,534` | `45,231` | `48,765` | `7.25%` |
| **Total catalog (`1..59,047`)** | **`13,816`** | `45,231` | **`59,047`** | **`23.40%`** |

## Task 2: Two-Arm Training Summary & Norm Statistics

Both arms use the Part 12 MLP shape (`input_dim -> 256 -> 256 -> 256`, `ReLU`, `Dropout(0.1)`, linear output), `Adam(lr=1e-3)`, `batch_size=512`, `max_epochs=100`, `patience=10`, identical `seed=42`, and the cosine + log-norm loss.

| Arm | Features (`dim`) | Trainable Params | Epochs Run | Selected Epoch | Reload Max Diff | Train Time |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **Arm 1 (`arm1_loss_only`)** | Base genres + year (`22`) | `137,472` | `11` (early stop) | **`1`** | `0.00e+00` | `10.71s` |
| **Arm 2 (`arm2_loss_plus_genome`)** | Base + Tag Genome (`1,151`) | `426,496` | `11` (early stop) | **`1`** | `0.00e+00` | `9.63s` |

### Held-Out Warm Embedding & Norm Statistics (`N = 5,000` simulated-cold items)

Target learned embedding L2 norm on the `5,000` held-out warm items: mean **`5.0903`** (std `0.6940`).

| Model / Snapshot | Mean Cosine | Pred Mean L2 Norm | Target Mean L2 Norm | Pred/Target Ratio | Mean Abs Norm Err | Held-Out MSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| No information (mean of all `59,047` items) | `0.226092` | `4.2603` (`std 0.0000`) | `5.0903` | `0.837x` | `0.8533` | `0.132841` |
| Part 12 reference (MSE, Ep 1 / Ep 11) | `0.2868` / `0.4201` | `1.5216` / `2.0760` | `5.0903` | `0.299x` / `0.408x` | — | `0.0940` / `0.0843` |
| **Arm 1 — Selected (Epoch `1`)** | **`0.038581`** | **`8.3041`** (`std 1.0576`, `[5.30, 12.22]`) | **`5.0903`** | **`1.631x`** | **`3.2154`** | `0.363636` |
| Arm 1 — Final run epoch (Epoch `11`) | `0.311129` | `4.9426` | `5.0903` | `0.971x` | `0.5918` | `0.134409` |
| **Arm 2 — Selected (Epoch `1`)** | **`0.064100`** | **`7.2924`** (`std 1.3977`, `[4.18, 13.58]`) | **`5.0903`** | **`1.433x`** | **`2.3081`** | `0.299816` |
| Arm 2 — Final run epoch (Epoch `11`) | `0.291451` | `4.9972` | `5.0903` | `0.982x` | `0.5213` | `0.139232` |

**Shrinkage check:** The log-norm loss completely eliminates Part 12's norm collapse—by Epoch 2–11 both arms calibrate predicted mean L2 norms to **`4.9426`** (`0.971x`) and **`4.9972`** (`0.982x`) against the `5.0903` target (compared to `1.52–2.08` under MSE). However, at **Epoch 1** the initial radial gradient from small Kaiming-initialized outputs overshoots norms upward (`8.3041` for Arm 1, `7.2924` for Arm 2) before settling on target at Epoch 2, which triggered the early-stopping artifact analyzed below.

## Task 3: Evaluation — Validation First, Test Once

Full-catalog scoring (`59,047` items, history masked via `src/metrics.py`) over users whose target belongs to the `5,000` simulated-cold set.

### Validation — Arm 1 (`arm1_loss_only`, 22 dims, Selected Epoch 1)

Validation population: `75,737 / 162,541` users (`46.60%`).

| Row | Simulated-Cold Item Embeddings | Val HR@10 | Val NDCG@10 | Val MRR@10 |
| --- | --- | ---: | ---: | ---: |
| **(a) Oracle** | Learned embeddings everywhere (ceiling) | `0.351189` | `0.212516` | `0.169980` |
| **(b) Tower** | Arm 1 predicted (Epoch `1`, selected) | `0.000066` | `0.000024` | `0.000011` |
| **(c) No information** | Mean of all `59,047` learned item embeddings (floor) | `0.000000` | `0.000000` | `0.000000` |
| **Oracle Gap Closed** | `(Tower - Floor) / (Oracle - Floor)` | **`0.02%`** (`0.019%`) | **`0.01%`** (`0.011%`) | **`0.01%`** (`0.007%`) |

### Validation — Arm 2 (`arm2_loss_plus_genome`, 1,151 dims, Selected Epoch 1)

Validation population: `75,737 / 162,541` users (`46.60%`).

| Row | Simulated-Cold Item Embeddings | Val HR@10 | Val NDCG@10 | Val MRR@10 |
| --- | --- | ---: | ---: | ---: |
| **(a) Oracle** | Learned embeddings everywhere (ceiling) | `0.351189` | `0.212516` | `0.169980` |
| **(b) Tower** | Arm 2 predicted (Epoch `1`, selected) | `0.000026` | `0.000009` | `0.000004` |
| **(c) No information** | Mean of all `59,047` learned item embeddings (floor) | `0.000000` | `0.000000` | `0.000000` |
| **Oracle Gap Closed** | `(Tower - Floor) / (Oracle - Floor)` | **`0.01%`** (`0.008%`) | **`0.00%`** (`0.004%`) | **`0.00%`** (`0.002%`) |

### Arm Selection (Validation Only)

- **Selected arm:** **`arm1_loss_only`** (`Epoch 1`), chosen on the primary criterion `val NDCG@10` (`0.000024` vs `0.000009` for `arm2_loss_plus_genome`; tie-breaker not invoked because neither arm was tied at Epoch 1).

### Single Test Evaluation — Selected Arm (`arm1_loss_only`, Epoch 1)

Test population: `75,556 / 162,541` users (`46.48%`); fresh `train + val` user states encoded once from the frozen winning Transformer checkpoint (`94.05s` encode, `96.89s` total test eval; `649` of `162,541` test targets—`0.40%`—have `< 10` train interactions and `68` have `0`).

| Row | Simulated-Cold Item Embeddings | Test HR@10 | Test NDCG@10 | Test MRR@10 |
| --- | --- | ---: | ---: | ---: |
| **(a) Oracle** | Learned embeddings everywhere (ceiling) | `0.322383` | `0.198507` | `0.160514` |
| **(b) Tower** | Arm 1 predicted (Epoch `1`, selected) | `0.000053` | `0.000017` | `0.000007` |
| **(c) No information** | Mean of all `59,047` learned item embeddings (floor) | `0.000000` | `0.000000` | `0.000000` |
| **Oracle Gap Closed** | `(Tower - Floor) / (Oracle - Floor)` | **`0.02%`** (`0.016%`) | **`0.01%`** (`0.009%`) | **`0.00%`** (`0.004%`) |

## Honest Assessment: Did the Fix Work, and What Remains Missing?

In the official Part 12.1 protocol run, the fix **failed at the test gate**, closing only **`0.01%`** of the `NDCG@10` oracle gap on both validation (`0.000024` vs `0.212516`) and test (`0.000017` vs `0.198507`)—effectively still a null result (`5` hits out of `75,737` validation users; `4` hits out of `75,556` test users)—and selecting the 22-dim Arm 1 over the 1,151-dim genome Arm 2. Crucially, however, this failure is **not** because the loss or genome features failed, but because a **second-order early-stopping interaction** derailed checkpoint selection before either arm could train. At Epoch 1, the log-norm penalty from small Kaiming-initialized outputs overshoots predicted L2 norms to `8.304` (Arm 1, max `12.22`) and `7.292` (Arm 2, max `13.58`) against the `5.090` target while directions are still near-random (`mean_cosine = 0.0386` / `0.0641`); a few oversized vectors accidentally sneak into users' top-10 lists (`val NDCG@10 = 0.000024` and `0.000009`). From Epoch 2 through Epoch 11, the loss calibrates predicted norms cleanly onto target (`4.943` and `4.997` vs `5.090`) while directional cosine climbs steadily (`0.311` and `0.291`), but those accidental Epoch-1 hits vanish (`val NDCG@10 = 0.000000`). Because `0.000024 > 0.000000` is strictly non-zero rather than a tie, the repaired cosine tie-breaker never fires and `patience = 10` terminates both arms at Epoch 11—literally one epoch before real ranking signal turns on.

A **validation-only** diagnostic extending the exact same two training runs to all `100` epochs without early stopping (never reading `test_token` and never re-running test) confirms that **both underlying fixes—norm calibration and Tag Genome features—work dramatically once training gets past Epoch 11**:
- Real calibrated top-10 hits begin immediately at **Epoch 12–13** (`Arm 2` jumps from `0.000000` at Ep 11 to `0.000386` at Ep 13 and `0.017951` by Ep 20; `Arm 1` surpasses Ep 1 at Ep 14 with `0.000030`).
- **Arm 1 (loss fix only, 22 dims, val-only diagnostic):** reaches `val HR@10 = 0.015686`, `NDCG@10 = 0.007246`, `MRR@10 = 0.004733` at Ep 90 (`3.41%` of validation `NDCG@10` oracle gap; `cos = 0.4583`, `pred_norm = 4.809` vs `5.090`)—a **45×** improvement over Part 12's 100-epoch MSE diagnostic (`0.000159` `NDCG@10`, `0.075%` gap).
- **Arm 2 (loss fix + Tag Genome, 1,151 dims, val-only diagnostic):** reaches `val HR@10 = 0.125262`, `NDCG@10 = 0.064197`, `MRR@10 = 0.045804` at Ep 100 (**`30.21%` of the validation `NDCG@10` oracle gap** and **`35.67%` of `HR@10`**; `cos = 0.5505`, `pred_norm = 4.875` vs `5.090`, `abs_norm_err = 0.434`)—and is still rising at Epoch 100.

Three concrete items remain missing for a clean Part 12.2 follow-up:
1. **Selection / early-stopping repair against early norm transients:** decouple early-stopping patience from discrete top-10 `NDCG@10` (e.g., drive patience by held-out continuous v2 loss or enforce a minimum warmup / norm-error gate before allowing `NDCG@10` checkpoint selection, and allow `> 100` epochs with cosine/LR scheduling since Arm 2 had not plateaued at Epoch 100).
2. **True zero-interaction feature realism:** `100.00%` of the `10,282` `>= 100`-interaction movies have Tag Genome rows, whereas only `7.25%` (`3,534 / 48,765`) of `< 100`-interaction items (`23.40%` of the catalog) do, because MovieLens Tag Genome is itself community-derived; production cold start for brand-new items requires pre-launch text/visual metadata (synopses, cast/director, posters) rather than Tag Genome alone.
3. **Closing the remaining `~70%` gap:** even at Epoch 100 on validation, per-item embedding regression misses collaborative popularity and co-viewing structure, pointing toward user–item contrastive / InfoNCE alignment against frozen user states or dedicated cold-item candidate blending.
