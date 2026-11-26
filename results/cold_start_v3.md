# Part 12.2: Cold-Start Tower — Selection Repair and Full Training

Targeted selection-and-stopping repair to Part 12.1 (`results/cold_start_v2.md`, untouched) under the identical **Protocol A** MovieLens 25M evaluation setup (`162,541` users, `59,047` item tokens, token `0` reserved for padding, leave-last-2-out by time `train -> val -> test`, frozen `src/metrics.py` full-catalog history-masked ranking, identical seed-42 item split of `5,282` warm-train and `5,000` simulated-cold items, identical two-arm feature matrices, identical MLP shape, identical cosine + log-norm loss, identical constant Adam `lr = 1e-3` and `batch_size = 512`, and frozen Part 8 embeddings / winning Transformer v1 checkpoint).

Only the checkpoint selection rule, early-stopping rule, and training length change relative to Part 12.1:
1. **Repaired stopping:** `max_epochs = 200`, with early-stopping `patience = 20` driven strictly by the continuous **held-out warm v2 loss** on the `5,000` simulated-cold items' embeddings (not by discrete top-10 `NDCG@10`).
2. **Repaired selection:** a checkpoint is **eligible** only if `epoch >= 5` **and** its held-out mean absolute L2 norm error is `<= 0.75` (eliminating Part 12.1's Epoch-1 norm-overshoot transient, where norm errors were `3.22` and `2.31`). Among eligible checkpoints, selection maximizes validation Row (b) `NDCG@10`, breaking ties (including all-zero ties) by held-out mean cosine similarity and then by smaller held-out mean absolute norm error.

- **Date:** 2026-11-26
- **Script:** `src/cold_start_tower_v3.py` (`src/cold_start_tower.py`, `src/cold_start_tower_v2.py`, `results/cold_start.md`, and `results/cold_start_v2.md` untouched)
- **Frozen Embeddings & Backbone:** `artifacts/embeddings/fullattn_fullsoftmax_seed43_20261124/` and `~/data/movielens/processed/checkpoints/transformer_v1_direct_seed43_fullattn_fullsoftmax.pt` (SHA-256 `9fd00d0f81153d48aa55a5d3ec728f5fbbb8a45a6110d103743038024340ad5d`; item embedding parity `max_abs_diff = 0.00e+00`)
- **Saved Checkpoints (gitignored):**
  - Arm 1 (`arm1_loss_only`): `artifacts/cold_start_v3/arm1_loss_only_seed42.pt` (selected Epoch `192`)
  - Arm 2 (`arm2_loss_plus_genome`): `artifacts/cold_start_v3/arm2_loss_plus_genome_seed42.pt` (selected Epoch `149`)
  - Full JSON summary: `artifacts/cold_start_v3/summary_seed42.json`
- **Hardware / Software:** `NVIDIA GeForce RTX 5080 Laptop GPU`, PyTorch `2.11.0+cu128`, total end-to-end runtime **`408.79s`**
- **Test-Set Discipline:** `test_token` was unread during Tasks 1–2 and evaluated **strictly once**, at the end, on the validation-winning arm (`arm2_loss_plus_genome`, Epoch `149`) only.

## Task 1: Mandatory Fail-Fast Sanity Gate

Re-ran the unchanged full-catalog validation gate across all `162,541` users using all `59,047` frozen learned item embeddings (`2.19s`):

| Metric | Obtained | Spec Target | Signed Diff | Tolerance | Status |
| --- | ---: | ---: | ---: | ---: | --- |
| **HR@10** | `0.348687` (`0.3486874081`) | `0.348687` | `+4.081e-07` | `<= 1.0e-06` | **PASSED** |
| **NDCG@10** | `0.211680` (`0.2116804249`) | `0.211680` | `+4.249e-07` | `<= 1.0e-06` | **PASSED** |
| **MRR@10** | `0.169642` (`0.1696420625`) | `0.169642` | `+6.247e-08` | `<= 1.0e-06` | **PASSED** |

Max absolute difference: `4.249e-07` (`<= 1.0e-06`). Item split (`seed = 42`) and Tag Genome coverage are identical to Part 12.1: `5,282` warm-train (`100.00%` genome coverage), `5,000` simulated-cold (`100.00%`), `48,765` `< 100`-interaction items (`7.25%`, `3,534 / 48,765`), and `59,047` total catalog (`23.40%`, `13,816 / 59,047`).

## Task 2: Two-Arm Training & Repaired Selection Summary

Both arms use the identical Part 12.1 MLP (`input_dim -> 256 -> 256 -> 256`, `ReLU`, `Dropout(0.1)`, linear output), loss $L = (1 - \cos(\hat{e}, e)) + (\log \|\hat{e}\|_2 - \log \|e\|_2)^2$, constant `Adam(lr=1e-3)`, `batch_size=512`, `seed=42`, `max_epochs=200`, `patience=20` on held-out warm v2 loss, and eligibility gate `epoch >= 5` & `mean_abs_norm_error <= 0.75`.

| Arm | Features (`dim`) | Params | Epochs Run | Stop Reason (Best Loss Ep) | First Eligible Ep | Selected Ep | Reload Max Diff | Train Time |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| **Arm 1 (`arm1_loss_only`)** | Base genres + year (`22`) | `137,472` | `200` | Max epochs (`0.549405` @ Ep `193`) | **`5`** | **`192`** | `0.00e+00` | `159.55s` |
| **Arm 2 (`arm2_loss_plus_genome`)** | Base + Tag Genome (`1,151`) | `426,496` | `170` | Early stop (`0.449699` @ Ep `150`) | **`7`** | **`149`** | `0.00e+00` | `137.78s` |

The eligibility gate cleanly blocked the Epoch-1 overshoot in both arms (`norm_err = 3.2154` for Arm 1, `2.3081` for Arm 2); for Arm 2, the `<= 0.75` norm-error cap also gated Epochs `5` (`0.8937`) and `6` (`0.8056`) until calibration crossed below `0.75` at Epoch `7` (`0.7240`).

### Held-Out Warm Diagnostics at Selected Checkpoints (`N = 5,000` simulated-cold items)

Target learned embedding L2 norm on the `5,000` held-out warm items: mean **`5.0903`** (std `0.6940`).

| Arm / Snapshot | Selected Ep | Held-Out v2 Loss | Mean Cosine | Mean Abs Norm Err | Pred Mean L2 Norm (Ratio) | Held-Out MSE | Val NDCG@10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No information (catalog mean) | — | `0.820310` | `0.226092` | `0.853312` | `4.2603` (`0.837x`) | `0.132841` | `0.000000` |
| **Arm 1 (`arm1_loss_only`)** | **`192`** | **`0.550462`** | **`0.469401`** | **`0.572990`** | **`4.8963`** (`0.962x`) | `0.104822` | **`0.008427`** |
| **Arm 2 (`arm2_loss_plus_genome`)** | **`149`** | **`0.455950`** | **`0.563461`** | **`0.536394`** | **`4.6714`** (`0.918x`) | `0.084008` | **`0.068671`** |

### Trajectory Reproduction vs. Part 12.1 100-Epoch Validation Diagnostic

| Arm | Part 12.1 100-Ep Diag Val NDCG@10 | Part 12.2 Same-Epoch Reproduction | Part 12.2 Selected Val NDCG@10 | Delta vs. Part 12.1 Diag |
| --- | ---: | ---: | ---: | ---: |
| **Arm 1 (`arm1_loss_only`)** | `0.007246` (Ep `90`) | `0.007246` (`0.00724636` @ Ep `90`) | **`0.008427`** (Ep `192`) | **`+0.001181`** (`+16.3%` rel) |
| **Arm 2 (`arm2_loss_plus_genome`)** | `0.064197` (Ep `100`) | `0.064197` (`0.06419705` @ Ep `100`) | **`0.068671`** (Ep `149`) | **`+0.004474`** (`+7.0%` rel) |

Both arms reproduce Part 12.1's 100-epoch validation trajectory to 6 decimal places, and running past Epoch `100` under loss-driven patience yields further validation gains in both arms (`+0.001181` for Arm 1; `+0.004474` for Arm 2, with Arm 2 peaking at Epoch `149`—one epoch before its Epoch `150` held-out loss minimum—and stopping cleanly at Epoch `170`).

## Task 3: Evaluation — Validation First, Test Once

Full-catalog scoring (`59,047` items, history masked per `src/metrics.py`) over users whose target belongs to the `5,000` simulated-cold items. Gap closed is `(Tower - Floor) / (Oracle - Floor)`.

### Validation — Arm 1 (`arm1_loss_only`, 22 dims, Selected Epoch `192`)

Validation population: `75,737 / 162,541` users (`46.60%`).

| Row | Simulated-Cold Item Embeddings | Val HR@10 | Val NDCG@10 | Val MRR@10 |
| --- | --- | ---: | ---: | ---: |
| **(a) Oracle** | Learned embeddings everywhere (ceiling) | `0.351189` | `0.212516` | `0.169980` |
| **(b) Tower** | Arm 1 predicted (Epoch `192`, selected) | `0.018089` | `0.008427` | `0.005553` |
| **(c) No information** | Mean of all `59,047` learned item embeddings (floor) | `0.000000` | `0.000000` | `0.000000` |
| **Oracle Gap Closed** | `(Tower - Floor) / (Oracle - Floor)` | **`5.15%`** | **`3.97%`** | **`3.27%`** |

### Validation — Arm 2 (`arm2_loss_plus_genome`, 1,151 dims, Selected Epoch `149`)

Validation population: `75,737 / 162,541` users (`46.60%`).

| Row | Simulated-Cold Item Embeddings | Val HR@10 | Val NDCG@10 | Val MRR@10 |
| --- | --- | ---: | ---: | ---: |
| **(a) Oracle** | Learned embeddings everywhere (ceiling) | `0.351189` | `0.212516` | `0.169980` |
| **(b) Tower** | Arm 2 predicted (Epoch `149`, selected) | `0.134122` | `0.068671` | `0.048999` |
| **(c) No information** | Mean of all `59,047` learned item embeddings (floor) | `0.000000` | `0.000000` | `0.000000` |
| **Oracle Gap Closed** | `(Tower - Floor) / (Oracle - Floor)` | **`38.19%`** | **`32.31%`** | **`28.83%`** |

### Arm Selection (Validation Only)

- **Winning arm:** **`arm2_loss_plus_genome`** (Epoch `149`), selected cleanly on the primary criterion `val NDCG@10` (`0.068671` vs. `0.008427` for `arm1_loss_only`—an **8.15×** advantage from Tag Genome features; tie-breakers not invoked).

### Single Test Evaluation — Winning Arm (`arm2_loss_plus_genome`, Epoch `149`)

Test population: `75,556 / 162,541` users (`46.48%`); fresh `train + val` user states encoded once from the frozen winning Transformer v1 checkpoint (`94.60s` encode, `97.54s` total test eval; `649` of `162,541` test targets—`0.40%`—have `< 10` train interactions and `68` have `0`).

| Row | Simulated-Cold Item Embeddings | Test HR@10 | Test NDCG@10 | Test MRR@10 |
| --- | --- | ---: | ---: | ---: |
| **(a) Oracle** | Learned embeddings everywhere (ceiling) | `0.322383` | `0.198507` | `0.160514` |
| **(b) Tower** | Arm 2 predicted (Epoch `149`, selected) | `0.125774` | `0.063247` | `0.044479` |
| **(c) No information** | Mean of all `59,047` learned item embeddings (floor) | `0.000000` | `0.000000` | `0.000000` |
| **Oracle Gap Closed** | `(Tower - Floor) / (Oracle - Floor)` | **`39.01%`** | **`31.86%`** | **`27.71%`** |

## Closing Assessment: The Full Cold-Start Arc (Parts 12, 12.1, 12.2)

Across this three-part cold-start arc, every failure mode had a distinct, falsifiable cause and was isolated one change at a time. **Part 12** (`results/cold_start.md`) delivered a clean null (`0.00%` test `NDCG@10` gap closed) because MSE regression on coarse `22`-dim genre-and-year features collapsed predicted L2 norms to `1.52–2.08` against `5.09` warm targets, starving cold items out of full-catalog dot-product top-10 lists while discrete `NDCG@10` patience halted training on the zero plateau. **Part 12.1** (`results/cold_start_v2.md`) fixed both the loss (cosine + log-norm) and the feature representation (`1,128` Tag Genome dimensions), yet still failed at the test gate (`0.01%` gap closed, test `NDCG@10 = 0.000017`) because an unguarded Epoch-1 radial norm overshoot (`8.30` and `7.29`) produced accidental nonzero `NDCG@10` (`0.000024`), locking selection onto Epoch `1` and triggering `NDCG@10` patience at Epoch `11` one epoch before calibrated hits turned on. **Part 12.2** repaired only stopping (continuous held-out loss, `patience = 20`, `max_epochs = 200`) and selection eligibility (`epoch >= 5` and `mean_abs_norm_error <= 0.75`), and the underlying design held up cleanly through the single test evaluation: norm calibration alone lifts genre+year validation `NDCG@10` to `0.008427` (`3.97%` gap closed), adding Tag Genome lifts validation `NDCG@10` 8.15× to `0.068671` (`32.31%` gap closed), and the single test evaluation of Arm 2 achieves **`0.063247` `NDCG@10`** (`0.125774` `HR@10`, `0.044479` `MRR@10`), closing **`31.86%`** of the `NDCG@10` oracle gap (`39.01%` `HR@10`, `27.71%` `MRR@10`) with almost no validation-to-test drop (`32.31% -> 31.86%`). One major realism caveat must remain attached to this headline number: MovieLens Tag Genome is itself community-derived and covers **`100.00%`** (`10,282 / 10,282`) of popular items (`>= 100` train interactions) but only **`7.25%`** (`3,534 / 48,765`) of items with fewer than `100` train interactions (`23.40%` of the catalog overall). Part 12.2 therefore proves that a simple offline MLP tower with norm-calibrated directional alignment recovers roughly a third of full-catalog collaborative ranking quality for **cold-start items that already have rich semantic/community metadata**—while closing the remaining `~68%` gap, and achieving the same result for truly zero-interaction catalog launches, still requires pre-launch multimodal content features (text synopses, cast/crew, imagery) and user–item contrastive alignment.
