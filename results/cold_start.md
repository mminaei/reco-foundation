# Part 12: Multimodal Cold-Start Tower

Offline cold-start item tower evaluation on MovieLens 25M under **Protocol A** (`162,541` users, `59,047` item tokens, token `0` reserved for padding, leave-last-2-out by time `train -> val -> test`, frozen `src/metrics.py` full-catalog evaluation with history masking).

MovieLens 25M is interaction-dense, so genuinely cold items are rare (`649` of `162,541` test targets—`0.40%`—have fewer than `10` train interactions, and only `68` have `0`). To measure cold-start quality honestly, this study uses an item-level cold-start **simulation** holding out `5,000` warm items (`>= 100` train interactions) whose learned embeddings are hidden from the tower during training and replaced at evaluation time.

- **Date:** 2026-11-26
- **Script:** `src/cold_start_tower.py`
- **Frozen Embeddings & Backbone:** `artifacts/embeddings/fullattn_fullsoftmax_seed43_20261124/` and `~/data/movielens/processed/checkpoints/transformer_v1_direct_seed43_fullattn_fullsoftmax.pt` (SHA-256 `9fd00d0f81153d48aa55a5d3ec728f5fbbb8a45a6110d103743038024340ad5d`; neither fine-tuned nor regenerated; item embedding parity `max_abs_diff = 0.00e+00`)
- **Saved Tower Checkpoint:** `artifacts/cold_start/cold_start_tower_seed42.pt` (gitignored; summary at `artifacts/cold_start/summary_seed42.json`)
- **Hardware / Software:** `NVIDIA GeForce RTX 5080 Laptop GPU`, PyTorch `2.11.0+cu128`, total end-to-end runtime `117.31s`
- **Serving Latency:** The cold-start tower runs **offline** (cold item embeddings are precomputed at export / catalog-ingestion time and inserted into the item embedding table), so online serving latency is unchanged and no latency benchmark is measured.
- **Test-Set Discipline:** `test_token` was structurally excluded during Tasks 1–2 and loaded **once** in Task 3 strictly after model selection froze on validation.

## Task 1: Harness Verification & Sanity Gate

Scored frozen Part 8 validation user states (`train` history only) against all `59,047` frozen learned item embeddings across all `162,541` users via `src/metrics.py::evaluate_ranking` (`train` history + token `0` masked, `2.08s`):

| Metric | Obtained | Spec Target | Signed Diff | Tolerance | Status |
| --- | ---: | ---: | ---: | ---: | --- |
| **HR@10** | `0.348687` (`0.3486874081`) | `0.348687` | `+4.081e-07` | `<= 1.0e-06` | **PASSED** |
| **NDCG@10** | `0.211680` (`0.2116804249`) | `0.211680` | `+4.249e-07` | `<= 1.0e-06` | **PASSED** |
| **MRR@10** | `0.169642` (`0.1696420625`) | `0.169642` | `+6.247e-08` | `<= 1.0e-06` | **PASSED** |

## Item Split & Pure Content Features

- **Content Features (dim `22`, strictly interaction-free):**
  - `20`-dim genre multi-hot from `items.parquet` via `src/genre_map.json` (all listed genres; `4,568` items have `(no genres listed)` at index `0`; mean `1.81` genre tags per item).
  - Normalized release year parsed from `title` in `~/data/movielens/ml-25m/movies.csv`: `clip((year - 1995) / 25, -2, 2)` (`58,675` items parsed, range `[1874, 2019]`, `3,638` clipped at `-2`, `0` clipped at `+2`; `372` unparseable items set to `0.0`) plus a `has_year` binary flag (`1.0` / `0.0`).
  - Zero interaction-derived features (no popularity, rating counts, or `ratings.csv` aggregates).

- **Item-Level Split (`seed = 42`):**

| Partition | Definition | Item Count | Share of Catalog | Role |
| --- | --- | ---: | ---: | --- |
| Eligible warm items | `>= 100` train interactions | `10,282` | `17.41%` | Pool split into warm-train & simulated-cold |
| **Warm-train items** | Eligible minus simulated-cold | **`5,282`** | **`8.95%`** | Tower training targets |
| **Simulated-cold items** | Random sample (`seed = 42`) from eligible | **`5,000`** | **`8.47%`** | Never trained on; replaced at eval |
| Other items | `< 100` train interactions | `48,765` | `82.59%` | Keep learned embeddings throughout |
| **Total catalog** | Tokens `1..59,047` | **`59,047`** | **`100.00%`** | Full-catalog ranking pool |

- **Descriptive low-interaction test targets (all `162,541` users):** `649` test targets (`0.40%`) have fewer than `10` train interactions (`68` have `0` train interactions), confirming why MovieLens 25M requires a warm-item cold-start simulation for an informative measurement.

## Task 2: Cold-Start Tower Training Summary

- **Architecture:** MLP `22 -> 256 -> 256 -> 256` (`ReLU`, `Dropout(0.1)` after each hidden layer, unconstrained linear output; `137,472` trainable parameters).
- **Optimization & Selection:** MSE loss to learned item embeddings on the `5,282` warm-train items; `Adam(lr=1e-3)`, `batch_size=512`, `max_epochs=100`, `patience=10`, early stopping and checkpoint selection strictly on validation Row (b) `NDCG@10` (`11.95s` total training time).
- **Training Outcome:** Ran **`11` epochs** and stopped early (`patience = 10`), selecting **Epoch `1`** (`reload_max_abs_diff = 0.00e+00`). **The tower did not beat the no-information floor on validation** (`val NDCG@10 = 0.000000` vs floor `0.000000` across all `11` epochs).

| Diagnostic Snapshot | Held-Out Warm MSE (`N=5,000`) | Held-Out Warm Mean Cosine | Pred Mean L2 Norm | Target Mean L2 Norm |
| --- | ---: | ---: | ---: | ---: |
| No information (mean of all `59,047` learned items) | `0.132841` | `0.226092` | `4.2603` | `5.0903` |
| **Selected checkpoint (Epoch `1`)** | **`0.093950`** | **`0.286797`** | **`1.5216`** | **`5.0903`** |
| **Final epoch run (Epoch `11`, early stop)** | **`0.084345`** | **`0.420064`** | **`2.0760`** | **`5.0903`** |

## Task 3: Cold-Start Ranking Results (Validation First, Test Once)

Full-catalog scoring (`59,047` items, history masked per `src/metrics.py`) over users whose target item belongs to the `5,000` simulated-cold set. Validation uses frozen Part 8 `train`-history user states; test uses fresh `train + val` user states encoded once from the frozen winning Transformer checkpoint (`94.45s` encode).

### Validation Population (`75,737 / 162,541` users, `46.60%`)

| Row | Simulated-Cold Item Embeddings | Val HR@10 | Val NDCG@10 | Val MRR@10 |
| --- | --- | ---: | ---: | ---: |
| **(a) Oracle** | Learned embeddings everywhere (ceiling) | `0.351189` | `0.212516` | `0.169980` |
| **(b) Tower** | Tower-predicted (Epoch `1`, selected) | `0.000000` | `0.000000` | `0.000000` |
| **(c) No information** | Mean of all `59,047` learned item embeddings (floor) | `0.000000` | `0.000000` | `0.000000` |

### Test Population (`75,556 / 162,541` users, `46.48%` — Single Evaluation)

| Row | Simulated-Cold Item Embeddings | Test HR@10 | Test NDCG@10 | Test MRR@10 |
| --- | --- | ---: | ---: | ---: |
| **(a) Oracle** | Learned embeddings everywhere (ceiling) | `0.322383` | `0.198507` | `0.160514` |
| **(b) Tower** | Tower-predicted (Epoch `1`, selected) | `0.000000` | `0.000000` | `0.000000` |
| **(c) No information** | Mean of all `59,047` learned item embeddings (floor) | `0.000000` | `0.000000` | `0.000000` |

## Honest Assessment: How Much of the Oracle Gap Does Content Alone Close?

Under the frozen protocol, the cold-start tower closes **`0.0%` of the oracle gap** on both validation (`0.000000` vs `0.212516` NDCG@10) and test (`0.000000` vs `0.198507` NDCG@10), failing to beat the `0.000000` no-information floor even though it clearly learns real geometric alignment in embedding space (cutting held-out warm MSE from `0.132841` to `0.093950` at Epoch 1 and `0.084345` by Epoch 11, while lifting mean cosine similarity from `0.2261` to `0.2868` and `0.4201`). Three structural mechanisms explain this stark gap between embedding-space progress and full-catalog top-10 retrieval. First, **MSE norm shrinkage breaks dot-product comparability**: regressing a `256`-dim collaborative embedding from coarse features predicts the conditional mean `E[e_i | genre, year]`, which averages out item-specific variance and collapses predicted L2 norms to `1.52` (Epoch 1) and `2.08` (Epoch 11) versus `5.09` for warm learned embeddings and `7.16` for the `48,765` `<100`-interaction learned items; in an unnormalized full-catalog dot-product competition against `54,047` full-norm learned items, a typical user's top-10 cutoff sits around `+7.94`, whereas cold-tower target scores average `-3.38` at Epoch 1 and `-1.31` at Epoch 11. Second, **early stopping on discrete top-10 NDCG@10 stalls on the zero plateau**: because `val NDCG@10` stays identically `0.000000` through Epoch 11 while MSE and cosine are still improving, `patience = 10` halts training early and picks Epoch 1. Third, and most fundamentally, **20 genres plus release year carry too little discriminative signal to place a single unseen movie into top-10 of `59,047`**: a validation-only diagnostic extending the same training run to all `100` epochs (never touching test) reaches `heldout_warm_mse = 0.080761`, `heldout_warm_cosine = 0.4631`, and `pred_mean_l2_norm = 2.444`, yet validation `HR@10` still reaches only `0.000383` and `NDCG@10` only `0.000159` (`0.075%` of the `0.212516` oracle gap, mean target score `-0.21` vs `+7.94` top-10 cutoff). Content-only genre and year features locate a cold item's rough neighborhood in embedding space (`cos ~ 0.42–0.46`), which is enough for coarse thematic matching, but nowhere near enough—especially without rich multimodal signals (text synopsis, cast/director, imagery) and cosine/contrastive norm-calibrated training or dedicated cold-item candidate blending—to compete head-to-head against interaction-trained embeddings in full-catalog top-10 ranking.
