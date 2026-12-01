# Part 16: Metaflow Example Running the Project 1 Baseline Pipeline

End-to-end local execution of the Project 1 (Protocol A) baseline pipeline orchestrated with Metaflow in [`examples/metaflow/reco_flow.py`](../examples/metaflow/reco_flow.py) (`RecoFlow`), calling the repository's unmodified tokenization, Poor Man's Inversion, BPR-MF training, and frozen full-catalog evaluation code.

- **Date:** 2026-12-01
- **Metaflow version:** `2.19.41`
- **Python / PyTorch:** Python `3.12.16`, PyTorch `2.11.0+cu128`
- **GPU:** `NVIDIA GeForce RTX 5080 Laptop GPU` (16 GB VRAM)
- **Serving test suite after install:** `16 / 16` passed (`python -m pytest -v tests/test_serve.py`, `2.41s`; `uv pip check` confirmed all 64 installed packages compatible)
- **Metaflow run path (run id):** `RecoFlow/1796132005569056` (`run_id`: `1796132005569056`)
- **Total wall-clock runtime:** `853.1s` (`14.22 min` from `Workflow starting` to `Done!`; `852.8s` measured inside the flow from `start` to `report`, well under 30 minutes with the full 100-epoch / patience-10 BPR-MF budget intact)

---

## How to Run

From the repository root, with `metaflow` installed in the project environment:

```bash
python examples/metaflow/reco_flow.py run
```

To inspect the stored artifacts from a completed run using the Metaflow Client API:

```bash
python -c "from metaflow import Run; r = Run('RecoFlow/1796132005569056'); print(r.data.report_text)"
```

---

## Step Graph

`RecoFlow` runs seven logical steps across eight tasks in local Metaflow execution:

1. **`start`** (`RecoFlow/1796132005569056/start/1`): records Protocol A metadata, the random seed (`42`), the Poor Man's Inversion decay grid (`[1.0, 0.9]`), and the exact Part 2 BPR-MF configuration (`embed_dim=64`, `lr=0.001`, `batch_size=8192`, `eval_batch_size=512`, `max_epochs=100`, `patience=10`, `seed=42`) as tracked artifacts (`run_params`, `mf_config`, `decays`).
2. **`prepare`** (`RecoFlow/1796132005569056/prepare/2`): verifies `sequences.parquet` (`162,541` users) and `items.parquet` (`59,047` items) exist under `~/data/movielens/processed` (regenerating them via unmodified `src/tokenize.py` if either is missing), verifies `mf_item_embeddings.npy` is present for Poor Man's Inversion, and records streaming SHA-256 digests as artifacts (`sequences_sha256`, `items_sha256`, `mf_embeddings_sha256`, `data_fingerprints`) before fanning out over `decays`.
3. **`eval_poor_mans` (foreach over `[1.0, 0.9]`)** (`RecoFlow/1796132005569056/eval_poor_mans/3` and `.../4`): runs two parallel branches on GPU—one for `decay=1.0` (plain average) and one for `decay=0.9` (recency weighted)—calling `src/poor_mans.py` (`load_data`, `compute_batch_user_vectors`) and the frozen full-catalog evaluator `src/metrics.py` (`evaluate_ranking`, full 59,047-item catalog, history masked, `eval_batch_size=512`, `k=10`), storing validation and test metrics as per-branch artifacts.
4. **`join`** (`RecoFlow/1796132005569056/join/5`): collects both `eval_poor_mans` branches into `poor_mans_results` and merges upstream parameter and dataset-hash artifacts via `merge_artifacts`.
5. **`train_bpr`** (`RecoFlow/1796132005569056/train_bpr/6`): invokes unmodified `src/train_mf.py` with the exact Part 2 hyperparameters, writing the freshly trained item embeddings to a temporary directory (so the frozen Part 2 `~/data/movielens/processed/mf_item_embeddings.npy` is never overwritten), hashes the trained `(59048, 64)` matrix, and stores validation/test metrics and early-stopping metadata (`best_epoch=78`, `stopped_epoch=88`).
6. **`report`** (`RecoFlow/1796132005569056/report/7`): assembles the three-baseline comparison table against frozen Part 2 references with exact deltas as Metaflow artifacts (`comparison_table`, `report_text`) and prints the full summary including the Metaflow run id and run path.
7. **`end`** (`RecoFlow/1796132005569056/end/8`): finalizes the flow run.

---

## Verified Data Fingerprints

Recorded by `prepare` (`data_regenerated=False`) and verified against the untouched files in `~/data/movielens/processed`:

| File | Rows / Shape | Size (bytes) | SHA-256 |
| --- | --- | ---: | --- |
| `sequences.parquet` | `162,541` users | `57,257,759` | `3b45725039f0283783ff4a8c384ceab68ffbeb014af89e2b01e696515a84d0b2` |
| `items.parquet` | `59,047` items | `2,026,526` | `0e5d0ffa1a216af6a18486f6282a180a83ea3772eb4e4e2cc73bffc201dcafa2` |
| `mf_item_embeddings.npy` (frozen Part 2 input) | `(59048, 64)` `float32` | `15,116,416` | `e850091d1c3e48f51fcec7ab2c4d10b47fd27b8895d74da448a6ea6d08dc8312` |
| `train_bpr` output embeddings (temp file) | `(59048, 64)` `float32` | `15,116,416` | `e850091d1c3e48f51fcec7ab2c4d10b47fd27b8895d74da448a6ea6d08dc8312` |

---

## Metrics Comparison vs. Frozen Part 2 Baselines

All metrics are evaluated on **MovieLens 25M** under frozen **Protocol A** (`162,541` users, full `59,047`-item catalog, padding token `0` and user history masked, `eval_batch_size=512`, `k=10`). Frozen Part 2 reference values are taken verbatim from [`results/baselines.md`](baselines.md). Deltas are computed as `RecoFlow - Part 2`.

### Validation Metrics (`train_tokens` -> `validation_token`)

| Model | RecoFlow Val HR@10 | Part 2 Val HR@10 | Delta HR@10 | RecoFlow Val NDCG@10 | Part 2 Val NDCG@10 | Delta NDCG@10 | RecoFlow Val MRR@10 | Part 2 Val MRR@10 | Delta MRR@10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Poor Man's Inversion (`decay=1.0`) | `0.050117` | `0.050117` | `0.000000` | `0.025079` | `0.025079` | `0.000000` | `0.017558` | `0.017558` | `0.000000` |
| Poor Man's Inversion (`decay=0.9`) | `0.069312` | `0.069312` | `0.000000` | `0.035580` | `0.035580` | `0.000000` | `0.025429` | `0.025429` | `0.000000` |
| BPR-MF (`dim=64`, `seed=42`, `best_ep=78`) | `0.085412` | `0.085412` | `0.000000` | `0.042223` | `0.042223` | `0.000000` | `0.029295` | `0.029295` | `0.000000` |

### Test Metrics (`train_tokens + validation_token` -> `test_token`)

| Model | RecoFlow Test HR@10 | Part 2 Test HR@10 | Delta HR@10 | RecoFlow Test NDCG@10 | Part 2 Test NDCG@10 | Delta NDCG@10 | RecoFlow Test MRR@10 | Part 2 Test MRR@10 | Delta MRR@10 | Step Runtime |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Poor Man's Inversion (`decay=1.0`) | `0.048886` | `0.048886` | `0.000000` | `0.024121` | `0.024121` | `0.000000` | `0.016708` | `0.016708` | `0.000000` | `4.4s` |
| Poor Man's Inversion (`decay=0.9`) | `0.065220` | `0.065220` | `0.000000` | `0.033653` | `0.033653` | `0.000000` | `0.024148` | `0.024148` | `0.000000` | `4.4s` |
| BPR-MF (`dim=64`, `seed=42`, `best_ep=78`, `stop=88`) | `0.081346` | `0.081346` | `0.000000` | `0.040741` | `0.040741` | `0.000000` | `0.028577` | `0.028577` | `0.000000` | `841.7s` (`843.3s` step) |

- **BPR-MF reproduction check:** `train_bpr` stopped at the exact same epoch (`88`, `best_epoch=78`), reached Test NDCG@10 **`0.040741`** (delta **`+0.000000`** vs. Part 2 reference `0.040741`), and wrote an item embedding matrix with the exact same SHA-256 digest (`e850091d1c3e48f51fcec7ab2c4d10b47fd27b8895d74da448a6ea6d08dc8312`) as Part 2.
- **Poor Man's Inversion precision note:** `eval_poor_mans` stores full `float64` values directly from `src/metrics.py` (`test_ndcg10 = 0.02412106663413193` for `decay=1.0`, `0.03365281184174161` for `decay=0.9`), which match the 6-decimal Part 2 figures (`0.024121` and `0.033653`) identically after rounding (`+6.66e-8` and `-1.88e-7` from 6-decimal formatting).

---

## What Metaflow Changed—and What It Did Not

Wrapping the Project 1 baseline pipeline in Metaflow did not alter any modeling logic, data split, masking rule, or numerical outcome: `RecoFlow` invokes the exact unmodified `src/` modules under frozen Protocol A and reproduces all three baselines to `0.000000` delta (even matching Part 2's BPR-MF item embedding tensor bit-for-bit on this GPU and PyTorch stack). What Metaflow added around that unchanged computation is orchestration hygiene: every run's parameters, input parquet SHA-256 fingerprints, per-branch evaluation dicts, trained-embedding digest, and final comparison table are automatically persisted as immutable, queryable artifacts under a unique run path (`RecoFlow/1796132005569056`); independent baselines fan out cleanly via `foreach` (`eval_poor_mans`) and fan back in through `join`; and any failed or iterated downstream step (such as reformatting `report` after a 14-minute `train_bpr` run) can be resumed with `python examples/metaflow/reco_flow.py resume` without re-running completed upstream steps.
