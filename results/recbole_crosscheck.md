# Part 14: RecBole External Cross-Check of Part 2 Baselines

Independent framework credibility check against Part 2 (`results/baselines.md`) on MovieLens 25M under **Protocol A** (`162,541` users, `59,047` item tokens `1..59047`, token `0` reserved for padding, exact leave-last-2-out split from `~/data/movielens/processed/sequences.parquet`, strictly full-catalog ranking over all `59,047` items — zero sampled evaluation).

- **Date:** 2026-11-26
- **Isolated venv:** `~/venv/recbole` (project venv `~/venv/reco-foundation`, existing `src/`, and existing `results/` untouched)
- **RecBole version:** `recbole==1.2.1` (unmodified)
- **Environment:** Python `3.11.18`, PyTorch `2.11.0+cu128`, NumPy `1.26.4`, SciPy `1.12.0`, Pandas `2.2.3`, PyArrow `18.1.0`
  - *Compatibility pins:* `ray<=2.6.3` (required by `recbole==1.2.1`) provides wheels up to Python `3.11`; `numpy<2` and `scipy<1.13` are required by RecBole 1.2.1; `pyarrow<19` and `pandas<2.3` match NumPy `1.26.4`; `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1` is set at runtime because PyTorch `>=2.6` defaults `torch.load` to `weights_only=True`, which rejects RecBole's pickled `Config` object inside best-checkpoint `.pth` files without forking RecBole.
- **Hardware:** WSL2 Linux, `NVIDIA GeForce RTX 5080 Laptop GPU` (`16,303 MiB` VRAM, driver `616.56`), 32 vCPUs, `23.59 GiB` RAM + `7.00 GiB` swap (`30.59 GiB` total virtual memory)
- **Working directory:** `crosscheck/recbole/` (`prepare_data.py`, `verify_history_semantics.py`, `run_recbole.py`, `probe_sasrec_blocker.py`, `bpr_ml25m.yaml`, `sasrec_ml25m.yaml`)

---

## 1. Split Generation & Verification (`crosscheck/recbole/prepare_data.py`)

Generated three RecBole benchmark files (`ml25m.train.inter`, `ml25m.valid.inter`, `ml25m.test.inter`) directly from `~/data/movielens/processed/sequences.parquet` in `4.04s` with header `user_id:token\titem_id:token\ttimestamp:float`. Because `sequences.parquet` stores exact chronological token order (`train_tokens -> validation_token -> test_token`) rather than raw Unix timestamps, strictly increasing per-user ordinal timestamps (`1..L` for `train_tokens`, `L + 1` for `validation_token`, `L + 2` for `test_token`) are emitted so any `(user_id, timestamp)` sort reproduces the exact parquet order with zero tie-breaking ambiguity.

| Check | `sequences.parquet` (Ground Truth) | Generated `.inter` Files (Disk Read-Back) | RecBole `Dataset` Loaded (`bpr.log`) | Status |
| --- | ---: | ---: | ---: | --- |
| Users | `162,541` (`1..162,541`) | `162,541` (all 3 splits) | `162,542` (`162,541` + `[PAD]`) | Exact match |
| Items (union) | `59,047` (`1..59,047`) | `59,047` (`1..59,047`; train `58,932`, valid `11,042`, test `11,606`) | `59,048` (`59,047` + `[PAD]`) | Exact match |
| Train interactions | `24,675,013` | `24,675,013` | `24,675,013` | Exact match |
| Valid interactions | `162,541` | `162,541` | `162,541` | Exact match |
| Test interactions | `162,541` | `162,541` | `162,541` | Exact match |
| Total interactions | `25,000,095` | `25,000,095` | `25,000,095` | Exact match |

---

## 2. Explicit History-Semantics Check (`crosscheck/recbole/verify_history_semantics.py`)

Verified on 3 deterministic users from `sequences.parquet` spanning short, medium, and truncated (`>200`) histories:
- `user_id = 6`: `len(train) = 24`, `val = 1071`, `test = 2306` → expected test history length `25`
- `user_id = 1`: `len(train) = 68`, `val = 293`, `test = 7237` → expected test history length `69`
- `user_id = 3`: `len(train) = 654`, `val = 4159`, `test = 1667` → expected test history length `200` (`(train + [val])[-200:]`)

### Findings

1. **`SASRec` + 3-column benchmark-file mode (`ml25m.{train,valid,test}.inter`) — FAILS:**
   - In unmodified RecBole `1.2.1`, `SequentialDataset._change_feat_format()` (`recbole/data/dataset/sequential_dataset.py:46-47`) skips `data_augmentation()` whenever `benchmark_filename` is set, and `SequentialDataset._benchmark_presets()` (`sequential_dataset.py:154-165`) expects pre-augmented files containing an `item_id_list:token_seq` column (`alias_of_item_id: [item_id_list]`).
   - Passing 3-column `(user_id, item_id, timestamp)` benchmark files immediately raises:
     `AttributeError: 'SequentialDataset' object has no attribute 'item_id_list_field'` (verified both on the 3-user check and on the full `ml25m` files in `44.47s`).

2. **`SASRec` test-time history sequence (pre-augmented sequential benchmark mode AND single-file `data_augmentation()` + `LS: valid_and_test`, `order: TO`, `MAX_ITEM_LIST_LENGTH: 200`):**
   - For all 3 sampled users, the decoded `item_id_list[:item_length]` consumed by `SASRec.full_sort_predict()` matches `(train_tokens + [validation_token])[-200:]` in timestamp order **100% element-for-element**, and targets match `test_token` exactly:
     - `user_id = 6` (`len = 25`): first 5 `[160, 1425, 2331, 882, 841]`, last 5 `[893, 1169, 899, 1863, 1071]`, target `2306` (`exact_sequence_match = True`).
     - `user_id = 1` (`len = 69`): first 5 `[5841, 1924, 1923, 1592, 1218]`, last 5 `[3471, 9121, 5574, 7194, 293]`, target `7237` (`exact_sequence_match = True`).
     - `user_id = 3` (`len = 200`): first 5 `[28840, 31780, 34178, 27038, 24539]`, last 5 `[14918, 16697, 20532, 15523, 4159]`, target `1667` (`exact_sequence_match = True`).
   - **Critical evaluation-masking divergence:** Unmodified RecBole `1.2.1` **forbids** `repeatable: False` for `ModelType.SEQUENTIAL` (`recbole/config/configurator.py:378-385` raises `ValueError: Sequential models currently only support repeatable recommendation, please set repeatable as True`), and `FullSortEvalDataLoader.collate_fn()` (`recbole/data/dataloader/general_dataloader.py:288`) unconditionally returns `history_index = None` when `is_sequential == True`. Consequently, `Trainer._full_sort_batch_eval()` only masks padding index `0` and **does not mask `train_tokens` or `validation_token`** during SASRec validation or test evaluation (`history_masking_passed_by_dataloader = False` in both modes).

3. **`BPR` + 3-column benchmark-file mode (`ml25m.{train,valid,test}.inter`, `repeatable: False`) — EXACT MATCH:**
   - `FullSortEvalDataLoader` masks exact `train_tokens` at validation (`24`, `68`, `654` items for users `6`, `1`, `3`) and exact `train_tokens + [validation_token]` at test (`25`, `69`, `655` items), plus padding index `0`, with `exact_mask_match = True` and `exact_target_match = True` for all 3 users.

---

## 3. Config Deltas & Unaligned Part 2 Settings

### BPR (`crosscheck/recbole/bpr_ml25m.yaml`)

**Deltas from RecBole 1.2.1 defaults (`overall.yaml`, `sample.yaml`, `BPR.yaml`):**

| Setting | RecBole Default | `bpr_ml25m.yaml` | Reason |
| --- | --- | --- | --- |
| `seed` | `2020` | `42` | Match Part 2 seed |
| `benchmark_filename` | `None` | `['train', 'valid', 'test']` | Use exact Protocol A split |
| `load_col` | `{'inter': ['user_id', 'item_id']}` | `{'inter': ['user_id', 'item_id']}` | Same (timestamps unused by BPR) |
| `epochs` | `300` | `100` | Match Part 2 `max_epochs=100` |
| `train_batch_size` | `2048` | `8192` | Match Part 2 `batch_size=8192` |
| `eval_args.mode` | `full` | `{'valid': 'full', 'test': 'full'}` | Explicitly enforce full-catalog ranking |
| `metrics` | `['Recall','MRR','NDCG','Hit','Precision']` | `['Hit', 'NDCG', 'MRR']` | Protocol A metrics |
| `valid_metric` | `MRR@10` | `NDCG@10` | Match Part 2 early-stopping metric |
| `eval_batch_size` | `4096` | `30232576` (`512 * 59048`) | For general models RecBole computes `users_per_batch = max(eval_batch_size // item_num, 1)`; `4096` would evaluate 1 user/batch, whereas `512 * 59048` matches Part 2's `eval_batch_size=512` users/batch (`1.9s/eval`) |
| `metric_decimal_place` | `4` | `6` | Match `results/baselines.md` precision |
| `show_progress` | `True` | `False` | Clean tmux log output |

**Part 2 BPR-MF settings that could not be identically aligned without forking RecBole:**
- **Weight initialization:** RecBole `BPR` uses `xavier_normal_initialization` (`recbole/model/general_recommender/bpr.py:44`); Part 2 `src/train_mf.py` uses `N(0, 0.01)`.
- **Loss numerical form:** RecBole `BPRLoss` computes `-log(1e-10 + sigmoid(pos - neg)).mean()`; Part 2 computes `F.softplus(-(pos - neg)).mean()` (identical up to `gamma=1e-10`).
- **Negative-sampling RNG & placement:** RecBole samples 1 uniform negative per positive excluding the user's training set on CPU via `Sampler.sample_by_key_ids`; Part 2 samples on GPU via sorted binary search.
- **Early-stopping boundary:** RecBole `early_stopping(..., max_step=10)` stops when `cur_step > 10` (11 non-improving epochs after best: best epoch `62` → stopped at epoch `73`); Part 2 stops at `epochs_no_improve >= 10` (10 non-improving epochs).

### SASRec (`crosscheck/recbole/sasrec_ml25m.yaml` — Blocked at Full 25M Scale)

**Intended deltas from RecBole defaults (`overall.yaml`, `sample.yaml`, `sequential.yaml`, `SASRec.yaml`):**
`seed: 42`, `benchmark_filename: ['train', 'valid', 'test']`, `load_col: {inter: ['user_id', 'item_id', 'timestamp']}`, `MAX_ITEM_LIST_LENGTH: 200` (default `50`), `hidden_dropout_prob: 0.2` (default `0.5`), `attn_dropout_prob: 0.2` (default `0.5`), `loss_type: BPR` (default `CE`; closest available 1-negative loss to Part 2's 1-negative BCE), `epochs: 60` (default `300`), `metrics: ['Hit', 'NDCG', 'MRR']`, `valid_metric: NDCG@10`, `eval_batch_size: 512`, `metric_decimal_place: 6`.

**Part 2 SASRec settings that cannot be aligned in unmodified RecBole 1.2.1:**
- **Loss & supervision granularity:** Part 2 `src/train_sasrec.py` computes 1-negative BCE (`softplus(-pos) + softplus(neg)`) across all shifted sequence positions `1..T` (`T <= 200`) in one forward pass per user (`162,541` sequences/epoch). RecBole `SASRec` (`sasrec.py:113-133`) only supports `BPR` or full-softmax `CE` and only computes loss at the **single final position** (`item_seq_len - 1`) per row, requiring prefix data augmentation (`24,512,472` train rows).
- **Transformer block norm & scaling:** Part 2 uses pre-norm (`norm1`/`norm2` before attention/FFN) plus `sqrt(d)` item embedding scaling and `final_norm`; RecBole `SASRec` uses post-norm (`TransformerEncoder`) with embedding `LayerNorm` and no `sqrt(d)` scaling.
- **Evaluation history masking:** RecBole forces `repeatable: True` and sets `history_index = None` for sequential models (no history masking).

### Evidence for the RecBole 1.2.1 SASRec Blocker (`crosscheck/recbole/probe_sasrec_blocker.py`)

Per the project guardrails, rather than substituting a smaller dataset, shortening context, subsampling training transitions, or switching to sampled evaluation, we recorded four compounding blockers on unmodified RecBole `1.2.1`:

1. **Benchmark-file schema failure (live test on `ml25m.{train,valid,test}.inter`, `44.47s`):**
   `create_dataset()` with `sasrec_ml25m.yaml` raises `AttributeError: 'SequentialDataset' object has no attribute 'item_id_list_field'` in `sequential_dataset.py:164`.
2. **Host RAM OOM wall at `MAX_ITEM_LIST_LENGTH = 200` (host has `23.59 GiB` RAM + `7.00 GiB` swap = `30.59 GiB` VM):**
   - Single-file `data_augmentation()` (`24,837,554` prefix rows): `item_id_list` (`int64`, `8 B`) = **`37.01 GiB`** + `timestamp_list` (`float32`, `4 B`, created unconditionally for all non-uid fields at `sequential_dataset.py:127`) = **`18.51 GiB`** → **`55.52 GiB`** for those two dense tensors alone (plus Python slice lists and DataFrame `>62 GiB`).
   - Pre-augmented sequential benchmark files (`item_id_list:token_seq`, no timestamp) with all `24,512,472` train prefixes (`24,837,554` total rows): **`37.01 GiB`** dense `int64` tensor alone (`>75 GiB` peak with `pd.read_csv(..., engine='python')` and `rnn_utils.pad_sequence`).
   - Even capping pre-augmented train prefixes to the last-200 window per user (`15,116,474` train + `325,082` valid/test = `15,441,556` rows): **`23.01 GiB`** dense `int64` tensor alone (`>50 GiB` peak during `pd.read_csv` + `pad_sequence`).
3. **GPU compute wall (direct RTX 5080 microbenchmark of unmodified RecBole `SASRec` at `seq_len=200`, `d=64`, `2` layers, `2` heads, `59,048` items; GPU-only lower bound excluding CPU dataloader & negative sampling):**

| RecBole `SASRec` Mode | Batch Size | Measured `ms/step` | `rows/s` | Peak VRAM | Est. Epoch (`24.51M` rows) | Est. 60 Epochs (`24.51M` rows) | Est. 60 Epochs (`15.12M` last-200 rows) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `loss_type=BPR` | `2048` | `210.65` | `9,722.1` | `9,510.6 MiB` | `2,521.3 s` (`42.0 m`) | **`42.02 h`** | `25.91 h` |
| `loss_type=BPR` | `128` | `25.78` | `4,965.4` | `666.1 MiB` | `4,936.7 s` (`82.3 m`) | **`82.28 h`** | `50.74 h` |
| `loss_type=CE` | `2048` | `219.23` | `9,341.7` | `9,510.6 MiB` | `2,624.0 s` (`43.7 m`) | **`43.73 h`** | `26.97 h` |
| `loss_type=CE` | `512` | `58.42` | `8,763.9` | `2,437.8 MiB` | `2,797.0 s` (`46.6 m`) | **`46.62 h`** | `28.75 h` |

   *(For comparison, Part 2 `src/train_sasrec.py` computes loss across all `<=200` positions per user sequence in parallel and completes all 60 epochs in `903.0 s` = `15.05 min`.)*

4. **Protocol A history-masking rejection:** `Config` raises `ValueError` on `repeatable: False` (`configurator.py:378-385`), and `FullSortEvalDataLoader` skips history masking (`history_index = None`), so even with sufficient RAM and 40+ hours of GPU time, unmodified RecBole `SASRec` cannot run history-masked Protocol A evaluation natively.

---

## 4. Comparison Table (Protocol A, Full-Catalog 59,047 Items, All 162,541 Users)

All RecBole BPR metrics verified from `crosscheck/recbole/logs/bpr.log` and `crosscheck/recbole/logs/bpr_summary.json` with `mode: {'valid': 'full', 'test': 'full'}`, `repeatable: False`, and zero sampled-eval references.

| Model | Implementation | Best Epoch | Val HR@10 | Val NDCG@10 | Val MRR@10 | Test HR@10 | Test NDCG@10 | Test MRR@10 | Delta vs Ours (Test NDCG@10) | Active Runtime |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **BPR-MF** | Ours (`src/train_mf.py`, Part 2) | 78 (stop 88) | `0.085412` | `0.042223` | `0.029295` | `0.081346` | `0.040741` | `0.028577` | — | `897.8s` |
| **BPR** | RecBole `1.2.1` (`bpr_ml25m.yaml`) | 63* (stop 74) | `0.083179` | `0.041403` | `0.028883` | `0.079703` | `0.040476` | `0.028718` | **`-0.000265` (`-0.65%`)** | `2,664.7s`† |
| **SASRec** | Ours (`src/train_sasrec.py`, Part 2) | 52 | `0.148621` | `0.073998` | `0.051591` | `0.137510` | `0.069309` | `0.048854` | — | `903.0s` |
| **SASRec** | RecBole `1.2.1` (`sasrec_ml25m.yaml`) | Blocked | — | — | — | — | — | — | Blocked (see §3) | — |

*\*RecBole logs 0-indexed epochs: best at `epoch 62` (63rd epoch), stopped at `epoch 73` (74 epochs completed).*
*†Active monotonic runtime (`time.perf_counter()`): `data_prep = 51.59s`, `fit = 2,608.50s` (`~35.2s/epoch`, including `1.9s/epoch` full-catalog eval), `test = 2.03s`, `total = 2,664.74s`. Wall-clock span (`16:32`–`17:50`) also included an OS sleep pause during epoch 34.*

Test-metric deltas for **BPR** (RecBole − Ours):
- **Test HR@10:** `0.079703 - 0.081346 = -0.001643` (`-2.02%`)
- **Test NDCG@10:** `0.040476 - 0.040741 = -0.000265` (`-0.65%`)
- **Test MRR@10:** `0.028718 - 0.028577 = +0.000141` (`+0.49%`)

---

## 5. Verdict

- **BPR classification: `strict`.** Both implementations trained on the exact same `24,675,013`-interaction split, used identical `dim=64`, `Adam lr=0.001`, `batch_size=8192`, `1` uniform negative excluding user training history, and evaluated full-catalog top-10 ranking over all `59,047` items with identical history masking (`train` on validation, `train + val` on test, plus padding token `0`). RecBole `1.2.1` lands at Test `NDCG@10 = 0.040476` vs our `0.040741` (`-0.65%`), `MRR@10 = 0.028718` vs `0.028577` (`+0.49%`), and `HR@10 = 0.079703` vs `0.081346` (`-2.02%`) — well within normal initialization and RNG variance. **This directly and strongly supports our Part 2 baseline numbers and confirms that our Protocol A split, history-masking logic, and frozen full-catalog evaluator (`src/metrics.py`) are not quietly wrong.**
- **SASRec classification: `not comparable` (blocked in unmodified RecBole 1.2.1 at ML-25M scale).** Unmodified RecBole `1.2.1` cannot consume 3-column benchmark files in `SequentialDataset`, cannot materialize `24.5M`–`24.8M` length-200 prefixes in `23.59 GiB` RAM (`37.01`–`55.52 GiB` dense tensors alone), would require `>=42` GPU-only hours for 60 epochs due to single-target-per-row forward passes, and cannot enable history masking (`repeatable=False` raises `ValueError`). Following the guardrail against downsampling or sampled evaluation, no RecBole SASRec number is claimed; our harness credibility is established by the `strict` full-scale BPR cross-check.

