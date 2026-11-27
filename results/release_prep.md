# Part 15: Release Preparation Audit & Dec 6 Checklist

Release-preparation audit for **RecoFoundation** (`mminaei/reco-foundation`). Target public release date: **2026-12-06**.

> **Status:** Preparation complete — repository remains **PRIVATE**, no git tag has been created, and nothing has been published.

- **Date:** 2026-11-26
- **Python / PyTorch:** Python `3.12.16`, PyTorch `2.11.0+cu128`
- **Repository Visibility Verified:** `PRIVATE` (`isPrivate: true`)

---

## 1. What Part 15 Changed

1. **Created [`README.md`](../README.md):** Project overview, Protocol A headline results table (every cell re-verified against its `results/*.md` source), full narrative matching all results notes (evaluation protocol, baselines, direct vs. multiscale matrix, v2 ablation ladder, separated Protocol B summary, Patterns A/B/C with staleness explanation, the 3-part cold-start arc with Tag Genome coverage caveat, FastAPI serving, and RecBole cross-check), traceable 1-sentence findings list, generic reproduction instructions (zero local home/username/venv paths), part-to-script map, and complete evidence index linking every file in `results/`.
2. **Created [`LICENSE`](../LICENSE):** Standard MIT License (`Copyright (c) 2026 Mohsen Minaei`).
3. **Hardened [`.gitignore`](../.gitignore):** Expanded from 3 lines (`__pycache__/`, `*.pyc`, `artifacts/`) to cover Python bytecode (`*.py[cod]`), `.pytest_cache/`, `artifacts/`, `checkpoints/`, binary arrays and model checkpoints (`*.npy`, `*.npz`, `*.pt`, `*.pth`, `*.ckpt`), and raw/processed datasets (`data/`, `*.parquet`, `*.csv`).
4. **Untracked `src/token_genres.npy` (`118,224` bytes):** Removed the only `.npy` binary from git tracking via `git rm --cached src/token_genres.npy` (leaving the local file intact and ignored by `.gitignore`; `src/dataset.py::load_genre_mapping` automatically rebuilds it from `items.parquet` if absent).
5. **Created `results/release_prep.md`:** This audit record and Dec 6 release checklist.
6. **Untouched per guardrails:** Zero edits to any existing `results/*.md` file, zero edits to `artifacts/embeddings/fullattn_fullsoftmax_seed43_20261124/manifest.json`, no visibility change, no git tag, no public posting.

---

## 2. Headline Table Source Re-Verification

Every cell in the `README.md` Headline Results table was programmatically cross-checked against its `results/*.md` source file after writing:

| README Row | Test HR@10 | Test NDCG@10 | Test MRR@10 | Latency p50 (ms) | Source File | Status |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| Poor Man's Inversion (`decay=0.9`) | `0.065220` | `0.033653` | `0.024148` | — | `results/baselines.md` | Exact match |
| BPR-MF (`dim=64`, `neg=1`) | `0.081346` | `0.040741` | `0.028577` | — | `results/baselines.md` | Exact match |
| SASRec (`dim=64`, `max_len=200`) | `0.137510` | `0.069309` | `0.048854` | — | `results/baselines.md` | Exact match |
| Transformer v1 best (`sampled256`, multiscale, 100 ep) | `0.286248` | `0.164726` | `0.127682` | — | `results/transformer_v1.md` | Exact match |
| Winning configuration (`fullattn_fullsoftmax`, 50 ep) | `0.315680` | `0.193148` | `0.155590` | `3.27` (`3.270`) | `results/transformer_v1.md`, `results/pattern_a.md` | Exact match |
| Pattern A (cascade + fixed MLP, Part 9.1) | `0.253678` | `0.145075` | `0.111914` | `0.78` (`0.778`) | `results/pattern_a.md` | Exact match |
| Pattern B (frozen Transformer + fixed MLP, Part 10) | `0.317132` | `0.194962` | `0.157495` | `3.64` (`3.639`) | `results/pattern_b.md` | Exact match |
| Pattern C (fine-tuned Transformer direct, Part 11) | `0.322165` | `0.198051` | `0.159969` | `3.50` (`3.497`) | `results/pattern_c.md` | Exact match |

All 101 relative links in `README.md` (including all 14 `results/*.md` notes) were verified valid.

---

## 3. Largest Tracked Files & Binary Audit

Checked all tracked files via `git ls-files` after untracking `src/token_genres.npy`:

- **Tracked `.npy` / `.npz` / `.pyc` / `.pyo` / `.pt` / `.pth` / `.ckpt` / `.parquet` / `.csv` files:** **`0`** (previously `1`: `src/token_genres.npy`, now untracked and gitignored).
- **`.git/` directory size:** `2.4 MiB`.
- **Top 15 largest tracked files (all plain-text source or Markdown):**

| Rank | Size (bytes) | File |
| ---: | ---: | --- |
| 1 | 128,728 | `src/pattern_a_ranker.py` |
| 2 | 93,482 | `src/pattern_b_serving.py` |
| 3 | 72,643 | `src/pattern_c_finetune.py` |
| 4 | 60,065 | `src/train_v1.py` |
| 5 | 58,132 | `src/cold_start_tower.py` |
| 6 | 50,683 | `src/cold_start_tower_v2.py` |
| 7 | 48,531 | `src/export_embeddings.py` |
| 8 | 48,278 | `src/cold_start_tower_v3.py` |
| 9 | 40,979 | `src/dataset.py` |
| 10 | 25,403 | `README.md` |
| 11 | 24,946 | `src/model.py` |
| 12 | 24,407 | `results/pattern_a.md` |
| 13 | 23,834 | `src/serve.py` |
| 14 | 17,591 | `src/train_sasrec.py` |
| 15 | 16,788 | `results/recbole_crosscheck.md` |

---

## 4. Hygiene Grep Results

Searched all tracked files with `git grep` across the following pattern groups:

| Search Category | Patterns Searched | Code, Tests, Configs, `README.md`, `LICENSE` | Frozen `results/*.md` & `manifest.json` |
| --- | --- | --- | --- |
| **Credentials / secrets** | `AKIA[0-9A-Z]{16}`, `ASIA[0-9A-Z]{16}`, `ghp_`, `gho_`, `github_pat_`, `sk-`, `xox[baprs]-`, `-----BEGIN ... PRIVATE KEY-----`, `AIza`, `aws_secret_access_key`, `AWS_SECRET`, `api_key=`, `secret_key=`, `password=`, `bearer <token>` | **0 hits** | **0 hits** |
| **Windows mount paths** | `/mnt/c` | **0 hits** | **0 hits** |
| **macOS home paths** | `/Users/` | **0 hits** | **0 hits** |
| **Linux absolute home path / local username** | `/home/<user>` and `<user>` | **0 hits** | **18 lines across 5 frozen files** (see note below) |
| **Local virtualenv paths** | `venv` | **0 hits** | **3 lines across 2 frozen notes** (`results/serving.md`: lines 18, 115; `results/recbole_crosscheck.md`: line 6) |

**Note on frozen provenance and results files (owner decision before Dec 6):**
Per Part 15 guardrails, no existing `results/*.md` file and no Part 8 provenance manifest was edited. The 18 lines containing the build machine's absolute `/home/<user>/data/movielens/...` path live strictly in those 5 frozen provenance/results files:
- `artifacts/embeddings/fullattn_fullsoftmax_seed43_20261124/manifest.json` (4 lines: lines 8, 37, 39, 43)
- `results/transformer_v1.md` (9 lines: lines 15–23, checkpoint paths column)
- `results/transformer_protocol_b.md` (2 lines: lines 9, 15)
- `results/embedding_export.md` (2 lines: lines 27, 31)
- `results/serving.md` (1 line: line 22)

All code (`src/`, `tests/`, `crosscheck/`), `requirements-serve.txt`, `.gitignore`, `README.md`, `LICENSE`, and `results/release_prep.md` contain **0** occurrences of the local home directory, username, or local venv path. Before flipping the repo public on Dec 6, either accept those 18 lines as benign local-machine provenance or sanitize them in a dedicated cleanup commit if you prefer zero username strings anywhere in the history.

---

## 5. Test Suite Result

Executed `pytest -v tests/test_serve.py` after all Part 15 edits and `.gitignore` / untracking updates:

- **Result:** **`16 / 16` passed** (`1` Starlette `httpx` deprecation warning, runtime `1.83s`).
- **Tests verified:**
  - `test_health_returns_ok_and_embedding_version`
  - `test_recommend_with_user_id_returns_k_unseen_items`
  - `test_recommend_with_default_k_is_ten`
  - `test_recommend_with_history_returns_k_excluding_supplied_items`
  - `test_unknown_user_id_returns_clean_404`
  - `test_empty_history_returns_clean_400`
  - `test_invalid_recommend_inputs_return_400` (4 parameterized cases)
  - `test_k_out_of_bounds_is_rejected` (4 parameterized cases)
  - `test_startup_fails_fast_on_manifest_shape_mismatch`
  - `test_scoring_parity_100_sampled_users_seed42` (`100 / 100` exact top-10 parity)

---

## 6. Dec 6, 2026 Release Checklist (Copyable Commands)

Run these steps on **2026-12-06** from the repository root on `main`:

### Step 1: Confirm clean working tree and up-to-date `main`

```bash
git checkout main
git pull --ff-only origin main
git status -sb
gh repo view mminaei/reco-foundation --json nameWithOwner,isPrivate,visibility
```

### Step 2: Flip repository visibility to public

```bash
# gh CLI 2.46.0 (add --accept-visibility-change-consequences on gh >= 2.55 if prompted)
gh repo edit mminaei/reco-foundation --visibility public
gh repo view mminaei/reco-foundation --json nameWithOwner,isPrivate,visibility
```

### Step 3: Create and push the `v1.0.0` release tag

```bash
git tag -a v1.0.0 -m "RecoFoundation v1.0.0: initial public release"
git push origin v1.0.0
```

*(Optional: create a GitHub Release attached to `v1.0.0`:)*

```bash
gh release create v1.0.0 \
  --title "RecoFoundation v1.0.0" \
  --notes "Initial public release of RecoFoundation: 20.8M-parameter Transformer backbone on MovieLens 25M under frozen full-catalog Protocol A, Netflix integration patterns A/B/C comparison, cold-start item tower arc, FastAPI serving layer, and RecBole 1.2.1 cross-check."
```

### Step 4: Verify the public GitHub page renders cleanly

```bash
# Confirm public HTTP 200 without authentication
curl -fsSLI https://github.com/mminaei/reco-foundation | head -n 5

# Open in browser (or visit https://github.com/mminaei/reco-foundation in an incognito window)
gh repo view mminaei/reco-foundation --web
```

Visual verification checklist in an incognito browser tab:
- [ ] Repo banner shows **Public** and **MIT license** badge in the right sidebar.
- [ ] `README.md` Headline Results table, Direct vs. Multiscale table, v2 Ablation Ladder table, and Part-to-Script map render with clean column alignment and no broken markdown syntax.
- [ ] Spot-check relative links in the Evidence Index (`results/*.md`) and `LICENSE` — all open cleanly on `main`.
- [ ] Tag `v1.0.0` appears under **Tags / Releases**.

---

## 7. Addendum (2026-11-26): Part 15.1 Path Sanitization

- **Owner decision:** Sanitize the 18 lines containing the build machine's absolute `/home/<user>/...` paths across the 5 frozen provenance/results files in a single cleanup commit on the current tree (no git history rewrite).
- **Files changed (5):**
  - `artifacts/embeddings/fullattn_fullsoftmax_seed43_20261124/manifest.json` (4 lines: 8, 37, 39, 43; SHA-256 fingerprints and all non-path values unchanged)
  - `results/transformer_v1.md` (9 lines: 15–23, checkpoint paths)
  - `results/transformer_protocol_b.md` (2 lines: 9, 15)
  - `results/embedding_export.md` (2 lines: 27, 31)
  - `results/serving.md` (1 line: 22)
- **Replacement form:** `/home/<user>/...` replaced with `~/...`, preserving the remainder of each path verbatim.
- **`src/serve.py` check:** No adjustment needed — `src/serve.py` already resolves `manifest.json["data_fingerprints"]["data_dir"]` via `_resolve_path`, which calls `Path(value).expanduser().resolve()`.
- **Grep verification:** `git grep -n "/home/<user>"` (exact local home path literal) across all tracked files returned **0 hits**.
- **Test verification:** `~/venv/reco-foundation/bin/python -m pytest -v tests/test_serve.py` passed **`16 / 16`** (`2.11s`), including startup validation against the edited `manifest.json` and the 100-user seed-42 scoring parity test.
- **History note:** By design, the original absolute path strings remain in earlier git history; this cleanup governs the current tree only.
