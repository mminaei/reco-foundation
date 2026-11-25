# Versioned Embedding Export (`fullattn_fullsoftmax_seed43_20261124`)

This note documents the versioned item and user embedding export produced from the winning Week 1 Transformer v1 checkpoint (`fullattn_fullsoftmax`, direct mode, seed 43, Protocol A, test NDCG@10 `0.193148`).

Downstream Week 2 parts consume this versioned embedding artifact exclusively and never load the model checkpoint directly.

## Artifact Location and Tracking

- Artifact directory: `artifacts/embeddings/fullattn_fullsoftmax_seed43_20261124/`
- Version control policy: `artifacts/` is ignored in `.gitignore` so the large `.npy` binaries stay out of git; `artifacts/embeddings/fullattn_fullsoftmax_seed43_20261124/manifest.json` is force-added (`git add -f`) and tracked directly in git as the single provenance manifest.

| File | Shape | Dtype | Size (bytes) | Tracked in Git |
| --- | --- | --- | ---: | --- |
| `item_embeddings.npy` | `(59047, 256)` | `float32` | 60,464,256 | No (`.gitignore`) |
| `user_embeddings.npy` | `(162541, 256)` | `float32` | 166,442,112 | No (`.gitignore`) |
| `item_ids.npy` | `(59047,)` | `int32` | 236,316 | No (`.gitignore`) |
| `user_ids.npy` | `(162541,)` | `int32` | 650,292 | No (`.gitignore`) |
| `user_event_counts.npy` | `(162541,)` | `int32` | 650,292 | No (`.gitignore`) |
| `manifest.json` | — | JSON | 3,800 | Yes (`git add -f`) |

## Provenance

- **Created at:** `2026-11-24T23:08:11.858410-06:00`
- **Export script:** `src/export_embeddings.py`
- **Code commit at export time:** `7d9eec24c55f99b317daad3c2defde3cd203f080` (`git_tracked_dirty=false`)
- **Inference hardware / precision:** `NVIDIA GeForce RTX 5080 Laptop GPU`, `bf16` autocast, batch size `512`
- **Checkpoint path:** `/home/mohsen/data/movielens/processed/checkpoints/transformer_v1_direct_seed43_fullattn_fullsoftmax.pt`
- **Checkpoint SHA-256:** `9fd00d0f81153d48aa55a5d3ec728f5fbbb8a45a6110d103743038024340ad5d`
- **Checkpoint settings (from `.pt` metadata):** `mode=direct, seed=43, num_items=59047, dim=256, max_len=500, layers=7, heads=8, window=0, genre_profile=off, dropout=0.2, loss=full_softmax, best_epoch=50, trainable_params=20777216, tag=fullattn_fullsoftmax`
- **Results table settings (`results/transformer_v1.md`):** `dim=256, max_len=500, layers=7, heads=8, window=0, genre_profile=off, dropout=0.2, lr=0.001, batch_size=64, loss=full_softmax, epochs=50, patience=6, prec=bf16, tag=fullattn_fullsoftmax`
- **Data directory:** `/home/mohsen/data/movielens/processed` (Protocol A)
- **`sequences.parquet` SHA-256:** `3b45725039f0283783ff4a8c384ceab68ffbeb014af89e2b01e696515a84d0b2`
- **`items.parquet` SHA-256:** `0e5d0ffa1a216af6a18486f6282a180a83ea3772eb4e4e2cc73bffc201dcafa2`

## Embedding Definitions

- **Item embedding (`item_embeddings.npy`):** Rows `1..59047` of the model's weight-tied item embedding table (`model.item_emb.weight[1:]`, excluding padding row `0`), exported raw in `float32` with no normalization and aligned row-for-row with authoritative MovieLens `movieId` values in `item_ids.npy` from `items.parquet`.
- **User embedding (`user_embeddings.npy`):** Final transformer hidden state over train history only — computed in `eval()` mode with `bf16` autocast by passing each user's left-padded train sequence (full history minus validation and test items, built via `SequenceData.get_eval_batch(..., split="val", max_len=500)`) through `model.encode(...)` and taking the hidden state at the last non-padding position (`-1`, before `score_all_items`), stored raw in `float32` with no normalization in ascending `userId` order (`user_ids.npy`).
- **Train event counts (`user_event_counts.npy`):** Number of non-padding train events fed to the transformer per user (`min(len(train_tokens), 500)`), aligned with `user_ids.npy` (min `18`, mean `126.68`, max `500`; `9,598` of `162,541` users had raw train histories exceeding `max_len=500`).

## Verification Summary

- **Integrity:** All 5 `.npy` arrays reloaded fresh from disk match expected shapes, dtypes, byte sizes, and manifest SHA-256 digests; `0` NaNs and `0` Infs in both embedding arrays.
- **L2 norms (float64):** Item embeddings `min=3.717940`, `mean=6.797916`, `max=10.691864`; user embeddings `min=4.267692`, `mean=7.921420`, `max=11.909727`.
- **Alignment:** `59,047` unique `movieId`s in `item_ids.npy` matching `items.parquet`, and `162,541` unique strictly ascending `userId`s in `user_ids.npy` matching `sequences.parquet`.
- **Leakage guarantee:** Guaranteed by construction (`SequenceData.get_eval_batch(split="val")` reads only `train_tokens`/`train_ratings`/`train_gap_buckets`) and exhaustively verified across all `162,541` users (`0` validation-token collisions, `0` test-token collisions).
- **Ranking cross-check:** Scoring `user_embeddings @ item_embeddings.T` on the validation split via `src/metrics.py` reproduced the checkpoint's recorded `best_val_metrics` exactly (`HR@10=0.348687`, `NDCG@10=0.211680`, `MRR@10=0.169642`, `abs_diff=0.00e+00`).
