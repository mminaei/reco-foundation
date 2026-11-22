# Protocol B Baseline Results

Full-catalog ranking evaluation under Protocol B on MovieLens 25M (ratings strictly below `3.5` excluded before sorting, deduplication, and leave-one-out splitting; users with fewer than 3 surviving interactions dropped).
All runs use the frozen evaluation module in `src/metrics.py` with history masking and batch size 512 over the surviving Protocol B catalog.

- Date: 2026-11-22
- PyTorch: `2.11.0+cu128`
- GPU: `NVIDIA GeForce RTX 5080 Laptop GPU` (16 GB VRAM)
- Data directory: `~/data/movielens/processed_b`

## Protocol B Dataset Fingerprint

- Filter: `--min-rating 3.5` (ratings `>= 3.5` kept)
- Raw MovieLens 25M interactions: `25,000,095` across `162,541` users
- Dropped by rating filter (`< 3.5`): `9,369,966` interactions (127 users left with 0 interactions)
- Duplicate `(userId, movieId)` pairs removed: `0`
- Short users dropped (`< 3` surviving interactions): `266` users (`426` interactions)
- Surviving users: `162,148`
- Interactions kept: `15,629,703` (`15,305,407` training interactions, plus 1 validation and 1 test interaction per user)
- Surviving catalog size (`items.parquet`): `47,396` item tokens (token 0 reserved for padding)
- Full history length: `min=3`, `mean=96.4` (`96.39`), `max=12,802`
- Training sequence length: `min=1`, `mean=94.4` (`94.39`), `max=12,800`

## Results Table

| Model and Variant | Date | Seed | Key Settings | Val HR@10 | Val NDCG@10 | Val MRR@10 | Test HR@10 | Test NDCG@10 | Test MRR@10 | Runtime |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline 0: Poor Man's Inversion (plain average) | 2026-11-22 | N/A | decay=1.0, dim=64, eval_batch_size=512, Protocol B MF item embeddings | 0.083917 | 0.042363 | 0.029894 | 0.077121 | 0.038904 | 0.027445 | 1.9s |
| Baseline 0: Poor Man's Inversion (recency weighted) | 2026-11-22 | N/A | decay=0.9, dim=64, eval_batch_size=512, Protocol B MF item embeddings | 0.105780 | 0.055019 | 0.039711 | 0.096190 | 0.049493 | 0.035443 | 1.6s |
| Baseline 1: BPR Matrix Factorization | 2026-11-22 | 42 | dim=64, Adam lr=0.001, batch_size=8192, neg=1, max_epochs=100, patience=10, best_epoch=87, stopped_epoch=97, eval_batch_size=512 | 0.095407 | 0.047366 | 0.032966 | 0.084059 | 0.042155 | 0.029592 | 568.4s |
| Baseline 2: SASRec | 2026-11-22 | 42 | dim=64, max_len=200, layers=2, heads=2, dropout=0.2, Adam lr=0.001, batch_size=128, neg=1 BCE, max_epochs=60, patience=10, best_epoch=58, eval_batch_size=512 | 0.153335 | 0.076692 | 0.053685 | 0.141507 | 0.071300 | 0.050224 | 872.7s |

## Protocol Notes

- Protocol B is a separate evaluation protocol from Protocol A; its metrics are evaluated over the surviving 47,396-item catalog and 162,148 users and must not be mixed with Protocol A numbers.
- Validation scores predict `validation_token` from `train_tokens` and mask `train_tokens` plus padding token 0.
- Test scores predict `test_token` from `train_tokens` plus `validation_token` appended at the end (for Baseline 0 and Baseline 2) and mask `train_tokens`, `validation_token`, and padding token 0.
- Baseline 1 trains on `train_tokens` only and reuses its learned user vectors for both validation and test evaluation, masking `train_tokens` for validation and `train_tokens` plus `validation_token` for test.
- Baseline 1 saved its best-checkpoint item embedding table `(47397, 64)` to `~/data/movielens/processed_b/mf_item_embeddings.npy`.
