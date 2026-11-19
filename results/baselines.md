# Part 2 Baseline Results

Full-catalog ranking evaluation on MovieLens 25M (162,541 users, 59,047 item tokens, token 0 reserved for padding).
All runs use the frozen evaluation module in `src/metrics.py` with history masking and batch size 512.

- Date: 2026-11-19
- PyTorch: `2.11.0+cu128`
- GPU: `NVIDIA GeForce RTX 5080 Laptop GPU` (16 GB VRAM)

## Results Table

| Model and Variant | Date | Seed | Key Settings | Val HR@10 | Val NDCG@10 | Val MRR@10 | Test HR@10 | Test NDCG@10 | Test MRR@10 | Runtime |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline 0: Poor Man's Inversion (plain average) | 2026-11-19 | N/A | decay=1.0, dim=64, eval_batch_size=512, MF item embeddings | 0.050117 | 0.025079 | 0.017558 | 0.048886 | 0.024121 | 0.016708 | 2.5s |
| Baseline 0: Poor Man's Inversion (recency weighted) | 2026-11-19 | N/A | decay=0.9, dim=64, eval_batch_size=512, MF item embeddings | 0.069312 | 0.035580 | 0.025429 | 0.065220 | 0.033653 | 0.024148 | 2.0s |
| Baseline 1: BPR Matrix Factorization | 2026-11-19 | 42 | dim=64, Adam lr=0.001, batch_size=8192, neg=1, max_epochs=100, patience=10, best_epoch=78, stopped_epoch=88, eval_batch_size=512 | 0.085412 | 0.042223 | 0.029295 | 0.081346 | 0.040741 | 0.028577 | 897.8s |
| Baseline 2: SASRec | 2026-11-19 | 42 | dim=64, max_len=200, layers=2, heads=2, dropout=0.2, Adam lr=0.001, batch_size=128, neg=1 BCE, max_epochs=60, patience=10, best_epoch=52, eval_batch_size=512 | 0.148621 | 0.073998 | 0.051591 | 0.137510 | 0.069309 | 0.048854 | 903.0s |

## Protocol Notes

- Validation scores predict `validation_token` from `train_tokens` and mask `train_tokens` plus padding token 0.
- Test scores predict `test_token` from `train_tokens` plus `validation_token` appended at the end (for Baseline 0 and Baseline 2) and mask `train_tokens`, `validation_token`, and padding token 0.
- Baseline 1 trains on `train_tokens` only and reuses its learned user vectors for both validation and test evaluation, masking `train_tokens` for validation and `train_tokens` plus `validation_token` for test.
- Baseline 1 saved its best-checkpoint item embedding table `(59048, 64)` to `~/data/movielens/processed/mf_item_embeddings.npy`.
