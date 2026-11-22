# Part 3 Transformer v1 Results

Full-catalog ranking evaluation on MovieLens 25M (162,541 users, 59,047 item tokens, token 0 reserved for padding).
All runs use the frozen evaluation module in `src/metrics.py` with history masking.

- Date: 2026-11-21
- PyTorch: `2.11.0+cu128`
- GPU: `NVIDIA GeForce RTX 5080 Laptop GPU`
- Baseline to beat (SASRec test NDCG@10): `0.069309`

## Results Table

| Mode | Seed | Key Settings | Params | Best Epoch | Val HR@10 | Val NDCG@10 | Val MRR@10 | Test HR@10 | Test NDCG@10 | Test MRR@10 | Runtime | Peak GPU Mem | Checkpoint Path |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| direct | 42 | dim=256, max_len=500, layers=7, heads=8, window=128, dropout=0.2, lr=0.001, batch_size=64, neg=256, epochs=30, patience=6, prec=bf16 | 20,777,216 | 30 | 0.278508 | 0.154907 | 0.117285 | 0.255923 | 0.143507 | 0.109328 | 7874.1s | 3348.6 MiB | `/home/mohsen/data/movielens/processed/checkpoints/transformer_v1_direct_seed42.pt` |
| multiscale | 42 | dim=256, max_len=500, layers=7, heads=8, window=128, dropout=0.2, lr=0.001, batch_size=64, neg=256, stage1=5, stage2=25, patience=6, prec=bf16 | 20,777,216 | 28 | 0.277776 | 0.154247 | 0.116675 | 0.253739 | 0.142055 | 0.108119 | 8043.2s | 3348.1 MiB | `/home/mohsen/data/movielens/processed/checkpoints/transformer_v1_multiscale_seed42.pt` |
| direct | 43 | dim=256, max_len=500, layers=7, heads=8, window=128, dropout=0.2, lr=0.001, batch_size=64, neg=256, epochs=50, patience=6, prec=bf16 | 20,777,216 | 50 | 0.295692 | 0.165985 | 0.126475 | 0.270836 | 0.153847 | 0.118244 | 13109.6s | 3348.6 MiB | `/home/mohsen/data/movielens/processed/checkpoints/transformer_v1_direct_seed43.pt` |
| direct | 43 | dim=256, max_len=500, layers=7, heads=8, window=0, dropout=0.2, lr=0.001, batch_size=64, loss=sampled256, epochs=50, patience=6, prec=bf16, tag=fullattn | 20,777,216 | 50 | 0.295095 | 0.165484 | 0.126022 | 0.269600 | 0.153180 | 0.117738 | 13076.7s | 3348.6 MiB | `/home/mohsen/data/movielens/processed/checkpoints/transformer_v1_direct_seed43_fullattn.pt` |
| direct | 43 | dim=256, max_len=500, layers=7, heads=8, window=0, genre_profile=off, dropout=0.2, lr=0.001, batch_size=64, loss=full_softmax, epochs=50, patience=6, prec=bf16, tag=fullattn_fullsoftmax | 20,777,216 | 50 | 0.348687 | 0.211680 | 0.169642 | 0.315680 | 0.193148 | 0.155590 | 19895.1s | 6659.3 MiB | `/home/mohsen/data/movielens/processed/checkpoints/transformer_v1_direct_seed43_fullattn_fullsoftmax.pt` |
| direct | 43 | dim=256, max_len=500, layers=7, heads=8, window=0, genre_profile=on, dropout=0.2, lr=0.001, batch_size=64, loss=full_softmax, epochs=50, patience=6, prec=bf16, tag=fullattn_fullsoftmax_genreprofile | 20,782,336 | 49 | 0.349044 | 0.211577 | 0.169382 | 0.314862 | 0.192969 | 0.155598 | 19640.1s | 6661.9 MiB | `/home/mohsen/data/movielens/processed/checkpoints/transformer_v1_direct_seed43_fullattn_fullsoftmax_genreprofile.pt` |
| multiscale | 43 | dim=256, max_len=500, layers=7, heads=8, window=128, dropout=0.2, lr=0.001, batch_size=64, neg=256, stage1=5, stage2=45, patience=6, prec=bf16 | 20,777,216 | 50 | 0.297033 | 0.167249 | 0.127689 | 0.272713 | 0.154738 | 0.118857 | 13269.0s | 3348.1 MiB | `/home/mohsen/data/movielens/processed/checkpoints/transformer_v1_multiscale_seed43.pt` |
| direct | 44 | dim=256, max_len=500, layers=7, heads=8, window=128, dropout=0.2, lr=0.001, batch_size=64, loss=sampled256, epochs=100, patience=6, prec=bf16 | 20,777,216 | 70 | 0.305025 | 0.171799 | 0.131182 | 0.279825 | 0.160404 | 0.124069 | 19900.8s | 3349.0 MiB | `/home/mohsen/data/movielens/processed/checkpoints/transformer_v1_direct_seed44.pt` |
| multiscale | 44 | dim=256, max_len=500, layers=7, heads=8, window=128, dropout=0.2, lr=0.001, batch_size=64, loss=sampled256, stage1=5, stage2=95, patience=6, prec=bf16 | 20,777,216 | 94 | 0.311995 | 0.177223 | 0.136126 | 0.286248 | 0.164726 | 0.127682 | 26061.3s | 3348.1 MiB | `/home/mohsen/data/movielens/processed/checkpoints/transformer_v1_multiscale_seed44.pt` |

## Comparison Against SASRec Baseline

- The `direct` arm (seed 42) beat the SASRec baseline (test NDCG@10 0.143507 vs 0.069309, delta +0.074198).
- The `multiscale` arm (seed 42) beat the SASRec baseline (test NDCG@10 0.142055 vs 0.069309, delta +0.072746).
- The `direct` arm (seed 43) beat the SASRec baseline (test NDCG@10 0.153847 vs 0.069309, delta +0.084538).
- The `direct` arm (seed 43, tag `fullattn`) beat the SASRec baseline (test NDCG@10 0.153180 vs 0.069309, delta +0.083871).
- The `direct` arm (seed 43, tag `fullattn_fullsoftmax`) beat the SASRec baseline (test NDCG@10 0.193148 vs 0.069309, delta +0.123839).
- The `direct` arm (seed 43, tag `fullattn_fullsoftmax_genreprofile`) beat the SASRec baseline (test NDCG@10 0.192969 vs 0.069309, delta +0.123660).
- The `multiscale` arm (seed 43) beat the SASRec baseline (test NDCG@10 0.154738 vs 0.069309, delta +0.085429).
- The `direct` arm (seed 44) beat the SASRec baseline (test NDCG@10 0.160404 vs 0.069309, delta +0.091095).
- The `multiscale` arm (seed 44) beat the SASRec baseline (test NDCG@10 0.164726 vs 0.069309, delta +0.095417).
