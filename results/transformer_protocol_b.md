# Transformer v1 Results

Full-catalog ranking evaluation on MovieLens 25M (162,148 users, 47,396 item tokens, token 0 reserved for padding).
All runs use the frozen evaluation module in `src/metrics.py` with history masking.

- Date: 2026-11-22
- PyTorch: `2.11.0+cu128`
- GPU: `NVIDIA GeForce RTX 5080 Laptop GPU`
- Data directory: `/home/mohsen/data/movielens/processed_b`

## Results Table

| Mode | Seed | Key Settings | Params | Best Epoch | Val HR@10 | Val NDCG@10 | Val MRR@10 | Test HR@10 | Test NDCG@10 | Test MRR@10 | Runtime | Peak GPU Mem | Checkpoint Path |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| direct | 42 | dim=256, max_len=500, layers=7, heads=8, window=0, genre_profile=off, dropout=0.2, lr=0.001, batch_size=64, loss=full_softmax, epochs=50, patience=6, prec=bf16, tag=protocolb_fullsoftmax, data_dir=/home/mohsen/data/movielens/processed_b | 17,794,560 | 50 | 0.319714 | 0.188130 | 0.147852 | 0.288496 | 0.170420 | 0.134351 | 16130.7s | 5879.1 MiB | `/home/mohsen/data/movielens/processed_b/checkpoints/transformer_v1_direct_seed42_protocolb_fullsoftmax.pt` |
