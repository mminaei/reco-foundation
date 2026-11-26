# Part 13: FastAPI Serving for the Versioned Embedding Artifact

Production-shaped Pattern A HTTP serving layer over the frozen Part 8 versioned embedding artifact (`artifacts/embeddings/fullattn_fullsoftmax_seed43_20261124/`). The service performs no model training, no fine-tuning, and no evaluation against the protocol; `sequences.parquet` is read strictly for `user_id` and `train_tokens` (validation and test splits are never read).

- **Date:** 2026-11-26
- **Service module:** `src/serve.py`
- **Test suite:** `tests/test_serve.py`
- **Dependencies:** `requirements-serve.txt` (`fastapi==0.165.0`, `uvicorn==0.54.0`, `httpx==0.29.0`, `pytest==9.2.0`)
- **Artifact version:** `fullattn_fullsoftmax_seed43_20261124` (`59,047 × 256` item embeddings, `162,541 × 256` user embeddings, `float32`, validated against `manifest.json` at startup)
- **Startup time:** `0.242 s` (loads all 5 `.npy` arrays, validates shapes/dtypes/counts/finiteness against `manifest.json`, verifies `items.parquet` and `movies.csv` alignment, and loads `train_tokens` offsets from `sequences.parquet`)

## How to Run

Install the serving dependencies (if not already installed in the repo environment) and launch with `uvicorn` from the repository root:

```bash
EMBEDDING_ARTIFACT_DIR=artifacts/embeddings/fullattn_fullsoftmax_seed43_20261124 \
  ~/venv/reco-foundation/bin/uvicorn src.serve:app --host 127.0.0.1 --port 8000
```

- `EMBEDDING_ARTIFACT_DIR` sets the artifact directory path (defaults to `artifacts/embeddings/fullattn_fullsoftmax_seed43_20261124` when unset). Its directory basename is the `embedding_version` returned on every response and must match `manifest.json["artifact_version"]`.
- Optional overrides: `RECO_DATA_DIR` (defaults to `manifest.json["data_fingerprints"]["data_dir"]`, `/home/mohsen/data/movielens/processed`) and `MOVIES_CSV_PATH` (defaults to `/home/mohsen/data/movielens/ml-25m/movies.csv`).
- On startup, any missing file, shape/dtype/count mismatch against `manifest.json`, non-finite embedding value, or metadata alignment error raises `ArtifactValidationError` and aborts boot cleanly.

## Endpoint Contract

### `GET /health`

Returns service liveness and the loaded embedding version string:

```json
{
  "status": "ok",
  "embedding_version": "fullattn_fullsoftmax_seed43_20261124"
}
```

### `POST /recommend`

Request body (JSON, extra fields forbidden):

| Field | Type | Constraints | Description |
| --- | --- | --- | --- |
| `k` | `int` | `1 <= k <= 100`, default `10` | Number of recommendations to return |
| `user_id` | `int \| null` | Mutually exclusive with `history` | Known MovieLens `userId` in `user_ids.npy`; scores stored user embedding against all items and masks `train_tokens` from `sequences.parquet` |
| `history` | `list[int] \| null` | Non-empty list of 1-based item tokens (`1..59047`), ordered oldest to most recent; mutually exclusive with `user_id` | Baseline 0 poor man's recency-weighted mean (`decay = 0.9`, most recent item weight `1.0`) of item embeddings; masks the supplied tokens |

Error behavior:
- Unknown `user_id`: HTTP `404` with plain `{"detail": "Unknown user_id: ..."}` (no stack trace).
- Empty `history`, out-of-range item token, or supplying both/neither of `user_id` and `history`: HTTP `400` with plain `{"detail": "..."}`.
- `k` outside `[1, 100]` or malformed payload: HTTP `422`.

Example request (`POST /recommend`):

```json
{
  "user_id": 1,
  "k": 5
}
```

Example response (`200 OK`):

```json
{
  "embedding_version": "fullattn_fullsoftmax_seed43_20261124",
  "source": "user_embedding",
  "recommendations": [
    {
      "token": 5906,
      "movie_id": 6017,
      "title": "Divine Intervention (Yadon ilaheyya) (2002)",
      "score": 6.648377418518066
    },
    {
      "token": 5504,
      "movie_id": 5613,
      "title": "8 Women (2002)",
      "score": 6.616275787353516
    },
    {
      "token": 5207,
      "movie_id": 5314,
      "title": "Behind the Sun (Abril Despedaçado) (2001)",
      "score": 6.4815216064453125
    },
    {
      "token": 6670,
      "movie_id": 6792,
      "title": "Barber of Siberia, The (Sibirskij tsiryulnik) (1998)",
      "score": 6.455618858337402
    },
    {
      "token": 9574,
      "movie_id": 31584,
      "title": "Rosenstrasse (2003)",
      "score": 6.007087707519531
    }
  ]
}
```

For `history` requests, `source` is `"history_mean"` (labeling the Baseline 0 poor man's recency-weighted mean with `decay = 0.9`) and `recommendations` follows the same `{token, movie_id, title, score}` schema.

## Verification Results

### 1. Scoring Parity (100 Sampled Known Users, Seed 42)

For 100 known users sampled without replacement (`np.random.default_rng(42)`), `EmbeddingService.recommend_for_user(uid, k=10)` was compared against an independent fresh-from-disk NumPy computation (`user_embeddings @ item_embeddings.T`, `train_tokens` masked to `-inf`, stable descending sort):

- **Exact top-10 token-list matches:** **`100 / 100`** (identical against both batched `user_embeddings[sample] @ item_embeddings.T` and single-user `user_embeddings[i] @ item_embeddings.T`).

### 2. API and Startup Validation Tests (`tests/test_serve.py`)

Command: `~/venv/reco-foundation/bin/python -m pytest -v tests/test_serve.py`

- **Result:** **`16 / 16` passed** (`1.36s`), covering:
  - `GET /health` returns `status="ok"` and `embedding_version="fullattn_fullsoftmax_seed43_20261124"`
  - `POST /recommend` with `user_id` returns `k` unique items (and default `k=10`), descending by score, with zero overlap against that user's `train_tokens`
  - `POST /recommend` with `history` returns `k` items excluding all supplied tokens, matching direct NumPy Baseline 0 recency-weighted mean (`decay = 0.9`)
  - Unknown `user_id` returns clean HTTP `404` without a stack trace
  - Empty `history`, both/neither `user_id` and `history`, and out-of-range item tokens return clean HTTP `400` without a stack trace
  - Out-of-bounds `k` (`0`, `-5`, `101`, `1000`) is rejected with HTTP `422`
  - Startup fails fast with `ArtifactValidationError` on a `manifest.json` shape mismatch
  - 100-user seed-42 scoring parity regression test (`100 / 100`)

## Latency Benchmark

Measured in-process via FastAPI's `TestClient` across **200 requests** (`k = 10`, sampled known users, `seed = 42`) following **20 warmup requests**. Because `TestClient` invokes the ASGI application directly in-process, **these numbers exclude TCP/network serialization and socket round-trip time**.

| Measurement | p50 (ms) | p95 (ms) | p99 (ms) | Mean (ms) | Min / Max (ms) | Notes |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **`POST /recommend` via `TestClient` (in-process, no network)** | **1.617** | **3.455** | **5.177** | **1.988** | `1.083 / 27.994` | Full FastAPI + Starlette + Pydantic + CPU NumPy |
| Internal `service.recommend_for_user` (CPU NumPy only) | 0.315 | 0.656 | 0.771 | 0.369 | `0.257 / 1.080` | Dot product + history mask + top-10 + metadata |
| Part 9 reference: Stage 1 raw dot product (GPU, top-500) | 0.475 | 0.537 | 0.618 | 0.478 | — | PyTorch CUDA in `results/pattern_a.md`, no HTTP framework |

As expected, full `POST /recommend` latency (`1.617 ms` p50 / `5.177 ms` p99) is higher than Part 9's `0.475 ms` p50 raw Stage 1 dot product: the CPU NumPy scoring core itself takes `0.315 ms` p50, while FastAPI routing, Pydantic request/response validation, JSON serialization, and Starlette sync-endpoint threadpool dispatch add ~`1.30 ms` of framework overhead at p50.

## Design Notes

Versioning the embedding artifact by directory name and binding every response to `embedding_version` guarantees end-to-end traceability back to `manifest.json` (checkpoint SHA-256, data parquet hashes, export commit, and creation timestamp) so offline quality numbers, online logs, and rollbacks always refer to an immutable snapshot rather than a mutable checkpoint or database table. Loading the full artifact (`~228 MB` of contiguous `float32` embeddings plus compact Arrow-offset `train_tokens`) into RAM once at startup keeps every request deterministic, lock-free, and sub-2ms without requiring a GPU, model runtime, or external vector index at this catalog scale (`59,047` items), while failing fast before traffic arrives if any array disagrees with its manifest. Finally, the `history` path (`source = "history_mean"`) is explicitly a Baseline 0 "poor man's" recency-weighted average (`decay = 0.9`) over frozen item vectors: it is a lightweight, zero-model fallback for arbitrary or session-only item lists, and it is **not** a forward pass of the 7-layer Transformer encoder—it ignores attention interactions, ratings, and time-gap buckets, and therefore does not match the sequence-modeling accuracy of the stored `user_embedding` vectors or of Pattern B online Transformer inference.
