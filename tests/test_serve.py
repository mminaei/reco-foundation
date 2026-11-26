"""API and startup validation tests for src/serve.py."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.serve import (
    DEFAULT_ARTIFACT_DIR,
    DEFAULT_ARTIFACT_NAME,
    DEFAULT_DATA_DIR,
    HISTORY_DECAY,
    ArtifactValidationError,
    app,
    create_app,
)
import pyarrow.parquet as pq


@pytest.fixture(scope="module")
def client() -> TestClient:
    with TestClient(app) as test_client:
        yield test_client


def test_health_returns_ok_and_embedding_version(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body == {
        "status": "ok",
        "embedding_version": DEFAULT_ARTIFACT_NAME,
    }


def test_recommend_with_user_id_returns_k_unseen_items(client: TestClient) -> None:
    service = app.state.service
    user_id = int(service.user_ids[0])
    train_history = set(service.get_user_train_history(user_id).tolist())
    assert len(train_history) > 0

    response = client.post("/recommend", json={"user_id": user_id, "k": 15})
    assert response.status_code == 200
    body = response.json()

    assert body["embedding_version"] == DEFAULT_ARTIFACT_NAME
    assert body["source"] == "user_embedding"

    recs = body["recommendations"]
    assert len(recs) == 15

    seen_tokens: set[int] = set()
    prev_score = float("inf")
    for item in recs:
        assert set(item.keys()) == {"token", "movie_id", "title", "score"}
        assert isinstance(item["token"], int)
        assert isinstance(item["movie_id"], int)
        assert isinstance(item["title"], str) and len(item["title"]) > 0
        assert isinstance(item["score"], float)
        assert item["token"] not in train_history
        assert item["token"] not in seen_tokens
        seen_tokens.add(item["token"])
        assert item["score"] <= prev_score
        prev_score = item["score"]


def test_recommend_with_default_k_is_ten(client: TestClient) -> None:
    user_id = int(app.state.service.user_ids[10])
    response = client.post("/recommend", json={"user_id": user_id})
    assert response.status_code == 200
    body = response.json()
    assert body["embedding_version"] == DEFAULT_ARTIFACT_NAME
    assert body["source"] == "user_embedding"
    assert len(body["recommendations"]) == 10


def test_recommend_with_history_returns_k_excluding_supplied_items(
    client: TestClient,
) -> None:
    history = [1, 260, 50, 318]
    response = client.post("/recommend", json={"history": history, "k": 12})
    assert response.status_code == 200
    body = response.json()

    assert body["embedding_version"] == DEFAULT_ARTIFACT_NAME
    assert body["source"] == "history_mean"

    recs = body["recommendations"]
    assert len(recs) == 12
    rec_tokens = [item["token"] for item in recs]
    assert len(set(rec_tokens)) == 12
    assert set(rec_tokens).isdisjoint(set(history))

    # Cross-check exact recency-weighted mean (decay=0.9) parity against NumPy.
    service = app.state.service
    idx = np.asarray(history, dtype=np.int64) - 1
    ages = np.arange(len(history) - 1, -1, -1, dtype=np.int64)
    weights = np.power(HISTORY_DECAY, ages, dtype=np.float64).astype(np.float32)
    expected_vec = (weights @ service.item_embeddings[idx]) / np.sum(
        weights, dtype=np.float32
    )
    expected_scores = expected_vec @ service.item_embeddings.T
    expected_scores[idx] = -np.inf
    expected_top = (np.argsort(-expected_scores, kind="stable")[:12] + 1).tolist()
    assert rec_tokens == expected_top


def test_unknown_user_id_returns_clean_404(client: TestClient) -> None:
    response = client.post("/recommend", json={"user_id": 999_999_999, "k": 10})
    assert response.status_code == 404
    body = response.json()
    assert "detail" in body
    assert isinstance(body["detail"], str)
    assert "999999999" in body["detail"]
    assert "Traceback" not in response.text


def test_empty_history_returns_clean_400(client: TestClient) -> None:
    response = client.post("/recommend", json={"history": [], "k": 10})
    assert response.status_code == 400
    body = response.json()
    assert "detail" in body
    assert isinstance(body["detail"], str)
    assert "Traceback" not in response.text


@pytest.mark.parametrize(
    "payload",
    [
        {"user_id": 1, "history": [1, 2], "k": 10},
        {"k": 10},
        {"history": [0], "k": 10},
        {"history": [999_999], "k": 10},
    ],
)
def test_invalid_recommend_inputs_return_400(
    client: TestClient, payload: dict[str, object]
) -> None:
    response = client.post("/recommend", json=payload)
    assert response.status_code == 400
    body = response.json()
    assert "detail" in body
    assert isinstance(body["detail"], str)
    assert "Traceback" not in response.text


@pytest.mark.parametrize("bad_k", [0, -5, 101, 1000])
def test_k_out_of_bounds_is_rejected(client: TestClient, bad_k: int) -> None:
    response = client.post("/recommend", json={"user_id": 1, "k": bad_k})
    assert response.status_code == 422
    assert "Traceback" not in response.text


def test_startup_fails_fast_on_manifest_shape_mismatch(tmp_path: Path) -> None:
    broken_dir = tmp_path / "broken_artifact_v1"
    broken_dir.mkdir()

    np.save(broken_dir / "item_embeddings.npy", np.zeros((4, 8), dtype=np.float32))
    np.save(broken_dir / "user_embeddings.npy", np.zeros((3, 8), dtype=np.float32))
    np.save(broken_dir / "item_ids.npy", np.arange(1, 5, dtype=np.int32))
    np.save(broken_dir / "user_ids.npy", np.arange(1, 4, dtype=np.int32))
    np.save(broken_dir / "user_event_counts.npy", np.ones(3, dtype=np.int32))

    # Deliberately declare wrong item_embeddings shape (5, 8) vs actual (4, 8).
    manifest = {
        "artifact_version": "broken_artifact_v1",
        "counts": {"num_items": 5, "num_users": 3},
        "arrays": {
            "item_embeddings.npy": {"shape": [5, 8], "dtype": "float32"},
            "user_embeddings.npy": {"shape": [3, 8], "dtype": "float32"},
            "item_ids.npy": {"shape": [4], "dtype": "int32"},
            "user_ids.npy": {"shape": [3], "dtype": "int32"},
            "user_event_counts.npy": {"shape": [3], "dtype": "int32"},
        },
    }
    (broken_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    broken_app = create_app(artifact_dir=broken_dir)
    with pytest.raises(ArtifactValidationError, match="Shape mismatch"):
        with TestClient(broken_app):
            pass


def test_scoring_parity_100_sampled_users_seed42(client: TestClient) -> None:
    service = app.state.service

    item_emb = np.load(DEFAULT_ARTIFACT_DIR / "item_embeddings.npy")
    user_emb = np.load(DEFAULT_ARTIFACT_DIR / "user_embeddings.npy")
    user_ids = np.load(DEFAULT_ARTIFACT_DIR / "user_ids.npy")
    seq_table = pq.read_table(
        DEFAULT_DATA_DIR / "sequences.parquet",
        columns=["user_id", "train_tokens"],
    )
    train_list = seq_table["train_tokens"].combine_chunks()
    train_offsets = train_list.offsets.to_numpy(zero_copy_only=False)
    train_tokens = train_list.values.to_numpy(zero_copy_only=False)

    rng = np.random.default_rng(42)
    sample_indices = rng.choice(len(user_ids), size=100, replace=False)
    batched_scores = user_emb[sample_indices] @ item_emb.T

    exact_matches = 0
    for row_i, u_idx in enumerate(sample_indices):
        uid = int(user_ids[u_idx])
        hist = train_tokens[int(train_offsets[u_idx]) : int(train_offsets[u_idx + 1])]
        scores = batched_scores[row_i].copy()
        scores[hist.astype(np.int64) - 1] = -np.inf
        expected_top10 = (np.argsort(-scores, kind="stable")[:10] + 1).tolist()

        actual_top10 = [item.token for item in service.recommend_for_user(uid, k=10)]
        if actual_top10 == expected_top10:
            exact_matches += 1

    assert exact_matches == 100

