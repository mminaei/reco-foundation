"""FastAPI serving service for the versioned Pattern A embedding artifact.

Serves frozen dot-product retrieval over the full MovieLens-25M catalog from a
versioned embedding export directory (default: Part 8 artifact
``artifacts/embeddings/fullattn_fullsoftmax_seed43_20261124``). No model training,
fine-tuning, or test-split reading occurs in this service.
"""

from __future__ import annotations

import json
import logging
import os
import sys
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

# Prevent src/tokenize.py from shadowing Python's standard-library tokenize module
# if this file is ever executed directly from within src/.
_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parent
sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != _SCRIPT_DIR]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
from fastapi import FastAPI, HTTPException, Request  # noqa: E402
from pydantic import BaseModel, ConfigDict, Field  # noqa: E402

logger = logging.getLogger(__name__)

ARTIFACT_DIR_ENV = "EMBEDDING_ARTIFACT_DIR"
DATA_DIR_ENV = "RECO_DATA_DIR"
MOVIES_CSV_ENV = "MOVIES_CSV_PATH"

DEFAULT_ARTIFACT_NAME = "fullattn_fullsoftmax_seed43_20261124"
DEFAULT_ARTIFACT_DIR = _REPO_ROOT / "artifacts" / "embeddings" / DEFAULT_ARTIFACT_NAME
DEFAULT_DATA_DIR = Path("~/data/movielens/processed").expanduser()
DEFAULT_MOVIES_CSV_PATH = Path("~/data/movielens/ml-25m/movies.csv").expanduser()

HISTORY_DECAY = 0.9
MIN_K = 1
MAX_K = 100
DEFAULT_K = 10
MAX_HISTORY_LEN = 50_000

REQUIRED_ARRAYS = (
    "item_embeddings.npy",
    "user_embeddings.npy",
    "item_ids.npy",
    "user_ids.npy",
    "user_event_counts.npy",
)

RecommendSource = Literal["user_embedding", "history_mean"]


class ArtifactValidationError(ValueError):
    """Raised at startup when the embedding artifact or metadata is invalid."""


class HealthResponse(BaseModel):
    """Response payload for GET /health."""

    status: Literal["ok"]
    embedding_version: str


class RecommendRequest(BaseModel):
    """Request payload for POST /recommend."""

    model_config = ConfigDict(extra="forbid")

    k: int = Field(
        default=DEFAULT_K,
        ge=MIN_K,
        le=MAX_K,
        description="Number of recommendations to return (1 to 100).",
    )
    user_id: int | None = Field(
        default=None,
        description="Known MovieLens userId present in user_ids.npy.",
    )
    history: list[int] | None = Field(
        default=None,
        description=(
            "Ordered list of 1-based item tokens (oldest to most recent), scored "
            "with Baseline 0 poor man's recency-weighted mean (decay=0.9)."
        ),
    )


class RecommendationItem(BaseModel):
    """Single recommended item with catalog metadata and dot-product score."""

    token: int
    movie_id: int
    title: str
    score: float


class RecommendResponse(BaseModel):
    """Response payload for POST /recommend."""

    embedding_version: str
    source: RecommendSource
    recommendations: list[RecommendationItem]


@dataclass(frozen=True)
class RankedItem:
    """Internal ranked result before HTTP serialization."""

    token: int
    movie_id: int
    title: str
    score: float


def _resolve_path(value: str | Path) -> Path:
    return Path(value).expanduser().resolve()


def _load_manifest(artifact_dir: Path) -> dict[str, Any]:
    if not artifact_dir.is_dir():
        raise ArtifactValidationError(
            f"Embedding artifact directory does not exist: {artifact_dir}"
        )
    manifest_path = artifact_dir / "manifest.json"
    if not manifest_path.is_file():
        raise ArtifactValidationError(
            f"Missing manifest.json in embedding artifact directory: {manifest_path}"
        )
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ArtifactValidationError(
            f"Invalid JSON in manifest {manifest_path}: {exc}"
        ) from exc
    if not isinstance(manifest, dict):
        raise ArtifactValidationError(
            f"Expected JSON object in manifest {manifest_path}."
        )
    return manifest


def _load_and_validate_array(
    artifact_dir: Path,
    filename: str,
    arrays_meta: dict[str, Any],
) -> np.ndarray:
    if filename not in arrays_meta:
        raise ArtifactValidationError(
            f"manifest.json is missing array entry for '{filename}'."
        )
    meta = arrays_meta[filename]
    expected_shape = meta.get("shape")
    expected_dtype = meta.get("dtype")
    if not isinstance(expected_shape, list) or not isinstance(expected_dtype, str):
        raise ArtifactValidationError(
            f"manifest.json has malformed shape/dtype metadata for '{filename}'."
        )

    array_path = artifact_dir / filename
    if not array_path.is_file():
        raise ArtifactValidationError(
            f"Missing required artifact array file: {array_path}"
        )

    arr = np.load(array_path, allow_pickle=False)
    expected_tuple = tuple(int(dim) for dim in expected_shape)
    if arr.shape != expected_tuple:
        raise ArtifactValidationError(
            f"Shape mismatch for '{filename}': expected {expected_tuple} "
            f"from manifest.json, got {arr.shape}."
        )
    if str(arr.dtype) != expected_dtype:
        raise ArtifactValidationError(
            f"Dtype mismatch for '{filename}': expected '{expected_dtype}' "
            f"from manifest.json, got '{arr.dtype}'."
        )
    return arr


def _load_item_titles(
    items_parquet_path: Path,
    movies_csv_path: Path,
    item_ids: np.ndarray,
) -> tuple[str, ...]:
    if not items_parquet_path.is_file():
        raise ArtifactValidationError(
            f"Missing items.parquet metadata file: {items_parquet_path}"
        )
    if not movies_csv_path.is_file():
        raise ArtifactValidationError(
            f"Missing movies.csv metadata file: {movies_csv_path}"
        )

    items_table = pq.read_table(items_parquet_path, columns=["token_id", "movieId"])
    token_ids = items_table["token_id"].to_numpy(zero_copy_only=False)
    parquet_movie_ids = items_table["movieId"].to_numpy(zero_copy_only=False)

    num_items = int(item_ids.shape[0])
    if token_ids.shape[0] != num_items:
        raise ArtifactValidationError(
            f"items.parquet row count ({token_ids.shape[0]}) does not match "
            f"item_ids.npy ({num_items})."
        )
    expected_tokens = np.arange(1, num_items + 1, dtype=token_ids.dtype)
    if not np.array_equal(token_ids, expected_tokens):
        raise ArtifactValidationError(
            "items.parquet token_id column is not contiguous 1..num_items."
        )
    if not np.array_equal(parquet_movie_ids.astype(np.int64), item_ids.astype(np.int64)):
        raise ArtifactValidationError(
            "items.parquet movieId column does not match item_ids.npy."
        )

    movies_df = pd.read_csv(
        movies_csv_path,
        usecols=["movieId", "title"],
        dtype={"movieId": np.int64, "title": str},
    )
    movie_title_map = dict(zip(movies_df["movieId"].tolist(), movies_df["title"].tolist()))

    titles: list[str] = []
    missing_movie_ids: list[int] = []
    for mid in parquet_movie_ids.tolist():
        title = movie_title_map.get(int(mid))
        if title is None:
            missing_movie_ids.append(int(mid))
        else:
            titles.append(title)

    if missing_movie_ids:
        sample = missing_movie_ids[:5]
        raise ArtifactValidationError(
            f"movies.csv is missing {len(missing_movie_ids)} movieId(s) present in "
            f"items.parquet (sample: {sample})."
        )
    return tuple(titles)


def _load_train_histories(
    sequences_parquet_path: Path,
    user_ids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Load ONLY user_id and train_tokens from sequences.parquet (never validation/test)."""
    if not sequences_parquet_path.is_file():
        raise ArtifactValidationError(
            f"Missing sequences.parquet file: {sequences_parquet_path}"
        )

    # Guardrail: read strictly user_id and train_tokens; never touch validation or test data.
    seq_table = pq.read_table(
        sequences_parquet_path,
        columns=["user_id", "train_tokens"],
    )
    seq_user_ids = seq_table["user_id"].to_numpy(zero_copy_only=False)
    if not np.array_equal(seq_user_ids.astype(np.int64), user_ids.astype(np.int64)):
        raise ArtifactValidationError(
            "sequences.parquet user_id column does not match user_ids.npy."
        )

    train_list = seq_table["train_tokens"].combine_chunks()
    train_offsets = np.array(
        train_list.offsets.to_numpy(zero_copy_only=False),
        dtype=np.int64,
        copy=True,
    )
    train_tokens = np.array(
        train_list.values.to_numpy(zero_copy_only=False),
        dtype=np.int32,
        copy=True,
    )
    return train_offsets, train_tokens


def select_top_k_indices(scores: np.ndarray, k: int) -> np.ndarray:
    """Return top-k item indices sorted by descending score with ascending index tie-break.

    Produces the exact same ordering as ``np.argsort(-scores, kind="stable")[:k]``
    in O(N + k log k) time while filtering out non-finite (-inf) masked entries.
    """
    num_items = scores.shape[0]
    if k <= 0 or num_items == 0:
        return np.empty(0, dtype=np.int64)

    eff_k = min(k, num_items)
    if eff_k == num_items:
        candidates = np.arange(num_items, dtype=np.int64)
    else:
        kth_idx = int(np.argpartition(-scores, eff_k - 1)[eff_k - 1])
        kth_val = scores[kth_idx]
        above = np.flatnonzero(scores > kth_val)
        if above.size < eff_k:
            equal = np.flatnonzero(scores == kth_val)
            candidates = np.concatenate((above, equal[: eff_k - above.size]))
        else:
            candidates = above

    finite_candidates = candidates[np.isfinite(scores[candidates])]
    if finite_candidates.size == 0:
        return np.empty(0, dtype=np.int64)

    order = np.lexsort((finite_candidates, -scores[finite_candidates]))
    return finite_candidates[order[:eff_k]]


class EmbeddingService:
    """In-memory Pattern A dot-product retrieval service backed by a versioned artifact."""

    def __init__(
        self,
        *,
        embedding_version: str,
        item_embeddings: np.ndarray,
        user_embeddings: np.ndarray,
        item_ids: np.ndarray,
        user_ids: np.ndarray,
        user_event_counts: np.ndarray,
        item_titles: tuple[str, ...],
        train_offsets: np.ndarray,
        train_tokens: np.ndarray,
    ) -> None:
        self.embedding_version = embedding_version
        self.item_embeddings = np.ascontiguousarray(item_embeddings, dtype=np.float32)
        self.user_embeddings = np.ascontiguousarray(user_embeddings, dtype=np.float32)
        self.item_ids = np.ascontiguousarray(item_ids, dtype=np.int32)
        self.user_ids = np.ascontiguousarray(user_ids, dtype=np.int32)
        self.user_event_counts = np.ascontiguousarray(user_event_counts, dtype=np.int32)
        self.item_titles = item_titles
        self.train_offsets = train_offsets
        self.train_tokens = train_tokens

        self.num_items = int(self.item_embeddings.shape[0])
        self.num_users = int(self.user_embeddings.shape[0])
        self.embed_dim = int(self.item_embeddings.shape[1])
        self._user_id_to_index: dict[int, int] = {
            int(uid): idx for idx, uid in enumerate(self.user_ids.tolist())
        }

    @classmethod
    def from_artifact(
        cls,
        artifact_dir: Path,
        data_dir: Path | None = None,
        movies_csv_path: Path | None = None,
    ) -> EmbeddingService:
        resolved_artifact_dir = _resolve_path(artifact_dir)
        manifest = _load_manifest(resolved_artifact_dir)

        embedding_version = resolved_artifact_dir.name
        manifest_version = manifest.get("artifact_version")
        if manifest_version is not None and manifest_version != embedding_version:
            raise ArtifactValidationError(
                f"Artifact directory name '{embedding_version}' does not match "
                f"manifest.json artifact_version '{manifest_version}'."
            )

        arrays_meta = manifest.get("arrays")
        if not isinstance(arrays_meta, dict):
            raise ArtifactValidationError("manifest.json is missing 'arrays' metadata.")

        loaded = {
            name: _load_and_validate_array(resolved_artifact_dir, name, arrays_meta)
            for name in REQUIRED_ARRAYS
        }

        item_embeddings = loaded["item_embeddings.npy"]
        user_embeddings = loaded["user_embeddings.npy"]
        item_ids = loaded["item_ids.npy"]
        user_ids = loaded["user_ids.npy"]
        user_event_counts = loaded["user_event_counts.npy"]

        if item_embeddings.ndim != 2 or user_embeddings.ndim != 2:
            raise ArtifactValidationError(
                "item_embeddings.npy and user_embeddings.npy must be 2D arrays."
            )
        if item_embeddings.shape[1] != user_embeddings.shape[1]:
            raise ArtifactValidationError(
                f"Embedding dimension mismatch: item_embeddings has dim "
                f"{item_embeddings.shape[1]}, user_embeddings has dim "
                f"{user_embeddings.shape[1]}."
            )
        if item_ids.ndim != 1 or item_ids.shape[0] != item_embeddings.shape[0]:
            raise ArtifactValidationError(
                f"item_ids.npy shape {item_ids.shape} does not match "
                f"item_embeddings.npy rows ({item_embeddings.shape[0]})."
            )
        if user_ids.ndim != 1 or user_ids.shape[0] != user_embeddings.shape[0]:
            raise ArtifactValidationError(
                f"user_ids.npy shape {user_ids.shape} does not match "
                f"user_embeddings.npy rows ({user_embeddings.shape[0]})."
            )
        if user_event_counts.shape != user_ids.shape:
            raise ArtifactValidationError(
                f"user_event_counts.npy shape {user_event_counts.shape} does not "
                f"match user_ids.npy shape {user_ids.shape}."
            )

        counts = manifest.get("counts")
        if not isinstance(counts, dict):
            raise ArtifactValidationError("manifest.json is missing 'counts' metadata.")
        if counts.get("num_items") != item_embeddings.shape[0]:
            raise ArtifactValidationError(
                f"manifest.json counts.num_items ({counts.get('num_items')}) does "
                f"not match item_embeddings rows ({item_embeddings.shape[0]})."
            )
        if counts.get("num_users") != user_embeddings.shape[0]:
            raise ArtifactValidationError(
                f"manifest.json counts.num_users ({counts.get('num_users')}) does "
                f"not match user_embeddings rows ({user_embeddings.shape[0]})."
            )

        if not np.all(np.isfinite(item_embeddings)):
            raise ArtifactValidationError("item_embeddings.npy contains NaN or Inf values.")
        if not np.all(np.isfinite(user_embeddings)):
            raise ArtifactValidationError("user_embeddings.npy contains NaN or Inf values.")

        resolved_data_dir = data_dir
        if resolved_data_dir is None:
            manifest_data_dir = manifest.get("data_fingerprints", {}).get("data_dir")
            resolved_data_dir = (
                Path(manifest_data_dir) if manifest_data_dir else DEFAULT_DATA_DIR
            )
        resolved_data_dir = _resolve_path(resolved_data_dir)
        resolved_movies_csv = _resolve_path(
            movies_csv_path if movies_csv_path is not None else DEFAULT_MOVIES_CSV_PATH
        )

        item_titles = _load_item_titles(
            resolved_data_dir / "items.parquet",
            resolved_movies_csv,
            item_ids,
        )
        train_offsets, train_tokens = _load_train_histories(
            resolved_data_dir / "sequences.parquet",
            user_ids,
        )

        logger.info(
            "Loaded embedding artifact %s: %d items, %d users, dim=%d",
            embedding_version,
            item_embeddings.shape[0],
            user_embeddings.shape[0],
            item_embeddings.shape[1],
        )

        return cls(
            embedding_version=embedding_version,
            item_embeddings=item_embeddings,
            user_embeddings=user_embeddings,
            item_ids=item_ids,
            user_ids=user_ids,
            user_event_counts=user_event_counts,
            item_titles=item_titles,
            train_offsets=train_offsets,
            train_tokens=train_tokens,
        )

    def get_user_train_history(self, user_id: int) -> np.ndarray:
        """Return the user's 1-based train history tokens from sequences.parquet."""
        user_idx = self._user_id_to_index.get(user_id)
        if user_idx is None:
            raise KeyError(f"Unknown user_id: {user_id}")
        start = int(self.train_offsets[user_idx])
        end = int(self.train_offsets[user_idx + 1])
        return self.train_tokens[start:end]

    def _rank_vector(
        self,
        user_vec: np.ndarray,
        mask_tokens: np.ndarray,
        k: int,
    ) -> list[RankedItem]:
        scores = np.asarray(user_vec @ self.item_embeddings.T, dtype=np.float32)
        if mask_tokens.size > 0:
            mask_indices = mask_tokens.astype(np.int64, copy=False) - 1
            valid_mask = (mask_indices >= 0) & (mask_indices < self.num_items)
            scores[mask_indices[valid_mask]] = -np.inf

        top_indices = select_top_k_indices(scores, k)
        return [
            RankedItem(
                token=int(idx) + 1,
                movie_id=int(self.item_ids[idx]),
                title=self.item_titles[int(idx)],
                score=float(scores[idx]),
            )
            for idx in top_indices
        ]

    def recommend_for_user(self, user_id: int, k: int = DEFAULT_K) -> list[RankedItem]:
        """Rank catalog items using the stored user embedding, masking train history."""
        user_idx = self._user_id_to_index.get(user_id)
        if user_idx is None:
            raise KeyError(f"Unknown user_id: {user_id}")
        user_vec = self.user_embeddings[user_idx]
        start = int(self.train_offsets[user_idx])
        end = int(self.train_offsets[user_idx + 1])
        history_tokens = self.train_tokens[start:end]
        return self._rank_vector(user_vec, history_tokens, k)

    def recommend_for_history(
        self,
        history: list[int],
        k: int = DEFAULT_K,
        decay: float = HISTORY_DECAY,
    ) -> list[RankedItem]:
        """Rank catalog items via Baseline 0 poor man's recency-weighted mean (decay=0.9)."""
        if not history:
            raise ValueError("history must be a non-empty list of item tokens.")
        if len(history) > MAX_HISTORY_LEN:
            raise ValueError(
                f"history length ({len(history)}) exceeds maximum allowed ({MAX_HISTORY_LEN})."
            )

        tokens = np.asarray(history, dtype=np.int64)
        invalid = tokens[(tokens < 1) | (tokens > self.num_items)]
        if invalid.size > 0:
            sample = invalid[:5].tolist()
            raise ValueError(
                f"history contains out-of-range item token(s): {sample} "
                f"(valid range: 1..{self.num_items})."
            )

        item_indices = tokens - 1
        ages = np.arange(tokens.size - 1, -1, -1, dtype=np.int64)
        weights = np.power(decay, ages, dtype=np.float64).astype(np.float32)
        weighted_sum = weights @ self.item_embeddings[item_indices]
        user_vec = (weighted_sum / np.sum(weights, dtype=np.float32)).astype(
            np.float32, copy=False
        )
        return self._rank_vector(user_vec, tokens, k)


def create_app(
    *,
    artifact_dir: str | Path | None = None,
    data_dir: str | Path | None = None,
    movies_csv_path: str | Path | None = None,
) -> FastAPI:
    """Create the FastAPI application configured to load the embedding artifact at startup."""

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        resolved_artifact = (
            Path(artifact_dir)
            if artifact_dir is not None
            else Path(os.environ.get(ARTIFACT_DIR_ENV, str(DEFAULT_ARTIFACT_DIR)))
        )
        env_data_dir = os.environ.get(DATA_DIR_ENV)
        resolved_data = (
            Path(data_dir)
            if data_dir is not None
            else (Path(env_data_dir) if env_data_dir else None)
        )
        env_movies_csv = os.environ.get(MOVIES_CSV_ENV)
        resolved_movies = (
            Path(movies_csv_path)
            if movies_csv_path is not None
            else (Path(env_movies_csv) if env_movies_csv else None)
        )

        application.state.service = EmbeddingService.from_artifact(
            artifact_dir=resolved_artifact,
            data_dir=resolved_data,
            movies_csv_path=resolved_movies,
        )
        yield

    application = FastAPI(
        title="Reco-Foundation Pattern A Serving API",
        description=(
            "Frozen embedding dot-product retrieval service for the versioned "
            "Transformer v1 artifact. Supports stored user embeddings and "
            "Baseline 0 poor man's recency-weighted history mean (decay=0.9)."
        ),
        lifespan=lifespan,
    )

    def _get_service(request: Request) -> EmbeddingService:
        service = getattr(request.app.state, "service", None)
        if service is None:
            raise HTTPException(
                status_code=503,
                detail="Embedding service is not initialized.",
            )
        return service

    @application.get("/health", response_model=HealthResponse)
    def health(request: Request) -> HealthResponse:
        service = _get_service(request)
        return HealthResponse(
            status="ok",
            embedding_version=service.embedding_version,
        )

    @application.post("/recommend", response_model=RecommendResponse)
    def recommend(payload: RecommendRequest, request: Request) -> RecommendResponse:
        service = _get_service(request)

        has_user = payload.user_id is not None
        has_history = payload.history is not None
        if has_user == has_history:
            raise HTTPException(
                status_code=400,
                detail="Provide exactly one of 'user_id' or 'history'.",
            )

        if has_user:
            assert payload.user_id is not None
            try:
                ranked = service.recommend_for_user(payload.user_id, k=payload.k)
            except KeyError as exc:
                raise HTTPException(status_code=404, detail=str(exc.args[0])) from exc
            source: RecommendSource = "user_embedding"
        else:
            assert payload.history is not None
            try:
                ranked = service.recommend_for_history(payload.history, k=payload.k)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            source = "history_mean"

        return RecommendResponse(
            embedding_version=service.embedding_version,
            source=source,
            recommendations=[
                RecommendationItem(
                    token=item.token,
                    movie_id=item.movie_id,
                    title=item.title,
                    score=item.score,
                )
                for item in ranked
            ],
        )

    return application


app = create_app()
