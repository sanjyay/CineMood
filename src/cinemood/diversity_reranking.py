"""Deterministic diversity reranking over Phase 5 ranked candidates.

Input: quality-ranked candidates and the persisted normalized movie embeddings.
Output: a new ordering with transparent Maximal Marginal Relevance breakdowns.
Algorithm: greedy MMR using Phase 5 final score as relevance and embedding cosine
similarity as redundancy.
Assumptions: the existing semantic representation captures recommendation-set
redundancy sufficiently well for a simple diversity baseline.
Limitations: greedy MMR is locally optimal, and embedding biases affect both retrieval
and diversity. This stage cannot introduce candidates or repair upstream relevance.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd

from cinemood.config import DiversityRerankingConfig
from cinemood.embedding_retrieval import (
    EMBEDDING_ARTIFACT_VERSION,
    EMBEDDING_FILENAME,
    MANIFEST_FILENAME,
    MOVIE_MAPPING_FILENAME,
)
from cinemood.retrieval import file_sha256


class RelevanceBreakdown(Protocol):
    """Minimal relevance contract accepted from Phase 5/7 or Phase 8."""

    final_score: float


class RankedCandidateLike(Protocol):
    movie_id: int
    title: str
    release_year: int | None
    genres: str
    ranking: RelevanceBreakdown


def _movie_id_hash(movie_ids: pd.Series) -> str:
    values = movie_ids.to_numpy(dtype="<i8", copy=True)
    return hashlib.sha256(values.tobytes()).hexdigest()


def _validate_normalized_vectors(vectors: np.ndarray) -> None:
    if vectors.ndim != 2 or vectors.shape[1] == 0:
        raise ValueError("Semantic vectors must be a non-empty two-dimensional matrix")
    if not np.issubdtype(vectors.dtype, np.floating) or not np.isfinite(vectors).all():
        raise ValueError("Semantic vectors must contain finite floating-point values")
    if not np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-4):
        raise ValueError("Semantic vectors must be L2-normalized")


def intra_list_diversity(vectors: np.ndarray) -> float:
    """Return mean pairwise normalized cosine distance in [0, 1].

    ILD(S) = 2/(n(n-1)) * sum_{i<j} ((1 - cos(e_i, e_j)) / 2).
    Sets with fewer than two items have no pairwise diversity and return zero.
    """
    matrix = np.asarray(vectors)
    if matrix.ndim != 2:
        raise ValueError("Semantic vectors must be a two-dimensional matrix")
    if len(matrix) < 2:
        if matrix.shape[1] == 0 or not np.isfinite(matrix).all():
            raise ValueError("Semantic vectors must contain finite dimensions")
        return 0.0
    _validate_normalized_vectors(matrix)
    similarities = np.clip(matrix @ matrix.T, -1.0, 1.0)
    upper = similarities[np.triu_indices(len(matrix), k=1)]
    return float(np.mean((1.0 - upper) / 2.0))


@dataclass(frozen=True)
class RerankingBreakdown:
    """Auditable MMR terms for one selected movie."""

    original_rank: int
    relevance_score: float
    relevance_tradeoff: float
    max_similarity_to_selected: float | None
    redundancy_score: float
    relevance_contribution: float
    diversity_penalty: float
    mmr_score: float


@dataclass(frozen=True)
class RerankedCandidate:
    """Upstream relevance record plus a separate MMR breakdown."""

    movie_id: int
    title: str
    release_year: int | None
    genres: str
    ranking: RelevanceBreakdown
    reranking: RerankingBreakdown


class MMRReranker:
    """Greedy MMR over a fixed Phase 5 candidate pool."""

    def __init__(
        self,
        embeddings: np.ndarray,
        movie_ids: np.ndarray,
        config: DiversityRerankingConfig,
    ) -> None:
        matrix = np.asarray(embeddings)
        ids = np.asarray(movie_ids, dtype=np.int64)
        _validate_normalized_vectors(matrix)
        if len(ids) != len(matrix) or len(ids) == 0:
            raise ValueError("Movie IDs must align one-to-one with semantic vectors")
        if np.any(ids <= 0) or len(np.unique(ids)) != len(ids):
            raise ValueError("Embedding movie IDs must be unique and positive")
        self._embeddings = matrix
        self._row_by_id = {int(movie_id): row for row, movie_id in enumerate(ids)}
        self._config = config

    @classmethod
    def load(cls, artifact_dir: Path, config: DiversityRerankingConfig) -> MMRReranker:
        """Load only the persisted document representation; never regenerate it."""
        required = (EMBEDDING_FILENAME, MOVIE_MAPPING_FILENAME, MANIFEST_FILENAME)
        missing = [name for name in required if not (artifact_dir / name).is_file()]
        if missing:
            raise FileNotFoundError(f"Build embedding artifacts first; missing: {missing}")
        manifest = json.loads((artifact_dir / MANIFEST_FILENAME).read_text(encoding="utf-8"))
        if manifest.get("artifact_version") != EMBEDDING_ARTIFACT_VERSION:
            raise ValueError("Unsupported embedding artifact version")
        embeddings_path = artifact_dir / EMBEDDING_FILENAME
        mapping_path = artifact_dir / MOVIE_MAPPING_FILENAME
        if file_sha256(embeddings_path) != manifest.get("embeddings_sha256"):
            raise ValueError("Embedding matrix failed SHA-256 integrity verification")
        if file_sha256(mapping_path) != manifest.get("mapping_sha256"):
            raise ValueError("Movie mapping failed SHA-256 integrity verification")
        embeddings = np.load(embeddings_path, mmap_mode="r", allow_pickle=False)
        mapping = pd.read_parquet(mapping_path)
        if "movieId" not in mapping.columns:
            raise ValueError("Embedding movie mapping is missing movieId")
        movie_ids = mapping["movieId"]
        if (
            mapping.empty
            or movie_ids.duplicated().any()
            or (movie_ids <= 0).any()
            or not movie_ids.is_monotonic_increasing
        ):
            raise ValueError("Embedding movie mapping must contain unique ascending positive IDs")
        if _movie_id_hash(movie_ids) != manifest.get("movie_ids_sha256"):
            raise ValueError("Movie ID mapping does not align with the embedding manifest")
        if len(mapping) != manifest.get("movies") or embeddings.shape != (
            manifest.get("movies"),
            manifest.get("dimension"),
        ):
            raise ValueError("Embedding dimensions or movie mapping do not match the manifest")
        if embeddings.dtype != np.float32:
            raise ValueError("Persisted semantic vectors must use float32")
        return cls(embeddings, movie_ids.to_numpy(), config)

    @property
    def config(self) -> DiversityRerankingConfig:
        return self._config

    def _rows_for(self, movie_ids: list[int]) -> np.ndarray:
        missing = [movie_id for movie_id in movie_ids if movie_id not in self._row_by_id]
        if missing:
            raise ValueError(f"Movie IDs are absent from semantic embeddings: {missing}")
        return np.asarray([self._row_by_id[movie_id] for movie_id in movie_ids], dtype=np.int64)

    def diversity(self, movie_ids: list[int]) -> float:
        """Measure intra-list diversity for unique, known movie IDs."""
        if len(set(movie_ids)) != len(movie_ids):
            raise ValueError("Diversity movie IDs must be unique")
        if not movie_ids:
            return 0.0
        return intra_list_diversity(self._embeddings[self._rows_for(movie_ids)])

    def rerank(
        self,
        candidates: list[RankedCandidateLike],
        top_k: int | None = None,
        relevance_tradeoff: float | None = None,
    ) -> list[RerankedCandidate]:
        """Select with MMR while leaving supplied relevance records unchanged.

        MMR(d) = lambda * relevance(d)
                 - (1-lambda) * max_{s in selected} ((cos(d,s)+1)/2).
        The Phase 5 leader is always the seed. This is the standard relevance-first
        MMR initialization and makes lambda=1 reproduce the input ranking exactly.
        """
        if top_k is not None and top_k <= 0:
            raise ValueError("top_k must be positive")
        tradeoff = (
            self._config.relevance_tradeoff
            if relevance_tradeoff is None
            else float(relevance_tradeoff)
        )
        if not np.isfinite(tradeoff) or not 0.0 <= tradeoff <= 1.0:
            raise ValueError("relevance_tradeoff must be finite and between 0 and 1")
        movie_ids = [candidate.movie_id for candidate in candidates]
        if len(set(movie_ids)) != len(movie_ids):
            raise ValueError("Reranking candidates must have unique movie IDs")
        rows = self._rows_for(movie_ids)
        for candidate in candidates:
            score = candidate.ranking.final_score
            if not np.isfinite(score) or not 0.0 <= score <= 1.0:
                raise ValueError("Upstream relevance scores must be finite and within [0, 1]")
        limit = min(len(candidates), top_k if top_k is not None else len(candidates))
        if limit == 0:
            return []

        vectors = self._embeddings[rows]
        remaining = list(range(len(candidates)))
        selected: list[int] = []
        result: list[RerankedCandidate] = []
        while len(selected) < limit:
            scored: list[tuple[float, float, int, int, float | None, float]] = []
            for index in remaining:
                relevance = candidates[index].ranking.final_score
                if not selected:
                    raw_similarity = None
                    redundancy = 0.0
                else:
                    raw_similarity = float(
                        np.clip(np.max(vectors[selected] @ vectors[index]), -1.0, 1.0)
                    )
                    redundancy = (raw_similarity + 1.0) / 2.0
                score = tradeoff * relevance - (1.0 - tradeoff) * redundancy
                scored.append(
                    (
                        score,
                        relevance,
                        -index,
                        -candidates[index].movie_id,
                        raw_similarity,
                        redundancy,
                    )
                )
            best = max(scored, key=lambda item: item[:4])
            index = -best[2]
            candidate = candidates[index]
            relevance_contribution = tradeoff * best[1]
            diversity_penalty = (1.0 - tradeoff) * best[5]
            result.append(
                RerankedCandidate(
                    movie_id=candidate.movie_id,
                    title=candidate.title,
                    release_year=candidate.release_year,
                    genres=candidate.genres,
                    ranking=candidate.ranking,
                    reranking=RerankingBreakdown(
                        original_rank=index + 1,
                        relevance_score=best[1],
                        relevance_tradeoff=tradeoff,
                        max_similarity_to_selected=best[4],
                        redundancy_score=best[5],
                        relevance_contribution=relevance_contribution,
                        diversity_penalty=diversity_penalty,
                        mmr_score=relevance_contribution - diversity_penalty,
                    ),
                )
            )
            selected.append(index)
            remaining.remove(index)
        return result
