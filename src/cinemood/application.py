"""Testable orchestration and presentation helpers for the Streamlit application.

This module coordinates already-built recommendation components. It does not train,
download, preprocess, embed, or duplicate any Phase 5--8 scoring formula.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import pandas as pd

from cinemood.config import (
    load_diversity_reranking_config,
    load_negative_preference_config,
)
from cinemood.diversity_reranking import MMRReranker, RerankedCandidate
from cinemood.embedding_retrieval import EmbeddingRetriever
from cinemood.negative_preferences import (
    NegativePreferenceRanker,
    PreferenceAwareCandidate,
    PreferenceResult,
)
from cinemood.quality_ranking import QualityRanker, RankedCandidate
from cinemood.retrieval import RetrievalCandidate

DEFAULT_CANDIDATE_POOL_SIZE = 200
MAX_REPORT_BYTES = 5_000_000
REPORT_FILES = (
    "retrieval-benchmark.json",
    "quality-ranking-benchmark.json",
    "discovery-control-benchmark.json",
    "negative-preference-benchmark.json",
    "diversity-reranking-benchmark.json",
)


class Retriever(Protocol):
    def retrieve(self, query: str, top_k: int = 10) -> list[RetrievalCandidate]: ...


class Ranker(Protocol):
    def rank(
        self,
        candidates: list[RetrievalCandidate],
        top_k: int | None = None,
        discovery_preference: float = 0.0,
    ) -> list[RankedCandidate]: ...


class PreferenceRanker(Protocol):
    def apply(
        self,
        candidates: list[RankedCandidate],
        negative_phrases: list[str] | tuple[str, ...] = (),
        top_k: int | None = None,
    ) -> list[PreferenceResult]: ...


class Reranker(Protocol):
    def rerank(
        self,
        candidates: list[Any],
        top_k: int | None = None,
        relevance_tradeoff: float | None = None,
    ) -> list[RerankedCandidate]: ...

    def diversity(self, movie_ids: list[int]) -> float: ...


@dataclass(frozen=True)
class MovieFilters:
    """Visible, explicit constraints applied between retrieval and ranking.

    Selected genres use OR semantics. When a year bound is active, movies without a
    parsed year are excluded because they cannot be proven to satisfy the constraint.
    """

    genres: tuple[str, ...] = ()
    minimum_year: int | None = None
    maximum_year: int | None = None

    def __post_init__(self) -> None:
        normalized = tuple(genre.strip() for genre in self.genres)
        if any(not genre for genre in normalized):
            raise ValueError("Genre filters must contain non-whitespace text")
        if len({genre.casefold() for genre in normalized}) != len(normalized):
            raise ValueError("Genre filters must be unique (case-insensitive)")
        if (
            self.minimum_year is not None
            and self.maximum_year is not None
            and self.minimum_year > self.maximum_year
        ):
            raise ValueError("minimum_year must not exceed maximum_year")

    @property
    def active_labels(self) -> tuple[str, ...]:
        labels: list[str] = []
        if self.genres:
            labels.append("Genres (any): " + ", ".join(self.genres))
        if self.minimum_year is not None or self.maximum_year is not None:
            lower = str(self.minimum_year) if self.minimum_year is not None else "earliest"
            upper = str(self.maximum_year) if self.maximum_year is not None else "latest"
            labels.append(f"Year: {lower}–{upper}")
        return tuple(labels)


@dataclass(frozen=True)
class RecommendationRequest:
    positive_query: str
    negative_phrases: tuple[str, ...] = ()
    filters: MovieFilters = MovieFilters()
    discovery_preference: float = 0.0
    result_count: int = 10
    candidate_pool_size: int = DEFAULT_CANDIDATE_POOL_SIZE
    use_diversity: bool = True
    relevance_tradeoff: float | None = None

    def __post_init__(self) -> None:
        if not self.positive_query.strip():
            raise ValueError("A positive movie request is required")
        if self.result_count <= 0:
            raise ValueError("result_count must be positive")
        if self.candidate_pool_size < self.result_count:
            raise ValueError("candidate_pool_size must be at least result_count")
        if not -1.0 <= self.discovery_preference <= 1.0:
            raise ValueError("discovery_preference must be between -1 and 1")
        if self.relevance_tradeoff is not None and not 0.0 <= self.relevance_tradeoff <= 1.0:
            raise ValueError("relevance_tradeoff must be between 0 and 1")


@dataclass(frozen=True)
class Recommendation:
    """One result plus references to every explanation-bearing upstream stage."""

    movie_id: int
    title: str
    release_year: int | None
    genres: str
    quality: RankedCandidate
    preference: PreferenceAwareCandidate | None
    reranked: RerankedCandidate | None


@dataclass(frozen=True)
class PipelineRun:
    recommendations: tuple[Recommendation, ...]
    retrieved_count: int
    filtered_count: int
    ranked_count: int
    active_filters: tuple[str, ...]
    negative_phrases: tuple[str, ...]
    diversity_enabled: bool
    intra_list_diversity: float | None
    stages: tuple[str, ...]


@dataclass(frozen=True)
class RecommendationExplanation:
    semantic_similarity: float
    semantic_score: float
    bayesian_quality: float
    quality_score: float
    rating_count: int
    confidence_score: float
    popularity_score: float
    discovery_preference: float
    discovery_adjustment: float
    quality_ranking_score: float
    negative_phrase: str | None
    negative_similarity: float | None
    negative_penalty: float
    final_upstream_score: float
    active_filters: tuple[str, ...]
    mmr_relevance_tradeoff: float | None
    mmr_redundancy: float | None
    mmr_diversity_penalty: float | None
    mmr_score: float | None


@dataclass(frozen=True)
class CatalogOptions:
    genres: tuple[str, ...]
    minimum_year: int
    maximum_year: int


@dataclass(frozen=True)
class ApplicationResources:
    retriever: EmbeddingRetriever
    quality_ranker: QualityRanker
    preference_ranker: NegativePreferenceRanker
    reranker: MMRReranker
    catalog_options: CatalogOptions


class ApplicationStartupError(RuntimeError):
    """A user-actionable startup failure that must not trigger artifact generation."""


@dataclass(frozen=True)
class EvaluationReport:
    filename: str
    data: dict[str, Any] | None
    error: str | None

    @property
    def human_metrics_available(self) -> bool | None:
        if self.data is None:
            return None
        value = self.data.get("quality_comparison_available")
        return value if isinstance(value, bool) else None


def filter_candidates(
    candidates: list[RetrievalCandidate], filters: MovieFilters
) -> list[RetrievalCandidate]:
    """Apply visible metadata constraints without changing semantic scores."""
    selected_genres = {genre.casefold() for genre in filters.genres}
    result: list[RetrievalCandidate] = []
    for candidate in candidates:
        candidate_genres = {
            genre.strip().casefold()
            for genre in candidate.genres.split("|")
            if genre.strip() and genre != "(no genres listed)"
        }
        if selected_genres and not selected_genres.intersection(candidate_genres):
            continue
        if filters.minimum_year is not None and (
            candidate.release_year is None or candidate.release_year < filters.minimum_year
        ):
            continue
        if filters.maximum_year is not None and (
            candidate.release_year is None or candidate.release_year > filters.maximum_year
        ):
            continue
        result.append(candidate)
    return result


def recommend(
    request: RecommendationRequest,
    retriever: Retriever,
    ranker: Ranker,
    preference_ranker: PreferenceRanker,
    reranker: Reranker,
) -> PipelineRun:
    """Execute retrieval, filters, ranking, preferences, and optional MMR in order."""
    stages = ["semantic_retrieval", "explicit_filters", "quality_ranking"]
    retrieved = retriever.retrieve(request.positive_query.strip(), request.candidate_pool_size)
    filtered = filter_candidates(retrieved, request.filters)
    ranked = ranker.rank(
        filtered,
        top_k=None,
        discovery_preference=request.discovery_preference,
    )
    stages.append("negative_preferences")
    preferred = preference_ranker.apply(ranked, request.negative_phrases, top_k=None)

    if request.use_diversity:
        stages.append("mmr_reranking")
        final_candidates: list[RankedCandidate | PreferenceAwareCandidate | RerankedCandidate] = (
            reranker.rerank(
                preferred,
                top_k=request.result_count,
                relevance_tradeoff=request.relevance_tradeoff,
            )
        )
    else:
        final_candidates = list(preferred[: request.result_count])

    quality_by_id = {candidate.movie_id: candidate for candidate in ranked}
    preference_by_id = {
        candidate.movie_id: candidate
        for candidate in preferred
        if isinstance(candidate, PreferenceAwareCandidate)
    }
    recommendations = tuple(
        Recommendation(
            movie_id=candidate.movie_id,
            title=candidate.title,
            release_year=candidate.release_year,
            genres=candidate.genres,
            quality=quality_by_id[candidate.movie_id],
            preference=preference_by_id.get(candidate.movie_id),
            reranked=candidate if isinstance(candidate, RerankedCandidate) else None,
        )
        for candidate in final_candidates
    )
    diversity = (
        reranker.diversity([item.movie_id for item in recommendations])
        if request.use_diversity
        else None
    )
    return PipelineRun(
        recommendations=recommendations,
        retrieved_count=len(retrieved),
        filtered_count=len(filtered),
        ranked_count=len(ranked),
        active_filters=request.filters.active_labels,
        negative_phrases=request.negative_phrases,
        diversity_enabled=request.use_diversity,
        intra_list_diversity=diversity,
        stages=tuple(stages),
    )


def explain_recommendation(
    recommendation: Recommendation, active_filters: tuple[str, ...] = ()
) -> RecommendationExplanation:
    """Flatten existing transparent stage breakdowns for presentation."""
    quality = recommendation.quality.ranking
    preference = recommendation.preference.ranking if recommendation.preference else None
    reranking = recommendation.reranked.reranking if recommendation.reranked else None
    return RecommendationExplanation(
        semantic_similarity=quality.semantic_similarity,
        semantic_score=quality.semantic_score,
        bayesian_quality=quality.bayesian_quality,
        quality_score=quality.quality_score,
        rating_count=quality.rating_count,
        confidence_score=quality.confidence_score,
        popularity_score=quality.popularity_score,
        discovery_preference=quality.discovery_preference,
        discovery_adjustment=quality.discovery_adjustment,
        quality_ranking_score=quality.final_score,
        negative_phrase=(preference.controlling_negative_phrase if preference else None),
        negative_similarity=(preference.controlling_similarity if preference else None),
        negative_penalty=(preference.configured_penalty if preference else 0.0),
        final_upstream_score=(preference.final_score if preference else quality.final_score),
        active_filters=active_filters,
        mmr_relevance_tradeoff=(reranking.relevance_tradeoff if reranking else None),
        mmr_redundancy=(reranking.redundancy_score if reranking else None),
        mmr_diversity_penalty=(reranking.diversity_penalty if reranking else None),
        mmr_score=(reranking.mmr_score if reranking else None),
    )


def load_catalog_options(mapping_path: Path) -> CatalogOptions:
    """Read validated UI filter options from the persisted embedding mapping."""
    if not mapping_path.is_file():
        raise FileNotFoundError(f"Missing movie mapping: {mapping_path}")
    mapping = pd.read_parquet(mapping_path, columns=["release_year", "genres"])
    if mapping.empty or not {"release_year", "genres"}.issubset(mapping.columns):
        raise ValueError("Movie mapping has no usable catalog metadata")
    years = pd.to_numeric(mapping["release_year"], errors="coerce").dropna()
    if years.empty:
        raise ValueError("Movie mapping has no valid release years")
    genres = sorted(
        {
            genre.strip()
            for value in mapping["genres"].dropna().astype(str)
            for genre in value.split("|")
            if genre.strip() and genre.strip() != "(no genres listed)"
        },
        key=str.casefold,
    )
    if not genres:
        raise ValueError("Movie mapping has no valid genres")
    return CatalogOptions(tuple(genres), int(years.min()), int(years.max()))


def load_application_resources(project_root: Path) -> ApplicationResources:
    """Load immutable artifacts only; failures provide exact offline build commands."""
    embedding_dir = project_root / "data/models/sentence_embeddings"
    quality_dir = project_root / "data/models/quality_ranking"
    config_path = project_root / "config/retrieval.toml"
    try:
        retriever = EmbeddingRetriever.load(embedding_dir)
        quality_ranker = QualityRanker.load(quality_dir)
        diversity_config = load_diversity_reranking_config(config_path)
        preference_config = load_negative_preference_config(config_path)
        reranker = MMRReranker.load(embedding_dir, diversity_config)
        options = load_catalog_options(embedding_dir / "embedding_movies.parquet")
    except (
        FileNotFoundError,
        KeyError,
        OSError,
        TypeError,
        ValueError,
        json.JSONDecodeError,
    ) as exc:
        message = (
            "CineMood could not load required local artifacts. The app will not generate or "
            "download them during startup. From the project root run:\n\n"
            "uv run cinemood-data build-embeddings\n"
            "uv run cinemood-data build-rating-statistics\n\n"
            f"Load failure: {exc}"
        )
        raise ApplicationStartupError(message) from exc
    return ApplicationResources(
        retriever,
        quality_ranker,
        NegativePreferenceRanker(retriever, preference_config),
        reranker,
        options,
    )


def load_evaluation_reports(report_dir: Path) -> tuple[EvaluationReport, ...]:
    """Read a fixed allowlist of bounded JSON reports without executing content."""
    reports: list[EvaluationReport] = []
    for filename in REPORT_FILES:
        path = report_dir / filename
        if not path.is_file():
            reports.append(EvaluationReport(filename, None, "Report not generated yet"))
            continue
        try:
            if path.stat().st_size > MAX_REPORT_BYTES:
                raise ValueError(f"report exceeds {MAX_REPORT_BYTES:,} byte safety limit")
            data = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                raise ValueError("report root must be a JSON object")
        except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
            reports.append(EvaluationReport(filename, None, f"Could not read report: {exc}"))
        else:
            reports.append(EvaluationReport(filename, data, None))
    return tuple(reports)
