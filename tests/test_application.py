from __future__ import annotations

import json
from pathlib import Path

import pytest

from cinemood.application import (
    ApplicationStartupError,
    MovieFilters,
    Recommendation,
    RecommendationRequest,
    explain_recommendation,
    filter_candidates,
    load_application_resources,
    load_evaluation_reports,
    recommend,
)
from cinemood.diversity_reranking import RerankedCandidate, RerankingBreakdown
from cinemood.negative_preferences import (
    NegativeMatchBreakdown,
    PreferenceAwareCandidate,
    PreferenceRankingBreakdown,
)
from cinemood.quality_ranking import RankedCandidate, RankingBreakdown
from cinemood.retrieval import RetrievalCandidate


def retrieval(movie_id: int, genre: str, year: int | None, score: float) -> RetrievalCandidate:
    return RetrievalCandidate(movie_id, f"Movie {movie_id}", year, genre, score)


def ranking(score: float = 0.75) -> RankingBreakdown:
    return RankingBreakdown(
        semantic_similarity=0.5,
        semantic_score=0.75,
        rating_count=120,
        raw_mean_rating=4.0,
        global_mean_rating=3.5,
        prior_rating_count=36.0,
        bayesian_quality=3.88,
        quality_score=0.751,
        confidence_score=0.769,
        semantic_contribution=0.6,
        quality_contribution=0.113,
        confidence_contribution=0.038,
        final_score=score,
        base_score=0.751,
        popularity_score=0.62,
        discovery_preference=0.5,
        discovery_adjustment=-0.001,
    )


def ranked(movie_id: int, score: float = 0.75) -> RankedCandidate:
    return RankedCandidate(movie_id, f"Movie {movie_id}", 2001, "Drama", ranking(score))


def test_filters_use_visible_or_genre_semantics_and_exclude_unknown_bounded_years() -> None:
    candidates = [
        retrieval(1, "Drama|Thriller", 1999, 0.9),
        retrieval(2, "Comedy", 2005, 0.8),
        retrieval(3, "Drama", None, 0.7),
    ]
    filters = MovieFilters(("Comedy", "Thriller"), 1995, 2002)
    assert [item.movie_id for item in filter_candidates(candidates, filters)] == [1]
    assert filters.active_labels == ("Genres (any): Comedy, Thriller", "Year: 1995–2002")
    with pytest.raises(ValueError, match="minimum_year"):
        MovieFilters(minimum_year=2002, maximum_year=2001)


class RecordingRetriever:
    def __init__(self, events: list[str]) -> None:
        self.events = events

    def retrieve(self, query: str, top_k: int = 10) -> list[RetrievalCandidate]:
        self.events.append(f"retrieve:{query}:{top_k}")
        return [
            retrieval(1, "Drama", 2001, 0.9),
            retrieval(2, "Comedy", 2001, 0.8),
        ]


class RecordingRanker:
    def __init__(self, events: list[str]) -> None:
        self.events = events

    def rank(
        self,
        candidates: list[RetrievalCandidate],
        top_k: int | None = None,
        discovery_preference: float = 0.0,
    ) -> list[RankedCandidate]:
        self.events.append(f"rank:{[item.movie_id for item in candidates]}:{discovery_preference}")
        return [ranked(item.movie_id, item.similarity) for item in candidates]


class RecordingPreferenceRanker:
    def __init__(self, events: list[str]) -> None:
        self.events = events

    def apply(
        self,
        candidates: list[RankedCandidate],
        negative_phrases: list[str] | tuple[str, ...] = (),
        top_k: int | None = None,
    ) -> list[RankedCandidate]:
        self.events.append(f"prefer:{tuple(negative_phrases)}")
        return candidates if top_k is None else candidates[:top_k]


class RecordingReranker:
    def __init__(self, events: list[str]) -> None:
        self.events = events

    def rerank(
        self,
        candidates: list[RankedCandidate],
        top_k: int | None = None,
        relevance_tradeoff: float | None = None,
    ) -> list[RerankedCandidate]:
        self.events.append(f"mmr:{relevance_tradeoff}:{top_k}")
        return [
            RerankedCandidate(
                item.movie_id,
                item.title,
                item.release_year,
                item.genres,
                item.ranking,
                RerankingBreakdown(index, item.ranking.final_score, 0.8, None, 0, 0.6, 0, 0.6),
            )
            for index, item in enumerate(candidates[:top_k], start=1)
        ]

    def diversity(self, movie_ids: list[int]) -> float:
        self.events.append(f"diversity:{movie_ids}")
        return 0.4


def test_pipeline_order_and_explicit_filter_boundary() -> None:
    events: list[str] = []
    run = recommend(
        RecommendationRequest(
            "moody mystery",
            ("violence",),
            MovieFilters(("Drama",)),
            discovery_preference=0.5,
            result_count=1,
            candidate_pool_size=100,
            use_diversity=True,
            relevance_tradeoff=0.8,
        ),
        RecordingRetriever(events),
        RecordingRanker(events),
        RecordingPreferenceRanker(events),
        RecordingReranker(events),
    )
    assert events == [
        "retrieve:moody mystery:100",
        "rank:[1]:0.5",
        "prefer:('violence',)",
        "mmr:0.8:1",
        "diversity:[1]",
    ]
    assert run.stages == (
        "semantic_retrieval",
        "explicit_filters",
        "quality_ranking",
        "negative_preferences",
        "mmr_reranking",
    )


def test_no_negative_and_no_mmr_paths_preserve_upstream_result() -> None:
    events: list[str] = []
    run = recommend(
        RecommendationRequest(
            "drama", result_count=1, candidate_pool_size=100, use_diversity=False
        ),
        RecordingRetriever(events),
        RecordingRanker(events),
        RecordingPreferenceRanker(events),
        RecordingReranker(events),
    )
    assert [item.movie_id for item in run.recommendations] == [1]
    assert run.recommendations[0].preference is None
    assert run.recommendations[0].reranked is None
    assert run.intra_list_diversity is None
    assert not any(event.startswith("mmr") or event.startswith("diversity") for event in events)


def test_explanation_retains_quality_preference_filters_and_mmr_terms() -> None:
    quality = ranked(1)
    preference = PreferenceAwareCandidate(
        1,
        quality.title,
        quality.release_year,
        quality.genres,
        PreferenceRankingBreakdown(
            upstream_score=0.75,
            upstream_rank=1,
            negative_matches=(NegativeMatchBreakdown("violence", 0.8, 0.9, 0.75),),
            controlling_negative_phrase="violence",
            controlling_similarity=0.8,
            normalized_activation=0.75,
            activation_threshold=0.6,
            penalty_weight=0.2,
            configured_penalty=0.15,
            final_score=0.6,
            tie_semantic_similarity=0.5,
            tie_movie_id=1,
        ),
        quality,
    )
    reranked = RerankedCandidate(
        1,
        quality.title,
        quality.release_year,
        quality.genres,
        preference.ranking,
        RerankingBreakdown(1, 0.6, 0.8, 0.4, 0.7, 0.48, 0.14, 0.34),
    )
    explanation = explain_recommendation(
        Recommendation(1, quality.title, 2001, "Drama", quality, preference, reranked),
        ("Genres (any): Drama",),
    )
    assert explanation.bayesian_quality == 3.88
    assert explanation.rating_count == 120
    assert explanation.negative_phrase == "violence"
    assert explanation.negative_penalty == 0.15
    assert explanation.final_upstream_score == 0.6
    assert explanation.mmr_score == 0.34
    assert explanation.active_filters == ("Genres (any): Drama",)


@pytest.mark.parametrize(
    "failure",
    (FileNotFoundError("missing manifest"), ValueError("invalid artifact checksum")),
)
def test_missing_or_invalid_artifacts_fail_with_exact_generation_commands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: Exception
) -> None:
    monkeypatch.setattr(
        "cinemood.application.EmbeddingRetriever.load",
        lambda path: (_ for _ in ()).throw(failure),
    )
    with pytest.raises(ApplicationStartupError) as caught:
        load_application_resources(tmp_path)
    assert "uv run cinemood-data build-embeddings" in str(caught.value)
    assert "uv run cinemood-data build-rating-statistics" in str(caught.value)
    assert str(failure) in str(caught.value)


def test_reports_are_allowlisted_and_invalid_or_missing_files_are_safe(tmp_path: Path) -> None:
    (tmp_path / "quality-ranking-benchmark.json").write_text("{bad", encoding="utf-8")
    (tmp_path / "discovery-control-benchmark.json").write_text(
        json.dumps({"quality_comparison_available": False, "aggregate": {"mean": 1}}),
        encoding="utf-8",
    )
    (tmp_path / "not-allowlisted.json").write_text("{}", encoding="utf-8")
    reports = load_evaluation_reports(tmp_path)
    by_name = {report.filename: report for report in reports}
    assert "not-allowlisted.json" not in by_name
    assert by_name["quality-ranking-benchmark.json"].error is not None
    assert by_name["retrieval-benchmark.json"].error == "Report not generated yet"
    assert by_name["discovery-control-benchmark.json"].human_metrics_available is False


def test_request_validation_edge_cases() -> None:
    with pytest.raises(ValueError, match="positive movie request"):
        RecommendationRequest(" ")
    with pytest.raises(ValueError, match="at least result_count"):
        RecommendationRequest("query", result_count=10, candidate_pool_size=5)
    with pytest.raises(ValueError, match="discovery_preference"):
        RecommendationRequest("query", discovery_preference=1.1)
    with pytest.raises(ValueError, match="relevance_tradeoff"):
        RecommendationRequest("query", relevance_tradeoff=float("nan"))


def test_pipeline_is_deterministic_for_identical_inputs() -> None:
    request = RecommendationRequest("drama", result_count=2, candidate_pool_size=100)

    def run_once() -> tuple[int, ...]:
        events: list[str] = []
        run = recommend(
            request,
            RecordingRetriever(events),
            RecordingRanker(events),
            RecordingPreferenceRanker(events),
            RecordingReranker(events),
        )
        return tuple(item.movie_id for item in run.recommendations)

    assert run_once() == run_once() == (1, 2)
