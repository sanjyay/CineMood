from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from cinemood.config import DiversityRerankingConfig, NegativePreferenceConfig
from cinemood.diversity_reranking import MMRReranker
from cinemood.negative_preferences import (
    NegativePreferenceRanker,
    PreferenceAwareCandidate,
    negative_activation,
)
from cinemood.preference_evaluation import benchmark_negative_preferences
from cinemood.quality_ranking import RankedCandidate, RankingBreakdown
from cinemood.retrieval import RetrievalCandidate


def breakdown(score: float, semantic: float | None = None) -> RankingBreakdown:
    similarity = score if semantic is None else semantic
    return RankingBreakdown(
        semantic_similarity=similarity,
        semantic_score=(similarity + 1.0) / 2.0,
        rating_count=20,
        raw_mean_rating=4.0,
        global_mean_rating=3.5,
        prior_rating_count=10.0,
        bayesian_quality=3.8,
        quality_score=0.73,
        confidence_score=2 / 3,
        semantic_contribution=score,
        quality_contribution=0.0,
        confidence_contribution=0.0,
        final_score=score,
    )


def ranked(movie_id: int, score: float, semantic: float | None = None) -> RankedCandidate:
    return RankedCandidate(movie_id, f"Movie {movie_id}", 2000, "Drama", breakdown(score, semantic))


class FixedSemanticIndex:
    def __init__(self, values: np.ndarray) -> None:
        self.values = values
        self.calls: list[tuple[list[int], tuple[str, ...]]] = []

    def semantic_similarities(self, movie_ids: list[int], phrases: tuple[str, ...]) -> np.ndarray:
        self.calls.append((list(movie_ids), phrases))
        return self.values.copy()


def test_activation_formula_and_boundaries() -> None:
    assert negative_activation(0.59, 0.6) == 0.0
    assert negative_activation(0.6, 0.6) == 0.0
    assert negative_activation(0.8, 0.6) == pytest.approx(0.5)
    assert negative_activation(1.0, 0.6) == 1.0
    with pytest.raises(ValueError, match="normalized_similarity"):
        negative_activation(float("nan"), 0.6)
    with pytest.raises(ValueError, match="threshold"):
        negative_activation(0.5, 1.0)


def test_no_negative_is_exact_identity_and_does_not_encode() -> None:
    candidates = [ranked(1, 0.9), ranked(2, 0.8)]
    index = FixedSemanticIndex(np.empty((2, 0)))
    ranker = NegativePreferenceRanker(index, NegativePreferenceConfig(0.6, 0.2))
    result = ranker.apply(candidates, ())
    assert result == candidates
    assert all(actual is expected for actual, expected in zip(result, candidates, strict=True))
    assert index.calls == []


def test_penalty_is_max_aggregated_bounded_explainable_and_never_boosts() -> None:
    candidates = [ranked(1, 0.90), ranked(2, 0.85)]
    index = FixedSemanticIndex(np.asarray([[1.0, 0.7], [0.2, 0.9]]))
    ranker = NegativePreferenceRanker(index, NegativePreferenceConfig(0.6, 0.2))
    result = ranker.apply(candidates, ["graphic violence", " romance "])
    assert all(isinstance(item, PreferenceAwareCandidate) for item in result)
    by_id = {item.movie_id: item for item in result}
    assert by_id[1].ranking.configured_penalty == pytest.approx(0.2)
    assert by_id[1].ranking.final_score == pytest.approx(0.7)
    assert by_id[2].ranking.configured_penalty == pytest.approx(0.175)
    assert by_id[2].ranking.controlling_negative_phrase == "romance"
    assert len(by_id[1].ranking.negative_matches) == 2
    assert all(item.ranking.final_score <= item.ranking.upstream_score for item in result)
    assert {item.movie_id for item in result} == {1, 2}
    assert candidates == [ranked(1, 0.90), ranked(2, 0.85)]


def test_deterministic_ties_repeated_calls_and_top_k() -> None:
    candidates = [ranked(9, 0.8), ranked(2, 0.8)]
    index = FixedSemanticIndex(np.asarray([[0.8], [0.8]]))
    ranker = NegativePreferenceRanker(index, NegativePreferenceConfig(0.6, 0.2))
    first = ranker.apply(candidates, ["violence"])
    second = ranker.apply(candidates, ["violence"])
    assert first == second
    assert [item.movie_id for item in first] == [9, 2]  # upstream rank is explicit tie key
    assert ranker.apply(candidates, ["violence"], top_k=1) == first[:1]


def test_validation_rejects_bad_phrases_config_scores_ids_and_similarities() -> None:
    good = [ranked(1, 0.8)]
    with pytest.raises(ValueError, match="activation_threshold"):
        NegativePreferenceConfig(1.0, 0.2)
    with pytest.raises(ValueError, match="penalty_weight"):
        NegativePreferenceConfig(0.6, float("nan"))
    ranker = NegativePreferenceRanker(
        FixedSemanticIndex(np.asarray([[0.5]])), NegativePreferenceConfig(0.6, 0.2)
    )
    with pytest.raises(ValueError, match="non-whitespace"):
        ranker.apply(good, [" "])
    with pytest.raises(ValueError, match="unique"):
        ranker.apply(good, ["Romance", " romance "])
    with pytest.raises(ValueError, match="unique movie IDs"):
        ranker.apply([ranked(1, 0.8), ranked(1, 0.7)], ["violence"])
    with pytest.raises(ValueError, match="Upstream scores"):
        ranker.apply([replace(good[0], ranking=breakdown(float("nan")))], ["violence"])
    with pytest.raises(ValueError, match="positive"):
        ranker.apply(good, ["violence"], top_k=0)
    bad = NegativePreferenceRanker(
        FixedSemanticIndex(np.asarray([[float("inf")]])), NegativePreferenceConfig(0.6, 0.2)
    )
    with pytest.raises(ValueError, match="finite"):
        bad.apply(good, ["violence"])


def test_preference_score_flows_into_unchanged_mmr_contract() -> None:
    candidates = [ranked(1, 0.9), ranked(2, 0.8)]
    preference_ranker = NegativePreferenceRanker(
        FixedSemanticIndex(np.asarray([[1.0], [0.0]])), NegativePreferenceConfig(0.6, 0.2)
    )
    preferred = preference_ranker.apply(candidates, ["violence"])
    reranker = MMRReranker(
        np.eye(2, dtype=np.float32), np.asarray([1, 2]), DiversityRerankingConfig(1.0)
    )
    reranked = reranker.rerank(preferred)
    assert [item.movie_id for item in reranked] == [2, 1]
    assert reranked[0].reranking.relevance_score == preferred[0].ranking.final_score
    assert reranked[0].ranking is preferred[0].ranking


class FixtureRetriever:
    def retrieve(self, query: str, top_k: int = 10) -> list[RetrievalCandidate]:
        return [
            RetrievalCandidate(movie_id, f"Movie {movie_id}", 2000, "Drama", score)
            for movie_id, score in [(1, 0.9), (2, 0.8), (3, 0.7)]
        ][:top_k]


class FixtureQualityRanker:
    def rank(
        self, candidates: list[RetrievalCandidate], discovery_preference: float = 0.0
    ) -> list[RankedCandidate]:
        return [ranked(candidate.movie_id, candidate.similarity) for candidate in candidates]


def test_benchmark_fixed_pool_and_no_fabricated_relevance(tmp_path: Path) -> None:
    queries = tmp_path / "queries.json"
    judgments = tmp_path / "judgments.json"
    scenarios = tmp_path / "scenarios.json"
    output = tmp_path / "report.json"
    queries.write_text(
        json.dumps({"queries": [{"query_id": "q", "text": "positive"}]}), encoding="utf-8"
    )
    judgments.write_text(
        json.dumps({"queries": [{"query_id": "q", "status": "unjudged", "judgments": []}]}),
        encoding="utf-8",
    )
    scenarios.write_text(
        json.dumps({"queries": [{"query_id": "q", "negative_phrases": ["violence"]}]}),
        encoding="utf-8",
    )
    ranker = NegativePreferenceRanker(
        FixedSemanticIndex(np.asarray([[1.0], [0.0], [0.0]])),
        NegativePreferenceConfig(0.6, 0.2),
    )
    report = benchmark_negative_preferences(
        FixtureRetriever(),  # type: ignore[arg-type]
        FixtureQualityRanker(),  # type: ignore[arg-type]
        ranker,
        queries,
        judgments,
        scenarios,
        output,
        candidate_k=3,
        top_k=2,
    )
    assert report["quality_comparison_available"] is False
    assert report["aggregate"]["no_negative_macro_relevance"] is None
    assert report["queries"][0]["positive_query"] == "positive"
    assert report["aggregate"]["mean_pool_score_suppression"] > 0
    assert output.is_file()
