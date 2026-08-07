from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cinemood.config import DiversityRerankingConfig, QualityRankingConfig
from cinemood.discovery_evaluation import benchmark_discovery_control
from cinemood.diversity_reranking import MMRReranker
from cinemood.quality_ranking import QualityRanker, normalize_popularity
from cinemood.retrieval import RetrievalCandidate


@pytest.fixture
def config() -> QualityRankingConfig:
    return QualityRankingConfig(0.75, 0.5, 5.0, 0.8, 0.15, 0.05)


@pytest.fixture
def ranker(config: QualityRankingConfig) -> QualityRanker:
    global_mean = 3.5
    prior_count = 10.0
    rows = []
    for movie_id, count, mean in [
        (1, 100, 4.0),
        (2, 5, 4.2),
        (3, 5, 1.0),
        (4, 0, None),
        (5, 5, 4.2),
    ]:
        filled_mean = global_mean if mean is None else mean
        quality = (count * filled_mean + prior_count * global_mean) / (count + prior_count)
        rows.append(
            {
                "movieId": movie_id,
                "rating_count": count,
                "raw_mean_rating": mean,
                "bayesian_quality": quality,
                "confidence": count / (count + prior_count),
            }
        )
    return QualityRanker(pd.DataFrame(rows), global_mean, prior_count, config)


def candidate(movie_id: int, similarity: float = 0.7) -> RetrievalCandidate:
    return RetrievalCandidate(movie_id, f"Movie {movie_id}", 2000, "Drama", similarity)


def test_log_popularity_handles_skew_and_boundaries() -> None:
    assert normalize_popularity(0, 100) == 0.0
    assert normalize_popularity(100, 100) == 1.0
    assert normalize_popularity(10_000, 100) == 1.0
    assert normalize_popularity(9, 100) == pytest.approx(np.log(10) / np.log(101))
    # The log transform prevents a 10x count gap from becoming a 10x feature gap.
    assert normalize_popularity(100, 1_000) / normalize_popularity(10, 1_000) < 2.0
    with pytest.raises(ValueError, match="non-negative"):
        normalize_popularity(-1, 100)
    with pytest.raises(ValueError, match="positive"):
        normalize_popularity(1, 0)


def test_slider_endpoints_and_neutral_identity(ranker: QualityRanker) -> None:
    pool = [candidate(2), candidate(1)]
    neutral_implicit = ranker.rank(pool)
    neutral_explicit = ranker.rank(pool, discovery_preference=0.0)
    assert neutral_implicit == neutral_explicit
    assert all(item.ranking.final_score == item.ranking.base_score for item in neutral_explicit)
    assert all(item.ranking.discovery_adjustment == 0.0 for item in neutral_explicit)

    mainstream = ranker.rank(pool, discovery_preference=-1.0)
    hidden = ranker.rank(pool, discovery_preference=1.0)
    assert mainstream[0].movie_id == 1
    assert hidden[0].movie_id == 2
    assert hidden[0].ranking.popularity_reference_count > 0
    assert mainstream[0].ranking.discovery_preference == -1.0
    assert hidden[0].ranking.discovery_preference == 1.0


def test_hidden_gem_safeguards_block_poor_unrated_and_irrelevant_movies(
    ranker: QualityRanker,
) -> None:
    ranked = ranker.rank(
        [candidate(2), candidate(3), candidate(4), candidate(5, similarity=0.0)],
        discovery_preference=1.0,
    )
    by_id = {item.movie_id: item.ranking for item in ranked}
    assert by_id[2].discovery_safeguard == 1.0
    assert by_id[2].discovery_adjustment > 0.0
    assert by_id[3].quality_safeguard == 0.0
    assert by_id[3].discovery_adjustment == 0.0
    assert by_id[4].confidence_safeguard == 0.0
    assert by_id[4].popularity_score == 0.0
    assert by_id[4].discovery_adjustment == 0.0
    assert by_id[5].semantic_safeguard == 0.0
    assert by_id[5].discovery_adjustment == 0.0


def test_bounded_control_preserves_large_semantic_advantage(ranker: QualityRanker) -> None:
    result = ranker.rank(
        [candidate(1, similarity=1.0), candidate(2, similarity=0.0)],
        discovery_preference=1.0,
    )
    assert result[0].movie_id == 1
    assert all(
        abs(item.ranking.discovery_adjustment) <= ranker.config.discovery_strength
        for item in result
    )


def test_invalid_configuration_preference_and_ties_are_deterministic(
    ranker: QualityRanker, config: QualityRankingConfig
) -> None:
    with pytest.raises(ValueError, match="between -1 and 1"):
        ranker.rank([candidate(1)], discovery_preference=1.01)
    with pytest.raises(ValueError, match="between -1 and 1"):
        ranker.rank([candidate(1)], discovery_preference=float("nan"))
    with pytest.raises(ValueError, match="discovery_strength"):
        replace(config, discovery_strength=0.11)
    with pytest.raises(ValueError, match="safeguards"):
        replace(config, hidden_gem_min_confidence=-0.1)
    assert [
        item.movie_id
        for item in ranker.rank([candidate(5), candidate(2)], discovery_preference=1.0)
    ] == [2, 5]


def test_discovery_score_is_compatible_with_unchanged_mmr(ranker: QualityRanker) -> None:
    ranked = ranker.rank([candidate(1), candidate(2), candidate(5)], discovery_preference=1.0)
    reranker = MMRReranker(
        np.asarray([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]], dtype=np.float32),
        np.asarray([1, 2, 5]),
        DiversityRerankingConfig(1.0),
    )
    reranked = reranker.rerank(ranked)
    assert [item.movie_id for item in reranked] == [item.movie_id for item in ranked]
    assert [item.reranking.relevance_score for item in reranked] == [
        item.ranking.final_score for item in ranked
    ]


class FixtureRetriever:
    def retrieve(self, query: str, top_k: int = 10) -> list[RetrievalCandidate]:
        assert query == "query"
        return [candidate(movie_id) for movie_id in [1, 2, 3, 4, 5]][:top_k]


def test_benchmark_compares_same_query_without_fabricating_metrics(
    tmp_path: Path, ranker: QualityRanker
) -> None:
    queries = tmp_path / "queries.json"
    judgments = tmp_path / "judgments.json"
    output = tmp_path / "report.json"
    queries.write_text(
        json.dumps({"queries": [{"query_id": "q", "text": "query"}]}), encoding="utf-8"
    )
    judgments.write_text(
        json.dumps({"queries": [{"query_id": "q", "status": "unjudged", "judgments": []}]}),
        encoding="utf-8",
    )
    report = benchmark_discovery_control(
        FixtureRetriever(),  # type: ignore[arg-type]
        ranker,
        queries,
        judgments,
        output,
        candidate_k=5,
        top_k=2,
        preferences=(-1.0, 0.0, 1.0),
    )
    assert report["quality_comparison_available"] is False
    assert report["aggregate"]["0.0"]["macro_relevance_metrics"] is None
    assert (
        report["aggregate"]["-1.0"]["mean_popularity_score"]
        > report["aggregate"]["1.0"]["mean_popularity_score"]
    )
    assert output.is_file()
