from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest

from cinemood.config import QualityRankingConfig
from cinemood.quality_ranking import (
    STATISTICS_FILENAME,
    QualityRanker,
    bayesian_weighted_rating,
    build_rating_statistics,
    normalize_rating,
    normalize_semantic_similarity,
)
from cinemood.ranking_evaluation import compare_retrieval_and_ranking
from cinemood.retrieval import RetrievalCandidate


@pytest.fixture
def ranking_config() -> QualityRankingConfig:
    return QualityRankingConfig(0.75, 0.5, 5.0, 0.8, 0.15, 0.05)


@pytest.fixture
def rating_artifacts(
    tmp_path: Path, ranking_config: QualityRankingConfig
) -> tuple[Path, dict[str, object]]:
    intermediate = tmp_path / "intermediate"
    intermediate.mkdir()
    pd.DataFrame(
        {
            "movieId": [1, 2, 3],
            "title": ["One", "Two", "Unrated"],
        }
    ).to_parquet(intermediate / "movies.parquet", index=False)
    pd.DataFrame(
        {
            "userId": [1, 2, 1],
            "movieId": [1, 1, 2],
            "rating": [5.0, 4.0, 1.0],
        }
    ).to_parquet(intermediate / "ratings.parquet", index=False)
    artifacts = tmp_path / "artifacts"
    manifest = build_rating_statistics(intermediate, artifacts, ranking_config)
    return artifacts, manifest


def candidate(movie_id: int, similarity: float, title: str = "Movie") -> RetrievalCandidate:
    return RetrievalCandidate(movie_id, title, 2000, "Drama", similarity)


def test_bayesian_formula_shrinks_small_samples_and_handles_unrated() -> None:
    assert bayesian_weighted_rating(1, 5.0, 3.0, 9.0) == pytest.approx(3.2)
    assert bayesian_weighted_rating(100, 5.0, 3.0, 9.0) == pytest.approx(4.8348623853)
    assert bayesian_weighted_rating(0, None, 3.0, 9.0) == 3.0
    with pytest.raises(ValueError, match="unrated"):
        bayesian_weighted_rating(0, 4.0, 3.0, 9.0)
    with pytest.raises(ValueError, match="raw mean"):
        bayesian_weighted_rating(1, None, 3.0, 9.0)


def test_fixed_range_normalization_has_stable_boundaries() -> None:
    assert normalize_semantic_similarity(-1.0) == 0.0
    assert normalize_semantic_similarity(0.0) == 0.5
    assert normalize_semantic_similarity(1.0) == 1.0
    assert normalize_rating(0.5, 0.5, 5.0) == 0.0
    assert normalize_rating(5.0, 0.5, 5.0) == 1.0
    with pytest.raises(ValueError, match=r"\[-1, 1\]"):
        normalize_semantic_similarity(1.1)
    with pytest.raises(ValueError, match="configured scale"):
        normalize_rating(5.1, 0.5, 5.0)


def test_artifact_records_distribution_prior_and_unrated_movies(
    rating_artifacts: tuple[Path, dict[str, object]],
) -> None:
    artifacts, manifest = rating_artifacts
    statistics = pd.read_parquet(artifacts / STATISTICS_FILENAME).set_index("movieId")

    assert manifest["distribution"] == {
        "catalog_movies": 3,
        "rated_movies": 2,
        "unrated_movies": 1,
        "ratings": 3,
        "global_mean_rating": pytest.approx(10 / 3),
        "rating_count_rated_movies": {
            "minimum": 1,
            "p25": 1.25,
            "median": 1.5,
            "p75": 1.75,
            "p90": 1.9,
            "p95": 1.95,
            "p99": 1.99,
            "maximum": 2,
        },
    }
    assert manifest["prior_rating_count"] == 1.75
    assert statistics.loc[1, "raw_mean_rating"] == 4.5
    assert statistics.loc[3, "rating_count"] == 0
    assert pd.isna(statistics.loc[3, "raw_mean_rating"])
    assert statistics.loc[3, "bayesian_quality"] == pytest.approx(10 / 3)
    assert statistics.loc[3, "confidence"] == 0.0


def test_artifact_build_rejects_missing_and_misaligned_sources(
    tmp_path: Path, ranking_config: QualityRankingConfig
) -> None:
    with pytest.raises(FileNotFoundError, match="missing"):
        build_rating_statistics(tmp_path, tmp_path / "output", ranking_config)

    intermediate = tmp_path / "intermediate"
    intermediate.mkdir()
    pd.DataFrame({"movieId": [1]}).to_parquet(intermediate / "movies.parquet", index=False)
    pd.DataFrame({"movieId": [2], "rating": [4.0]}).to_parquet(
        intermediate / "ratings.parquet", index=False
    )
    with pytest.raises(ValueError, match="unknown movie IDs"):
        build_rating_statistics(intermediate, tmp_path / "output", ranking_config)


def test_ranker_exposes_contributions_and_semantic_signal_remains_dominant(
    rating_artifacts: tuple[Path, dict[str, object]],
) -> None:
    artifacts, _ = rating_artifacts
    ranker = QualityRanker.load(artifacts)

    ranked = ranker.rank([candidate(2, 0.9, "Low"), candidate(1, 0.8, "High")])

    assert [item.movie_id for item in ranked] == [1, 2]
    breakdown = ranked[0].ranking
    assert breakdown.semantic_similarity == 0.8
    assert breakdown.rating_count == 2
    assert breakdown.raw_mean_rating == 4.5
    assert breakdown.final_score == pytest.approx(
        breakdown.semantic_contribution
        + breakdown.quality_contribution
        + breakdown.confidence_contribution
    )
    # Even the largest possible combined auxiliary swing cannot overturn a
    # sufficiently large semantic-score difference with the default weights.
    far_apart = ranker.rank([candidate(2, 1.0), candidate(1, 0.0)])
    assert far_apart[0].movie_id == 2


def test_unrated_movies_use_prior_and_ties_break_by_movie_id(
    rating_artifacts: tuple[Path, dict[str, object]],
) -> None:
    artifacts, _ = rating_artifacts
    ranker = QualityRanker.load(artifacts)
    ranked = ranker.rank([candidate(3, 0.5), candidate(1, 0.5)])
    unrated = next(item for item in ranked if item.movie_id == 3).ranking

    assert unrated.raw_mean_rating is None
    assert unrated.bayesian_quality == pytest.approx(unrated.global_mean_rating)
    assert unrated.confidence_score == 0.0

    statistics = pd.read_parquet(artifacts / STATISTICS_FILENAME)
    tied = statistics.copy()
    tied.loc[tied["movieId"].isin([1, 2]), tied.columns != "movieId"] = (
        statistics.loc[statistics["movieId"] == 1, statistics.columns != "movieId"]
        .iloc[0]
        .to_numpy()
    )
    ranker_with_tie = QualityRanker(
        tied,
        unrated.global_mean_rating,
        unrated.prior_rating_count,
        ranker.config,
    )
    assert [
        item.movie_id for item in ranker_with_tie.rank([candidate(2, 0.5), candidate(1, 0.5)])
    ] == [
        1,
        2,
    ]


def test_ranker_rejects_bad_requests_missing_movies_and_corrupt_artifacts(
    rating_artifacts: tuple[Path, dict[str, object]],
) -> None:
    artifacts, _ = rating_artifacts
    ranker = QualityRanker.load(artifacts)
    with pytest.raises(ValueError, match="absent"):
        ranker.rank([candidate(999, 0.5)])
    with pytest.raises(ValueError, match="unique"):
        ranker.rank([candidate(1, 0.5), candidate(1, 0.4)])
    with pytest.raises(ValueError, match="positive"):
        ranker.rank([candidate(1, 0.5)], top_k=0)

    with (artifacts / STATISTICS_FILENAME).open("ab") as handle:
        handle.write(b"corrupt")
    with pytest.raises(ValueError, match="SHA-256"):
        QualityRanker.load(artifacts)


def test_configuration_requires_semantic_dominance_and_normalized_weights(
    ranking_config: QualityRankingConfig,
) -> None:
    with pytest.raises(ValueError, match="sum to 1"):
        replace(ranking_config, semantic_weight=0.7)
    with pytest.raises(ValueError, match="exceed"):
        QualityRankingConfig(0.75, 0.5, 5.0, 0.5, 0.4, 0.1)


class FixtureRetriever:
    def retrieve(self, query: str, top_k: int = 10) -> list[RetrievalCandidate]:
        assert query == "query"
        return [candidate(2, 0.9, "Low"), candidate(1, 0.8, "High"), candidate(3, 0.7)][:top_k]


def test_ranking_evaluation_compares_same_pool_without_fabricating_metrics(
    rating_artifacts: tuple[Path, dict[str, object]], tmp_path: Path
) -> None:
    artifacts, _ = rating_artifacts
    queries = tmp_path / "queries.json"
    judgments = tmp_path / "judgments.json"
    output = tmp_path / "report.json"
    queries.write_text(
        json.dumps({"queries": [{"query_id": "q", "text": "query"}]}), encoding="utf-8"
    )
    judgments.write_text(
        json.dumps(
            {
                "queries": [
                    {"query_id": "q", "status": "unjudged", "reviewer": None, "judgments": []}
                ]
            }
        ),
        encoding="utf-8",
    )

    report = compare_retrieval_and_ranking(
        FixtureRetriever(),
        QualityRanker.load(artifacts),
        queries,
        judgments,
        output,
        candidate_k=3,
        top_k=2,
    )

    assert report["quality_comparison_available"] is False
    assert report["retrieval_only_macro_metrics"] is None
    assert report["quality_aware_macro_metrics"] is None
    assert report["queries"][0]["retrieval_only"][0]["movie_id"] == 2
    assert report["queries"][0]["quality_aware"][0]["movie_id"] == 1
    assert "semantic_contribution" in report["queries"][0]["quality_aware"][0]["ranking"]
    diagnostics = report["queries"][0]["selected_set_diagnostics"]
    assert diagnostics["quality_aware"]["mean_bayesian_quality"] == pytest.approx(
        diagnostics["retrieval_only"]["mean_bayesian_quality"]
    )
    assert diagnostics["quality_aware"]["mean_rating_count"] > 0
    assert output.is_file()
