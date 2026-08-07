from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cinemood.config import DiversityRerankingConfig
from cinemood.diversity_evaluation import benchmark_diversity_reranking
from cinemood.diversity_reranking import MMRReranker, intra_list_diversity
from cinemood.quality_ranking import RankedCandidate, RankingBreakdown
from cinemood.retrieval import RetrievalCandidate, file_sha256


def breakdown(score: float) -> RankingBreakdown:
    return RankingBreakdown(
        semantic_similarity=score,
        semantic_score=score,
        rating_count=10,
        raw_mean_rating=4.0,
        global_mean_rating=3.5,
        prior_rating_count=20.0,
        bayesian_quality=3.7,
        quality_score=0.7,
        confidence_score=1 / 3,
        semantic_contribution=score,
        quality_contribution=0.0,
        confidence_contribution=0.0,
        final_score=score,
    )


def ranked(movie_id: int, score: float) -> RankedCandidate:
    return RankedCandidate(movie_id, f"Movie {movie_id}", 2000, "Drama", breakdown(score))


@pytest.fixture
def reranker() -> MMRReranker:
    vectors = np.asarray(
        [
            [1.0, 0.0],
            [0.995, 0.1],
            [0.0, 1.0],
            [-1.0, 0.0],
        ],
        dtype=np.float32,
    )
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    return MMRReranker(vectors, np.asarray([1, 2, 3, 4]), DiversityRerankingConfig(0.8))


def test_intra_list_diversity_formula_and_edge_cases() -> None:
    orthogonal = np.asarray([[1.0, 0.0], [0.0, 1.0]])
    identical = np.asarray([[1.0, 0.0], [1.0, 0.0]])
    opposite = np.asarray([[1.0, 0.0], [-1.0, 0.0]])
    assert intra_list_diversity(orthogonal) == pytest.approx(0.5)
    assert intra_list_diversity(identical) == pytest.approx(0.0)
    assert intra_list_diversity(opposite) == pytest.approx(1.0)
    assert intra_list_diversity(np.asarray([[1.0, 0.0]])) == 0.0
    with pytest.raises(ValueError, match="normalized"):
        intra_list_diversity(np.asarray([[2.0, 0.0], [0.0, 1.0]]))


def test_lambda_endpoints_preserve_relevance_or_maximize_diversity(
    reranker: MMRReranker,
) -> None:
    candidates = [ranked(1, 0.9), ranked(2, 0.8), ranked(3, 0.7)]
    relevance_only = reranker.rerank(candidates, relevance_tradeoff=1.0)
    diversity_only = reranker.rerank(candidates, relevance_tradeoff=0.0)
    assert [item.movie_id for item in relevance_only] == [1, 2, 3]
    assert [item.movie_id for item in diversity_only] == [1, 3, 2]
    assert diversity_only[0].reranking.max_similarity_to_selected is None
    assert relevance_only[1].reranking.diversity_penalty == 0.0
    assert reranker.diversity([item.movie_id for item in diversity_only[:2]]) > reranker.diversity(
        [item.movie_id for item in relevance_only[:2]]
    )


def test_ties_are_deterministic_and_input_phase5_ranking_is_not_mutated(
    reranker: MMRReranker,
) -> None:
    candidates = [ranked(1, 0.9), ranked(3, 0.7), ranked(4, 0.7)]
    snapshot = tuple(candidates)
    first = reranker.rerank(candidates, relevance_tradeoff=0.0)
    second = reranker.rerank(candidates, relevance_tradeoff=0.0)
    assert first == second
    assert [item.movie_id for item in first] == [1, 4, 3]
    assert tuple(candidates) == snapshot
    assert first[1].ranking is candidates[2].ranking
    assert first[1].reranking.original_rank == 3


def test_bad_inputs_duplicate_and_missing_ids_are_rejected(reranker: MMRReranker) -> None:
    with pytest.raises(ValueError, match="unique"):
        reranker.rerank([ranked(1, 0.9), ranked(1, 0.8)])
    with pytest.raises(ValueError, match="absent"):
        reranker.rerank([ranked(99, 0.9)])
    with pytest.raises(ValueError, match="positive"):
        reranker.rerank([ranked(1, 0.9)], top_k=0)
    with pytest.raises(ValueError, match="between 0 and 1"):
        reranker.rerank([ranked(1, 0.9)], relevance_tradeoff=1.1)
    with pytest.raises(ValueError, match="within"):
        reranker.rerank([replace(ranked(1, 0.9), ranking=breakdown(1.1))])
    with pytest.raises(ValueError, match="unique"):
        reranker.diversity([1, 1])


def test_constructor_and_configuration_validate_alignment() -> None:
    vectors = np.eye(2, dtype=np.float32)
    with pytest.raises(ValueError, match="unique"):
        MMRReranker(vectors, np.asarray([1, 1]), DiversityRerankingConfig(0.8))
    with pytest.raises(ValueError, match="align"):
        MMRReranker(vectors, np.asarray([1]), DiversityRerankingConfig(0.8))
    with pytest.raises(ValueError, match="between"):
        DiversityRerankingConfig(-0.1)


def embedding_artifacts(tmp_path: Path) -> Path:
    artifact_dir = tmp_path / "embeddings"
    artifact_dir.mkdir()
    vectors = np.eye(2, dtype=np.float32)
    np.save(artifact_dir / "movie_embeddings.npy", vectors, allow_pickle=False)
    mapping = pd.DataFrame(
        {
            "movieId": [1, 2],
            "title": ["One", "Two"],
            "release_year": [2000, 2001],
            "genres": ["Drama", "Comedy"],
        }
    )
    mapping.to_parquet(artifact_dir / "embedding_movies.parquet", index=False)
    movie_id_bytes = mapping["movieId"].to_numpy(dtype="<i8", copy=True).tobytes()
    manifest = {
        "artifact_version": 1,
        "movies": 2,
        "dimension": 2,
        "embeddings_sha256": file_sha256(artifact_dir / "movie_embeddings.npy"),
        "mapping_sha256": file_sha256(artifact_dir / "embedding_movies.parquet"),
        "movie_ids_sha256": hashlib.sha256(movie_id_bytes).hexdigest(),
    }
    (artifact_dir / "embedding_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return artifact_dir


def test_load_validates_persisted_mapping_and_integrity(tmp_path: Path) -> None:
    artifacts = embedding_artifacts(tmp_path)
    loaded = MMRReranker.load(artifacts, DiversityRerankingConfig(0.8))
    assert loaded.diversity([1, 2]) == pytest.approx(0.5)
    mapping = pd.read_parquet(artifacts / "embedding_movies.parquet")
    mapping.loc[1, "movieId"] = 1
    mapping.to_parquet(artifacts / "embedding_movies.parquet", index=False)
    with pytest.raises(ValueError, match="SHA-256"):
        MMRReranker.load(artifacts, DiversityRerankingConfig(0.8))


class FixtureRetriever:
    def retrieve(self, query: str, top_k: int = 10) -> list[RetrievalCandidate]:
        assert query == "query"
        return [
            RetrievalCandidate(index, f"Movie {index}", 2000, "Drama", 0.9) for index in [1, 2, 3]
        ][:top_k]


class FixtureRanker:
    def rank(self, candidates: list[RetrievalCandidate]) -> list[RankedCandidate]:
        return [
            ranked(candidate.movie_id, score)
            for candidate, score in zip(candidates, [0.9, 0.8, 0.7], strict=True)
        ]


def test_benchmark_records_tradeoff_without_fabricating_relevance_metrics(
    tmp_path: Path, reranker: MMRReranker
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
    report = benchmark_diversity_reranking(
        FixtureRetriever(),  # type: ignore[arg-type]
        FixtureRanker(),  # type: ignore[arg-type]
        reranker,
        queries,
        judgments,
        output,
        candidate_k=3,
        top_k=2,
        tradeoffs=(1.0, 0.0),
    )
    assert report["quality_comparison_available"] is False
    assert report["aggregate"]["1.0"]["macro_relevance_metrics"] is None
    assert (
        report["aggregate"]["0.0"]["mean_intra_list_diversity"]
        > report["aggregate"]["1.0"]["mean_intra_list_diversity"]
    )
    assert report["selection_policy"]["recommended_relevance_tradeoff"] == 1.0
    assert output.is_file()
