from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from cinemood.config import TfidfConfig
from cinemood.evaluation import (
    benchmark_retrievers,
    evaluate_retriever,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)
from cinemood.retrieval import TfidfRetriever, build_tfidf_artifacts


@pytest.fixture
def tfidf_artifacts(tmp_path: Path) -> Path:
    profiles = pd.DataFrame(
        {
            "movieId": [2, 1, 3],
            "title": ["Family Quest (2001)", "Dark Space (1999)", "Another Space (2002)"],
            "release_year": pd.array([2001, 1999, 2002], dtype="Int16"),
            "genres": ["Adventure|Children", "Sci-Fi|Thriller", "Sci-Fi"],
            "semantic_profile": [
                "Title: Family Quest. Genres: Adventure, Children. Concepts: light; family.",
                "Title: Dark Space. Genres: Sci-Fi, Thriller. Concepts: dark; cerebral; space.",
                "Title: Another Space. Genres: Sci-Fi. Concepts: space.",
            ],
        }
    )
    profiles_path = tmp_path / "profiles.parquet"
    profiles.to_parquet(profiles_path, index=False)
    artifacts = tmp_path / "artifacts"
    build_tfidf_artifacts(
        profiles_path,
        artifacts,
        TfidfConfig(1, 1.0, 1, 2, True, "unicode"),
    )
    return artifacts


def test_saved_retriever_returns_similarity_candidates(tfidf_artifacts: Path) -> None:
    retriever = TfidfRetriever.load(tfidf_artifacts)

    candidates = retriever.retrieve("dark cerebral space", top_k=2)

    assert candidates[0].movie_id == 1
    assert candidates[0].similarity > candidates[1].similarity
    assert all(candidate.similarity > 0 for candidate in candidates)
    assert retriever.retrieve("vocabularynotpresent", top_k=3) == []


def test_retrieval_rejects_invalid_requests(tfidf_artifacts: Path) -> None:
    retriever = TfidfRetriever.load(tfidf_artifacts)
    with pytest.raises(ValueError, match="non-whitespace"):
        retriever.retrieve(" ")
    with pytest.raises(ValueError, match="positive"):
        retriever.retrieve("space", top_k=0)


def test_metrics_use_explicit_relevance_labels() -> None:
    relevance = {1: 3, 3: 1, 4: 2}

    assert precision_at_k([1, 2, 3], relevance, 3) == pytest.approx(2 / 3)
    assert recall_at_k([1, 2, 3], relevance, 3) == pytest.approx(2 / 3)
    assert 0 < ndcg_at_k([1, 2, 3], relevance, 3) < 1


def test_unjudged_evaluation_reports_latency_without_metrics(
    tfidf_artifacts: Path, tmp_path: Path
) -> None:
    queries = tmp_path / "queries.json"
    judgments = tmp_path / "judgments.json"
    output = tmp_path / "report.json"
    queries.write_text(
        json.dumps({"queries": [{"query_id": "space", "text": "dark space"}]}),
        encoding="utf-8",
    )
    judgments.write_text(
        json.dumps(
            {
                "queries": [
                    {
                        "query_id": "space",
                        "status": "unjudged",
                        "reviewer": None,
                        "judgments": [],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    report = evaluate_retriever(
        TfidfRetriever.load(tfidf_artifacts),
        queries,
        judgments,
        output,
        top_k=2,
        latency_repetitions=2,
    )

    assert report["macro_metrics"] is None
    assert report["queries"][0]["metrics"] is None
    assert report["queries"][0]["candidates"][0]["judged_relevance"] is None
    assert report["query_latency_ms"]["median"] >= 0
    assert output.is_file()

    benchmark = benchmark_retrievers(
        {
            "first": TfidfRetriever.load(tfidf_artifacts),
            "second": TfidfRetriever.load(tfidf_artifacts),
        },
        queries,
        judgments,
        tmp_path / "benchmark.json",
        top_k=2,
        latency_repetitions=1,
    )
    assert not benchmark["quality_comparison_available"]
    assert set(benchmark["systems"]) == {"first", "second"}


def test_completed_judgments_enable_metrics(tfidf_artifacts: Path, tmp_path: Path) -> None:
    queries = tmp_path / "queries.json"
    judgments = tmp_path / "judgments.json"
    queries.write_text(
        json.dumps({"queries": [{"query_id": "space", "text": "dark cerebral space"}]}),
        encoding="utf-8",
    )
    judgments.write_text(
        json.dumps(
            {
                "queries": [
                    {
                        "query_id": "space",
                        "status": "complete",
                        "reviewer": "fixture",
                        "judgments": [
                            {"movie_id": 1, "relevance": 3},
                            {"movie_id": 3, "relevance": 1},
                        ],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    report = evaluate_retriever(
        TfidfRetriever.load(tfidf_artifacts),
        queries,
        judgments,
        tmp_path / "report.json",
        top_k=2,
        latency_repetitions=1,
    )

    assert report["judged_query_count"] == 1
    assert report["macro_metrics"]["precision@2"] == 1.0
    assert report["macro_metrics"]["recall@2"] == 1.0
    assert report["macro_metrics"]["ndcg@2"] == 1.0


def test_curated_judgments_are_explicitly_unjudged() -> None:
    document = json.loads(Path("evaluation/judgments.json").read_text(encoding="utf-8"))

    assert len(document["queries"]) == 8
    assert all(query["status"] == "unjudged" for query in document["queries"])
    assert all(query["judgments"] == [] for query in document["queries"])
