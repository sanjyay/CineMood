"""Reproducible comparison of semantic retrieval order and Phase 5 ranking."""

from __future__ import annotations

import json
import statistics
import time
from dataclasses import asdict
from pathlib import Path

from cinemood.evaluation import (
    _judgment_map,
    _load_evaluation_inputs,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)
from cinemood.quality_ranking import QualityRanker, RankedCandidate, RankingBreakdown
from cinemood.retrieval import CandidateRetriever, RetrievalCandidate


def _metrics(ids: list[int], judgments: dict[int, int], top_k: int) -> dict[str, float]:
    return {
        f"precision@{top_k}": precision_at_k(ids, judgments, top_k),
        f"recall@{top_k}": recall_at_k(ids, judgments, top_k),
        f"ndcg@{top_k}": ndcg_at_k(ids, judgments, top_k),
    }


def _retrieval_record(candidate: RetrievalCandidate, judgment: int | None) -> dict[str, object]:
    record = asdict(candidate)
    record["judged_relevance"] = judgment
    return record


def _ranking_record(candidate: RankedCandidate, judgment: int | None) -> dict[str, object]:
    record = asdict(candidate)
    record["judged_relevance"] = judgment
    return record


def _aggregate_metrics(
    reports: list[dict[str, float]],
) -> dict[str, float] | None:
    if not reports:
        return None
    return {name: statistics.fmean(report[name] for report in reports) for name in reports[0]}


def compare_retrieval_and_ranking(
    retriever: CandidateRetriever,
    ranker: QualityRanker,
    queries_path: Path,
    judgments_path: Path,
    output_path: Path,
    candidate_k: int = 100,
    top_k: int = 10,
) -> dict[str, object]:
    """Compare two orderings of one semantic pool; never infer missing judgments."""
    if top_k <= 0 or candidate_k < top_k:
        raise ValueError("candidate_k must be at least top_k, and top_k must be positive")
    queries, judgment_entries = _load_evaluation_inputs(queries_path, judgments_path)
    query_reports: list[dict[str, object]] = []
    retrieval_metric_reports: list[dict[str, float]] = []
    ranking_metric_reports: list[dict[str, float]] = []
    retrieval_latencies: list[float] = []
    ranking_latencies: list[float] = []
    overlaps: list[float] = []

    for query in queries:
        start = time.perf_counter()
        pool = retriever.retrieve(query["text"], top_k=candidate_k)
        retrieval_latencies.append((time.perf_counter() - start) * 1000)
        start = time.perf_counter()
        ranked_pool = ranker.rank(pool)
        ranked = ranked_pool[:top_k]
        ranking_latencies.append((time.perf_counter() - start) * 1000)
        retrieved = pool[:top_k]
        breakdown_by_id: dict[int, RankingBreakdown] = {
            candidate.movie_id: candidate.ranking for candidate in ranked_pool
        }
        retrieved_ids = [candidate.movie_id for candidate in retrieved]
        ranked_ids = [candidate.movie_id for candidate in ranked]
        overlap = len(set(retrieved_ids) & set(ranked_ids)) / top_k
        overlaps.append(overlap)

        entry = judgment_entries[query["query_id"]]
        judgments = _judgment_map(entry)
        retrieval_metrics = None
        ranking_metrics = None
        if entry["status"] == "complete":
            retrieval_metrics = _metrics(retrieved_ids, judgments, top_k)
            ranking_metrics = _metrics(ranked_ids, judgments, top_k)
            retrieval_metric_reports.append(retrieval_metrics)
            ranking_metric_reports.append(ranking_metrics)
        elif entry["status"] != "unjudged":
            raise ValueError(f"Unsupported judgment status for {query['query_id']}")
        query_reports.append(
            {
                "query_id": query["query_id"],
                "query": query["text"],
                "judgment_status": entry["status"],
                "top_k_overlap": overlap,
                "retrieval_metrics": retrieval_metrics,
                "ranking_metrics": ranking_metrics,
                "selected_set_diagnostics": {
                    "retrieval_only": {
                        "mean_rating_count": statistics.fmean(
                            breakdown_by_id[candidate.movie_id].rating_count
                            for candidate in retrieved
                        ),
                        "mean_bayesian_quality": statistics.fmean(
                            breakdown_by_id[candidate.movie_id].bayesian_quality
                            for candidate in retrieved
                        ),
                        "mean_semantic_similarity": statistics.fmean(
                            candidate.similarity for candidate in retrieved
                        ),
                    },
                    "quality_aware": {
                        "mean_rating_count": statistics.fmean(
                            candidate.ranking.rating_count for candidate in ranked
                        ),
                        "mean_bayesian_quality": statistics.fmean(
                            candidate.ranking.bayesian_quality for candidate in ranked
                        ),
                        "mean_semantic_similarity": statistics.fmean(
                            candidate.ranking.semantic_similarity for candidate in ranked
                        ),
                    },
                },
                "retrieval_only": [
                    _retrieval_record(candidate, judgments.get(candidate.movie_id))
                    for candidate in retrieved
                ],
                "quality_aware": [
                    _ranking_record(candidate, judgments.get(candidate.movie_id))
                    for candidate in ranked
                ],
            }
        )

    report: dict[str, object] = {
        "candidate_k": candidate_k,
        "top_k": top_k,
        "judged_query_count": len(retrieval_metric_reports),
        "quality_comparison_available": bool(retrieval_metric_reports),
        "retrieval_only_macro_metrics": _aggregate_metrics(retrieval_metric_reports),
        "quality_aware_macro_metrics": _aggregate_metrics(ranking_metric_reports),
        "descriptive_comparison": {
            "mean_top_k_overlap": statistics.fmean(overlaps),
            "retrieval_latency_ms_median": statistics.median(retrieval_latencies),
            "ranking_latency_ms_median": statistics.median(ranking_latencies),
        },
        "ranking_configuration": asdict(ranker.config),
        "queries": query_reports,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + ".part")
    temporary.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(output_path)
    return report
