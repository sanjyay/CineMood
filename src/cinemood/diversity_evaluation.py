"""Reproducible relevance/diversity benchmark for Phase 6 MMR reranking."""

from __future__ import annotations

import json
import statistics
import time
from dataclasses import asdict
from pathlib import Path

from cinemood.diversity_reranking import MMRReranker, RerankedCandidate
from cinemood.evaluation import (
    _judgment_map,
    _load_evaluation_inputs,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)
from cinemood.quality_ranking import QualityRanker
from cinemood.retrieval import CandidateRetriever

BENCHMARK_TRADEOFFS = (1.0, 0.8, 0.6, 0.4, 0.2, 0.0)
MINIMUM_SCORE_RETENTION = 0.99
MINIMUM_TOP_K_RETENTION = 0.70


def _metrics(ids: list[int], judgments: dict[int, int], top_k: int) -> dict[str, float]:
    return {
        f"precision@{top_k}": precision_at_k(ids, judgments, top_k),
        f"recall@{top_k}": recall_at_k(ids, judgments, top_k),
        f"ndcg@{top_k}": ndcg_at_k(ids, judgments, top_k),
    }


def _macro(reports: list[dict[str, float]]) -> dict[str, float] | None:
    if not reports:
        return None
    return {key: statistics.fmean(report[key] for report in reports) for key in reports[0]}


def _record(candidate: RerankedCandidate, judgment: int | None) -> dict[str, object]:
    value = asdict(candidate)
    value["judged_relevance"] = judgment
    return value


def benchmark_diversity_reranking(
    retriever: CandidateRetriever,
    ranker: QualityRanker,
    reranker: MMRReranker,
    queries_path: Path,
    judgments_path: Path,
    output_path: Path,
    candidate_k: int = 100,
    top_k: int = 10,
    tradeoffs: tuple[float, ...] = BENCHMARK_TRADEOFFS,
) -> dict[str, object]:
    """Evaluate fixed lambdas over identical candidate pools and Phase 5 rankings."""
    if top_k <= 0 or candidate_k < top_k:
        raise ValueError("candidate_k must be at least top_k, and top_k must be positive")
    if not tradeoffs or len(set(tradeoffs)) != len(tradeoffs) or 1.0 not in tradeoffs:
        raise ValueError("tradeoffs must be unique, non-empty, and include the lambda=1 baseline")
    if any(not 0.0 <= value <= 1.0 for value in tradeoffs):
        raise ValueError("tradeoffs must be between 0 and 1")
    queries, judgment_entries = _load_evaluation_inputs(queries_path, judgments_path)
    query_reports: list[dict[str, object]] = []
    summaries: dict[float, dict[str, list[object]]] = {
        value: {
            "relevance": [],
            "diversity": [],
            "latency": [],
            "metrics": [],
            "top_k_retention": [],
            "original_rank": [],
        }
        for value in tradeoffs
    }

    for query in queries:
        pool = retriever.retrieve(query["text"], top_k=candidate_k)
        ranked_pool = ranker.rank(pool)
        entry = judgment_entries[query["query_id"]]
        judgments = _judgment_map(entry)
        if entry["status"] not in {"complete", "unjudged"}:
            raise ValueError(f"Unsupported judgment status for {query['query_id']}")
        systems: dict[str, object] = {}
        for tradeoff in tradeoffs:
            start = time.perf_counter()
            reranked = reranker.rerank(ranked_pool, top_k, relevance_tradeoff=tradeoff)
            latency = (time.perf_counter() - start) * 1000
            ids = [candidate.movie_id for candidate in reranked]
            mean_relevance = statistics.fmean(
                candidate.reranking.relevance_score for candidate in reranked
            )
            diversity = reranker.diversity(ids)
            metrics = _metrics(ids, judgments, top_k) if entry["status"] == "complete" else None
            original_ranks = [candidate.reranking.original_rank for candidate in reranked]
            top_k_retention = sum(rank <= top_k for rank in original_ranks) / top_k
            summaries[tradeoff]["relevance"].append(mean_relevance)
            summaries[tradeoff]["diversity"].append(diversity)
            summaries[tradeoff]["latency"].append(latency)
            summaries[tradeoff]["top_k_retention"].append(top_k_retention)
            summaries[tradeoff]["original_rank"].extend(original_ranks)
            if metrics is not None:
                summaries[tradeoff]["metrics"].append(metrics)
            systems[str(tradeoff)] = {
                "mean_phase5_relevance": mean_relevance,
                "intra_list_diversity": diversity,
                "phase5_top_k_retention": top_k_retention,
                "mean_original_rank": statistics.fmean(original_ranks),
                "metrics": metrics,
                "reranking_latency_ms": latency,
                "candidates": [
                    _record(candidate, judgments.get(candidate.movie_id)) for candidate in reranked
                ],
            }
        query_reports.append(
            {
                "query_id": query["query_id"],
                "query": query["text"],
                "judgment_status": entry["status"],
                "systems": systems,
            }
        )

    aggregate: dict[str, object] = {}
    for tradeoff in tradeoffs:
        values = summaries[tradeoff]
        aggregate[str(tradeoff)] = {
            "mean_phase5_relevance": statistics.fmean(values["relevance"]),
            "mean_intra_list_diversity": statistics.fmean(values["diversity"]),
            "mean_phase5_top_k_retention": statistics.fmean(values["top_k_retention"]),
            "mean_original_rank": statistics.fmean(values["original_rank"]),
            "median_reranking_latency_ms": statistics.median(values["latency"]),
            "macro_relevance_metrics": _macro(values["metrics"]),
        }
    baseline_relevance = aggregate["1.0"]["mean_phase5_relevance"]  # type: ignore[index]
    eligible = [
        value
        for value in tradeoffs
        if aggregate[str(value)]["mean_phase5_relevance"]  # type: ignore[index]
        >= MINIMUM_SCORE_RETENTION * baseline_relevance
        and aggregate[str(value)]["mean_phase5_top_k_retention"]  # type: ignore[index]
        >= MINIMUM_TOP_K_RETENTION
    ]
    recommended = max(
        eligible,
        key=lambda value: (
            aggregate[str(value)]["mean_intra_list_diversity"],  # type: ignore[index]
            value,
        ),
    )
    report: dict[str, object] = {
        "candidate_k": candidate_k,
        "top_k": top_k,
        "tradeoffs": list(tradeoffs),
        "judged_query_count": sum(
            judgment_entries[query["query_id"]]["status"] == "complete" for query in queries
        ),
        "quality_comparison_available": any(
            judgment_entries[query["query_id"]]["status"] == "complete" for query in queries
        ),
        "selection_policy": {
            "rule": (
                "maximize mean ILD while retaining at least 99% of lambda=1 mean Phase 5 "
                "score and 70% of the Phase 5 top-K set"
            ),
            "minimum_score_retention": MINIMUM_SCORE_RETENTION,
            "minimum_top_k_retention": MINIMUM_TOP_K_RETENTION,
            "recommended_relevance_tradeoff": recommended,
            "note": (
                "Phase 5 score/set retention and ILD support this conservative recommendation; "
                "human relevance metrics remain unavailable when judgments are unjudged."
            ),
        },
        "aggregate": aggregate,
        "queries": query_reports,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + ".part")
    temporary.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(output_path)
    return report
