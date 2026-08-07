"""Reproducible benchmark for Phase 7 mainstream/hidden-gem control.

The benchmark holds semantic candidate generation fixed, compares predeclared
slider positions, and reports descriptive exposure/relevance proxies. Human
relevance metrics are emitted only for queries with complete judgments.
"""

from __future__ import annotations

import json
import statistics
from dataclasses import asdict
from pathlib import Path

from cinemood.evaluation import (
    _judgment_map,
    _load_evaluation_inputs,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)
from cinemood.quality_ranking import QualityRanker, RankedCandidate
from cinemood.retrieval import CandidateRetriever

BENCHMARK_PREFERENCES = (-1.0, -0.5, 0.0, 0.5, 1.0)


def _metrics(ids: list[int], judgments: dict[int, int], top_k: int) -> dict[str, float]:
    return {
        f"precision@{top_k}": precision_at_k(ids, judgments, top_k),
        f"recall@{top_k}": recall_at_k(ids, judgments, top_k),
        f"ndcg@{top_k}": ndcg_at_k(ids, judgments, top_k),
    }


def _macro(reports: list[dict[str, float]]) -> dict[str, float] | None:
    if not reports:
        return None
    return {name: statistics.fmean(report[name] for report in reports) for name in reports[0]}


def _diagnostics(candidates: list[RankedCandidate]) -> dict[str, float]:
    return {
        "mean_semantic_similarity": statistics.fmean(
            item.ranking.semantic_similarity for item in candidates
        ),
        "mean_bayesian_quality": statistics.fmean(
            item.ranking.bayesian_quality for item in candidates
        ),
        "mean_rating_count": statistics.fmean(item.ranking.rating_count for item in candidates),
        "mean_popularity_score": statistics.fmean(
            item.ranking.popularity_score for item in candidates
        ),
        "mean_base_score": statistics.fmean(item.ranking.base_score for item in candidates),
        "mean_final_score": statistics.fmean(item.ranking.final_score for item in candidates),
        "hidden_gem_safeguard_pass_rate": statistics.fmean(
            item.ranking.semantic_safeguard
            * item.ranking.quality_safeguard
            * item.ranking.confidence_safeguard
            for item in candidates
        ),
    }


def benchmark_discovery_control(
    retriever: CandidateRetriever,
    ranker: QualityRanker,
    queries_path: Path,
    judgments_path: Path,
    output_path: Path,
    candidate_k: int = 100,
    top_k: int = 10,
    preferences: tuple[float, ...] = BENCHMARK_PREFERENCES,
) -> dict[str, object]:
    """Compare fixed slider positions over identical semantic candidate pools."""
    if top_k <= 0 or candidate_k < top_k:
        raise ValueError("candidate_k must be at least top_k, and top_k must be positive")
    if not preferences or len(set(preferences)) != len(preferences) or 0.0 not in preferences:
        raise ValueError("preferences must be unique, non-empty, and include neutral 0")
    if any(not -1.0 <= value <= 1.0 for value in preferences):
        raise ValueError("preferences must be between -1 and 1")

    queries, judgment_entries = _load_evaluation_inputs(queries_path, judgments_path)
    summaries: dict[float, dict[str, list[object]]] = {
        value: {"diagnostics": [], "metrics": [], "overlap": [], "original_ranks": []}
        for value in preferences
    }
    query_reports: list[dict[str, object]] = []
    for query in queries:
        pool = retriever.retrieve(query["text"], top_k=candidate_k)
        neutral_pool = ranker.rank(pool, discovery_preference=0.0)
        neutral_rank = {item.movie_id: index + 1 for index, item in enumerate(neutral_pool)}
        neutral_ids = {item.movie_id for item in neutral_pool[:top_k]}
        entry = judgment_entries[query["query_id"]]
        if entry["status"] not in {"complete", "unjudged"}:
            raise ValueError(f"Unsupported judgment status for {query['query_id']}")
        judgments = _judgment_map(entry)
        systems: dict[str, object] = {}
        for preference in preferences:
            selected = ranker.rank(pool, top_k=top_k, discovery_preference=preference)
            ids = [item.movie_id for item in selected]
            overlap = len(set(ids) & neutral_ids) / top_k
            original_ranks = [neutral_rank[movie_id] for movie_id in ids]
            metrics = _metrics(ids, judgments, top_k) if entry["status"] == "complete" else None
            diagnostics = _diagnostics(selected)
            summaries[preference]["diagnostics"].append(diagnostics)
            summaries[preference]["overlap"].append(overlap)
            summaries[preference]["original_ranks"].extend(original_ranks)
            if metrics is not None:
                summaries[preference]["metrics"].append(metrics)
            records = []
            for item in selected:
                record = asdict(item)
                record["neutral_rank"] = neutral_rank[item.movie_id]
                record["judged_relevance"] = judgments.get(item.movie_id)
                records.append(record)
            systems[str(preference)] = {
                "diagnostics": diagnostics,
                "neutral_top_k_overlap": overlap,
                "mean_neutral_rank": statistics.fmean(original_ranks),
                "metrics": metrics,
                "candidates": records,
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
    for preference in preferences:
        values = summaries[preference]
        diagnostics = values["diagnostics"]
        aggregate[str(preference)] = {
            key: statistics.fmean(item[key] for item in diagnostics)  # type: ignore[index]
            for key in diagnostics[0]  # type: ignore[index]
        }
        aggregate[str(preference)].update(  # type: ignore[union-attr]
            {
                "mean_neutral_top_k_overlap": statistics.fmean(values["overlap"]),
                "mean_neutral_rank": statistics.fmean(values["original_ranks"]),
                "macro_relevance_metrics": _macro(values["metrics"]),
            }
        )

    judged_count = sum(
        judgment_entries[query["query_id"]]["status"] == "complete" for query in queries
    )
    report: dict[str, object] = {
        "candidate_k": candidate_k,
        "top_k": top_k,
        "preferences": list(preferences),
        "direction": "-1=mainstream, 0=neutral Phase 5, +1=hidden gems",
        "judged_query_count": judged_count,
        "quality_comparison_available": judged_count > 0,
        "ranking_configuration": asdict(ranker.config),
        "aggregate": aggregate,
        "queries": query_reports,
        "interpretation_note": (
            "Count, popularity, quality, score, and overlap changes are descriptive; "
            "recommendation relevance cannot be inferred for unjudged queries."
        ),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + ".part")
    temporary.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(output_path)
    return report
