"""Reproducible Phase 8 benchmark on identical positive-query candidate pools."""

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
from cinemood.negative_preferences import NegativePreferenceRanker, PreferenceAwareCandidate
from cinemood.quality_ranking import QualityRanker
from cinemood.retrieval import CandidateRetriever


def _load_scenarios(path: Path) -> dict[str, tuple[str, ...]]:
    document = json.loads(path.read_text(encoding="utf-8"))
    scenarios: dict[str, tuple[str, ...]] = {}
    for entry in document["queries"]:
        query_id = str(entry["query_id"])
        if query_id in scenarios:
            raise ValueError(f"Duplicate negative-preference scenario for {query_id}")
        phrases = tuple(str(value) for value in entry["negative_phrases"])
        if not phrases:
            raise ValueError(f"Scenario {query_id} must contain at least one negative phrase")
        scenarios[query_id] = phrases
    return scenarios


def _metrics(ids: list[int], judgments: dict[int, int], top_k: int) -> dict[str, float]:
    return {
        f"precision@{top_k}": precision_at_k(ids, judgments, top_k),
        f"recall@{top_k}": recall_at_k(ids, judgments, top_k),
        f"ndcg@{top_k}": ndcg_at_k(ids, judgments, top_k),
    }


def benchmark_negative_preferences(
    retriever: CandidateRetriever,
    quality_ranker: QualityRanker,
    preference_ranker: NegativePreferenceRanker,
    queries_path: Path,
    judgments_path: Path,
    scenarios_path: Path,
    output_path: Path,
    candidate_k: int = 100,
    top_k: int = 10,
    discovery_preference: float = 0.0,
) -> dict[str, object]:
    """Compare no-negative and explicit-negative orders over each fixed pool."""
    if top_k <= 0 or candidate_k < top_k:
        raise ValueError("candidate_k must be at least top_k, and top_k must be positive")
    queries, judgments_by_query = _load_evaluation_inputs(queries_path, judgments_path)
    scenarios = _load_scenarios(scenarios_path)
    query_ids = {query["query_id"] for query in queries}
    if set(scenarios) != query_ids:
        raise ValueError("Negative-preference scenarios must exactly match evaluation query IDs")

    overlaps: list[float] = []
    moved: list[float] = []
    suppression: list[float] = []
    baseline_metrics: list[dict[str, float]] = []
    preference_metrics: list[dict[str, float]] = []
    query_reports: list[dict[str, object]] = []
    for query in queries:
        retrieved = retriever.retrieve(query["text"], top_k=candidate_k)
        upstream = quality_ranker.rank(retrieved, discovery_preference=discovery_preference)
        baseline = preference_ranker.apply(upstream, (), top_k=top_k)
        penalized_pool = preference_ranker.apply(upstream, scenarios[query["query_id"]])
        penalized = penalized_pool[:top_k]
        upstream_rank = {item.movie_id: rank for rank, item in enumerate(upstream, start=1)}
        baseline_ids = [item.movie_id for item in baseline]
        penalized_ids = [item.movie_id for item in penalized]
        overlap = len(set(baseline_ids) & set(penalized_ids)) / top_k
        mean_rank_movement = statistics.fmean(
            abs(index - upstream_rank[movie_id])
            for index, movie_id in enumerate(penalized_ids, start=1)
        )
        penalized_records = [
            item for item in penalized_pool if isinstance(item, PreferenceAwareCandidate)
        ]
        mean_suppression = statistics.fmean(
            item.ranking.configured_penalty for item in penalized_records
        )
        overlaps.append(overlap)
        moved.append(mean_rank_movement)
        suppression.append(mean_suppression)
        judgment_entry = judgments_by_query[query["query_id"]]
        status = judgment_entry["status"]
        if status not in {"complete", "unjudged"}:
            raise ValueError(f"Unsupported judgment status for {query['query_id']}: {status}")
        judgments = _judgment_map(judgment_entry)
        no_negative_metrics = (
            _metrics(baseline_ids, judgments, top_k) if status == "complete" else None
        )
        negative_metrics = (
            _metrics(penalized_ids, judgments, top_k) if status == "complete" else None
        )
        if no_negative_metrics is not None and negative_metrics is not None:
            baseline_metrics.append(no_negative_metrics)
            preference_metrics.append(negative_metrics)
        query_reports.append(
            {
                "query_id": query["query_id"],
                "positive_query": query["text"],
                "negative_phrases": list(scenarios[query["query_id"]]),
                "judgment_status": status,
                "top_k_overlap": overlap,
                "mean_absolute_rank_movement": mean_rank_movement,
                "mean_pool_score_suppression": mean_suppression,
                "no_negative_metrics": no_negative_metrics,
                "negative_preference_metrics": negative_metrics,
                "no_negative": [asdict(item) for item in baseline],
                "with_negative_preferences": [asdict(item) for item in penalized],
            }
        )

    def macro(values: list[dict[str, float]]) -> dict[str, float] | None:
        if not values:
            return None
        return {key: statistics.fmean(value[key] for value in values) for key in values[0]}

    report: dict[str, object] = {
        "candidate_k": candidate_k,
        "top_k": top_k,
        "discovery_preference": discovery_preference,
        "preference_configuration": asdict(preference_ranker.config),
        "judged_query_count": len(baseline_metrics),
        "quality_comparison_available": bool(baseline_metrics),
        "aggregate": {
            "mean_top_k_overlap": statistics.fmean(overlaps),
            "mean_absolute_rank_movement": statistics.fmean(moved),
            "mean_pool_score_suppression": statistics.fmean(suppression),
            "no_negative_macro_relevance": macro(baseline_metrics),
            "negative_preference_macro_relevance": macro(preference_metrics),
        },
        "queries": query_reports,
        "interpretation_note": (
            "Suppression, movement, and overlap measure behavior, not recommendation quality; "
            "relevance metrics are emitted only for completed human judgments."
        ),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + ".part")
    temporary.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(output_path)
    return report
