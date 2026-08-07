"""Human-reviewable retrieval evaluation and standard ranking metrics."""

from __future__ import annotations

import json
import math
import statistics
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from cinemood.retrieval import CandidateRetriever, RetrievalCandidate


def precision_at_k(retrieved_ids: list[int], relevance: dict[int, int], k: int) -> float:
    """Fraction of the first K positions containing a judgment greater than zero."""
    if k <= 0:
        raise ValueError("k must be positive")
    relevant_retrieved = sum(relevance.get(movie_id, 0) > 0 for movie_id in retrieved_ids[:k])
    return relevant_retrieved / k


def recall_at_k(retrieved_ids: list[int], relevance: dict[int, int], k: int) -> float:
    """Fraction of all positively judged movies retrieved in the first K positions."""
    if k <= 0:
        raise ValueError("k must be positive")
    relevant_ids = {movie_id for movie_id, grade in relevance.items() if grade > 0}
    if not relevant_ids:
        return 0.0
    return len(set(retrieved_ids[:k]) & relevant_ids) / len(relevant_ids)


def ndcg_at_k(retrieved_ids: list[int], relevance: dict[int, int], k: int) -> float:
    """Normalized discounted cumulative gain using explicit non-negative grades."""
    if k <= 0:
        raise ValueError("k must be positive")

    def dcg(grades: list[int]) -> float:
        return sum((2**grade - 1) / math.log2(rank + 2) for rank, grade in enumerate(grades))

    actual = [relevance.get(movie_id, 0) for movie_id in retrieved_ids[:k]]
    ideal = sorted(relevance.values(), reverse=True)[:k]
    ideal_dcg = dcg(ideal)
    return dcg(actual) / ideal_dcg if ideal_dcg else 0.0


def _load_evaluation_inputs(
    queries_path: Path, judgments_path: Path
) -> tuple[list[dict[str, str]], dict[str, dict[str, object]]]:
    queries_document = json.loads(queries_path.read_text(encoding="utf-8"))
    judgments_document = json.loads(judgments_path.read_text(encoding="utf-8"))
    queries = queries_document["queries"]
    if len({query["query_id"] for query in queries}) != len(queries):
        raise ValueError("Evaluation query IDs must be unique")
    judgments = {item["query_id"]: item for item in judgments_document["queries"]}
    missing = {query["query_id"] for query in queries} - set(judgments)
    if missing:
        raise ValueError(f"Missing judgment entries for query IDs: {sorted(missing)}")
    return queries, judgments


def _judgment_map(entry: dict[str, object]) -> dict[int, int]:
    result: dict[int, int] = {}
    for judgment in entry["judgments"]:  # type: ignore[union-attr]
        movie_id = int(judgment["movie_id"])
        relevance = int(judgment["relevance"])
        if relevance < 0:
            raise ValueError("Relevance grades must be non-negative integers")
        if movie_id in result:
            raise ValueError(f"Duplicate judgment for movie ID {movie_id}")
        result[movie_id] = relevance
    return result


def _candidate_record(
    candidate: RetrievalCandidate, judgments: dict[int, int]
) -> dict[str, object]:
    record = asdict(candidate)
    record["judged_relevance"] = judgments.get(candidate.movie_id)
    return record


def evaluate_retriever(
    retriever: CandidateRetriever,
    queries_path: Path,
    judgments_path: Path,
    output_path: Path,
    top_k: int = 10,
    latency_repetitions: int = 5,
) -> dict[str, object]:
    """Retrieve curated queries, measure latency, and score only completed judgments."""
    if top_k <= 0 or latency_repetitions <= 0:
        raise ValueError("top_k and latency_repetitions must be positive")
    queries, judgment_entries = _load_evaluation_inputs(queries_path, judgments_path)
    query_reports: list[dict[str, object]] = []
    all_latencies: list[float] = []
    completed_metrics: list[dict[str, float]] = []

    for query in queries:
        query_id = query["query_id"]
        judgment_entry = judgment_entries[query_id]
        judgments = _judgment_map(judgment_entry)
        latencies: list[float] = []
        candidates: list[RetrievalCandidate] = []
        for _ in range(latency_repetitions):
            start = time.perf_counter()
            candidates = retriever.retrieve(query["text"], top_k=top_k)
            latencies.append((time.perf_counter() - start) * 1000)
        all_latencies.extend(latencies)
        retrieved_ids = [candidate.movie_id for candidate in candidates]
        status = judgment_entry["status"]
        metrics: dict[str, float] | None = None
        if status == "complete":
            metrics = {
                f"precision@{top_k}": precision_at_k(retrieved_ids, judgments, top_k),
                f"recall@{top_k}": recall_at_k(retrieved_ids, judgments, top_k),
                f"ndcg@{top_k}": ndcg_at_k(retrieved_ids, judgments, top_k),
            }
            completed_metrics.append(metrics)
        elif status != "unjudged":
            raise ValueError(f"Unsupported judgment status for {query_id}: {status}")
        query_reports.append(
            {
                "query_id": query_id,
                "query": query["text"],
                "judgment_status": status,
                "latency_ms": {
                    "median": statistics.median(latencies),
                    "minimum": min(latencies),
                    "maximum": max(latencies),
                },
                "metrics": metrics,
                "candidates": [_candidate_record(candidate, judgments) for candidate in candidates],
            }
        )

    metric_names = completed_metrics[0].keys() if completed_metrics else ()
    report: dict[str, object] = {
        "top_k": top_k,
        "latency_repetitions": latency_repetitions,
        "judged_query_count": len(completed_metrics),
        "macro_metrics": {
            name: statistics.fmean(metrics[name] for metrics in completed_metrics)
            for name in metric_names
        }
        if completed_metrics
        else None,
        "query_latency_ms": {
            "mean": statistics.fmean(all_latencies),
            "median": statistics.median(all_latencies),
            "p95": float(np.quantile(all_latencies, 0.95)),
        },
        "queries": query_reports,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + ".part")
    temporary.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(output_path)
    return report


def benchmark_retrievers(
    retrievers: dict[str, CandidateRetriever],
    queries_path: Path,
    judgments_path: Path,
    output_path: Path,
    top_k: int = 10,
    latency_repetitions: int = 5,
) -> dict[str, object]:
    """Evaluate multiple candidate generators with identical queries and judgments."""
    if len(retrievers) < 2:
        raise ValueError("A benchmark requires at least two retrievers")
    system_reports: dict[str, object] = {}
    for name, retriever in retrievers.items():
        system_output = output_path.with_name(f"{output_path.stem}-{name}.json")
        system_reports[name] = evaluate_retriever(
            retriever,
            queries_path,
            judgments_path,
            system_output,
            top_k,
            latency_repetitions,
        )
    benchmark = {
        "top_k": top_k,
        "systems": system_reports,
        "quality_comparison_available": all(
            report["judged_query_count"] > 0
            for report in system_reports.values()  # type: ignore[union-attr]
        ),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + ".part")
    temporary.write_text(json.dumps(benchmark, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(output_path)
    return benchmark
