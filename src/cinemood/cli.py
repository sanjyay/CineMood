"""Command-line entry points for the data pipeline."""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import asdict
from pathlib import Path

from cinemood.config import (
    load_dataset_config,
    load_diversity_reranking_config,
    load_embedding_config,
    load_negative_preference_config,
    load_profile_config,
    load_quality_ranking_config,
    load_tfidf_config,
)
from cinemood.discovery_evaluation import benchmark_discovery_control
from cinemood.diversity_evaluation import benchmark_diversity_reranking
from cinemood.diversity_reranking import MMRReranker
from cinemood.download import prepare_raw
from cinemood.eda import write_eda
from cinemood.embedding_retrieval import (
    EmbeddingRetriever,
    build_embedding_artifacts,
)
from cinemood.evaluation import benchmark_retrievers, evaluate_retriever
from cinemood.ingest import ingest
from cinemood.negative_preferences import NegativePreferenceRanker
from cinemood.preference_evaluation import benchmark_negative_preferences
from cinemood.profiles import generate_profiles
from cinemood.quality_ranking import QualityRanker, build_rating_statistics
from cinemood.ranking_evaluation import compare_retrieval_and_ranking
from cinemood.retrieval import TfidfRetriever, build_tfidf_artifacts

DEFAULT_CONFIG = Path("config/datasets.toml")
DEFAULT_PROFILE_CONFIG = Path("config/profiles.toml")
DEFAULT_RETRIEVAL_CONFIG = Path("config/retrieval.toml")
DEFAULT_TFIDF_ARTIFACTS = Path("data/models/tfidf")
DEFAULT_EMBEDDING_ARTIFACTS = Path("data/models/sentence_embeddings")
DEFAULT_RATING_ARTIFACTS = Path("data/models/quality_ranking")


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(prog="cinemood-data")
    result.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    commands = result.add_subparsers(dest="command", required=True)
    download = commands.add_parser("download", help="download, verify and extract raw data")
    download.add_argument("--raw-root", type=Path, default=Path("data/raw"))
    ingestion = commands.add_parser("ingest", help="validate raw CSV and write Parquet")
    ingestion.add_argument("--raw-dir", type=Path)
    ingestion.add_argument("--output-dir", type=Path, default=Path("data/intermediate/ml-25m"))
    pipeline = commands.add_parser("pipeline", help="download and ingest in one command")
    pipeline.add_argument("--raw-root", type=Path, default=Path("data/raw"))
    pipeline.add_argument("--output-dir", type=Path, default=Path("data/intermediate/ml-25m"))
    eda = commands.add_parser("eda", help="write an EDA JSON report")
    eda.add_argument("--input-dir", type=Path, default=Path("data/intermediate/ml-25m"))
    eda.add_argument("--output", type=Path, default=Path("reports/ml-25m-eda.json"))
    profiles = commands.add_parser("profiles", help="generate deterministic semantic profiles")
    profiles.add_argument("--profile-config", type=Path, default=DEFAULT_PROFILE_CONFIG)
    profiles.add_argument("--input-dir", type=Path, default=Path("data/intermediate/ml-25m"))
    profiles.add_argument("--output-dir", type=Path, default=Path("data/processed/ml-25m"))
    build_tfidf = commands.add_parser("build-tfidf", help="fit and save TF-IDF artifacts")
    build_tfidf.add_argument("--retrieval-config", type=Path, default=DEFAULT_RETRIEVAL_CONFIG)
    build_tfidf.add_argument(
        "--profiles",
        type=Path,
        default=Path("data/processed/ml-25m/movie_semantic_profiles.parquet"),
    )
    build_tfidf.add_argument("--output-dir", type=Path, default=DEFAULT_TFIDF_ARTIFACTS)
    retrieve = commands.add_parser("retrieve", help="retrieve TF-IDF movie candidates")
    retrieve.add_argument("query")
    retrieve.add_argument("--top-k", type=int, default=10)
    retrieve.add_argument("--artifacts", type=Path, default=DEFAULT_TFIDF_ARTIFACTS)
    evaluate = commands.add_parser("evaluate-tfidf", help="run curated TF-IDF evaluation")
    evaluate.add_argument("--queries", type=Path, default=Path("evaluation/queries.json"))
    evaluate.add_argument("--judgments", type=Path, default=Path("evaluation/judgments.json"))
    evaluate.add_argument("--artifacts", type=Path, default=DEFAULT_TFIDF_ARTIFACTS)
    evaluate.add_argument("--output", type=Path, default=Path("reports/tfidf-evaluation.json"))
    evaluate.add_argument("--top-k", type=int, default=10)
    evaluate.add_argument("--latency-repetitions", type=int, default=5)
    build_embeddings = commands.add_parser(
        "build-embeddings", help="precompute sentence embeddings offline"
    )
    build_embeddings.add_argument("--retrieval-config", type=Path, default=DEFAULT_RETRIEVAL_CONFIG)
    build_embeddings.add_argument(
        "--profiles",
        type=Path,
        default=Path("data/processed/ml-25m/movie_semantic_profiles.parquet"),
    )
    build_embeddings.add_argument("--output-dir", type=Path, default=DEFAULT_EMBEDDING_ARTIFACTS)
    build_embeddings.add_argument(
        "--model-source",
        type=Path,
        help="optional local Sentence Transformers model directory",
    )
    retrieve_embeddings = commands.add_parser(
        "retrieve-embeddings", help="retrieve sentence-embedding movie candidates"
    )
    retrieve_embeddings.add_argument("query")
    retrieve_embeddings.add_argument("--top-k", type=int, default=10)
    retrieve_embeddings.add_argument("--artifacts", type=Path, default=DEFAULT_EMBEDDING_ARTIFACTS)
    evaluate_embeddings = commands.add_parser(
        "evaluate-embeddings", help="run curated sentence-embedding evaluation"
    )
    evaluate_embeddings.add_argument(
        "--queries", type=Path, default=Path("evaluation/queries.json")
    )
    evaluate_embeddings.add_argument(
        "--judgments", type=Path, default=Path("evaluation/judgments.json")
    )
    evaluate_embeddings.add_argument("--artifacts", type=Path, default=DEFAULT_EMBEDDING_ARTIFACTS)
    evaluate_embeddings.add_argument(
        "--output", type=Path, default=Path("reports/embedding-evaluation.json")
    )
    evaluate_embeddings.add_argument("--top-k", type=int, default=10)
    evaluate_embeddings.add_argument("--latency-repetitions", type=int, default=5)
    benchmark = commands.add_parser(
        "benchmark-retrieval", help="compare TF-IDF and sentence embeddings"
    )
    benchmark.add_argument("--queries", type=Path, default=Path("evaluation/queries.json"))
    benchmark.add_argument("--judgments", type=Path, default=Path("evaluation/judgments.json"))
    benchmark.add_argument("--tfidf-artifacts", type=Path, default=DEFAULT_TFIDF_ARTIFACTS)
    benchmark.add_argument("--embedding-artifacts", type=Path, default=DEFAULT_EMBEDDING_ARTIFACTS)
    benchmark.add_argument("--output", type=Path, default=Path("reports/retrieval-benchmark.json"))
    benchmark.add_argument("--top-k", type=int, default=10)
    benchmark.add_argument("--latency-repetitions", type=int, default=5)
    build_ratings = commands.add_parser(
        "build-rating-statistics", help="build Bayesian movie-quality statistics"
    )
    build_ratings.add_argument("--ranking-config", type=Path, default=DEFAULT_RETRIEVAL_CONFIG)
    build_ratings.add_argument("--input-dir", type=Path, default=Path("data/intermediate/ml-25m"))
    build_ratings.add_argument("--output-dir", type=Path, default=DEFAULT_RATING_ARTIFACTS)
    rank_embeddings = commands.add_parser(
        "rank-embeddings", help="rank semantic candidates with quality and confidence"
    )
    rank_embeddings.add_argument("query")
    rank_embeddings.add_argument("--top-k", type=int, default=10)
    rank_embeddings.add_argument("--candidate-k", type=int, default=100)
    rank_embeddings.add_argument(
        "--discovery-preference",
        type=float,
        default=0.0,
        help="-1 mainstream, 0 exact Phase 5, +1 hidden gems",
    )
    rank_embeddings.add_argument(
        "--embedding-artifacts", type=Path, default=DEFAULT_EMBEDDING_ARTIFACTS
    )
    rank_embeddings.add_argument("--rating-artifacts", type=Path, default=DEFAULT_RATING_ARTIFACTS)
    benchmark_ranking = commands.add_parser(
        "benchmark-ranking", help="compare semantic order with quality-aware ranking"
    )
    benchmark_ranking.add_argument("--queries", type=Path, default=Path("evaluation/queries.json"))
    benchmark_ranking.add_argument(
        "--judgments", type=Path, default=Path("evaluation/judgments.json")
    )
    benchmark_ranking.add_argument(
        "--embedding-artifacts", type=Path, default=DEFAULT_EMBEDDING_ARTIFACTS
    )
    benchmark_ranking.add_argument(
        "--rating-artifacts", type=Path, default=DEFAULT_RATING_ARTIFACTS
    )
    benchmark_ranking.add_argument(
        "--output", type=Path, default=Path("reports/quality-ranking-benchmark.json")
    )
    benchmark_ranking.add_argument("--candidate-k", type=int, default=100)
    benchmark_ranking.add_argument("--top-k", type=int, default=10)
    rerank_embeddings = commands.add_parser(
        "rerank-embeddings", help="diversify quality-ranked candidates with MMR"
    )
    rerank_embeddings.add_argument("query")
    rerank_embeddings.add_argument("--top-k", type=int, default=10)
    rerank_embeddings.add_argument("--candidate-k", type=int, default=100)
    rerank_embeddings.add_argument("--relevance-tradeoff", type=float)
    rerank_embeddings.add_argument(
        "--exclude",
        action="append",
        default=[],
        help="explicit negative semantic phrase; repeatable",
    )
    rerank_embeddings.add_argument(
        "--discovery-preference",
        type=float,
        default=0.0,
        help="-1 mainstream, 0 exact Phase 5, +1 hidden gems",
    )
    rerank_embeddings.add_argument(
        "--reranking-config", type=Path, default=DEFAULT_RETRIEVAL_CONFIG
    )
    rerank_embeddings.add_argument(
        "--preference-config", type=Path, default=DEFAULT_RETRIEVAL_CONFIG
    )
    rerank_embeddings.add_argument(
        "--embedding-artifacts", type=Path, default=DEFAULT_EMBEDDING_ARTIFACTS
    )
    rerank_embeddings.add_argument(
        "--rating-artifacts", type=Path, default=DEFAULT_RATING_ARTIFACTS
    )
    benchmark_diversity = commands.add_parser(
        "benchmark-diversity", help="benchmark fixed MMR relevance/diversity trade-offs"
    )
    benchmark_diversity.add_argument(
        "--queries", type=Path, default=Path("evaluation/queries.json")
    )
    benchmark_diversity.add_argument(
        "--judgments", type=Path, default=Path("evaluation/judgments.json")
    )
    benchmark_diversity.add_argument(
        "--embedding-artifacts", type=Path, default=DEFAULT_EMBEDDING_ARTIFACTS
    )
    benchmark_diversity.add_argument(
        "--rating-artifacts", type=Path, default=DEFAULT_RATING_ARTIFACTS
    )
    benchmark_diversity.add_argument(
        "--reranking-config", type=Path, default=DEFAULT_RETRIEVAL_CONFIG
    )
    benchmark_diversity.add_argument(
        "--output", type=Path, default=Path("reports/diversity-reranking-benchmark.json")
    )
    benchmark_diversity.add_argument("--candidate-k", type=int, default=100)
    benchmark_diversity.add_argument("--top-k", type=int, default=10)
    benchmark_discovery = commands.add_parser(
        "benchmark-discovery", help="compare mainstream/hidden-gem slider positions"
    )
    benchmark_discovery.add_argument(
        "--queries", type=Path, default=Path("evaluation/queries.json")
    )
    benchmark_discovery.add_argument(
        "--judgments", type=Path, default=Path("evaluation/judgments.json")
    )
    benchmark_discovery.add_argument(
        "--embedding-artifacts", type=Path, default=DEFAULT_EMBEDDING_ARTIFACTS
    )
    benchmark_discovery.add_argument(
        "--rating-artifacts", type=Path, default=DEFAULT_RATING_ARTIFACTS
    )
    benchmark_discovery.add_argument(
        "--output", type=Path, default=Path("reports/discovery-control-benchmark.json")
    )
    benchmark_discovery.add_argument("--candidate-k", type=int, default=100)
    benchmark_discovery.add_argument("--top-k", type=int, default=10)
    prefer_embeddings = commands.add_parser(
        "prefer-embeddings", help="apply explicit negative preferences to ranked candidates"
    )
    prefer_embeddings.add_argument("query")
    prefer_embeddings.add_argument(
        "--exclude", action="append", default=[], help="explicit negative phrase; repeatable"
    )
    prefer_embeddings.add_argument("--top-k", type=int, default=10)
    prefer_embeddings.add_argument("--candidate-k", type=int, default=100)
    prefer_embeddings.add_argument("--discovery-preference", type=float, default=0.0)
    prefer_embeddings.add_argument(
        "--preference-config", type=Path, default=DEFAULT_RETRIEVAL_CONFIG
    )
    prefer_embeddings.add_argument(
        "--embedding-artifacts", type=Path, default=DEFAULT_EMBEDDING_ARTIFACTS
    )
    prefer_embeddings.add_argument(
        "--rating-artifacts", type=Path, default=DEFAULT_RATING_ARTIFACTS
    )
    benchmark_preferences = commands.add_parser(
        "benchmark-preferences", help="compare no-negative and explicit-negative ranking"
    )
    benchmark_preferences.add_argument(
        "--queries", type=Path, default=Path("evaluation/queries.json")
    )
    benchmark_preferences.add_argument(
        "--judgments", type=Path, default=Path("evaluation/judgments.json")
    )
    benchmark_preferences.add_argument(
        "--scenarios", type=Path, default=Path("evaluation/negative_preferences.json")
    )
    benchmark_preferences.add_argument(
        "--preference-config", type=Path, default=DEFAULT_RETRIEVAL_CONFIG
    )
    benchmark_preferences.add_argument(
        "--embedding-artifacts", type=Path, default=DEFAULT_EMBEDDING_ARTIFACTS
    )
    benchmark_preferences.add_argument(
        "--rating-artifacts", type=Path, default=DEFAULT_RATING_ARTIFACTS
    )
    benchmark_preferences.add_argument(
        "--output", type=Path, default=Path("reports/negative-preference-benchmark.json")
    )
    benchmark_preferences.add_argument("--candidate-k", type=int, default=100)
    benchmark_preferences.add_argument("--top-k", type=int, default=10)
    benchmark_preferences.add_argument("--discovery-preference", type=float, default=0.0)
    return result


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = parser().parse_args()
    config = load_dataset_config(args.config)
    if args.command == "download":
        print(prepare_raw(config, args.raw_root))
    elif args.command == "ingest":
        raw_dir = args.raw_dir or Path("data/raw") / config.name
        print(json.dumps(ingest(raw_dir, args.output_dir), indent=2))
    elif args.command == "pipeline":
        raw_dir = prepare_raw(config, args.raw_root)
        print(json.dumps(ingest(raw_dir, args.output_dir), indent=2))
    elif args.command == "eda":
        print(json.dumps(write_eda(args.input_dir, args.output), indent=2))
    elif args.command == "profiles":
        profile_config = load_profile_config(args.profile_config)
        print(
            json.dumps(generate_profiles(args.input_dir, args.output_dir, profile_config), indent=2)
        )
    elif args.command == "build-tfidf":
        tfidf_config = load_tfidf_config(args.retrieval_config)
        print(
            json.dumps(
                build_tfidf_artifacts(args.profiles, args.output_dir, tfidf_config), indent=2
            )
        )
    elif args.command == "retrieve":
        candidates = TfidfRetriever.load(args.artifacts).retrieve(args.query, args.top_k)
        print(json.dumps([asdict(candidate) for candidate in candidates], indent=2))
    elif args.command == "evaluate-tfidf":
        retriever = TfidfRetriever.load(args.artifacts)
        print(
            json.dumps(
                evaluate_retriever(
                    retriever,
                    args.queries,
                    args.judgments,
                    args.output,
                    args.top_k,
                    args.latency_repetitions,
                ),
                indent=2,
            )
        )
    elif args.command == "build-embeddings":
        embedding_config = load_embedding_config(args.retrieval_config)
        print(
            json.dumps(
                build_embedding_artifacts(
                    args.profiles,
                    args.output_dir,
                    embedding_config,
                    model_source=args.model_source,
                ),
                indent=2,
            )
        )
    elif args.command == "retrieve-embeddings":
        candidates = EmbeddingRetriever.load(args.artifacts).retrieve(args.query, args.top_k)
        print(json.dumps([asdict(candidate) for candidate in candidates], indent=2))
    elif args.command == "evaluate-embeddings":
        retriever = EmbeddingRetriever.load(args.artifacts)
        print(
            json.dumps(
                evaluate_retriever(
                    retriever,
                    args.queries,
                    args.judgments,
                    args.output,
                    args.top_k,
                    args.latency_repetitions,
                ),
                indent=2,
            )
        )
    elif args.command == "benchmark-retrieval":
        retrievers = {
            "tfidf": TfidfRetriever.load(args.tfidf_artifacts),
            "sentence_embeddings": EmbeddingRetriever.load(args.embedding_artifacts),
        }
        print(
            json.dumps(
                benchmark_retrievers(
                    retrievers,
                    args.queries,
                    args.judgments,
                    args.output,
                    args.top_k,
                    args.latency_repetitions,
                ),
                indent=2,
            )
        )
    elif args.command == "build-rating-statistics":
        ranking_config = load_quality_ranking_config(args.ranking_config)
        print(
            json.dumps(
                build_rating_statistics(args.input_dir, args.output_dir, ranking_config),
                indent=2,
            )
        )
    elif args.command == "rank-embeddings":
        if args.candidate_k < args.top_k:
            raise ValueError("candidate-k must be at least top-k")
        candidates = EmbeddingRetriever.load(args.embedding_artifacts).retrieve(
            args.query, args.candidate_k
        )
        ranked = QualityRanker.load(args.rating_artifacts).rank(
            candidates, args.top_k, args.discovery_preference
        )
        print(json.dumps([asdict(candidate) for candidate in ranked], indent=2))
    elif args.command == "benchmark-ranking":
        print(
            json.dumps(
                compare_retrieval_and_ranking(
                    EmbeddingRetriever.load(args.embedding_artifacts),
                    QualityRanker.load(args.rating_artifacts),
                    args.queries,
                    args.judgments,
                    args.output,
                    args.candidate_k,
                    args.top_k,
                ),
                indent=2,
            )
        )
    elif args.command == "rerank-embeddings":
        if args.candidate_k < args.top_k:
            raise ValueError("candidate-k must be at least top-k")
        reranking_config = load_diversity_reranking_config(args.reranking_config)
        retriever = EmbeddingRetriever.load(args.embedding_artifacts)
        ranked = QualityRanker.load(args.rating_artifacts).rank(
            retriever.retrieve(args.query, args.candidate_k),
            discovery_preference=args.discovery_preference,
        )
        preferred = NegativePreferenceRanker(
            retriever, load_negative_preference_config(args.preference_config)
        ).apply(ranked, args.exclude)
        reranked = MMRReranker.load(args.embedding_artifacts, reranking_config).rerank(
            preferred, args.top_k, args.relevance_tradeoff
        )
        print(json.dumps([asdict(candidate) for candidate in reranked], indent=2))
    elif args.command == "benchmark-diversity":
        reranking_config = load_diversity_reranking_config(args.reranking_config)
        print(
            json.dumps(
                benchmark_diversity_reranking(
                    EmbeddingRetriever.load(args.embedding_artifacts),
                    QualityRanker.load(args.rating_artifacts),
                    MMRReranker.load(args.embedding_artifacts, reranking_config),
                    args.queries,
                    args.judgments,
                    args.output,
                    args.candidate_k,
                    args.top_k,
                ),
                indent=2,
            )
        )
    elif args.command == "benchmark-discovery":
        print(
            json.dumps(
                benchmark_discovery_control(
                    EmbeddingRetriever.load(args.embedding_artifacts),
                    QualityRanker.load(args.rating_artifacts),
                    args.queries,
                    args.judgments,
                    args.output,
                    args.candidate_k,
                    args.top_k,
                ),
                indent=2,
            )
        )
    elif args.command == "prefer-embeddings":
        if args.candidate_k < args.top_k:
            raise ValueError("candidate-k must be at least top-k")
        retriever = EmbeddingRetriever.load(args.embedding_artifacts)
        ranked = QualityRanker.load(args.rating_artifacts).rank(
            retriever.retrieve(args.query, args.candidate_k),
            discovery_preference=args.discovery_preference,
        )
        preferred = NegativePreferenceRanker(
            retriever, load_negative_preference_config(args.preference_config)
        ).apply(ranked, args.exclude, args.top_k)
        print(json.dumps([asdict(candidate) for candidate in preferred], indent=2))
    elif args.command == "benchmark-preferences":
        retriever = EmbeddingRetriever.load(args.embedding_artifacts)
        print(
            json.dumps(
                benchmark_negative_preferences(
                    retriever,
                    QualityRanker.load(args.rating_artifacts),
                    NegativePreferenceRanker(
                        retriever, load_negative_preference_config(args.preference_config)
                    ),
                    args.queries,
                    args.judgments,
                    args.scenarios,
                    args.output,
                    args.candidate_k,
                    args.top_k,
                    args.discovery_preference,
                ),
                indent=2,
            )
        )
