"""Dataset configuration loading."""

from __future__ import annotations

import math
import re
import tomllib
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DatasetConfig:
    name: str
    url: str
    archive_md5: str
    archive_root: str
    required_files: tuple[str, ...]


@dataclass(frozen=True)
class ProfileConfig:
    """Controls deterministic semantic-profile composition."""

    min_tag_relevance: float
    max_genome_tags: int
    excluded_tag_patterns: tuple[str, ...]

    def __post_init__(self) -> None:
        if not 0.0 <= self.min_tag_relevance <= 1.0:
            raise ValueError("min_tag_relevance must be between 0 and 1")
        if self.max_genome_tags <= 0:
            raise ValueError("max_genome_tags must be positive")
        for pattern in self.excluded_tag_patterns:
            re.compile(pattern)


@dataclass(frozen=True)
class TfidfConfig:
    """Controls the reproducible lexical retrieval baseline."""

    min_document_frequency: int
    max_document_frequency: float
    ngram_min: int
    ngram_max: int
    sublinear_term_frequency: bool
    strip_accents: str | None

    def __post_init__(self) -> None:
        if self.min_document_frequency <= 0:
            raise ValueError("min_document_frequency must be positive")
        if not 0.0 < self.max_document_frequency <= 1.0:
            raise ValueError("max_document_frequency must be in (0, 1]")
        if self.ngram_min <= 0 or self.ngram_max < self.ngram_min:
            raise ValueError("ngram range must be positive and ordered")


@dataclass(frozen=True)
class EmbeddingConfig:
    """Controls offline sentence-embedding generation."""

    model_name: str
    model_revision: str
    batch_size: int
    device: str
    normalize_embeddings: bool
    random_seed: int

    def __post_init__(self) -> None:
        if not self.model_name.strip() or not self.model_revision.strip():
            raise ValueError("model_name and model_revision must be non-empty")
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if not self.normalize_embeddings:
            raise ValueError("CineMood embedding retrieval requires normalized vectors")


@dataclass(frozen=True)
class QualityRankingConfig:
    """Controls Bayesian quality estimation and transparent feature weighting."""

    prior_count_quantile: float
    minimum_rating: float
    maximum_rating: float
    semantic_weight: float
    quality_weight: float
    confidence_weight: float
    discovery_strength: float = 0.08
    popularity_reference_quantile: float = 0.99
    hidden_gem_min_semantic_score: float = 0.65
    hidden_gem_min_quality_score: float = 0.60
    hidden_gem_min_confidence: float = 0.10

    def __post_init__(self) -> None:
        if not 0.0 < self.prior_count_quantile < 1.0:
            raise ValueError("prior_count_quantile must be in (0, 1)")
        if self.minimum_rating >= self.maximum_rating:
            raise ValueError("minimum_rating must be less than maximum_rating")
        weights = (self.semantic_weight, self.quality_weight, self.confidence_weight)
        if any(weight < 0.0 for weight in weights):
            raise ValueError("ranking weights must be non-negative")
        if not abs(sum(weights) - 1.0) < 1e-9:
            raise ValueError("ranking weights must sum to 1")
        if self.semantic_weight <= self.quality_weight + self.confidence_weight:
            raise ValueError("semantic_weight must exceed all non-semantic weights combined")
        if not 0.0 <= self.discovery_strength <= 0.10:
            raise ValueError("discovery_strength must be between 0 and 0.10")
        if not 0.0 < self.popularity_reference_quantile <= 1.0:
            raise ValueError("popularity_reference_quantile must be in (0, 1]")
        safeguards = (
            self.hidden_gem_min_semantic_score,
            self.hidden_gem_min_quality_score,
            self.hidden_gem_min_confidence,
        )
        if any(not 0.0 <= value <= 1.0 for value in safeguards):
            raise ValueError("hidden-gem safeguards must be between 0 and 1")


@dataclass(frozen=True)
class DiversityRerankingConfig:
    """Controls the relevance/diversity trade-off in MMR reranking."""

    relevance_tradeoff: float

    def __post_init__(self) -> None:
        if not 0.0 <= self.relevance_tradeoff <= 1.0:
            raise ValueError("relevance_tradeoff must be between 0 and 1")


@dataclass(frozen=True)
class NegativePreferenceConfig:
    """Controls explicit semantic exclusion penalties."""

    activation_threshold: float
    penalty_weight: float

    def __post_init__(self) -> None:
        if (
            not math.isfinite(self.activation_threshold)
            or not 0.0 <= self.activation_threshold < 1.0
        ):
            raise ValueError("activation_threshold must be in [0, 1)")
        if not math.isfinite(self.penalty_weight) or not 0.0 <= self.penalty_weight <= 1.0:
            raise ValueError("penalty_weight must be between 0 and 1")


def load_dataset_config(path: Path) -> DatasetConfig:
    """Load the explicitly selected MovieLens release from TOML."""
    with path.open("rb") as handle:
        values = tomllib.load(handle)["movielens"]
    return DatasetConfig(
        name=values["name"],
        url=values["url"],
        archive_md5=values["archive_md5"],
        archive_root=values["archive_root"],
        required_files=tuple(values["required_files"]),
    )


def load_profile_config(path: Path) -> ProfileConfig:
    """Load semantic-profile selection policy from TOML."""
    with path.open("rb") as handle:
        values = tomllib.load(handle)["semantic_profiles"]
    return ProfileConfig(
        min_tag_relevance=float(values["min_tag_relevance"]),
        max_genome_tags=int(values["max_genome_tags"]),
        excluded_tag_patterns=tuple(values.get("excluded_tag_patterns", ())),
    )


def load_tfidf_config(path: Path) -> TfidfConfig:
    """Load TF-IDF feature policy from TOML."""
    with path.open("rb") as handle:
        values = tomllib.load(handle)["tfidf"]
    return TfidfConfig(
        min_document_frequency=int(values["min_document_frequency"]),
        max_document_frequency=float(values["max_document_frequency"]),
        ngram_min=int(values["ngram_min"]),
        ngram_max=int(values["ngram_max"]),
        sublinear_term_frequency=bool(values["sublinear_term_frequency"]),
        strip_accents=values.get("strip_accents"),
    )


def load_embedding_config(path: Path) -> EmbeddingConfig:
    """Load the pinned sentence-embedding model and inference policy."""
    with path.open("rb") as handle:
        values = tomllib.load(handle)["sentence_embeddings"]
    return EmbeddingConfig(
        model_name=values["model_name"],
        model_revision=values["model_revision"],
        batch_size=int(values["batch_size"]),
        device=values["device"],
        normalize_embeddings=bool(values["normalize_embeddings"]),
        random_seed=int(values["random_seed"]),
    )


def load_quality_ranking_config(path: Path) -> QualityRankingConfig:
    """Load the confidence-aware ranking policy from TOML."""
    with path.open("rb") as handle:
        values = tomllib.load(handle)["quality_ranking"]
    return QualityRankingConfig(
        prior_count_quantile=float(values["prior_count_quantile"]),
        minimum_rating=float(values["minimum_rating"]),
        maximum_rating=float(values["maximum_rating"]),
        semantic_weight=float(values["semantic_weight"]),
        quality_weight=float(values["quality_weight"]),
        confidence_weight=float(values["confidence_weight"]),
        discovery_strength=float(values.get("discovery_strength", 0.08)),
        popularity_reference_quantile=float(values.get("popularity_reference_quantile", 0.99)),
        hidden_gem_min_semantic_score=float(values.get("hidden_gem_min_semantic_score", 0.65)),
        hidden_gem_min_quality_score=float(values.get("hidden_gem_min_quality_score", 0.60)),
        hidden_gem_min_confidence=float(values.get("hidden_gem_min_confidence", 0.10)),
    )


def load_diversity_reranking_config(path: Path) -> DiversityRerankingConfig:
    """Load the explicit MMR relevance/diversity policy from TOML."""
    with path.open("rb") as handle:
        values = tomllib.load(handle)["diversity_reranking"]
    return DiversityRerankingConfig(relevance_tradeoff=float(values["relevance_tradeoff"]))


def load_negative_preference_config(path: Path) -> NegativePreferenceConfig:
    """Load the explicit negative semantic preference policy from TOML."""
    with path.open("rb") as handle:
        values = tomllib.load(handle)["negative_preferences"]
    return NegativePreferenceConfig(
        activation_threshold=float(values["activation_threshold"]),
        penalty_weight=float(values["penalty_weight"]),
    )
