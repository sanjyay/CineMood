from pathlib import Path

from cinemood.config import (
    load_dataset_config,
    load_embedding_config,
    load_negative_preference_config,
    load_profile_config,
    load_quality_ranking_config,
    load_tfidf_config,
)


def test_selected_dataset_includes_stable_checksum() -> None:
    config = load_dataset_config(Path("config/datasets.toml"))

    assert config.name == "ml-25m"
    assert len(config.archive_md5) == 32
    assert "genome-scores.csv" in config.required_files


def test_profile_policy_is_explicitly_configured() -> None:
    config = load_profile_config(Path("config/profiles.toml"))

    assert config.min_tag_relevance > 0
    assert config.max_genome_tags > 0


def test_tfidf_policy_is_explicitly_configured() -> None:
    config = load_tfidf_config(Path("config/retrieval.toml"))

    assert (config.ngram_min, config.ngram_max) == (1, 2)
    assert config.min_document_frequency == 2


def test_embedding_model_and_revision_are_pinned() -> None:
    config = load_embedding_config(Path("config/retrieval.toml"))

    assert config.model_name == "sentence-transformers/multi-qa-MiniLM-L6-cos-v1"
    assert len(config.model_revision) == 40
    assert config.device == "cpu"
    assert config.normalize_embeddings


def test_quality_ranking_policy_is_explicit_and_semantically_dominant() -> None:
    config = load_quality_ranking_config(Path("config/retrieval.toml"))

    assert config.prior_count_quantile == 0.75
    assert config.semantic_weight > config.quality_weight + config.confidence_weight
    assert config.semantic_weight + config.quality_weight + config.confidence_weight == 1.0


def test_negative_preference_policy_is_explicit_and_bounded() -> None:
    config = load_negative_preference_config(Path("config/retrieval.toml"))

    assert config.activation_threshold == 0.60
    assert config.penalty_weight == 0.20
