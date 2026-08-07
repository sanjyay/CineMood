from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from cinemood.config import ProfileConfig, load_profile_config
from cinemood.ingest import ingest
from cinemood.profiles import (
    GenomeConcept,
    build_profile_text,
    generate_profiles,
    select_concepts,
)


def test_profile_configuration_loads_and_validates() -> None:
    config = load_profile_config(Path("config/profiles.toml"))

    assert config.min_tag_relevance == 0.7
    assert config.max_genome_tags == 20
    with pytest.raises(ValueError, match="between 0 and 1"):
        ProfileConfig(1.1, 10, ())


def test_concept_selection_is_filtered_capped_and_deterministic() -> None:
    config = ProfileConfig(0.7, 2, ("imdb top 250",))
    concepts = [
        GenomeConcept(4, "zebra", 0.8),
        GenomeConcept(3, "Alpha", 0.8),
        GenomeConcept(1, "imdb top 250", 0.99),
        GenomeConcept(2, "low signal", 0.69),
        GenomeConcept(5, "beta", 0.9),
        GenomeConcept(6, "be-ta", 0.85),
    ]

    selected = select_concepts(reversed(concepts), config)

    assert [concept.tag for concept in selected] == ["beta", "Alpha"]


def test_profile_text_omits_missing_components() -> None:
    assert build_profile_text("Unknown", None, (), ()) == "Title: Unknown."


def test_generation_writes_explanation_ready_artifact(raw_fixture: Path, tmp_path: Path) -> None:
    intermediate = tmp_path / "intermediate"
    processed = tmp_path / "processed"
    ingest(raw_fixture, intermediate)

    summary = generate_profiles(intermediate, processed, ProfileConfig(0.7, 20, ()))
    profiles = pd.read_parquet(processed / "movie_semantic_profiles.parquet")
    toy_story = profiles.loc[profiles["movieId"] == 1].iloc[0]
    unrated = profiles.loc[profiles["movieId"] == 3].iloc[0]

    assert len(profiles) == 3
    assert toy_story["genome_tags"].tolist() == ["animation"]
    assert toy_story["genome_relevances"].tolist() == pytest.approx([0.95])
    assert toy_story["semantic_profile"] == (
        "Title: Toy Story. Year: 1995. Genres: Adventure, Animation. Concepts: animation."
    )
    assert unrated["semantic_profile"] == "Title: Unrated. Year: 2001. Genres: Comedy."
    assert not bool(unrated["has_tag_genome_scores"])
    assert summary["movies_with_selected_concepts"] == 1
    assert summary["metadata_only_movies"] == 2
    assert (processed / "profile_statistics.json").is_file()
