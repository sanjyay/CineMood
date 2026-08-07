from pathlib import Path

import pandas as pd

from cinemood.eda import build_eda
from cinemood.ingest import ingest


def test_ingestion_writes_validated_parquet(raw_fixture: Path, tmp_path: Path) -> None:
    output = tmp_path / "intermediate"

    statistics = ingest(raw_fixture, output)
    movies = pd.read_parquet(output / "movies.parquet")

    assert statistics["rows"]["ratings"] == 3
    assert statistics["dropped_rows"]["tags"] == 1
    assert list(movies["title_clean"]) == ["Toy Story", "Film Without Year", "Unrated"]
    assert movies.loc[0, "release_year"] == 1995
    assert pd.isna(movies.loc[1, "release_year"])
    assert (output / "genome_scores.parquet").is_file()
    assert pd.read_parquet(output / "tags.parquet").loc[0, "tag"] == "NA"


def test_eda_reports_fixture_statistics(raw_fixture: Path, tmp_path: Path) -> None:
    output = tmp_path / "intermediate"
    ingest(raw_fixture, output)

    report = build_eda(output)

    assert report["number_of_movies"] == 3
    assert report["number_of_ratings"] == 3
    assert report["genre_frequencies"]["Drama"] == 1
    assert report["tag_genome_coverage"]["movies_with_genome"] == 1
    assert report["ratings_per_movie"]["min"] == 0
