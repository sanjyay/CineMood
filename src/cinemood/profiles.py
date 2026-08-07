"""Deterministic textual semantic-profile generation.

Input: validated MovieLens movie and Tag Genome intermediate Parquet tables.
Output: one processed Parquet row per movie plus JSON summary statistics.
Algorithm: thresholded, capped Tag Genome concept selection and templated text.
Assumptions: Tag Genome relevance is meaningful only for covered movies.
Limitations: metadata-only profiles are less descriptive; profiles inherit source taxonomy biases.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path

import duckdb
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from cinemood.config import ProfileConfig

LOGGER = logging.getLogger(__name__)
PROFILE_VERSION = 1


@dataclass(frozen=True)
class GenomeConcept:
    tag_id: int
    tag: str
    relevance: float


def select_concepts(
    concepts: Iterable[GenomeConcept], config: ProfileConfig
) -> tuple[GenomeConcept, ...]:
    """Select strong semantic concepts with deterministic score/name/id tie-breaking."""
    excluded = tuple(
        re.compile(pattern, flags=re.IGNORECASE) for pattern in config.excluded_tag_patterns
    )
    eligible = (
        concept
        for concept in concepts
        if concept.relevance >= config.min_tag_relevance
        and not any(pattern.fullmatch(concept.tag.strip()) for pattern in excluded)
    )
    ordered = sorted(eligible, key=lambda item: (-item.relevance, item.tag.casefold(), item.tag_id))
    selected: list[GenomeConcept] = []
    normalized_tags: set[str] = set()
    for concept in ordered:
        # Collapse punctuation/spacing variants such as "sci-fi", "sci fi", and "scifi".
        normalized = "".join(
            character for character in concept.tag.casefold() if character.isalnum()
        )
        if normalized in normalized_tags:
            continue
        normalized_tags.add(normalized)
        selected.append(concept)
        if len(selected) == config.max_genome_tags:
            break
    return tuple(selected)


def build_profile_text(
    title: str,
    year: int | None,
    genres: tuple[str, ...],
    concepts: tuple[GenomeConcept, ...],
) -> str:
    """Build stable, labelled natural-language text for later retrieval models."""
    components = [f"Title: {title}."]
    if year is not None:
        components.append(f"Year: {year}.")
    if genres:
        components.append(f"Genres: {', '.join(genres)}.")
    if concepts:
        components.append(f"Concepts: {'; '.join(item.tag for item in concepts)}.")
    return " ".join(components)


def _load_selected_concepts(
    connection: duckdb.DuckDBPyConnection, intermediate_dir: Path, config: ProfileConfig
) -> tuple[dict[int, tuple[GenomeConcept, ...]], set[int]]:
    scores_path = str(intermediate_dir / "genome_scores.parquet")
    tags_path = str(intermediate_dir / "genome_tags.parquet")
    rows = connection.execute(
        """
        SELECT scores.movieId, scores.tagId, tags.tag, scores.relevance
        FROM read_parquet(?) scores
        JOIN read_parquet(?) tags USING (tagId)
        WHERE scores.relevance >= ?
        ORDER BY scores.movieId, scores.relevance DESC, lower(tags.tag), scores.tagId
        """,
        [scores_path, tags_path, config.min_tag_relevance],
    ).fetchall()
    covered_movie_ids = set(
        connection.execute("SELECT DISTINCT movieId FROM read_parquet(?)", [scores_path])
        .fetchnumpy()["movieId"]
        .tolist()
    )
    candidates: dict[int, list[GenomeConcept]] = {}
    for movie_id, tag_id, tag, relevance in rows:
        candidates.setdefault(int(movie_id), []).append(
            GenomeConcept(int(tag_id), str(tag), float(relevance))
        )
    return (
        {movie_id: select_concepts(items, config) for movie_id, items in candidates.items()},
        covered_movie_ids,
    )


def _summary(
    frame: pd.DataFrame, config: ProfileConfig, covered_movie_ids: set[int]
) -> dict[str, object]:
    profile_lengths = frame["semantic_profile"].str.len()
    tag_counts = frame["genome_tag_count"]
    quantiles = (0.0, 0.25, 0.5, 0.75, 0.9, 0.99, 1.0)

    def distribution(series: pd.Series) -> dict[str, float | None]:
        if series.empty:
            return {f"p{int(quantile * 100):02d}": None for quantile in quantiles}
        values = series.quantile(quantiles)
        return {
            f"p{int(quantile * 100):02d}": float(values.loc[quantile]) for quantile in quantiles
        }

    selected = int((tag_counts > 0).sum())
    selected_tag_counts = tag_counts[tag_counts > 0]
    return {
        "profile_version": PROFILE_VERSION,
        "configuration": asdict(config),
        "movies": int(len(frame)),
        "movies_with_tag_genome_scores": len(covered_movie_ids),
        "movies_with_selected_concepts": selected,
        "metadata_only_movies": int(len(frame) - selected),
        "selected_concept_coverage": selected / len(frame),
        "profile_character_count": distribution(profile_lengths),
        "selected_concepts_per_movie": distribution(tag_counts),
        "selected_concepts_per_tagged_profile": distribution(selected_tag_counts),
    }


def generate_profiles(
    intermediate_dir: Path, processed_dir: Path, config: ProfileConfig
) -> dict[str, object]:
    """Generate one deterministic, explanation-ready semantic profile per movie."""
    required = ["movies.parquet", "genome_scores.parquet", "genome_tags.parquet"]
    missing = [name for name in required if not (intermediate_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Run ingestion first; missing intermediate tables: {missing}")

    connection = duckdb.connect()
    concepts_by_movie, covered_movie_ids = _load_selected_concepts(
        connection, intermediate_dir, config
    )
    movies = pd.read_parquet(intermediate_dir / "movies.parquet").sort_values(
        "movieId", kind="stable"
    )
    records: list[dict[str, object]] = []
    for movie in movies.itertuples(index=False):
        genres = tuple(
            genre for genre in str(movie.genres).split("|") if genre != "(no genres listed)"
        )
        concepts = concepts_by_movie.get(int(movie.movieId), ())
        year = None if pd.isna(movie.release_year) else int(movie.release_year)
        records.append(
            {
                "movieId": int(movie.movieId),
                "title": str(movie.title),
                "title_clean": str(movie.title_clean),
                "release_year": year,
                "genres": str(movie.genres),
                "profile_genres": list(genres),
                "genome_tag_ids": [item.tag_id for item in concepts],
                "genome_tags": [item.tag for item in concepts],
                "genome_relevances": [item.relevance for item in concepts],
                "genome_tag_count": len(concepts),
                "has_tag_genome_scores": int(movie.movieId) in covered_movie_ids,
                "semantic_profile": build_profile_text(
                    str(movie.title_clean), year, genres, concepts
                ),
                "profile_version": PROFILE_VERSION,
            }
        )
    result = pd.DataFrame.from_records(records)
    result["release_year"] = result["release_year"].astype("Int16")
    summary = _summary(result, config, covered_movie_ids)

    processed_dir.mkdir(parents=True, exist_ok=True)
    output_path = processed_dir / "movie_semantic_profiles.parquet"
    temporary = output_path.with_suffix(".parquet.part")
    table = pa.Table.from_pandas(result, preserve_index=False)
    pq.write_table(table, temporary, compression="zstd")
    temporary.replace(output_path)
    statistics_path = processed_dir / "profile_statistics.json"
    statistics_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    LOGGER.info("Wrote %s semantic profiles to %s", len(result), output_path)
    return summary
