"""MovieLens CSV to validated Parquet ingestion."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from cinemood.validation import (
    validate_batch,
    validate_foreign_keys,
    validate_unique,
)

LOGGER = logging.getLogger(__name__)
CHUNK_SIZE = 500_000
TABLE_FILES = {
    "movies": "movies.csv",
    "ratings": "ratings.csv",
    "tags": "tags.csv",
    "genome_scores": "genome-scores.csv",
    "genome_tags": "genome-tags.csv",
    "links": "links.csv",
}
DTYPES = {
    "movies": {"movieId": "int64", "title": "string", "genres": "string"},
    "ratings": {"userId": "int64", "movieId": "int64", "rating": "float32", "timestamp": "int64"},
    "tags": {"userId": "int64", "movieId": "int64", "tag": "string", "timestamp": "int64"},
    "genome_scores": {"movieId": "int64", "tagId": "int64", "relevance": "float32"},
    "genome_tags": {"tagId": "int64", "tag": "string"},
    "links": {"movieId": "int64", "imdbId": "string", "tmdbId": "Int64"},
}
YEAR_PATTERN = re.compile(r"\((\d{4})\)\s*$")


def transform_movies(frame: pd.DataFrame) -> pd.DataFrame:
    """Retain source metadata while deriving a clean title and nullable year."""
    result = frame.copy()
    years = result["title"].str.extract(YEAR_PATTERN, expand=False)
    result["release_year"] = years.astype("Int16")
    result["title_clean"] = result["title"].str.replace(YEAR_PATTERN, "", regex=True).str.strip()
    return result[["movieId", "title", "title_clean", "release_year", "genres"]]


def _write_table(
    table: str, raw_path: Path, output_path: Path, movie_ids: set[int], tag_ids: set[int]
) -> tuple[int, set[int], int]:
    temporary = output_path.with_suffix(".parquet.part")
    temporary.unlink(missing_ok=True)
    writer: pq.ParquetWriter | None = None
    row_count = 0
    dropped_rows = 0
    observed_ids: set[int] = set()
    try:
        # MovieLens user text can legitimately equal strings such as "NA".
        # Disable pandas' broad default NA vocabulary and recognize only the
        # documented nullable external identifier explicitly.
        na_values = {"tmdbId": [""]} if table == "links" else None
        for frame in pd.read_csv(
            raw_path,
            dtype=DTYPES[table],
            chunksize=CHUNK_SIZE,
            keep_default_na=False,
            na_values=na_values,
        ):
            if table == "tags":
                frame["tag"] = frame["tag"].str.strip()
                blank = frame["tag"].eq("")
                dropped_rows += int(blank.sum())
                frame = frame.loc[~blank].copy()
            validate_batch(table, frame)
            if table == "movies":
                validate_unique(table, frame, ["movieId"])
                frame = transform_movies(frame)
            elif table == "genome_tags":
                validate_unique(table, frame, ["tagId"])
            elif table == "links":
                validate_unique(table, frame, ["movieId"])
            if "movieId" in frame:
                current = set(frame["movieId"].astype(int))
                if movie_ids:
                    validate_foreign_keys(table, current, movie_ids, "movieId")
                observed_ids.update(current)
            if "tagId" in frame:
                current_tags = set(frame["tagId"].astype(int))
                if tag_ids:
                    validate_foreign_keys(table, current_tags, tag_ids, "tagId")
                observed_ids.update(current_tags)
            arrow_table = pa.Table.from_pandas(frame, preserve_index=False)
            if writer is None:
                writer = pq.ParquetWriter(temporary, arrow_table.schema, compression="zstd")
            writer.write_table(arrow_table)
            row_count += len(frame)
        if writer is None:
            raise ValueError(f"{table}: input has no rows")
        writer.close()
        writer = None
        temporary.replace(output_path)
    finally:
        if writer is not None:
            writer.close()
        temporary.unlink(missing_ok=True)
    return row_count, observed_ids, dropped_rows


def ingest(raw_dir: Path, intermediate_dir: Path) -> dict[str, object]:
    """Validate all required raw tables and atomically produce Parquet tables."""
    missing = [filename for filename in TABLE_FILES.values() if not (raw_dir / filename).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing raw MovieLens files: {missing}")
    intermediate_dir.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}
    dropped: dict[str, int] = {}

    count, movie_ids, dropped_count = _write_table(
        "movies", raw_dir / TABLE_FILES["movies"], intermediate_dir / "movies.parquet", set(), set()
    )
    counts["movies"] = count
    dropped["movies"] = dropped_count
    count, tag_ids, dropped_count = _write_table(
        "genome_tags",
        raw_dir / TABLE_FILES["genome_tags"],
        intermediate_dir / "genome_tags.parquet",
        movie_ids,
        set(),
    )
    counts["genome_tags"] = count
    dropped["genome_tags"] = dropped_count
    for table in ("links", "ratings", "tags", "genome_scores"):
        count, _, dropped_count = _write_table(
            table,
            raw_dir / TABLE_FILES[table],
            intermediate_dir / f"{table}.parquet",
            movie_ids,
            tag_ids,
        )
        counts[table] = count
        dropped[table] = dropped_count

    stats: dict[str, object] = {
        "dropped_rows": {table: count for table, count in dropped.items() if count},
        "rows": counts,
        "source": raw_dir.name,
    }
    stats_path = intermediate_dir / "ingestion_statistics.json"
    stats_path.write_text(json.dumps(stats, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    LOGGER.info("Wrote validated intermediate data to %s", intermediate_dir)
    return stats
