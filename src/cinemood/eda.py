"""Lightweight, reproducible EDA over intermediate Parquet artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import duckdb


def build_eda(intermediate_dir: Path) -> dict[str, object]:
    required = ["movies", "ratings", "tags", "genome_scores"]
    missing = [name for name in required if not (intermediate_dir / f"{name}.parquet").is_file()]
    if missing:
        raise FileNotFoundError(f"Run ingestion first; missing Parquet tables: {missing}")
    connection = duckdb.connect()
    paths = {name: str(intermediate_dir / f"{name}.parquet") for name in required}
    for name, path in paths.items():
        connection.read_parquet(path).create_view(name)

    def scalar(query: str) -> object:
        return connection.execute(query).fetchone()[0]

    def rows(query: str) -> list[tuple[object, ...]]:
        return connection.execute(query).fetchall()

    result: dict[str, object] = {
        "number_of_movies": scalar("SELECT count(*) FROM movies"),
        "number_of_ratings": scalar("SELECT count(*) FROM ratings"),
        "ratings_per_movie": dict(
            rows("""
            SELECT metric, value FROM (
                SELECT min(n)::DOUBLE min, avg(n) mean, median(n) median,
                       quantile_cont(n, .9) p90, quantile_cont(n, .99) p99,
                       max(n)::DOUBLE max
                FROM (
                    SELECT movies.movieId, count(ratings.movieId) n
                    FROM movies LEFT JOIN ratings USING (movieId)
                    GROUP BY movies.movieId
                )
            ) UNPIVOT(value FOR metric IN (min, mean, median, p90, p99, max))
        """)
        ),
        "genre_frequencies": dict(
            rows("""
            SELECT genre, count(*)
            FROM movies, UNNEST(string_split(genres, '|')) t(genre)
            GROUP BY genre ORDER BY count(*) DESC
        """)
        ),
        "year_distribution": dict(
            rows("""
            SELECT coalesce(cast(release_year AS VARCHAR), 'unknown'), count(*)
            FROM movies GROUP BY release_year ORDER BY release_year
        """)
        ),
        "top_tags": dict(
            rows("""
            SELECT lower(trim(tag)), count(*) FROM tags
            GROUP BY 1 ORDER BY 2 DESC, 1 LIMIT 50
        """)
        ),
        "tag_genome_coverage": {
            "movies_with_genome": scalar("SELECT count(DISTINCT movieId) FROM genome_scores"),
            "fraction_of_movies": scalar("""
                SELECT count(DISTINCT movieId)::DOUBLE / (SELECT count(*) FROM movies)
                FROM genome_scores
            """),
        },
    }
    popularity = rows("""
        WITH popularity AS (
            SELECT movies.movieId, count(ratings.movieId) n
            FROM movies LEFT JOIN ratings USING (movieId)
            GROUP BY movies.movieId
        ), ranked AS (
            SELECT
                sum(n) OVER (
                    ORDER BY n DESC ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
                )::DOUBLE / sum(n) OVER () AS cumulative_share,
                row_number() OVER (ORDER BY n DESC) rn,
                count(*) OVER () total
            FROM popularity
        )
        SELECT threshold, min(rn)::DOUBLE / max(total)
        FROM ranked, (VALUES (0.5), (0.8), (0.9)) t(threshold)
        WHERE cumulative_share >= threshold
        GROUP BY threshold ORDER BY threshold
    """)
    result["long_tail_popularity"] = {
        "movie_fraction_needed_for_rating_share": {str(key): value for key, value in popularity},
        "movies_with_fewer_than_10_ratings": scalar("""
            SELECT count(*) FROM (
                SELECT movies.movieId
                FROM movies LEFT JOIN ratings USING (movieId)
                GROUP BY movies.movieId HAVING count(ratings.movieId) < 10
            )
        """),
    }
    return result


def write_eda(intermediate_dir: Path, output: Path) -> dict[str, object]:
    report = build_eda(intermediate_dir)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report
