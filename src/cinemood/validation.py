"""Schema and invariant checks at the raw-to-intermediate boundary."""

from __future__ import annotations

from collections.abc import Iterable

import pandas as pd


class DataValidationError(ValueError):
    """Raised when MovieLens input violates an expected contract."""


REQUIRED_COLUMNS: dict[str, tuple[str, ...]] = {
    "movies": ("movieId", "title", "genres"),
    "ratings": ("userId", "movieId", "rating", "timestamp"),
    "tags": ("userId", "movieId", "tag", "timestamp"),
    "genome_scores": ("movieId", "tagId", "relevance"),
    "genome_tags": ("tagId", "tag"),
    "links": ("movieId", "imdbId", "tmdbId"),
}


def validate_columns(table: str, columns: Iterable[str]) -> None:
    actual = tuple(columns)
    expected = REQUIRED_COLUMNS[table]
    if actual != expected:
        raise DataValidationError(f"{table}: expected columns {expected}, found {actual}")


def validate_batch(table: str, frame: pd.DataFrame) -> None:
    validate_columns(table, frame.columns)
    if frame.empty:
        return
    id_columns = [name for name in ("userId", "movieId", "tagId") if name in frame]
    for column in id_columns:
        if frame[column].isna().any() or (frame[column] <= 0).any():
            raise DataValidationError(f"{table}.{column} must contain positive non-null IDs")
    if "timestamp" in frame and (frame["timestamp"].isna().any() or (frame["timestamp"] < 0).any()):
        raise DataValidationError(f"{table}.timestamp must be non-negative and non-null")
    if table == "ratings":
        rating = frame["rating"]
        if (
            rating.isna().any()
            or (~rating.between(0.5, 5.0)).any()
            or ((rating * 2) % 1 != 0).any()
        ):
            raise DataValidationError("ratings.rating must be 0.5..5.0 in half-star increments")
    if table == "genome_scores":
        relevance = frame["relevance"]
        if relevance.isna().any() or (~relevance.between(0.0, 1.0)).any():
            raise DataValidationError("genome_scores.relevance must be between 0 and 1")
    text_columns = {"movies": ("title", "genres"), "tags": ("tag",), "genome_tags": ("tag",)}
    for column in text_columns.get(table, ()):
        if frame[column].isna().any() or frame[column].astype(str).str.strip().eq("").any():
            raise DataValidationError(f"{table}.{column} must contain non-empty text")


def validate_unique(table: str, frame: pd.DataFrame, columns: list[str]) -> None:
    if frame.duplicated(columns).any():
        raise DataValidationError(f"{table}: duplicate key in {columns}")


def validate_foreign_keys(
    table: str, values: set[int], valid_values: set[int], column: str
) -> None:
    unknown = values - valid_values
    if unknown:
        sample = sorted(unknown)[:5]
        raise DataValidationError(f"{table}.{column} contains unknown IDs, e.g. {sample}")
