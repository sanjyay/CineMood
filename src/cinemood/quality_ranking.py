"""Confidence-aware ranking applied after semantic candidate generation.

Input: semantic retrieval candidates and offline MovieLens rating statistics.
Output: deterministic ranked candidates with a fully exposed score breakdown.
Algorithm: IMDb-style Bayesian weighted rating plus fixed-range feature scaling.
Assumptions: MovieLens ratings provide useful aggregate quality evidence.
Limitations: ratings reflect exposure and user-population biases; semantic relevance
remains the dominant configured signal and this module does not diversify results.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from cinemood.config import QualityRankingConfig
from cinemood.retrieval import RetrievalCandidate, file_sha256

LOGGER = logging.getLogger(__name__)
QUALITY_ARTIFACT_VERSION = 1
STATISTICS_FILENAME = "movie_rating_statistics.parquet"
MANIFEST_FILENAME = "rating_statistics_manifest.json"
REQUIRED_COLUMNS = (
    "movieId",
    "rating_count",
    "raw_mean_rating",
    "bayesian_quality",
    "confidence",
)


def bayesian_weighted_rating(
    rating_count: int,
    raw_mean_rating: float | None,
    global_mean_rating: float,
    prior_rating_count: float,
) -> float:
    """Shrink a movie mean toward the global mean according to its evidence count.

    WR = (v / (v + m)) * R + (m / (v + m)) * C, where v is the movie's
    rating count, R its mean, C the global rating mean, and m the prior count.
    """
    if rating_count < 0:
        raise ValueError("rating_count must be non-negative")
    if prior_rating_count <= 0 or not np.isfinite(prior_rating_count):
        raise ValueError("prior_rating_count must be finite and positive")
    if not np.isfinite(global_mean_rating):
        raise ValueError("global_mean_rating must be finite")
    if rating_count == 0:
        if raw_mean_rating is not None and not pd.isna(raw_mean_rating):
            raise ValueError("an unrated movie cannot have a raw mean rating")
        return float(global_mean_rating)
    if raw_mean_rating is None or not np.isfinite(raw_mean_rating):
        raise ValueError("a rated movie must have a finite raw mean rating")
    return float(
        (rating_count * raw_mean_rating + prior_rating_count * global_mean_rating)
        / (rating_count + prior_rating_count)
    )


def normalize_rating(value: float, minimum_rating: float, maximum_rating: float) -> float:
    """Map a bounded rating to [0, 1] using the fixed source rating scale."""
    if minimum_rating >= maximum_rating:
        raise ValueError("minimum_rating must be less than maximum_rating")
    if not np.isfinite(value) or value < minimum_rating or value > maximum_rating:
        raise ValueError("rating must be finite and within the configured scale")
    return float((value - minimum_rating) / (maximum_rating - minimum_rating))


def normalize_semantic_similarity(similarity: float) -> float:
    """Map cosine similarity's fixed [-1, 1] range linearly to [0, 1]."""
    if not np.isfinite(similarity) or similarity < -1.00001 or similarity > 1.00001:
        raise ValueError("semantic similarity must be finite and within [-1, 1]")
    return float((np.clip(similarity, -1.0, 1.0) + 1.0) / 2.0)


def normalize_popularity(rating_count: int, reference_count: float) -> float:
    """Compress a long-tailed count into [0, 1] using a robust log reference.

    P(v) = min(1, log(1 + v) / log(1 + v_q)), where v_q is a configured
    upper quantile of positive catalog counts. Zero interactions map to zero,
    and values above the reference saturate instead of stretching the scale.
    """
    if rating_count < 0:
        raise ValueError("rating_count must be non-negative")
    if not np.isfinite(reference_count) or reference_count <= 0:
        raise ValueError("reference_count must be finite and positive")
    return float(min(1.0, np.log1p(rating_count) / np.log1p(reference_count)))


def _validate_source_tables(ratings_path: Path, movies_path: Path) -> None:
    for path in (ratings_path, movies_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required Phase 1 artifact is missing: {path}")
    rating_columns = set(pq.read_schema(ratings_path).names)
    movie_columns = set(pq.read_schema(movies_path).names)
    if not {"movieId", "rating"}.issubset(rating_columns):
        raise ValueError("Ratings artifact must contain movieId and rating")
    if "movieId" not in movie_columns:
        raise ValueError("Movies artifact must contain movieId")


def _validate_statistics(
    statistics: pd.DataFrame,
    global_mean_rating: float,
    prior_rating_count: float,
    config: QualityRankingConfig,
) -> None:
    if tuple(statistics.columns) != REQUIRED_COLUMNS:
        raise ValueError(f"Rating statistics columns must be exactly {REQUIRED_COLUMNS}")
    if statistics.empty or statistics["movieId"].duplicated().any():
        raise ValueError("Rating statistics must contain unique movie IDs and at least one row")
    if (statistics["movieId"] <= 0).any() or not statistics["movieId"].is_monotonic_increasing:
        raise ValueError("Rating statistic movie IDs must be positive and ascending")
    counts = statistics["rating_count"]
    if (counts < 0).any() or not np.equal(counts, np.floor(counts)).all():
        raise ValueError("Rating counts must be non-negative integers")
    rated = counts > 0
    means = statistics["raw_mean_rating"]
    if means.loc[rated].isna().any() or means.loc[~rated].notna().any():
        raise ValueError("Raw means must be present exactly for rated movies")
    bounded_columns = ("bayesian_quality",)
    for column in bounded_columns:
        if (
            statistics[column].isna().any()
            or (statistics[column] < config.minimum_rating).any()
            or (statistics[column] > config.maximum_rating).any()
        ):
            raise ValueError(f"{column} must stay within the configured rating scale")
    if (
        statistics["confidence"].isna().any()
        or (statistics["confidence"] < 0).any()
        or (statistics["confidence"] >= 1).any()
    ):
        raise ValueError("Confidence must be in [0, 1)")
    expected = (
        counts.astype(float) * means.fillna(global_mean_rating)
        + prior_rating_count * global_mean_rating
    ) / (counts + prior_rating_count)
    if not np.allclose(statistics["bayesian_quality"], expected, atol=1e-12):
        raise ValueError("Bayesian quality values do not match manifest prior statistics")
    expected_confidence = counts / (counts + prior_rating_count)
    if not np.allclose(statistics["confidence"], expected_confidence, atol=1e-12):
        raise ValueError("Confidence values do not match rating counts and prior count")


def build_rating_statistics(
    intermediate_dir: Path,
    artifact_dir: Path,
    config: QualityRankingConfig,
) -> dict[str, object]:
    """Aggregate ratings and atomically persist one validated row per catalog movie."""
    ratings_path = intermediate_dir / "ratings.parquet"
    movies_path = intermediate_dir / "movies.parquet"
    _validate_source_tables(ratings_path, movies_path)
    connection = duckdb.connect()
    try:
        invalid = connection.execute(
            """SELECT count(*) FROM read_parquet(?)
               WHERE movieId <= 0 OR rating < ? OR rating > ? OR NOT isfinite(rating)""",
            [str(ratings_path), config.minimum_rating, config.maximum_rating],
        ).fetchone()[0]
        if invalid:
            raise ValueError(f"Ratings artifact contains {invalid} invalid rows")
        duplicate_movies = connection.execute(
            """SELECT count(*) - count(DISTINCT movieId) FROM read_parquet(?)""",
            [str(movies_path)],
        ).fetchone()[0]
        if duplicate_movies:
            raise ValueError("Movies artifact contains duplicate movie IDs")
        invalid_movies = connection.execute(
            "SELECT count(*) FROM read_parquet(?) WHERE movieId <= 0", [str(movies_path)]
        ).fetchone()[0]
        if invalid_movies:
            raise ValueError("Movies artifact contains non-positive movie IDs")
        orphan_ratings = connection.execute(
            """SELECT count(*) FROM read_parquet(?) AS ratings
               ANTI JOIN read_parquet(?) AS movies USING (movieId)""",
            [str(ratings_path), str(movies_path)],
        ).fetchone()[0]
        if orphan_ratings:
            raise ValueError(f"Ratings artifact contains {orphan_ratings} unknown movie IDs")
        aggregates = connection.execute(
            """SELECT movieId, count(*)::BIGINT AS rating_count,
                      avg(rating)::DOUBLE AS raw_mean_rating
               FROM read_parquet(?) GROUP BY movieId ORDER BY movieId""",
            [str(ratings_path)],
        ).df()
        catalog_ids = connection.execute(
            "SELECT movieId FROM read_parquet(?) ORDER BY movieId", [str(movies_path)]
        ).df()
    finally:
        connection.close()
    if aggregates.empty:
        raise ValueError("Ratings artifact contains no rows")
    global_mean = float(
        np.average(aggregates["raw_mean_rating"], weights=aggregates["rating_count"])
    )
    prior_count = float(
        np.quantile(aggregates["rating_count"], config.prior_count_quantile, method="linear")
    )
    if prior_count <= 0:
        raise ValueError("Configured rating-count quantile did not produce a positive prior")
    statistics = catalog_ids.merge(aggregates, on="movieId", how="left", validate="one_to_one")
    statistics["rating_count"] = statistics["rating_count"].fillna(0).astype("int64")
    counts = statistics["rating_count"].astype(float)
    means = statistics["raw_mean_rating"].fillna(global_mean)
    statistics["bayesian_quality"] = (counts * means + prior_count * global_mean) / (
        counts + prior_count
    )
    statistics["confidence"] = counts / (counts + prior_count)
    statistics = statistics[list(REQUIRED_COLUMNS)]
    _validate_statistics(statistics, global_mean, prior_count, config)

    counts_rated = aggregates["rating_count"].to_numpy(dtype=np.int64)
    distribution = {
        "catalog_movies": int(len(statistics)),
        "rated_movies": int(len(aggregates)),
        "unrated_movies": int((statistics["rating_count"] == 0).sum()),
        "ratings": int(counts_rated.sum()),
        "global_mean_rating": global_mean,
        "rating_count_rated_movies": {
            "minimum": int(counts_rated.min()),
            "p25": float(np.quantile(counts_rated, 0.25)),
            "median": float(np.quantile(counts_rated, 0.50)),
            "p75": float(np.quantile(counts_rated, 0.75)),
            "p90": float(np.quantile(counts_rated, 0.90)),
            "p95": float(np.quantile(counts_rated, 0.95)),
            "p99": float(np.quantile(counts_rated, 0.99)),
            "maximum": int(counts_rated.max()),
        },
    }
    artifact_dir.mkdir(parents=True, exist_ok=True)
    statistics_path = artifact_dir / STATISTICS_FILENAME
    temporary_statistics = statistics_path.with_suffix(".parquet.part")
    statistics.to_parquet(temporary_statistics, index=False, compression="zstd")
    temporary_statistics.replace(statistics_path)
    manifest: dict[str, object] = {
        "artifact_version": QUALITY_ARTIFACT_VERSION,
        "configuration": asdict(config),
        "formula": "(v * R + m * C) / (v + m)",
        "global_mean_rating": global_mean,
        "prior_rating_count": prior_count,
        "prior_count_definition": (
            f"quantile {config.prior_count_quantile} of counts among rated movies"
        ),
        "distribution": distribution,
        "ratings_sha256": file_sha256(ratings_path),
        "movies_sha256": file_sha256(movies_path),
        "statistics_sha256": file_sha256(statistics_path),
    }
    manifest_path = artifact_dir / MANIFEST_FILENAME
    temporary_manifest = manifest_path.with_suffix(".json.part")
    temporary_manifest.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    temporary_manifest.replace(manifest_path)
    LOGGER.info("Wrote rating statistics for %d catalog movies", len(statistics))
    return manifest


@dataclass(frozen=True)
class RankingBreakdown:
    """Auditable values and weighted contributions for a ranked candidate."""

    semantic_similarity: float
    semantic_score: float
    rating_count: int
    raw_mean_rating: float | None
    global_mean_rating: float
    prior_rating_count: float
    bayesian_quality: float
    quality_score: float
    confidence_score: float
    semantic_contribution: float
    quality_contribution: float
    confidence_contribution: float
    final_score: float
    base_score: float = 0.0
    popularity_score: float = 0.0
    popularity_reference_count: float = 0.0
    discovery_preference: float = 0.0
    discovery_target: float = 0.0
    semantic_safeguard: float = 1.0
    quality_safeguard: float = 1.0
    confidence_safeguard: float = 1.0
    discovery_safeguard: float = 1.0
    discovery_adjustment: float = 0.0


@dataclass(frozen=True)
class RankedCandidate:
    movie_id: int
    title: str
    release_year: int | None
    genres: str
    ranking: RankingBreakdown


class QualityRanker:
    """Stateless quality ranker over an unchanged semantic candidate pool."""

    def __init__(
        self,
        statistics: pd.DataFrame,
        global_mean_rating: float,
        prior_rating_count: float,
        config: QualityRankingConfig,
    ) -> None:
        _validate_statistics(statistics, global_mean_rating, prior_rating_count, config)
        self._statistics = statistics.set_index("movieId", verify_integrity=True)
        self._global_mean = global_mean_rating
        self._prior_count = prior_rating_count
        self._config = config
        positive_counts = statistics.loc[statistics["rating_count"] > 0, "rating_count"]
        if positive_counts.empty:
            raise ValueError("Popularity normalization requires at least one rated movie")
        self._popularity_reference_count = float(
            np.quantile(
                positive_counts,
                config.popularity_reference_quantile,
                method="linear",
            )
        )

    @classmethod
    def load(cls, artifact_dir: Path) -> QualityRanker:
        statistics_path = artifact_dir / STATISTICS_FILENAME
        manifest_path = artifact_dir / MANIFEST_FILENAME
        missing = [path.name for path in (statistics_path, manifest_path) if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"Build rating statistics first; missing: {missing}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("artifact_version") != QUALITY_ARTIFACT_VERSION:
            raise ValueError("Unsupported rating-statistics artifact version")
        if file_sha256(statistics_path) != manifest.get("statistics_sha256"):
            raise ValueError("Rating-statistics artifact failed SHA-256 verification")
        try:
            config = QualityRankingConfig(**manifest["configuration"])
            global_mean = float(manifest["global_mean_rating"])
            prior_count = float(manifest["prior_rating_count"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("Rating-statistics manifest is invalid") from error
        statistics = pd.read_parquet(statistics_path)
        if len(statistics) != manifest.get("distribution", {}).get("catalog_movies"):
            raise ValueError("Rating-statistics row count does not match manifest")
        return cls(statistics, global_mean, prior_count, config)

    @property
    def config(self) -> QualityRankingConfig:
        return self._config

    def rank(
        self,
        candidates: list[RetrievalCandidate],
        top_k: int | None = None,
        discovery_preference: float = 0.0,
    ) -> list[RankedCandidate]:
        """Rank one fixed semantic pool with optional discovery control.

        ``discovery_preference`` is -1 for mainstream, 0 for the exact Phase 5
        score/order, and +1 for hidden gems. Intermediate values interpolate.
        """
        if top_k is not None and top_k <= 0:
            raise ValueError("top_k must be positive")
        if not np.isfinite(discovery_preference) or not -1.0 <= discovery_preference <= 1.0:
            raise ValueError("discovery_preference must be finite and between -1 and 1")
        if len({candidate.movie_id for candidate in candidates}) != len(candidates):
            raise ValueError("Ranking candidates must have unique movie IDs")
        ranked: list[RankedCandidate] = []
        for candidate in candidates:
            if candidate.movie_id not in self._statistics.index:
                raise ValueError(f"Movie ID {candidate.movie_id} is absent from rating statistics")
            values = self._statistics.loc[candidate.movie_id]
            semantic_score = normalize_semantic_similarity(candidate.similarity)
            bayesian_quality = float(values["bayesian_quality"])
            quality_score = normalize_rating(
                bayesian_quality,
                self._config.minimum_rating,
                self._config.maximum_rating,
            )
            confidence = float(values["confidence"])
            semantic_contribution = self._config.semantic_weight * semantic_score
            quality_contribution = self._config.quality_weight * quality_score
            confidence_contribution = self._config.confidence_weight * confidence
            base_score = semantic_contribution + quality_contribution + confidence_contribution
            popularity = normalize_popularity(
                int(values["rating_count"]), self._popularity_reference_count
            )
            semantic_safeguard = float(semantic_score >= self._config.hidden_gem_min_semantic_score)
            quality_safeguard = float(quality_score >= self._config.hidden_gem_min_quality_score)
            confidence_safeguard = float(confidence >= self._config.hidden_gem_min_confidence)
            if discovery_preference > 0.0:
                discovery_target = 1.0 - popularity
                safeguard = semantic_safeguard * quality_safeguard * confidence_safeguard
                raw_discovery_adjustment = (
                    self._config.discovery_strength
                    * discovery_preference
                    * safeguard
                    * (0.5 - popularity)
                )
            else:
                discovery_target = popularity
                safeguard = 1.0
                raw_discovery_adjustment = (
                    self._config.discovery_strength * -discovery_preference * (popularity - 0.5)
                )
            final_score = float(np.clip(base_score + raw_discovery_adjustment, 0.0, 1.0))
            discovery_adjustment = final_score - base_score
            raw_mean = values["raw_mean_rating"]
            breakdown = RankingBreakdown(
                semantic_similarity=candidate.similarity,
                semantic_score=semantic_score,
                rating_count=int(values["rating_count"]),
                raw_mean_rating=None if pd.isna(raw_mean) else float(raw_mean),
                global_mean_rating=self._global_mean,
                prior_rating_count=self._prior_count,
                bayesian_quality=bayesian_quality,
                quality_score=quality_score,
                confidence_score=confidence,
                semantic_contribution=semantic_contribution,
                quality_contribution=quality_contribution,
                confidence_contribution=confidence_contribution,
                final_score=final_score,
                base_score=base_score,
                popularity_score=popularity,
                popularity_reference_count=self._popularity_reference_count,
                discovery_preference=discovery_preference,
                discovery_target=discovery_target,
                semantic_safeguard=semantic_safeguard,
                quality_safeguard=quality_safeguard,
                confidence_safeguard=confidence_safeguard,
                discovery_safeguard=safeguard,
                discovery_adjustment=discovery_adjustment,
            )
            ranked.append(
                RankedCandidate(
                    movie_id=candidate.movie_id,
                    title=candidate.title,
                    release_year=candidate.release_year,
                    genres=candidate.genres,
                    ranking=breakdown,
                )
            )
        ranked.sort(
            key=lambda item: (
                -item.ranking.final_score,
                -item.ranking.semantic_similarity,
                item.movie_id,
            )
        )
        return ranked[:top_k]
