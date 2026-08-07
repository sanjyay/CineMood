"""TF-IDF candidate retrieval baseline.

Input: Phase 2 semantic-profile text or a natural-language query.
Output: cosine-similarity candidate scores, without quality ranking or ratings.
Algorithm: L2-normalized word unigram/bigram TF-IDF and cosine similarity.
Assumptions: lexical overlap approximates semantic relevance for this baseline.
Limitations: no synonym understanding beyond words present in generated profiles.
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

import joblib
import numpy as np
import pandas as pd
import sklearn
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from cinemood.config import TfidfConfig

LOGGER = logging.getLogger(__name__)
ARTIFACT_VERSION = 1
REQUIRED_ARTIFACTS = (
    "tfidf_vectorizer.joblib",
    "tfidf_matrix.joblib",
    "tfidf_movies.parquet",
    "tfidf_manifest.json",
)


@dataclass(frozen=True)
class RetrievalCandidate:
    """A retrieval-stage result; similarity is not a quality score."""

    movie_id: int
    title: str
    release_year: int | None
    genres: str
    similarity: float


class CandidateRetriever(Protocol):
    """Common candidate-retrieval contract shared by lexical and dense baselines."""

    def retrieve(self, query: str, top_k: int = 10) -> list[RetrievalCandidate]: ...


def file_sha256(path: Path, block_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(block_size), b""):
            digest.update(block)
    return digest.hexdigest()


def build_tfidf_artifacts(
    profiles_path: Path, artifact_dir: Path, config: TfidfConfig
) -> dict[str, object]:
    """Fit and atomically persist row-aligned TF-IDF retrieval artifacts."""
    if not profiles_path.is_file():
        raise FileNotFoundError(f"Generate semantic profiles first: {profiles_path}")
    profiles = pd.read_parquet(
        profiles_path,
        columns=["movieId", "title", "release_year", "genres", "semantic_profile"],
    ).sort_values("movieId", kind="stable")
    if profiles.empty or profiles["movieId"].duplicated().any():
        raise ValueError("Semantic profiles must contain unique movie IDs and at least one row")
    if (
        profiles["semantic_profile"].isna().any()
        or profiles["semantic_profile"].str.strip().eq("").any()
    ):
        raise ValueError("Every movie must have a non-empty semantic profile")

    vectorizer = TfidfVectorizer(
        lowercase=True,
        min_df=config.min_document_frequency,
        max_df=config.max_document_frequency,
        ngram_range=(config.ngram_min, config.ngram_max),
        sublinear_tf=config.sublinear_term_frequency,
        strip_accents=config.strip_accents,
        dtype=np.float32,
        norm="l2",
    )
    matrix = vectorizer.fit_transform(profiles["semantic_profile"]).tocsr()
    # scikit-learn caches the process-specific object identity of stop_words.
    # It is recomputed on first transform and would otherwise make equivalent
    # serialized vectorizers differ byte-for-byte across builds.
    vectorizer.__dict__.pop("_stop_words_id", None)
    metadata = profiles.drop(columns="semantic_profile").reset_index(drop=True)
    manifest: dict[str, object] = {
        "artifact_version": ARTIFACT_VERSION,
        "configuration": asdict(config),
        "features": int(matrix.shape[1]),
        "movies": int(matrix.shape[0]),
        "profile_sha256": file_sha256(profiles_path),
        "scikit_learn_version": sklearn.__version__,
    }

    artifact_dir.mkdir(parents=True, exist_ok=True)
    outputs: tuple[tuple[str, object], ...] = (
        ("tfidf_vectorizer.joblib", vectorizer),
        ("tfidf_matrix.joblib", matrix),
    )
    for filename, value in outputs:
        target = artifact_dir / filename
        temporary = target.with_suffix(target.suffix + ".part")
        joblib.dump(value, temporary, compress=3)
        temporary.replace(target)
    metadata_path = artifact_dir / "tfidf_movies.parquet"
    metadata_temporary = metadata_path.with_suffix(".parquet.part")
    metadata.to_parquet(metadata_temporary, index=False, compression="zstd")
    metadata_temporary.replace(metadata_path)
    manifest_path = artifact_dir / "tfidf_manifest.json"
    manifest_temporary = manifest_path.with_suffix(".json.part")
    manifest_temporary.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    manifest_temporary.replace(manifest_path)
    LOGGER.info("Wrote TF-IDF matrix with shape %s to %s", matrix.shape, artifact_dir)
    return manifest


class TfidfRetriever:
    """Reusable, immutable candidate retriever for CLI and future presentation layers."""

    def __init__(
        self,
        vectorizer: TfidfVectorizer,
        matrix: csr_matrix,
        movies: pd.DataFrame,
    ) -> None:
        if matrix.shape[0] != len(movies):
            raise ValueError("TF-IDF matrix and movie metadata row counts do not match")
        self._vectorizer = vectorizer
        self._matrix = matrix
        self._movies = movies.reset_index(drop=True)

    @classmethod
    def load(cls, artifact_dir: Path) -> TfidfRetriever:
        missing = [name for name in REQUIRED_ARTIFACTS if not (artifact_dir / name).is_file()]
        if missing:
            raise FileNotFoundError(f"Build TF-IDF artifacts first; missing: {missing}")
        vectorizer = joblib.load(artifact_dir / "tfidf_vectorizer.joblib")
        matrix = joblib.load(artifact_dir / "tfidf_matrix.joblib")
        movies = pd.read_parquet(artifact_dir / "tfidf_movies.parquet")
        manifest = json.loads((artifact_dir / "tfidf_manifest.json").read_text(encoding="utf-8"))
        if manifest["artifact_version"] != ARTIFACT_VERSION:
            raise ValueError("Unsupported TF-IDF artifact version")
        if manifest["scikit_learn_version"] != sklearn.__version__:
            raise ValueError(
                "TF-IDF artifacts must be loaded with their fitted scikit-learn version"
            )
        if tuple(matrix.shape) != (manifest["movies"], manifest["features"]):
            raise ValueError("TF-IDF matrix shape does not match its manifest")
        if len(vectorizer.vocabulary_) != manifest["features"]:
            raise ValueError("TF-IDF vectorizer vocabulary does not match its manifest")
        return cls(vectorizer, matrix, movies)

    def retrieve(self, query: str, top_k: int = 10) -> list[RetrievalCandidate]:
        """Return lexical candidates only, deterministically breaking score ties by movie ID."""
        if not query.strip():
            raise ValueError("Query must contain non-whitespace text")
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        query_vector = self._vectorizer.transform([query])
        if query_vector.nnz == 0:
            return []
        similarities = cosine_similarity(query_vector, self._matrix).ravel()
        movie_ids = self._movies["movieId"].to_numpy()
        ordered = np.lexsort((movie_ids, -similarities))
        selected = [int(index) for index in ordered if similarities[index] > 0][:top_k]
        candidates: list[RetrievalCandidate] = []
        for index in selected:
            movie = self._movies.iloc[index]
            year = None if pd.isna(movie["release_year"]) else int(movie["release_year"])
            candidates.append(
                RetrievalCandidate(
                    movie_id=int(movie["movieId"]),
                    title=str(movie["title"]),
                    release_year=year,
                    genres=str(movie["genres"]),
                    similarity=float(similarities[index]),
                )
            )
        return candidates
