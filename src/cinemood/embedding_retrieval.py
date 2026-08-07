"""Offline sentence-embedding generation and dense candidate retrieval.

Input: Phase 2 semantic profiles and natural-language queries.
Output: normalized dense document vectors and dot-product candidates.
Model: pinned multi-qa-MiniLM-L6-cos-v1 through Sentence Transformers.
Assumptions: English semantic-search training transfers to movie intent/profile matching.
Limitations: no quality ranking; model and profile coverage biases remain.
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import asdict
from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd
import sentence_transformers
import torch
from sentence_transformers import SentenceTransformer

from cinemood.config import EmbeddingConfig
from cinemood.retrieval import RetrievalCandidate, file_sha256

LOGGER = logging.getLogger(__name__)
EMBEDDING_ARTIFACT_VERSION = 1
EMBEDDING_FILENAME = "movie_embeddings.npy"
MOVIE_MAPPING_FILENAME = "embedding_movies.parquet"
MANIFEST_FILENAME = "embedding_manifest.json"


class SentenceEncoder(Protocol):
    def get_sentence_embedding_dimension(self) -> int | None: ...

    def encode_document(self, sentences: list[str], **kwargs: object) -> np.ndarray: ...

    def encode_query(self, sentences: str | list[str], **kwargs: object) -> np.ndarray: ...

    def save_pretrained(self, path: str, **kwargs: object) -> None: ...


def _embedding_dimension(encoder: SentenceEncoder) -> int | None:
    current_api = getattr(encoder, "get_embedding_dimension", None)
    if callable(current_api):
        return current_api()
    return encoder.get_sentence_embedding_dimension()


def _load_encoder(config: EmbeddingConfig, model_source: Path | None = None) -> SentenceTransformer:
    if model_source is not None:
        return SentenceTransformer(str(model_source), device=config.device)
    return SentenceTransformer(
        config.model_name,
        revision=config.model_revision,
        device=config.device,
    )


def _directory_hashes(path: Path) -> dict[str, str]:
    return {
        str(file.relative_to(path)): file_sha256(file)
        for file in sorted(path.rglob("*"))
        if file.is_file()
    }


def _movie_id_hash(movie_ids: pd.Series) -> str:
    values = movie_ids.to_numpy(dtype="<i8", copy=True)
    return hashlib.sha256(values.tobytes()).hexdigest()


def _validate_embeddings(embeddings: np.ndarray, movie_count: int, dimension: int) -> None:
    if embeddings.shape != (movie_count, dimension):
        raise ValueError(
            f"Embedding shape {embeddings.shape} does not match ({movie_count}, {dimension})"
        )
    if embeddings.dtype != np.float32:
        raise ValueError(f"Embeddings must use float32, found {embeddings.dtype}")
    if not np.isfinite(embeddings).all():
        raise ValueError("Embeddings contain non-finite values")
    norms = np.linalg.norm(embeddings, axis=1)
    if not np.allclose(norms, 1.0, atol=1e-4):
        raise ValueError("Document embeddings must be L2-normalized")


def build_embedding_artifacts(
    profiles_path: Path,
    artifact_dir: Path,
    config: EmbeddingConfig,
    encoder: SentenceEncoder | None = None,
    model_source: Path | None = None,
) -> dict[str, object]:
    """Encode documents offline and atomically persist integrity-addressed artifacts."""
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

    torch.manual_seed(config.random_seed)
    torch.use_deterministic_algorithms(True)
    model = encoder or _load_encoder(config, model_source)
    dimension = _embedding_dimension(model)
    if dimension is None or dimension <= 0:
        raise ValueError("Sentence encoder did not report a valid embedding dimension")
    embeddings = model.encode_document(
        profiles["semantic_profile"].tolist(),
        batch_size=config.batch_size,
        convert_to_numpy=True,
        normalize_embeddings=config.normalize_embeddings,
        show_progress_bar=True,
    )
    embeddings = np.asarray(embeddings, dtype=np.float32)
    _validate_embeddings(embeddings, len(profiles), dimension)
    mapping = profiles.drop(columns="semantic_profile").reset_index(drop=True)

    artifact_dir.mkdir(parents=True, exist_ok=True)
    embeddings_path = artifact_dir / EMBEDDING_FILENAME
    embeddings_temporary = embeddings_path.with_suffix(".npy.part")
    with embeddings_temporary.open("wb") as handle:
        np.save(handle, embeddings, allow_pickle=False)
    embeddings_temporary.replace(embeddings_path)
    mapping_path = artifact_dir / MOVIE_MAPPING_FILENAME
    mapping_temporary = mapping_path.with_suffix(".parquet.part")
    mapping.to_parquet(mapping_temporary, index=False, compression="zstd")
    mapping_temporary.replace(mapping_path)
    encoder_path = artifact_dir / "encoder"
    model.save_pretrained(
        str(encoder_path),
        create_model_card=False,
        safe_serialization=True,
    )
    encoder_hashes = _directory_hashes(encoder_path)
    if not encoder_hashes:
        raise ValueError("Persisted sentence encoder contains no files")
    if encoder is not None:
        model_load_source = "injected_encoder"
    elif model_source is not None:
        model_load_source = "local_directory"
    else:
        model_load_source = "pinned_hub_revision"

    manifest: dict[str, object] = {
        "artifact_version": EMBEDDING_ARTIFACT_VERSION,
        "configuration": asdict(config),
        "dimension": dimension,
        "dtype": "float32",
        "document_encoding_api": "encode_document",
        "query_encoding_api": "encode_query",
        "similarity": "dot_product_of_l2_normalized_vectors",
        "movies": len(mapping),
        "profile_sha256": file_sha256(profiles_path),
        "embeddings_sha256": file_sha256(embeddings_path),
        "mapping_sha256": file_sha256(mapping_path),
        "movie_ids_sha256": _movie_id_hash(mapping["movieId"]),
        "encoder_files_sha256": encoder_hashes,
        "model_load_source": model_load_source,
        "source_model_files_sha256": _directory_hashes(model_source)
        if model_source is not None
        else None,
        "sentence_transformers_version": sentence_transformers.__version__,
        "torch_version": torch.__version__,
    }
    manifest_path = artifact_dir / MANIFEST_FILENAME
    manifest_temporary = manifest_path.with_suffix(".json.part")
    manifest_temporary.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    manifest_temporary.replace(manifest_path)
    LOGGER.info("Wrote normalized embedding matrix with shape %s", embeddings.shape)
    return manifest


class EmbeddingRetriever:
    """Dense dot-product retriever sharing the TF-IDF candidate contract."""

    def __init__(
        self,
        encoder: SentenceEncoder,
        embeddings: np.ndarray,
        movies: pd.DataFrame,
        config: EmbeddingConfig,
    ) -> None:
        dimension = _embedding_dimension(encoder)
        if dimension is None:
            raise ValueError("Sentence encoder did not report an embedding dimension")
        _validate_embeddings(embeddings, len(movies), dimension)
        self._encoder = encoder
        self._embeddings = embeddings
        self._movies = movies.reset_index(drop=True)
        self._config = config

    @classmethod
    def load(cls, artifact_dir: Path, encoder: SentenceEncoder | None = None) -> EmbeddingRetriever:
        required = (EMBEDDING_FILENAME, MOVIE_MAPPING_FILENAME, MANIFEST_FILENAME)
        missing = [name for name in required if not (artifact_dir / name).is_file()]
        if missing:
            raise FileNotFoundError(f"Build embedding artifacts first; missing: {missing}")
        manifest = json.loads((artifact_dir / MANIFEST_FILENAME).read_text(encoding="utf-8"))
        if manifest["artifact_version"] != EMBEDDING_ARTIFACT_VERSION:
            raise ValueError("Unsupported embedding artifact version")
        embeddings_path = artifact_dir / EMBEDDING_FILENAME
        mapping_path = artifact_dir / MOVIE_MAPPING_FILENAME
        if file_sha256(embeddings_path) != manifest["embeddings_sha256"]:
            raise ValueError("Embedding matrix failed SHA-256 integrity verification")
        if file_sha256(mapping_path) != manifest["mapping_sha256"]:
            raise ValueError("Movie mapping failed SHA-256 integrity verification")
        embeddings = np.load(embeddings_path, mmap_mode="r", allow_pickle=False)
        movies = pd.read_parquet(mapping_path)
        movie_ids = movies["movieId"]
        if movies.empty or movie_ids.duplicated().any() or (movie_ids <= 0).any():
            raise ValueError("Movie mapping must contain unique positive IDs")
        if not movie_ids.is_monotonic_increasing:
            raise ValueError("Movie mapping IDs must be in deterministic ascending order")
        if _movie_id_hash(movie_ids) != manifest["movie_ids_sha256"]:
            raise ValueError("Movie ID mapping does not align with the embedding manifest")
        if len(movies) != manifest["movies"] or embeddings.shape != (
            manifest["movies"],
            manifest["dimension"],
        ):
            raise ValueError("Embedding dimensions or movie mapping do not match the manifest")
        config = EmbeddingConfig(**manifest["configuration"])
        encoder_path = artifact_dir / "encoder"
        if _directory_hashes(encoder_path) != manifest["encoder_files_sha256"]:
            raise ValueError("Sentence encoder failed SHA-256 integrity verification")
        model = encoder or _load_encoder(config, encoder_path)
        return cls(model, embeddings, movies, config)

    def retrieve(self, query: str, top_k: int = 10) -> list[RetrievalCandidate]:
        if not query.strip():
            raise ValueError("Query must contain non-whitespace text")
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        query_embedding = self._encoder.encode_query(
            query,
            convert_to_numpy=True,
            normalize_embeddings=self._config.normalize_embeddings,
            show_progress_bar=False,
        )
        query_vector = np.asarray(query_embedding, dtype=np.float32).reshape(-1)
        if (
            query_vector.shape != (self._embeddings.shape[1],)
            or not np.isfinite(query_vector).all()
        ):
            raise ValueError("Query embedding has an invalid shape or non-finite values")
        if not np.isclose(np.linalg.norm(query_vector), 1.0, atol=1e-4):
            raise ValueError("Query embedding must be L2-normalized")
        similarities = self._embeddings @ query_vector
        movie_ids = self._movies["movieId"].to_numpy()
        limit = min(top_k, len(movie_ids))
        if limit < len(movie_ids):
            provisional = np.argpartition(-similarities, limit - 1)[:limit]
            boundary_score = similarities[provisional].min()
            pool = np.flatnonzero(similarities >= boundary_score)
        else:
            pool = np.arange(len(movie_ids))
        local_order = np.lexsort((movie_ids[pool], -similarities[pool]))
        ordered = pool[local_order[:limit]]
        candidates: list[RetrievalCandidate] = []
        for index in ordered:
            movie = self._movies.iloc[int(index)]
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

    def semantic_similarities(self, movie_ids: list[int], phrases: tuple[str, ...]) -> np.ndarray:
        """Compare known movies with explicit phrases using the retrieval representation.

        Rows follow ``movie_ids`` and columns follow ``phrases``. This method does
        not retrieve candidates and therefore cannot change the positive query pool.
        """
        if len(set(movie_ids)) != len(movie_ids):
            raise ValueError("Semantic comparison movie IDs must be unique")
        if any(not phrase.strip() for phrase in phrases):
            raise ValueError("Semantic comparison phrases must contain non-whitespace text")
        if not movie_ids or not phrases:
            return np.empty((len(movie_ids), len(phrases)), dtype=np.float32)
        row_by_id = {
            int(movie_id): row for row, movie_id in enumerate(self._movies["movieId"].tolist())
        }
        missing = [movie_id for movie_id in movie_ids if movie_id not in row_by_id]
        if missing:
            raise ValueError(f"Movie IDs are absent from semantic embeddings: {missing}")
        encoded = self._encoder.encode_query(
            list(phrases),
            convert_to_numpy=True,
            normalize_embeddings=self._config.normalize_embeddings,
            show_progress_bar=False,
        )
        phrase_vectors = np.asarray(encoded, dtype=np.float32)
        if phrase_vectors.shape != (len(phrases), self._embeddings.shape[1]):
            raise ValueError("Negative phrase embeddings have an invalid shape")
        if not np.isfinite(phrase_vectors).all() or not np.allclose(
            np.linalg.norm(phrase_vectors, axis=1), 1.0, atol=1e-4
        ):
            raise ValueError("Negative phrase embeddings must be finite and L2-normalized")
        rows = np.asarray([row_by_id[movie_id] for movie_id in movie_ids], dtype=np.int64)
        similarities = self._embeddings[rows] @ phrase_vectors.T
        if not np.isfinite(similarities).all():
            raise ValueError("Negative semantic similarities must be finite")
        return np.clip(similarities, -1.0, 1.0).astype(np.float32, copy=False)
