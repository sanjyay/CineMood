from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cinemood.config import EmbeddingConfig
from cinemood.embedding_retrieval import (
    EMBEDDING_FILENAME,
    EmbeddingRetriever,
    build_embedding_artifacts,
)


class FakeEncoder:
    def __init__(self) -> None:
        self.document_calls = 0
        self.query_calls = 0

    def get_sentence_embedding_dimension(self) -> int:
        return 4

    @staticmethod
    def _encode(texts: list[str]) -> np.ndarray:
        vectors: list[list[float]] = []
        for text in texts:
            lowered = text.lower()
            digest = hashlib.sha256(text.encode()).digest()
            vectors.append(
                [
                    float("dark" in lowered or "cerebral" in lowered),
                    float("space" in lowered or "science fiction" in lowered),
                    float("family" in lowered or "adventure" in lowered),
                    1.0 + digest[0] / 2550,
                ]
            )
        matrix = np.asarray(vectors, dtype=np.float32)
        return matrix / np.linalg.norm(matrix, axis=1, keepdims=True)

    def encode_document(self, sentences: list[str], **kwargs: object) -> np.ndarray:
        self.document_calls += 1
        assert kwargs["normalize_embeddings"] is True
        return self._encode(sentences)

    def encode_query(self, sentences: str | list[str], **kwargs: object) -> np.ndarray:
        self.query_calls += 1
        assert kwargs["normalize_embeddings"] is True
        texts = [sentences] if isinstance(sentences, str) else sentences
        result = self._encode(texts)
        return result[0] if isinstance(sentences, str) else result

    def save_pretrained(self, path: str, **kwargs: object) -> None:
        assert kwargs["safe_serialization"] is True
        destination = Path(path)
        destination.mkdir(parents=True, exist_ok=True)
        (destination / "fixture.json").write_text('{"dimension": 4}\n', encoding="utf-8")


@pytest.fixture
def embedding_config() -> EmbeddingConfig:
    return EmbeddingConfig("fixture/model", "abc123", 2, "cpu", True, 42)


@pytest.fixture
def embedding_artifacts(
    tmp_path: Path, embedding_config: EmbeddingConfig
) -> tuple[Path, FakeEncoder]:
    profiles = pd.DataFrame(
        {
            "movieId": [3, 1, 2],
            "title": ["Family (2001)", "Dark Space (1999)", "Plain (2000)"],
            "release_year": pd.array([2001, 1999, 2000], dtype="Int16"),
            "genres": ["Adventure", "Sci-Fi", "Drama"],
            "semantic_profile": [
                "Title: Family. Concepts: light family adventure.",
                "Title: Dark Space. Concepts: dark cerebral science fiction.",
                "Title: Plain. Genres: Drama.",
            ],
        }
    )
    profiles_path = tmp_path / "profiles.parquet"
    profiles.to_parquet(profiles_path, index=False)
    artifacts = tmp_path / "embeddings"
    encoder = FakeEncoder()
    build_embedding_artifacts(profiles_path, artifacts, embedding_config, encoder)
    return artifacts, encoder


def test_offline_build_and_query_use_distinct_encoding_apis(
    embedding_artifacts: tuple[Path, FakeEncoder],
) -> None:
    artifacts, encoder = embedding_artifacts
    assert encoder.document_calls == 1

    retriever = EmbeddingRetriever.load(artifacts, encoder)
    candidates = retriever.retrieve("dark cerebral space story", top_k=2)

    assert encoder.query_calls == 1
    assert candidates[0].movie_id == 1
    assert candidates[0].similarity >= candidates[1].similarity


def test_manifest_records_dimensions_and_integrity(
    embedding_artifacts: tuple[Path, FakeEncoder],
) -> None:
    artifacts, _ = embedding_artifacts
    manifest = json.loads((artifacts / "embedding_manifest.json").read_text(encoding="utf-8"))
    mapping = pd.read_parquet(artifacts / "embedding_movies.parquet")
    embeddings = np.load(artifacts / EMBEDDING_FILENAME, allow_pickle=False)

    assert manifest["movies"] == 3
    assert manifest["dimension"] == 4
    assert manifest["document_encoding_api"] == "encode_document"
    assert manifest["query_encoding_api"] == "encode_query"
    assert "fixture.json" in manifest["encoder_files_sha256"]
    assert manifest["model_load_source"] == "injected_encoder"
    assert len(manifest["movie_ids_sha256"]) == 64
    assert list(mapping["movieId"]) == [1, 2, 3]
    assert embeddings.shape == (3, 4)
    assert np.allclose(np.linalg.norm(embeddings, axis=1), 1.0)


def test_load_rejects_corrupt_embedding_artifact(
    embedding_artifacts: tuple[Path, FakeEncoder],
) -> None:
    artifacts, encoder = embedding_artifacts
    with (artifacts / EMBEDDING_FILENAME).open("ab") as handle:
        handle.write(b"corrupt")

    with pytest.raises(ValueError, match="SHA-256"):
        EmbeddingRetriever.load(artifacts, encoder)


def test_load_rejects_corrupt_encoder_artifact(
    embedding_artifacts: tuple[Path, FakeEncoder],
) -> None:
    artifacts, encoder = embedding_artifacts
    (artifacts / "encoder" / "fixture.json").write_text("changed\n", encoding="utf-8")

    with pytest.raises(ValueError, match="encoder failed SHA-256"):
        EmbeddingRetriever.load(artifacts, encoder)


def test_embedding_retrieval_validates_requests(
    embedding_artifacts: tuple[Path, FakeEncoder],
) -> None:
    artifacts, encoder = embedding_artifacts
    retriever = EmbeddingRetriever.load(artifacts, encoder)

    with pytest.raises(ValueError, match="non-whitespace"):
        retriever.retrieve(" ")
    with pytest.raises(ValueError, match="positive"):
        retriever.retrieve("space", top_k=0)


def test_semantic_similarity_api_reuses_document_and_query_representation(
    embedding_artifacts: tuple[Path, FakeEncoder],
) -> None:
    artifacts, encoder = embedding_artifacts
    retriever = EmbeddingRetriever.load(artifacts, encoder)
    matrix = retriever.semantic_similarities([1, 3], ("dark science fiction", "family"))
    assert matrix.shape == (2, 2)
    assert matrix[0, 0] > matrix[1, 0]
    assert matrix[1, 1] > matrix[0, 1]
    with pytest.raises(ValueError, match="absent"):
        retriever.semantic_similarities([99], ("family",))
    with pytest.raises(ValueError, match="unique"):
        retriever.semantic_similarities([1, 1], ("family",))
