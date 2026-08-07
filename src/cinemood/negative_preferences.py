"""Explicit negative semantic preferences over an unchanged ranked pool.

Input: Phase 7 ranked candidates and zero or more user-supplied exclusion phrases.
Output: the identical upstream records when no exclusions exist, otherwise immutable
preference-aware records with a transparent bounded penalty.
Algorithm: thresholded normalized cosine similarity with max aggregation.
Assumptions: the existing sentence-embedding space usefully represents exclusions.
Limitations: phrases are explicit; this stage does not parse negation or hard-filter.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, TypeAlias

import numpy as np

from cinemood.config import NegativePreferenceConfig
from cinemood.quality_ranking import RankedCandidate


class SemanticPreferenceIndex(Protocol):
    def semantic_similarities(
        self, movie_ids: list[int], phrases: tuple[str, ...]
    ) -> np.ndarray: ...


@dataclass(frozen=True)
class NegativeMatchBreakdown:
    """Similarity and activation for one explicit negative phrase."""

    phrase: str
    semantic_similarity: float
    normalized_similarity: float
    activation: float


@dataclass(frozen=True)
class PreferenceRankingBreakdown:
    """Auditable Phase 8 relevance score, separate from its Phase 7 input."""

    upstream_score: float
    upstream_rank: int
    negative_matches: tuple[NegativeMatchBreakdown, ...]
    controlling_negative_phrase: str
    controlling_similarity: float
    normalized_activation: float
    activation_threshold: float
    penalty_weight: float
    configured_penalty: float
    final_score: float
    tie_semantic_similarity: float
    tie_movie_id: int


@dataclass(frozen=True)
class PreferenceAwareCandidate:
    """Immutable movie record retaining its full upstream ranking explanation."""

    movie_id: int
    title: str
    release_year: int | None
    genres: str
    ranking: PreferenceRankingBreakdown
    upstream: RankedCandidate


PreferenceResult: TypeAlias = RankedCandidate | PreferenceAwareCandidate


def normalize_negative_phrases(phrases: list[str] | tuple[str, ...]) -> tuple[str, ...]:
    """Trim explicit phrases and reject ambiguous empty or duplicate entries."""
    normalized = tuple(phrase.strip() for phrase in phrases)
    if any(not phrase for phrase in normalized):
        raise ValueError("Negative preference phrases must contain non-whitespace text")
    folded = tuple(phrase.casefold() for phrase in normalized)
    if len(set(folded)) != len(folded):
        raise ValueError("Negative preference phrases must be unique (case-insensitive)")
    return normalized


def negative_activation(normalized_similarity: float, threshold: float) -> float:
    """Map similarity above a threshold linearly into [0, 1]."""
    if not np.isfinite(normalized_similarity) or not 0.0 <= normalized_similarity <= 1.0:
        raise ValueError("normalized_similarity must be finite and between 0 and 1")
    if not np.isfinite(threshold) or not 0.0 <= threshold < 1.0:
        raise ValueError("threshold must be finite and in [0, 1)")
    return float(max(0.0, (normalized_similarity - threshold) / (1.0 - threshold)))


class NegativePreferenceRanker:
    """Penalty-only preference stage over a fixed upstream candidate list."""

    def __init__(
        self, semantic_index: SemanticPreferenceIndex, config: NegativePreferenceConfig
    ) -> None:
        self._semantic_index = semantic_index
        self._config = config

    @property
    def config(self) -> NegativePreferenceConfig:
        return self._config

    def apply(
        self,
        candidates: list[RankedCandidate],
        negative_phrases: list[str] | tuple[str, ...] = (),
        top_k: int | None = None,
    ) -> list[PreferenceResult]:
        """Penalize phrase matches without adding candidates or mutating input.

        For normalized cosine ``s=(cos+1)/2`` and threshold ``t``, phrase
        activation is ``max(0, (s-t)/(1-t))``. Candidate activation is the
        maximum across phrases. Penalty is ``w*activation`` and the final score
        is ``max(0, upstream_score-penalty)``.
        """
        if top_k is not None and top_k <= 0:
            raise ValueError("top_k must be positive")
        if len({candidate.movie_id for candidate in candidates}) != len(candidates):
            raise ValueError("Preference candidates must have unique movie IDs")
        for candidate in candidates:
            score = candidate.ranking.final_score
            if not np.isfinite(score) or not 0.0 <= score <= 1.0:
                raise ValueError("Upstream scores must be finite and within [0, 1]")
        phrases = normalize_negative_phrases(negative_phrases)
        limit = min(len(candidates), top_k if top_k is not None else len(candidates))
        if not phrases:
            return list(candidates[:limit])
        similarities = np.asarray(
            self._semantic_index.semantic_similarities(
                [candidate.movie_id for candidate in candidates], phrases
            ),
            dtype=float,
        )
        if similarities.shape != (len(candidates), len(phrases)):
            raise ValueError("Negative similarity matrix does not align with candidates/phrases")
        if (
            not np.isfinite(similarities).all()
            or np.any(similarities < -1.00001)
            or np.any(similarities > 1.00001)
        ):
            raise ValueError("Negative similarities must be finite and within [-1, 1]")

        results: list[PreferenceAwareCandidate] = []
        for upstream_rank, (candidate, row) in enumerate(
            zip(candidates, similarities, strict=True), start=1
        ):
            matches = tuple(
                NegativeMatchBreakdown(
                    phrase=phrase,
                    semantic_similarity=float(np.clip(similarity, -1.0, 1.0)),
                    normalized_similarity=float((np.clip(similarity, -1.0, 1.0) + 1.0) / 2.0),
                    activation=negative_activation(
                        float((np.clip(similarity, -1.0, 1.0) + 1.0) / 2.0),
                        self._config.activation_threshold,
                    ),
                )
                for phrase, similarity in zip(phrases, row, strict=True)
            )
            controlling_index = max(
                range(len(matches)), key=lambda index: (matches[index].activation, -index)
            )
            controlling = matches[controlling_index]
            penalty = self._config.penalty_weight * controlling.activation
            final_score = max(0.0, candidate.ranking.final_score - penalty)
            results.append(
                PreferenceAwareCandidate(
                    movie_id=candidate.movie_id,
                    title=candidate.title,
                    release_year=candidate.release_year,
                    genres=candidate.genres,
                    ranking=PreferenceRankingBreakdown(
                        upstream_score=candidate.ranking.final_score,
                        upstream_rank=upstream_rank,
                        negative_matches=matches,
                        controlling_negative_phrase=controlling.phrase,
                        controlling_similarity=controlling.semantic_similarity,
                        normalized_activation=controlling.activation,
                        activation_threshold=self._config.activation_threshold,
                        penalty_weight=self._config.penalty_weight,
                        configured_penalty=penalty,
                        final_score=final_score,
                        tie_semantic_similarity=candidate.ranking.semantic_similarity,
                        tie_movie_id=candidate.movie_id,
                    ),
                    upstream=candidate,
                )
            )
        results.sort(
            key=lambda item: (
                -item.ranking.final_score,
                -item.ranking.upstream_score,
                item.ranking.upstream_rank,
                item.movie_id,
            )
        )
        return results[:limit]
