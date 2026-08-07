# Retrieval relevance judgments

`queries.json` contains the fixed Phase 3 query set. `judgments.json` is intentionally unjudged; no relevance values were inferred from TF-IDF results or fabricated during implementation.

Run `uv run cinemood-data benchmark-retrieval` to retrieve the same queries with TF-IDF and sentence embeddings. It creates a combined benchmark plus per-system reports. Candidate rows include `judged_relevance: null` and form the review queue.

For each query, a reviewer should assess a sufficiently broad, pooled candidate set and add entries such as:

```json
{"movie_id": 123, "relevance": 2, "notes": "strong mood and genre match"}
```

Use consistent grades: `0` not relevant, `1` partially relevant, `2` relevant, and `3` highly relevant. Record the reviewer and change `status` to `complete` only when the judged pool is considered complete enough to define the relevant set. Precision@K, Recall@K, and NDCG@K remain `null` for `unjudged` queries. Recall is only interpretable relative to the completed judgment pool. Pool and deduplicate candidates from both systems—and future systems—before judging to reduce model-specific judgment bias.

Phase 5 adds `uv run cinemood-data benchmark-ranking`, which compares the original sentence-embedding order with quality-aware ordering of the exact same semantic candidate pool. Its report also remains unscored while judgments are unjudged. Future review pools must include the union of retrieval-only and quality-ranked candidates; otherwise judgments could systematically favor one ordering.

Phase 6 adds `uv run cinemood-data benchmark-diversity`. It applies predeclared MMR lambdas `1.0, 0.8, 0.6, 0.4, 0.2, 0.0` to each unchanged Phase 5 pool and records Phase 5 score retention, original-rank displacement, top-K set retention, normalized cosine intra-list diversity, latency, full score breakdowns, and relevance metrics only for completed judgments. Lambda `1.0` is the no-diversification baseline.

The current selection rule chooses the greatest-diversity tested lambda that retains at least 99% of the baseline mean Phase 5 score and 70% of its top-K set. These are conservative proxy guards, not substitutes for relevance judgments. When judgments are completed, pool the union of candidates across retrieval, Phase 5 ranking, and every evaluated MMR setting before review. Then reconsider the configured lambda using NDCG/Precision/Recall together with ILD and qualitative list inspection; do not preserve `0.8` merely because it is the current default.

Phase 7 adds `uv run cinemood-data benchmark-discovery`. It holds each 100-movie
semantic pool fixed and compares the predeclared preferences `-1.0, -0.5, 0.0,
0.5, 1.0`, where negative is mainstream and positive is hidden-gem. The report
records count, log-normalized popularity, Bayesian quality, semantic similarity,
base/final ranking score, hidden-gem gate pass rate, neutral rank/set retention,
and full candidate explanations. Relevance metrics remain `null` unless a query is
marked `complete`.

Future pooled review must include the union of candidates from retrieval, neutral
quality ranking, every discovery position, and evaluated MMR settings. Low count is
not itself a relevance or novelty judgment. Reviewers should assess query relevance
consistently, while a separate future protocol may be needed for perceived familiarity
or discovery value. Do not tune the discovery strength or safeguards from count shifts
alone.

Phase 8 adds `uv run cinemood-data benchmark-preferences`. It reads explicit
per-query exclusions from `negative_preferences.json`, retrieves each positive query
exactly once, and compares the no-negative Phase 7 order with the penalty-aware order
over that identical 100-movie pool. The report records per-movie phrase similarities,
activations and penalties, top-K overlap, absolute rank movement, mean pool score
suppression, and relevance metrics only for `complete` judgments.

Pooled review must include the union of the no-negative and preference-aware outputs,
as well as prior retrieval/ranking/MMR/discovery systems. Reviewers should judge the
positive request and separately note whether an explicitly excluded concept is
present; low embedding similarity is not itself a human exclusion judgment. Do not
tune the `0.60` activation threshold or `0.20` maximum penalty from rank movement
alone. The current eight-query suite is unjudged, so the recorded Phase 8 changes are
behavioral measurements rather than recommendation-quality improvements.
