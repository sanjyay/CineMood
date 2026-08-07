# Architecture

## System purpose

CineMood turns a free-text viewing intent into deterministic MovieLens recommendations. It uses a
sentence encoder for candidate retrieval and explicit, independently testable stages for metadata
constraints, aggregate rating evidence, discovery preference, negative preferences, and result-set
diversity. It is not an LLM recommendation wrapper.

## Component boundaries

```mermaid
flowchart TD
    UI[Streamlit UI<br/>streamlit_app.py]
    APP[Application orchestration<br/>application.py]
    RET[Semantic retrieval<br/>embedding_retrieval.py]
    FILTER[Metadata filters<br/>application.py]
    QUALITY[Bayesian quality ranking<br/>quality_ranking.py]
    DISCOVERY[Discovery adjustment<br/>quality_ranking.py]
    NEG[Negative preferences<br/>negative_preferences.py]
    MMR[MMR diversity<br/>diversity_reranking.py]
    RESULTS[Recommendations]

    UI --> APP
    APP --> RET
    RET --> FILTER
    FILTER --> QUALITY
    QUALITY --> DISCOVERY
    DISCOVERY --> NEG
    NEG --> MMR
    MMR --> RESULTS
```

The boundaries are deliberate:

- `streamlit_app.py` owns widgets, cards, feedback state, and presentation only.
- `src/cinemood/application.py` owns resource initialization, request validation, pipeline order,
  visible filters, and flattening score explanations for presentation.
- `src/cinemood/embedding_retrieval.py` owns query encoding and semantic candidate generation.
- `src/cinemood/quality_ranking.py` owns rating-statistics generation, Bayesian ranking, and the
  optional discovery adjustment over the unchanged candidate pool.
- `src/cinemood/negative_preferences.py` owns explicit avoid-phrase penalties.
- `src/cinemood/diversity_reranking.py` owns MMR and intra-list diversity.
- Data preparation and evaluation live in library modules under `src/cinemood` and are invoked by
  `cinemood-data`; Streamlit never starts those jobs.

## Runtime startup

Community Cloud and local runs use the repository-root entry point:

```bash
uv run streamlit run streamlit_app.py
```

`streamlit_app.py` derives `PROJECT_ROOT` from its own resolved path, not the shell's current
directory. Its `resources()` function is decorated with `st.cache_resource`, so one server process
loads one long-lived `ApplicationResources` object. The object contains the embedding retriever,
quality ranker, negative-preference ranker, MMR reranker, and catalog filter options.

Evaluation JSON parsing uses a short `st.cache_data` TTL and a fixed allowlist. Reports are optional
and never execute code.

## Data and artifact loading

`load_application_resources(PROJECT_ROOT)` reads:

1. the embedding matrix, movie mapping, encoder snapshot, and integrity manifest from
   `data/models/sentence_embeddings/`;
2. Bayesian rating statistics and their manifest from `data/models/quality_ranking/`;
3. ranking, discovery, negative-preference, and MMR configuration from
   `config/retrieval.toml`;
4. genre and release-year filter options from the embedding movie mapping.

Both semantic retrieval and MMR open the same `.npy` matrix with NumPy memory mapping. The process
creates two views/mappings, not two eager 95.9 MB array copies. Querying pages matrix data into RSS.
The encoder and pandas indexes remain resident for the process lifetime.

See [data-and-models.md](data-and-models.md) for exact names, sizes, checksums, ownership, and the
public-deployment blocker.

## Query lifecycle

1. `RecommendationRequest` validates nonblank wanted text, candidate/result sizes, discovery range,
   diversity range, avoid phrases, and filter bounds.
2. `EmbeddingRetriever.retrieve` encodes the positive text and returns the configured top semantic
   candidates with deterministic movie-ID tie-breaking.
3. `filter_candidates` applies genre OR matching and inclusive year bounds. Unknown years fail an
   active year bound.
4. `QualityRanker.rank` computes the Phase 5 score, then applies the optional Phase 7 discovery
   adjustment. It cannot add a candidate.
5. `NegativePreferenceRanker.apply` embeds explicit avoid phrases, computes a bounded penalty, and
   reorders the same ranked pool.
6. If enabled, `MMRReranker.rerank` greedily selects the requested result count using upstream
   relevance and inter-movie embedding similarity.
7. `explain_recommendation` exposes existing numeric stage terms to the UI; it does not generate a
   narrative explanation.

## Why orchestration is separate from Streamlit

The application layer accepts typed requests and protocol-compatible components. Unit tests can
therefore verify pipeline order and boundaries with small fakes, while the UI can be changed without
moving recommendation formulas into widget callbacks. The same core code is usable from tests,
experiments, or another presentation layer.

## Failure behavior

Artifact loaders verify file presence, manifest versions, SHA-256 hashes, schemas, row alignment,
embedding shape and dtype, finite values, and L2 normalization. `load_application_resources` wraps
these expected startup failures in `ApplicationStartupError`. Streamlit displays the diagnostic and
stops instead of rebuilding, downloading, or silently using partial data.

In a source-only fresh clone this failure is currently expected because redistribution of the
MovieLens-derived inference artifacts has not been authorized. This is a deployment blocker, not a
runtime fallback.

## Testing boundaries

- Unit tests cover validation, preprocessing, profile generation, retrieval contracts, Bayesian
  statistics, discovery safeguards, negative penalties, MMR selection, and pipeline ordering.
- Artifact-loader tests use temporary fixtures and corruption cases.
- `tests/test_streamlit_app.py` runs Streamlit `AppTest` against real local Phase 4/5 artifacts when
  their manifests are present; it verifies startup, a full query render, explanations, and the
  evaluation page.
- Headless startup verifies that the server reaches its serving state, but does not claim browser
  interaction.
- Evaluation reports are reproducible offline outputs, not runtime training inputs.
