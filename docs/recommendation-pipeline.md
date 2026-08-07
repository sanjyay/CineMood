# Recommendation pipeline

CineMood keeps candidate generation, ranking, and reranking separate. Every formula below is taken
from the current implementation and defaults in `config/retrieval.toml`.

## 1. Semantic candidate retrieval

Input is the user's positive viewing intent. The pinned
`sentence-transformers/multi-qa-MiniLM-L6-cos-v1` encoder maps it to a normalized 384-dimensional
query vector `q`. Offline generation maps every semantic movie profile to a normalized document
vector `e_i`. Similarity is their dot product:

```text
semantic_similarity(i) = q · e_i
```

Because both vectors are L2-normalized, this equals cosine similarity. Retrieval uses partial top-K
selection and then sorts by descending similarity and ascending MovieLens ID for deterministic ties.
The Streamlit default pool is 200; the UI offers 100, 200, 300, or 500. Retrieval uses:

- `movie_embeddings.npy` — normalized float32 vectors;
- `embedding_movies.parquet` — row-aligned ID, title, year, and genre metadata;
- `embedding_manifest.json` — model/configuration and integrity hashes;
- `encoder/` — the persisted query encoder.

No ratings, popularity, negative preference, or diversity signal participates in candidate
generation.

## 2. Explicit metadata filters

`application.filter_candidates` supports:

- zero or more MovieLens genres, matched with OR semantics; and
- optional inclusive minimum and maximum release years.

`(no genres listed)` is not a selectable genre. A movie with unknown release year is excluded when
either year bound is active. Filters remove records from the semantic pool without changing any
similarity score.

## 3. Bayesian quality ranking

A raw mean based on one or two ratings has much more uncertainty than the same mean based on
thousands. CineMood therefore uses an IMDb-style Bayesian weighted rating:

```text
WR = (vR + mC) / (v + m)
```

- `v` is the movie's MovieLens rating count.
- `R` is its raw arithmetic mean when `v > 0`.
- `C = 3.533854451353085` is the global mean over all 25,000,095 ratings.
- `m = 36` is the 75th percentile of rating counts among rated movies.
- `WR` is the confidence-aware quality estimate.

An unrated movie has `WR = C` and confidence zero. Confidence is:

```text
confidence = v / (v + m)
```

Features use fixed, interpretable normalizations:

```text
semantic_score = (semantic_similarity + 1) / 2
quality_score  = (WR - 0.5) / (5.0 - 0.5)
confidence     = v / (v + m)
```

The base ranking score is:

```text
base_score = 0.80 * semantic_score
           + 0.15 * quality_score
           + 0.05 * confidence
```

The weights sum to one and semantic relevance is dominant. Ranking only reorders candidates already
retrieved.

## 4. Mainstream / hidden-gem discovery control

The slider range is `[-1, 1]`:

- `-1` is strongest mainstream promotion;
- `0` exactly preserves the Phase 5 score;
- `+1` is strongest safeguarded hidden-gem promotion.

The popularity feature compresses the long-tailed MovieLens count distribution:

```text
P(v) = min(1, log(1 + v) / log(1 + v_99))
```

`v_99 = 9941.620000000003` is the 99th percentile count among rated movies. Counts above this
reference saturate at one rather than stretching every smaller value.

For preference `x < 0`, the adjustment is:

```text
A = 0.08 * (-x) * (P - 0.5)
```

For hidden-gem preference `x > 0`:

```text
A = 0.08 * x * G * (0.5 - P)
```

`G` is one only if all three safeguards pass:

- normalized semantic score at least `0.65`;
- normalized Bayesian quality at least `0.60`;
- confidence at least `0.10`.

Otherwise `G = 0`, so obscurity alone cannot promote a weak or unsupported candidate. The final
quality/discovery score is `clip(base_score + A, 0, 1)`.

## 5. Explicit negative semantic preferences

Avoid text is entered as one or more explicit phrases. Each phrase is encoded with the same query
encoder and compared against candidate movie vectors. For cosine similarity `c`, normalized
similarity is `s = (c + 1) / 2`. With threshold `t = 0.60`, activation is:

```text
activation = max(0, (s - t) / (1 - t))
```

The movie uses the maximum activation across avoid phrases. With penalty weight `w = 0.20`:

```text
penalty     = w * max_phrase_activation
final_score = max(0, upstream_score - penalty)
```

This is a bounded soft penalty, not keyword exclusion. It preserves the candidate pool, exposes the
controlling phrase and every intermediate value, and does not attempt to infer negation from the
positive request.

## 6. MMR diversity reranking

Optional Maximal Marginal Relevance greedily builds the final list. The relevance value is the
existing score after quality, discovery, and any negative penalty. Inter-movie redundancy uses the
same normalized semantic embeddings:

```text
MMR(d) = lambda * relevance(d)
       - (1 - lambda) * max(s in selected) ((cos(e_d, e_s) + 1) / 2)
```

The highest upstream result seeds the list. Each next item maximizes MMR; ties prefer upstream
relevance, earlier input rank, and then lower MovieLens ID. `lambda = 1` reproduces the incoming
ranking. Lower values increase pressure for semantic spread.

The default is `lambda = 0.8`. It was selected from the fixed sweep `{1.0, 0.8, 0.6, 0.4, 0.2,
0.0}` by maximizing mean intra-list diversity while retaining at least 99% of the `lambda = 1` mean
Phase 5 score and 70% of its top-10 set. This engineering rule does not substitute for human
relevance judgments.

Intra-list diversity for `n >= 2` is mean pairwise normalized cosine distance:

```text
ILD(S) = 2 / (n(n - 1)) * sum(i < j) ((1 - cos(e_i, e_j)) / 2)
```

Sets with fewer than two items return zero.

## Guarantees and limitations

- No downstream stage introduces a movie absent from semantic retrieval.
- All score terms and tie-breakers are deterministic and inspectable.
- MMR changes ordering and selection within the supplied pool; it cannot repair poor candidates.
- Sparse semantic profiles and title influence originate before quality ranking and remain a known
  representation limitation.
