# Data and models

## Source dataset

CineMood is built from the stable **MovieLens 25M** release (`ml-25m`), released in December
2019. `config/datasets.toml` pins the official archive URL and MD5
`6b51fb2759a8657d3bfcbfc42b592ada`.

The preparation pipeline consumes all six distributed files:

| Source file | Use |
|---|---|
| `movies.csv` | Movie IDs, titles, and pipe-separated genres |
| `ratings.csv` | Per-movie counts, raw means, global mean, and Bayesian statistics |
| `tags.csv` | Validated user-tag activity and exploratory analysis |
| `genome-scores.csv` | Movie/tag relevance values for semantic profiles |
| `genome-tags.csv` | Tag Genome labels |
| `links.csv` | Validated external identifiers; not used by runtime ranking |

The complete release has 62,423 movies, 25,000,095 ratings, and 15,584,448 Genome scores for
13,816 movies and 1,128 Genome tags after validation. Genome movie coverage is 22.13%; 13,768 movie
profiles retain at least one concept at the configured `0.70` threshold.

Official source and terms:

- [MovieLens datasets](https://grouplens.org/datasets/movielens/)
- [MovieLens 25M README and usage license](https://files.grouplens.org/datasets/movielens/ml-25m-README.html)

The license permits research use subject to conditions and explicitly says the data may not be
redistributed without separate permission. It also restricts commercial or revenue-bearing use
without permission. The repository therefore ignores raw data and MovieLens-derived runtime
payloads. The MIT source-code license does not override these terms.

## Sentence embedding model

| Property | Value |
|---|---|
| Model | `sentence-transformers/multi-qa-MiniLM-L6-cos-v1` |
| Pinned revision | `b207367332321f8e44f96e224ef15bc607f4dbf0` |
| Output | 384-dimensional normalized float32 vectors |
| Intended model-card use | Semantic search |
| Runtime API | `encode_query` |
| Offline document API | `encode_document` |
| Local saved weights | 90,864,192 bytes (`model.safetensors`) |
| Upstream source | [Hugging Face model card](https://huggingface.co/sentence-transformers/multi-qa-MiniLM-L6-cos-v1) |

The model card/API metadata inspected during the release audit does not declare a license field.
Do not assume the project's MIT license applies to it; verify upstream model and training-data terms
before redistributing a snapshot. The current application loads a locally persisted safe-serialization
snapshot and does not download a model during Streamlit startup.

## Artifact-generation stages

```text
MovieLens ZIP (third-party source)
  -> validated raw CSV (Phase 1)
  -> typed Parquet tables (Phase 1)
  -> semantic profile Parquet (Phase 2; title/year/genres/Genome concepts)
  -> normalized movie embedding matrix + row mapping + encoder snapshot (Phase 4)

ratings Parquet (Phase 1)
  -> per-movie Bayesian rating-statistics Parquet + manifest (Phase 5)
```

Phases 6–8 add no new required runtime artifacts. They consume the Phase 4 representation, Phase 5
statistics, and versioned values in `config/retrieval.toml`. Phase evaluation JSON is optional at
runtime and displayed only on the Streamlit Evaluation page.

## Exact runtime artifact inventory

Sizes below are the audited local files in bytes. “In Git” describes the prepared public source
tree, not the current working directory.

| Relative path | Type | Bytes | Purpose | Phase | Source/generated | Runtime required | Reproducible | In Git | Ignored | Deploy handling | If absent |
|---|---:|---:|---|---:|---|---|---|---|---|---|---|
| `config/retrieval.toml` | TOML | 2,095 | Ranking, discovery, negative, and MMR policy | 4–8 | Project source | Yes | N/A | Yes | No | Repository file | Startup error |
| `data/models/sentence_embeddings/movie_embeddings.npy` | NumPy float32 | 95,881,856 | 62,423 × 384 movie vectors for retrieval and MMR | 4 | Generated from profiles/model | Yes | Yes | No | Yes | Must be supplied in an authorized inference bundle | Startup error |
| `data/models/sentence_embeddings/embedding_movies.parquet` | Parquet | 1,308,274 | Row-aligned movie ID, title, year, genres | 4 | MovieLens-derived generated data | Yes | Yes | No | Yes | Same authorized bundle | Startup error |
| `data/models/sentence_embeddings/embedding_manifest.json` | JSON | 3,013 | Model/configuration, shape, and SHA-256 integrity | 4 | Generated manifest | Yes | Yes | No | Yes | Same authorized bundle | Startup error |
| `data/models/sentence_embeddings/encoder/model.safetensors` | Safetensors | 90,864,192 | Query/avoid-phrase encoder weights | 4 | Downloaded model snapshot | Yes | Yes from pinned upstream revision | No | Yes | Include only after upstream terms are verified, or implement/test pinned upstream download | Encoder integrity/startup error |
| `data/models/sentence_embeddings/encoder/tokenizer.json` | JSON | 711,649 | Tokenizer vocabulary/model | 4 | Downloaded/saved model | Yes | Yes | No | Yes | With encoder snapshot | Encoder integrity/startup error |
| `data/models/sentence_embeddings/encoder/config.json` | JSON | 745 | Transformer architecture | 4 | Downloaded/saved model | Yes | Yes | No | Yes | With encoder snapshot | Encoder integrity/startup error |
| `data/models/sentence_embeddings/encoder/tokenizer_config.json` | JSON | 593 | Tokenizer settings | 4 | Downloaded/saved model | Yes | Yes | No | Yes | With encoder snapshot | Encoder integrity/startup error |
| `data/models/sentence_embeddings/encoder/modules.json` | JSON | 429 | Sentence Transformers module graph | 4 | Downloaded/saved model | Yes | Yes | No | Yes | With encoder snapshot | Encoder integrity/startup error |
| `data/models/sentence_embeddings/encoder/config_sentence_transformers.json` | JSON | 282 | Sentence Transformers metadata | 4 | Downloaded/saved model | Yes | Yes | No | Yes | With encoder snapshot | Encoder integrity/startup error |
| `data/models/sentence_embeddings/encoder/sentence_bert_config.json` | JSON | 241 | Sentence encoder settings | 4 | Downloaded/saved model | Yes | Yes | No | Yes | With encoder snapshot | Encoder integrity/startup error |
| `data/models/sentence_embeddings/encoder/1_Pooling/config.json` | JSON | 90 | Mean-pooling configuration | 4 | Downloaded/saved model | Yes | Yes | No | Yes | With encoder snapshot | Encoder integrity/startup error |
| `data/models/quality_ranking/movie_rating_statistics.parquet` | Parquet | 799,244 | Count, raw mean, Bayesian quality, confidence per movie | 5 | MovieLens-derived generated data | Yes | Yes | No | Yes | Authorized inference bundle | Startup error |
| `data/models/quality_ranking/rating_statistics_manifest.json` | JSON | 1,089 | Prior/configuration and statistics checksum | 5 | Generated manifest | Yes | Yes | No | Yes | Same authorized bundle | Startup error |

Required inference payload size is **189,571,697 bytes** (about 180.79 MiB), excluding the 2,095-byte
repository configuration file. The two largest files are each below GitHub's 100 MiB ordinary-object
block but above its 50 MiB warning threshold.

Optional runtime files are the allowlisted JSON reports under `reports/`. Their absence only produces
“Report not generated yet” messages on the Evaluation page; recommendations continue to work. They
are reproducible experiment output, may contain MovieLens title/genre payloads, and remain ignored.

## Non-runtime artifacts

The following are not opened by `uv run streamlit run streamlit_app.py`:

- `data/raw/ml-25m.zip` and extracted CSVs (third-party source);
- `data/intermediate/ml-25m/*.parquet` and ingestion statistics;
- `data/processed/ml-25m/movie_semantic_profiles.parquet` and profile statistics;
- `data/models/tfidf/*` baseline artifacts;
- `data/experiments/*` and generated `reports/*`.

They are needed only to reproduce preparation or evaluation. The app must not regenerate them on a
cold start.

## Manifests and integrity

The embedding manifest records:

- embedding SHA-256 `28fbe0f135febd246bc1b000142c09aa00c333c1c41bb09224707fca065c6c3e`;
- mapping SHA-256 `d09401d9f1a0e9941a1342fac485a9087d788a5ef6a8be818624398de144ba57`;
- row-ID SHA-256 `c9ec1e5dc037cb40fe8bfc90f480aece5a4ba0f95812dba254ec104f11dfe904`;
- source-profile SHA-256 `e73a38f84b868e8d959d60b75c08fb10c7f4f0f74a8f43a8bce7b85ea28b5071`;
- individual hashes for every persisted encoder file.

The quality manifest records the statistics SHA-256 plus hashes of the intermediate movie and rating
tables, `C = 3.533854451353085`, and `m = 36`.

## Public repository and deployment strategy

The selected strategy is a **source-only public Git repository plus a prepared external inference
bundle after redistribution permission is resolved**. Raw MovieLens files, processed profiles,
generated mappings, embeddings, rating statistics, model snapshots, and candidate-rich reports are
not ordinary Git objects.

This strategy avoids:

- violating the explicit MovieLens no-redistribution condition;
- committing warning-size binaries;
- silently enabling Git LFS;
- rerunning the entire data pipeline on each Streamlit cold start.

It is not yet deployable because no authorized bundle URL exists and the current application has no
real URL/checksum to consume. The next lawful deployment step is:

1. obtain GroupLens permission covering public delivery of the required derived inference files;
2. verify the sentence encoder's redistribution terms;
3. publish one versioned, immutable inference bundle in an appropriate release/object store;
4. add its real URL, total size, and SHA-256 to project configuration;
5. implement one bounded download/extract path with checksum and clear failure behavior;
6. test that path from a source-only clean checkout and on Community Cloud.

Until those steps are complete, Streamlit Community Cloud cannot initialize CineMood from a fresh
public clone. This document intentionally does not provide a placeholder downloader or pretend that
local ignored artifacts are deployment assets.
