# Local data and inference artifacts

This directory contains reproducible local assets, not project source code. Do not use `git add -f`
to publish its ignored contents.

## Rebuild locally

From the repository root:

```bash
uv sync --locked
uv run cinemood-data pipeline
uv run cinemood-data eda
uv run cinemood-data profiles
uv run cinemood-data build-embeddings
uv run cinemood-data build-rating-statistics
```

This creates the prepared runtime artifacts under:

```text
data/models/sentence_embeddings/
data/models/quality_ranking/
```

The commands require internet access for the official MovieLens 25M archive and, when it is not
cached, the pinned Sentence Transformers model. They are offline preparation commands; the
Streamlit process only loads completed artifacts.

## Why the artifacts are not committed

MovieLens 25M's usage license says its data may not be redistributed without separate permission.
The inference mapping contains MovieLens titles and genres, while the embeddings and rating
statistics are derived from MovieLens profiles and ratings. The repository therefore treats them as
restricted until permission or a clearly lawful delivery decision is documented.

The embedding matrix is 95,881,856 bytes and the saved encoder weights are 90,864,192 bytes. Both
also exceed GitHub's 50 MiB warning threshold, although neither reaches its 100 MiB ordinary-object
block.

See [docs/data-and-models.md](../docs/data-and-models.md) for the exact runtime inventory and the
required external-bundle deployment plan.
