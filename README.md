# CineMood

CineMood is a natural-language movie recommendation system that lets users describe what they
feel like watching instead of selecting movies only by genre.

A request such as:

> “I want something surreal, unsettling and dreamlike, but not a superhero movie.”

is converted into semantic candidates and refined through explicit ranking stages for quality,
discovery preference, negative preferences, and diversity. CineMood is deterministic and
evaluable; an LLM does not generate its recommendations.

**Live Demo:** deployment pending — no public URL has been assigned.

**Screenshot:** add a verified application screenshot before publication.

> [!IMPORTANT]
> The source repository is prepared for publication, but a fresh clone does not yet contain the
> MovieLens-derived inference artifacts required by the app. MovieLens 25M forbids redistribution
> without separate permission. See [Data and models](docs/data-and-models.md) and
> [data/README.md](data/README.md).

## Why CineMood?

Many recommenders depend on a user's rating history, predefined genres, or collaborative signals
from “users like you.” CineMood instead accepts free-form viewing intent. The project investigates
how semantic NLP retrieval can be combined with traditional, inspectable ranking signals rather
than treating embedding similarity as a complete recommender.

## Features

- Natural-language movie intent
- Sentence-embedding semantic retrieval
- Explicit genre and release-year filtering
- Bayesian quality-aware ranking
- Mainstream ↔ hidden-gem discovery control
- Explicit negative semantic preferences
- MMR diversity reranking
- Streamlit interface
- Transparent ranking-stage breakdowns
- Tested application orchestration

## Example

Wanted:

```text
surreal, psychological and dreamlike
```

Avoid:

```text
superheroes
slapstick
```

CineMood embeds the wanted text, retrieves a fixed semantic candidate pool, applies visible
metadata filters, ranks the pool with Bayesian rating evidence, adjusts it toward the selected
discovery profile, applies bounded penalties for the avoid phrases, and optionally diversifies the
final list. It does not manufacture a result outside the retrieved pool.

## Recommendation pipeline

```text
User viewing intent
        │
        ▼
Semantic candidate retrieval
        │
        ▼
Explicit metadata filters
        │
        ▼
Bayesian quality ranking
        │
        ▼
Mainstream / hidden-gem adjustment
        │
        ▼
Negative-preference penalties
        │
        ▼
MMR diversity reranking
        │
        ▼
Final recommendations
```

Semantic similarity remains the dominant ranking signal. Every later stage operates on the
existing candidate pool and exposes its score terms. The exact formulas and defaults are in
[docs/recommendation-pipeline.md](docs/recommendation-pipeline.md).

## Architecture

```text
streamlit_app.py
        │
        ▼
application.py
        │
        ├── semantic retrieval
        ├── metadata filters
        ├── quality ranking
        ├── discovery adjustment
        ├── negative preferences
        └── MMR reranking
        │
        ▼
    artifacts/data
```

Streamlit is only the presentation layer. Recommendation and evaluation logic lives under
`src/cinemood`, while expensive data preparation is exposed as explicit CLI commands. See
[docs/architecture.md](docs/architecture.md).

## Evaluation

The checked local reports record these accepted engineering measurements over eight unjudged
queries:

- Phase 5: quality-aware ranking was evaluated on 8 queries; mean top-10 overlap with semantic
  retrieval was 43.75%.
- Phase 6: at `lambda = 0.8`, mean intra-list diversity increased 10.72% over `lambda = 1`, while
  retaining 99.64% of mean Phase 5 ranking score.
- Phase 7: five discovery positions (`-1`, `-0.5`, `0`, `0.5`, `1`) shifted mean top-10 MovieLens
  rating count from 747.26 at mainstream to 71.81 at hidden gems.
- Phase 8: negative preferences retained 82.5% mean top-10 overlap and produced bounded mean pool
  score suppression of `0.0093229554`.
- Phase 9: a real-artifact Streamlit AppTest exercised the full pipeline; the recorded run's final
  intra-list diversity was `0.258821`.

These measurements verify ranking behavior and engineering properties. They are not evidence of
improved human-perceived relevance because the project does not yet have labeled human relevance
judgments.

See [docs/evaluation.md](docs/evaluation.md) for the query set, lambda sweep, metrics, and limits.

## Data and models

CineMood uses the stable MovieLens 25M release (`ml-25m`, December 2019): movie metadata, ratings,
user tags, links, and the bundled Tag Genome scores and tag names. MovieLens contains 62,423 movies
and 25,000,095 ratings; 13,816 movies have Tag Genome scores. Semantic profiles select at most 20
Genome concepts with relevance at least `0.70`.

The sentence encoder is
[`sentence-transformers/multi-qa-MiniLM-L6-cos-v1`](https://huggingface.co/sentence-transformers/multi-qa-MiniLM-L6-cos-v1),
pinned to revision `b207367332321f8e44f96e224ef15bc607f4dbf0`. It produces normalized
384-dimensional vectors. The runtime consumes prepared movie embeddings, a row-aligned movie
mapping, an integrity manifest, a local encoder snapshot, and Bayesian rating statistics.

Project source code, third-party source data, downloaded model files, and generated artifacts are
different asset classes. MovieLens data and the encoder retain their own terms; the project's
source-code license does not replace them. The precise inventory and current delivery blocker are
documented in [docs/data-and-models.md](docs/data-and-models.md).

## Local setup

The project is pinned to Python 3.11 and uses `uv`.

```bash
git clone <repo-url>
cd cinemood
uv sync --locked
```

The public source tree intentionally cannot redistribute the required MovieLens-derived runtime
artifacts. To reproduce them locally from the official source, run:

```bash
uv run cinemood-data pipeline
uv run cinemood-data eda
uv run cinemood-data profiles
uv run cinemood-data build-embeddings
uv run cinemood-data build-rating-statistics
uv run streamlit run streamlit_app.py
```

`pipeline` downloads and validates MovieLens 25M and converts it to Parquet. The next two commands
write the EDA report and semantic profiles. Embedding generation then downloads the pinned encoder
if it is not already cached and saves a local snapshot. These are offline preparation steps, not
Streamlit startup work.

For a deployed app, provide the prepared inference bundle described in
[data/README.md](data/README.md). Do not run the full preparation pipeline on every cold start.

## Running tests

```bash
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv lock --check
```

The real-artifact Streamlit test skips when its local manifests are absent. That skip is intentional
for a source-only clone and must not be confused with a successful deployment smoke test.

## Repository structure

```text
cinemood/
├── streamlit_app.py       # presentation entry point
├── src/cinemood/          # data, retrieval, ranking, reranking, and orchestration
├── tests/                 # deterministic unit and Streamlit tests
├── config/                # dataset, profile, retrieval, and ranking policy
├── evaluation/            # versioned queries and unjudged relevance pool
├── docs/                  # architecture, pipeline, data, and evaluation documentation
├── data/                  # local/reproducible artifacts; see data/README.md
└── reports/               # locally generated evaluation output
```

## Known limitations

- Earlier retrieval diagnostics found that sparse movie profiles can become overly influenced by
  title wording when Tag Genome or other semantic evidence is weak. Most MovieLens items lack rich
  Genome coverage, so title text can influence embedding similarity too strongly. Phases 5–8 do
  not repair that representation limitation.
- There is no personalized collaborative history.
- There is no completed human-labeled relevance benchmark yet.
- Recommendations depend on MovieLens metadata and Tag Genome coverage and inherit their biases.
- The semantic-search encoder was not trained specifically for movie-mood retrieval.
- A lawful, deployed inference-artifact source is still required before Community Cloud can start
  from a fresh public clone.

## Roadmap

- Improve semantic-profile representation for sparse items.
- Add human relevance evaluation.
- Explore separate title and concept embedding channels.
- Complete permission-aware deployment artifact packaging.

## License

Project source code is provided under the [MIT License](LICENSE). MovieLens data, generated
MovieLens-derived artifacts, and downloaded model files are not relicensed by this repository;
their original licenses and terms continue to apply.
