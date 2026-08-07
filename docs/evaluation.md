# Evaluation

## Evaluation philosophy

CineMood treats evaluation as a reproducible engineering component. Versioned query definitions,
explicit judgment state, deterministic metrics, fixed candidate pools, and machine-readable reports
make system changes comparable.

The current eight-query pool is intentionally marked `unjudged`. Precision@K, Recall@K, and NDCG@K
are implemented but remain unavailable until a human completes the pooled judgments. Current results
therefore measure behavior—overlap, score retention, diversity, popularity movement, penalties, and
latency—not human-perceived recommendation quality.

The eight positive queries are:

1. `dark cerebral science fiction`
2. `light family adventure`
3. `surreal comedy`
4. `psychological thriller`
5. `romantic tearjerker`
6. `slow atmospheric drama`
7. `crime mystery`
8. `feel-good comedy`

The source definitions are `evaluation/queries.json`, `evaluation/judgments.json`, and
`evaluation/negative_preferences.json`. Generated reports remain local because candidate payloads
contain MovieLens metadata whose redistribution is restricted.

## Phase 5 — Quality ranking

`benchmark-ranking` retrieves 100 semantic candidates for each query and compares retrieval order
with the top 10 after Bayesian quality ranking. With no completed judgments, both systems' macro
relevance metrics are null.

Observed descriptive results:

| Measure | Value |
|---|---:|
| Queries | 8 |
| Candidate pool | 100 |
| Top K | 10 |
| Mean top-10 overlap | 0.4375 |
| Median retrieval latency | 82.4127 ms |
| Median ranking latency | 3.3812 ms |

The overlap shows that quality/confidence evidence materially changes order within the semantic
pool. It does not show which order users prefer.

## Phase 6 — MMR

The MMR benchmark holds Phase 5 candidate pools and ranking fixed, then sweeps six lambda values.

| Lambda | Mean ILD | Mean Phase 5 score | Top-10 retention |
|---:|---:|---:|---:|
| 1.0 | 0.210177 | 0.727048 | 1.0000 |
| 0.8 | 0.232714 | 0.724450 | 0.7125 |
| 0.6 | 0.260856 | 0.716622 | 0.4625 |
| 0.4 | 0.266010 | 0.710962 | 0.3375 |
| 0.2 | 0.269200 | 0.706687 | 0.2500 |
| 0.0 | 0.269411 | 0.705016 | 0.2250 |

Relative to `lambda = 1`, `lambda = 0.8` increased mean ILD by 10.72% and retained 99.64% of mean
Phase 5 score. It also retained 71.25% of the Phase 5 top-10 set. The configured default follows the
predeclared rule: maximize ILD subject to at least 99% mean score retention and 70% set retention.

## Phase 7 — Discovery control

The discovery benchmark evaluates the same queries, 100-candidate pools, and top-10 cutoff at five
positions. `-1` is mainstream, `0` is neutral, and `+1` is hidden gems.

| Position | Mean rating count | Mean popularity | Neutral top-10 overlap | Mean semantic similarity |
|---:|---:|---:|---:|---:|
| -1.0 | 747.2625 | 0.515900 | 0.7125 | 0.488812 |
| -0.5 | 730.7000 | 0.486608 | 0.8125 | 0.495720 |
| 0.0 | 663.9625 | 0.416099 | 1.0000 | 0.508047 |
| 0.5 | 356.7875 | 0.363997 | 0.7500 | 0.514641 |
| 1.0 | 71.8125 | 0.285546 | 0.4500 | 0.515073 |

The interaction-count profile moves in the intended direction across the full slider. This result is
specific to MovieLens exposure and the selected query pool; it is not a universal popularity claim.

## Phase 8 — Negative preferences

Each positive query has explicit avoid phrases, including `graphic violence`, `slapstick comedy`,
`romance`, and `action spectacle`. The benchmark compares a neutral Phase 7 list with and without
those penalties over 100 candidates and top 10.

| Measure | Value |
|---|---:|
| Mean top-10 overlap | 0.8250 |
| Mean absolute rank movement | 2.8375 |
| Mean pool score suppression | 0.0093229554 |

These values confirm that the penalty is active yet bounded. Macro relevance remains null because
the judgments are unjudged.

## Phase 9 — Application

`tests/test_streamlit_app.py` uses Streamlit's `AppTest` with real local Phase 4/5 artifacts. It
loads the recommendation page, submits `dark atmospheric science fiction`, verifies 10 rendered
cards and score explanations, then opens the evaluation page and verifies the unjudged warning.

The accepted full-pipeline application run recorded retrieval → filters → quality/discovery ranking
→ negative preferences → MMR and measured final ILD `0.258821`. The test is skipped in a source-only
checkout that lacks artifact manifests. A separate headless launch verifies that Streamlit reaches
serving state; it does not constitute browser testing.

## Reproducing reports

After preparing local artifacts, the corresponding CLI commands are:

```bash
uv run cinemood-data benchmark-ranking
uv run cinemood-data benchmark-diversity
uv run cinemood-data benchmark-discovery
uv run cinemood-data benchmark-preferences
```

Use `uv run cinemood-data --help` and each subcommand's `--help` for path and cutoff options.
Generated JSON records its configuration, candidate payloads, aggregate values, and whether human
quality comparison was available.

## What these metrics do NOT prove

They do not prove better human satisfaction, relevance, safety, fairness, or taste fit. In
particular, score retention is retention of CineMood's own upstream formula, and ILD is distance in
the same embedding space used by retrieval. Both can be useful engineering checks while still
sharing upstream representation bias. Recommendation-quality claims require completed, pooled human
judgments or an appropriate user study.
