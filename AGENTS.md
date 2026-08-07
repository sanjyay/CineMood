# AGENTS.md

## Project

CineMood is a natural-language movie recommendation system.

Users describe what they want to watch in ordinary language, such as:

"Something dark, atmospheric and philosophical, preferably sci-fi."

The system retrieves and ranks movies whose semantic characteristics match
the user's request.

This is intended to be a serious data-science / machine-learning portfolio
project, not an LLM wrapper.

## Core principles

1. The recommendation engine must remain deterministic and evaluable.
2. Do not use an LLM to directly generate movie recommendations.
3. NLP embeddings should be used for semantic retrieval.
4. Structured constraints should be implemented as explicit filters.
5. Candidate generation, ranking and reranking must remain separate concepts.
6. Every model should be compared against a meaningful baseline.
7. Evaluation is part of the product, not an afterthought.
8. Prefer simple architecture until complexity is justified by measurements.
9. Do not introduce infrastructure solely for résumé buzzwords.
10. Keep data processing separate from the Streamlit application.

## Initial dataset

Use MovieLens and its Tag Genome data as the primary recommendation dataset.

Raw data must not be tightly coupled to the Streamlit application.

Create reproducible processing scripts that transform raw datasets into
optimized processed artifacts.

## Architecture

The intended high-level pipeline is:

Raw MovieLens data
    ->
Data validation and preprocessing
    ->
Movie semantic profiles
    ->
Precomputed movie embeddings
    ->
Candidate retrieval
    ->
Ranking
    ->
Diversity reranking
    ->
Streamlit application

Future versions may add:

- user preference profiles
- collaborative filtering
- hybrid ranking
- pairwise feedback
- LLM-based query parsing

Do not implement future components prematurely.

## Development rules

Before making changes:

1. Read `git status --short`.
2. Inspect the repository tree.
3. Read all files directly involved in the task.
4. Search for all consumers before modifying shared code.
5. Understand existing tests before changing behaviour.

After implementation:

1. Run relevant unit tests.
2. Run linting/static checks.
3. Run any model/evaluation tests relevant to the change.
4. Run `git diff --check`.
5. Inspect `git diff`.
6. Report what changed and what was verified.

Do not claim something works unless it has been tested.

## Python

Prefer:

- type hints
- small focused functions
- dataclasses where appropriate
- pathlib rather than string paths
- structured logging instead of arbitrary prints
- deterministic random seeds in experiments
- explicit configuration rather than hidden constants

Avoid giant notebooks containing production logic.

Reusable logic belongs under `src/`.

Notebooks should consume the same library code used elsewhere.

## Data

Keep these concepts separate:

- raw data
- intermediate data
- processed artifacts
- models
- experiment outputs

Large generated datasets or model artifacts should not accidentally be committed
to Git.

Document how they are recreated.

Validate schemas at important pipeline boundaries.

## ML

Every ML component must document:

- input
- output
- model or algorithm
- assumptions
- evaluation metric
- limitations

Start with baselines before adding more sophisticated models.

For semantic recommendation, compare at least:

1. metadata/genre baseline
2. TF-IDF retrieval
3. sentence embedding retrieval

Do not assume sentence embeddings are better. Measure them.

## Recommendation architecture

Keep these stages logically separate:

### Candidate generation
Retrieve potentially relevant movies.

### Ranking
Estimate which candidates best match the user's request.

### Re-ranking
Apply diversity, novelty or other product-level constraints.

Do not mix all scoring logic into one opaque function.

## Statistics

Do not rank films using raw mean rating alone.

Use a confidence-aware method such as Bayesian/weighted ratings when rating
quality contributes to ranking.

Document formulas and assumptions.

## Evaluation

Evaluation must be reproducible.

Support metrics such as:

- Precision@K
- Recall@K
- NDCG@K
- diversity
- novelty
- latency

Store experiment results in a form that can be compared over time.

Never fabricate benchmark values.

## Streamlit

Streamlit is the presentation layer.

Do not put model training, large preprocessing jobs, or embedding generation in
normal application startup.

Cache immutable resources appropriately.

The app should fail clearly when required artifacts are missing and explain how
to generate them.

## UI

The application should eventually support:

- free-text mood/request input
- optional structured filters
- movie recommendation cards
- match explanations
- hidden-gem/mainstream preference
- feedback controls
- model explanation page
- evaluation page

Prioritize usability over excessive animation.

## Documentation

After implementing a meaningful change, update documentation when required.

README documentation should always accurately describe:

- architecture
- setup
- commands
- datasets
- model methodology
- evaluation
- deployment
- project limitations

If a command, dependency, directory layout, architecture or workflow changes,
update the relevant documentation in the same task.

## Scope discipline

Do not introduce:

- Kafka
- Spark
- Airflow
- Kubernetes
- vector databases
- agent frameworks
- LangChain/LangGraph
- external LLM APIs

unless a later requirement explicitly demonstrates why they are needed.

Prefer the simplest solution that satisfies the measured requirement.

## Python environment

This project must run inside a project-local isolated Python environment.

Use `uv` for:

- Python environment management
- dependency management
- dependency resolution
- lockfile generation
- running project commands

The expected project environment is:

`.venv/`

Do not commit `.venv/` to Git.

Do not use the system Python environment for project dependencies.

Prefer:

```bash
uv sync
uv run <command>

## Phase execution and stop conditions

Development from Phase 5 onward uses phase-scoped subagents coordinated by the
primary agent.

Each phase subagent owns exactly one project phase.

A phase agent must not begin work belonging to a later phase.

### Phase completion

A phase is COMPLETE only when:

1. The requested implementation is complete.
2. Relevant tests pass.
3. Relevant evaluation/experiments have been executed.
4. Measured results are recorded without fabrication.
5. `git diff --check` passes.
6. Documentation is updated when required.
7. No known critical correctness issue remains.
8. The agent provides a handoff report for the next phase.

Once these conditions are satisfied, STOP.

Do not continue improving, refactoring, optimizing or adding features unless
they are required by the current phase.

### Correction limit

A phase agent may perform at most two implementation -> validation correction
cycles after its initial implementation.

A correction cycle means:

implementation/change
-> tests/evaluation
-> discovered problem
-> corrective change

If the phase still cannot satisfy its acceptance criteria after two corrective
cycles:

STOP.

Report:

- what remains failing
- likely root cause
- evidence collected
- attempted fixes
- recommended next action

Do not continue making speculative changes.

An additional correction is permitted only when the remaining issue is a
clearly understood mechanical failure, such as formatting, an import error,
or a deterministic test failure with an identified fix.

### Experimental stop conditions

For ML experiments, a new method is not required to outperform the existing
method.

If an experiment demonstrates that the proposed method provides no useful
improvement or introduces unacceptable trade-offs:

1. record the result,
2. preserve the existing baseline,
3. document the finding,
4. STOP.

Do not repeatedly tune parameters merely to force the challenger to win.

Negative experimental results are valid project results.

### Blocking conditions

STOP and report BLOCKED if:

- a required artifact from an earlier phase is missing or invalid;
- the existing implementation violates an assumption required by this phase;
- completing the task would require changing architecture owned by another
  phase;
- required evaluation data is unavailable;
- proceeding would require fabricating results or assumptions.

Do not silently work around an upstream failure.

### Scope boundary

A phase agent must not implement future phases.

Examples:

- Phase 5 must not implement MMR.
- Phase 6 must not implement hidden-gem ranking.
- Phase 7 must not implement negative preferences.
- Phase 8 must not build Streamlit.
- Phase 9 must not add collaborative filtering.

Ideas for future phases should be included only in the handoff report.

### Handoff report

Every completed phase must report:

- status: COMPLETE / BLOCKED / FAILED
- files changed
- architecture/API introduced or changed
- commands executed
- tests executed
- experiment/evaluation results
- known limitations
- artifacts produced
- exact assumptions the next phase can rely on
