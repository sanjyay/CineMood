"""CineMood Streamlit entry point.

Launch from the repository root with:
    uv run streamlit run streamlit_app.py
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from cinemood.application import (
    ApplicationResources,
    ApplicationStartupError,
    MovieFilters,
    PipelineRun,
    RecommendationRequest,
    explain_recommendation,
    load_application_resources,
    load_evaluation_reports,
    recommend,
)

PROJECT_ROOT = Path(__file__).resolve().parent


@st.cache_resource(show_spinner="Loading verified local recommendation artifacts…")
def resources() -> ApplicationResources:
    """Load immutable model artifacts once per Streamlit server process."""
    return load_application_resources(PROJECT_ROOT)


@st.cache_data(ttl=30, show_spinner=False)
def evaluation_reports() -> tuple[object, ...]:
    """Briefly cache report parsing while still allowing newly generated reports."""
    return load_evaluation_reports(PROJECT_ROOT / "reports")


def _negative_phrases(value: str) -> tuple[str, ...]:
    return tuple(line.strip() for line in value.splitlines() if line.strip())


def _render_recommendations(run: PipelineRun) -> None:
    if not run.recommendations:
        st.warning(
            "No candidates in the semantic pool satisfied the explicit filters. "
            "Try broader filters or a larger candidate pool."
        )
        return

    summary_columns = st.columns(4)
    summary_columns[0].metric("Semantic pool", run.retrieved_count)
    summary_columns[1].metric("After filters", run.filtered_count)
    summary_columns[2].metric("Results", len(run.recommendations))
    summary_columns[3].metric(
        "Intra-list diversity",
        "Off" if run.intra_list_diversity is None else f"{run.intra_list_diversity:.3f}",
    )
    if run.active_filters:
        st.caption("Explicit filters applied: " + " · ".join(run.active_filters))
    st.caption("Pipeline: " + " → ".join(run.stages))

    for position, recommendation in enumerate(run.recommendations, start=1):
        explanation = explain_recommendation(recommendation, run.active_filters)
        year = str(recommendation.release_year) if recommendation.release_year else "Year unknown"
        with st.container(border=True):
            st.subheader(f"{position}. {recommendation.title}")
            st.caption(f"{year} · {recommendation.genres.replace('|', ' · ')}")
            with st.expander("Why this movie?"):
                metrics = st.columns(4)
                metrics[0].metric("Semantic similarity", f"{explanation.semantic_similarity:.3f}")
                metrics[1].metric("Bayesian quality", f"{explanation.bayesian_quality:.2f} / 5")
                metrics[2].metric("Rating confidence", f"{explanation.confidence_score:.3f}")
                metrics[3].metric("Ranking score", f"{explanation.final_upstream_score:.3f}")
                st.markdown(
                    f"""
- Semantic score: `{explanation.semantic_score:.4f}` from cosine similarity
  `{explanation.semantic_similarity:.4f}`
- Bayesian quality: `{explanation.bayesian_quality:.4f}`; normalized quality
  `{explanation.quality_score:.4f}`
- Rating evidence: `{explanation.rating_count:,}` ratings; confidence
  `{explanation.confidence_score:.4f}`
- Popularity: `{explanation.popularity_score:.4f}`; discovery preference
  `{explanation.discovery_preference:+.2f}`; adjustment
  `{explanation.discovery_adjustment:+.4f}`
- Quality/discovery ranking score: `{explanation.quality_ranking_score:.4f}`
"""
                )
                if explanation.active_filters:
                    st.write("Explicit constraints: " + " · ".join(explanation.active_filters))
                if explanation.negative_phrase is not None:
                    st.write(
                        f"Negative preference controlling the penalty: "
                        f"“{explanation.negative_phrase}” (similarity "
                        f"{explanation.negative_similarity:.4f}, penalty "
                        f"−{explanation.negative_penalty:.4f})."
                    )
                else:
                    st.write("Negative-preference effect: none requested.")
                st.write(f"Final upstream relevance score: {explanation.final_upstream_score:.4f}")
                if explanation.mmr_score is not None:
                    st.write(
                        f"MMR: λ={explanation.mmr_relevance_tradeoff:.2f}, redundancy="
                        f"{explanation.mmr_redundancy:.4f}, diversity penalty="
                        f"{explanation.mmr_diversity_penalty:.4f}, selection score="
                        f"{explanation.mmr_score:.4f}."
                    )
                else:
                    st.write("MMR diversity reranking: off.")
            feedback_key = f"feedback_{recommendation.movie_id}"
            if st.feedback("thumbs", key=feedback_key) is not None:
                st.caption("Feedback is stored only in this browser session and is not modeled.")


def recommendation_page() -> None:
    st.title("CineMood")
    st.caption("Describe what you feel like watching.")
    try:
        loaded = resources()
    except ApplicationStartupError as exc:
        st.error(str(exc))
        st.stop()

    options = loaded.catalog_options
    with st.form("recommendation_form"):
        query = st.text_area(
            "Positive viewing intent",
            placeholder="Something dark, atmospheric and philosophical, preferably sci-fi.",
            help="Describe the mood, themes, style, or kind of movie you want.",
        )
        negative_text = st.text_area(
            "Avoid / negative preferences (one phrase per line, optional)",
            placeholder="graphic violence\nslapstick comedy",
            help=(
                "These are explicit semantic penalties, not inferred negation or hard "
                "safety filters."
            ),
        )
        selected_genres = st.multiselect(
            "Genres (match any selected genre)", options.genres, default=[]
        )
        use_year_filter = st.checkbox("Limit release years")
        selected_years = st.slider(
            "Release-year range",
            options.minimum_year,
            options.maximum_year,
            (max(options.minimum_year, 1970), options.maximum_year),
            disabled=not use_year_filter,
        )
        discovery = st.slider(
            "Mainstream ↔ hidden gems",
            min_value=-1.0,
            max_value=1.0,
            value=0.0,
            step=0.25,
            help=(
                "Move left for familiar/popular titles or right for safeguarded lesser-known ones."
            ),
        )
        result_count = st.slider("Number of recommendations", 5, 25, 10)
        use_diversity = st.toggle(
            "Vary the recommendation set",
            value=True,
            help="Reduce near-duplicate choices while preserving the existing relevance ranking.",
        )
        with st.expander("Advanced controls"):
            candidate_pool = st.select_slider(
                "Semantic candidate pool", options=(100, 200, 300, 500), value=200
            )
            tradeoff = st.slider(
                "Relevance ↔ diversity (MMR λ)",
                0.0,
                1.0,
                0.8,
                0.05,
                disabled=not use_diversity,
                help=(
                    "Higher values preserve upstream relevance; lower values favor semantic spread."
                ),
            )
        submitted = st.form_submit_button("Find movies", type="primary")

    if submitted:
        filters = MovieFilters(
            genres=tuple(selected_genres),
            minimum_year=selected_years[0] if use_year_filter else None,
            maximum_year=selected_years[1] if use_year_filter else None,
        )
        try:
            request = RecommendationRequest(
                positive_query=query,
                negative_phrases=_negative_phrases(negative_text),
                filters=filters,
                discovery_preference=discovery,
                result_count=result_count,
                candidate_pool_size=candidate_pool,
                use_diversity=use_diversity,
                relevance_tradeoff=tradeoff if use_diversity else None,
            )
            run = recommend(
                request,
                loaded.retriever,
                loaded.quality_ranker,
                loaded.preference_ranker,
                loaded.reranker,
            )
        except ValueError as exc:
            st.error(f"Request could not be evaluated: {exc}")
        else:
            _render_recommendations(run)


def methodology_page() -> None:
    st.title("Model and methodology")
    st.markdown(
        """
CineMood is a deterministic MovieLens recommendation pipeline, not an LLM recommender.

1. **Candidate retrieval:** the positive request is embedded with the persisted semantic-search
   encoder and compared with precomputed movie-profile embeddings.
2. **Explicit filters:** selected genres and release years remove candidates. They never become
   hidden score terms.
3. **Quality ranking:** Bayesian weighted ratings shrink sparse movie means toward the global
   mean. Fixed-range normalization combines semantic relevance (dominant), quality, and rating
   confidence. The discovery slider adds a bounded log-popularity adjustment with safeguards.
4. **Negative preferences:** each phrase is explicitly embedded and can apply a bounded,
   thresholded penalty. CineMood does not infer negation.
5. **Diversity reranking:** optional greedy MMR balances the existing upstream score against
   similarity to already selected movies using the same semantic representation.

The detailed formulas, measured benchmarks, assumptions, and limitations are in `README.md`.
MovieLens interaction counts reflect exposure within that dataset, not universal popularity.
Bayesian shrinkage reduces small-sample uncertainty but does not remove selection or cultural bias.
"""
    )


def evaluation_page() -> None:
    st.title("Evaluation")
    st.write(
        "This view reads existing reproducible JSON reports. It never runs experiments or "
        "generates artifacts during app startup."
    )
    reports = evaluation_reports()
    available_flags: list[bool] = []
    for report in reports:
        with st.expander(report.filename):
            if report.error:
                st.info(report.error)
                continue
            if report.human_metrics_available is not None:
                available_flags.append(report.human_metrics_available)
            aggregate = report.data.get("aggregate") if report.data else None
            st.json(aggregate if aggregate is not None else report.data, expanded=False)
    if not available_flags or not any(available_flags):
        st.warning(
            "Human relevance metrics are unavailable: the committed query judgments are still "
            "unjudged. Reported score, rank-change, diversity, novelty, and latency summaries "
            "must not be interpreted as recommendation-quality proof."
        )


st.set_page_config(page_title="CineMood", page_icon="🎬", layout="wide")
page = st.sidebar.radio("View", ("Recommendations", "Methodology", "Evaluation"))
if page == "Recommendations":
    recommendation_page()
elif page == "Methodology":
    methodology_page()
else:
    evaluation_page()
