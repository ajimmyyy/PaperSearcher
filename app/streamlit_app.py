"""Streamlit interface for the Ollama-driven PaperSearcher."""

from __future__ import annotations

from dataclasses import asdict
import csv
import io
import json
from pathlib import Path

import streamlit as st

from papersearcher.defaults import (
    DEFAULT_EMBED_MODEL,
    DEFAULT_LLM_MODEL,
    DEFAULT_RERANKER_MODEL,
)
from papersearcher import PaperSearcher, SearchRequest, SearchResponse, SourceConfig


DEFAULT_QUERY = (
    "Find papers about VLM reasoning with tool use or multi-step reasoning. "
    "Avoid robotics-only papers."
)


st.set_page_config(
    page_title="PaperSearcher",
    page_icon="PS",
    layout="wide",
    initial_sidebar_state="expanded",
)


def main() -> None:
    st.title("PaperSearcher")

    settings = render_sidebar()

    settings_key = (
        settings["llm_model_name"],
        settings["embed_model_name"],
        settings["reranker_model_name"],
        settings["use_embeddings"],
        settings["embedding_mode"],
        settings["include_note_text"],
        settings["docs_dir"],
        settings["max_files"],
    )

    if settings["load_requested"]:
        st.session_state.searcher = get_loaded_searcher(
            llm_model_name=settings["llm_model_name"],
            embed_model_name=settings["embed_model_name"],
            reranker_model_name=settings["reranker_model_name"],
            use_embeddings=settings["use_embeddings"],
            embedding_mode=settings["embedding_mode"],
            docs_dir=settings["docs_dir"],
            include_note_text=settings["include_note_text"],
            max_files=settings["max_files"],
        )
        st.session_state.searcher_settings_key = settings_key

    searcher = st.session_state.get("searcher")
    if searcher is None:
        st.info("Load a paper corpus from the sidebar to start searching.")
        st.stop()

    if st.session_state.get("searcher_settings_key") != settings_key:
        st.warning("Corpus or model settings changed. Click Load corpus to apply them.")

    stats = searcher.stats

    render_corpus_summary(stats)
    request = render_search_form(stats, settings)

    if request:
        with st.status("Searching papers", expanded=False) as status:
            response = searcher.search(request)
            status.update(label="Search complete", state="complete")
        render_results(response)


def render_sidebar() -> dict:
    with st.sidebar:
        st.header("Corpus")
        docs_dir = st.text_input("Docs directory", value="plugins/docs")
        max_files_enabled = st.checkbox("Limit corpus size", value=False)
        include_note_text = st.checkbox(
            "Load full note text",
            value=False,
            help="Needed only when field-aware embeddings should include note_text.",
        )
        max_files = None
        if max_files_enabled:
            max_files = st.number_input(
                "Max markdown files",
                min_value=100,
                max_value=30000,
                value=2000,
                step=100,
            )

        st.divider()
        st.header("Ollama")
        llm_model_name = st.text_input("LLM model", value=DEFAULT_LLM_MODEL)
        embed_model_name = st.text_input("Embedding model", value=DEFAULT_EMBED_MODEL)
        reranker_model_name = st.text_input(
            "Reranker model",
            value=DEFAULT_RERANKER_MODEL,
            help="Reserved for a future cross-encoder reranker. Current reranker uses normalized embedding + keyword scores.",
        )
        use_embeddings = st.checkbox("Use embedding score", value=False)
        embedding_mode = st.selectbox(
            "Embedding mode",
            options=["compact", "field-aware"],
            index=0,
            help="Compact embeds title + keywords + area + abstract once. Field-aware embeds fields separately and blends them.",
        )
        use_llm = st.checkbox("Use Ollama semantic filter", value=True)

        st.divider()
        st.header("Search")
        candidate_k = st.slider("Candidates for reranking", 20, 500, 120, step=20)
        rerank_k = st.slider("Reranker top-K", 10, 300, 80, step=10)
        llm_filter_k = st.slider("Ollama validation top-K", 5, 100, 20, step=5)
        top_k = st.slider("Results to show", 5, 100, 20, step=5)
        threshold = st.slider("Score threshold", 0.0, 1.0, 0.2, step=0.05)
        require_abstract = st.checkbox("Require abstract or TL;DR", value=False)
        load_requested = st.button("Load corpus", type="primary", use_container_width=True)

    return {
        "docs_dir": docs_dir,
        "include_note_text": include_note_text,
        "max_files": int(max_files) if max_files else None,
        "llm_model_name": llm_model_name,
        "embed_model_name": embed_model_name,
        "reranker_model_name": reranker_model_name,
        "use_embeddings": use_embeddings,
        "embedding_mode": embedding_mode,
        "use_llm": use_llm,
        "candidate_k": candidate_k,
        "rerank_k": rerank_k,
        "llm_filter_k": llm_filter_k,
        "top_k": top_k,
        "threshold": threshold,
        "require_abstract": require_abstract,
        "load_requested": load_requested,
    }


@st.cache_resource(show_spinner="Loading paper corpus...")
def get_loaded_searcher(
    llm_model_name: str,
    embed_model_name: str,
    reranker_model_name: str,
    use_embeddings: bool,
    embedding_mode: str,
    docs_dir: str,
    include_note_text: bool,
    max_files: int | None,
) -> PaperSearcher:
    searcher = PaperSearcher(
        llm_model_name=llm_model_name,
        embed_model_name=embed_model_name,
        reranker_model_name=reranker_model_name,
        use_embeddings=use_embeddings,
        embedding_mode=embedding_mode,
    )
    searcher.load_corpus(
        SourceConfig(
            docs_dir=docs_dir,
            include_note_text=include_note_text,
            max_files=max_files,
        )
    )
    return searcher


def render_corpus_summary(stats) -> None:
    cols = st.columns(4)
    cols[0].metric("Papers", f"{stats.total_papers:,}")
    cols[1].metric("Conferences", f"{len(stats.conferences):,}")
    cols[2].metric("Areas", f"{len(stats.areas):,}")
    cols[3].metric("Source", Path(stats.source).as_posix())


def render_search_form(stats, settings: dict) -> SearchRequest | None:
    with st.form("paper_search_form", clear_on_submit=False):
        query = st.text_area(
            "Describe what you need",
            value=DEFAULT_QUERY,
            height=120,
            help="Natural language is fine. You can also use +term, -term, and [A, B].",
        )

        filter_cols = st.columns(3)
        with filter_cols[0]:
            conferences = st.multiselect(
                "Conferences",
                options=stats.conferences,
                default=[],
                placeholder="All conferences",
            )
        with filter_cols[1]:
            years = st.multiselect(
                "Years",
                options=available_years(stats.conferences),
                default=[],
                placeholder="All years",
            )
        with filter_cols[2]:
            areas = st.multiselect(
                "Areas",
                options=stats.areas,
                default=[],
                placeholder="All areas",
            )

        with st.expander("Query syntax"):
            st.markdown(
                """
`+rag` means the paper must include RAG semantically.

`-robotics` means robotics papers should be excluded.

`[RAG, retrieval augmented generation]` means any concept in the group can match.
                """.strip()
            )

        submitted = st.form_submit_button("Search", type="primary", use_container_width=True)

    if not submitted:
        return None

    if not query.strip():
        st.warning("Enter a search query first.")
        return None

    return SearchRequest(
        query=query.strip(),
        conferences=conferences or None,
        years=years or None,
        areas=areas or None,
        top_k=settings["top_k"],
        candidate_k=settings["candidate_k"],
        rerank_k=settings["rerank_k"],
        llm_filter_k=settings["llm_filter_k"],
        threshold=settings["threshold"],
        require_abstract=settings["require_abstract"],
        use_llm=settings["use_llm"],
    )


def render_results(response: SearchResponse) -> None:
    st.subheader(f"Results: {len(response.results)}")
    st.caption(
        f"Searched {response.total_papers:,} papers, "
        f"reranked {response.candidates:,} candidates."
    )

    if not response.results:
        st.info("No papers matched the current query and threshold.")
        return

    export_cols = st.columns([1, 1, 4])
    export_cols[0].download_button(
        "Download JSON",
        data=json.dumps(_response_to_dict(response), ensure_ascii=False, indent=2),
        file_name="papersearcher_results.json",
        mime="application/json",
        use_container_width=True,
    )
    export_cols[1].download_button(
        "Download CSV",
        data=_response_to_csv(response),
        file_name="papersearcher_results.csv",
        mime="text/csv",
        use_container_width=True,
    )

    for idx, result in enumerate(response.results, start=1):
        paper = result.paper
        heading = f"{idx}. [{result.score:.2f}] {paper.title}"
        with st.expander(heading, expanded=idx <= 3):
            meta_cols = st.columns(6)
            meta_cols[0].metric("Keyword", f"{result.keyword_score:.2f}")
            meta_cols[1].metric("Embedding", f"{result.embedding_score:.2f}")
            meta_cols[2].metric("Reranker", f"{result.reranker_score:.2f}")
            meta_cols[3].metric("LLM", f"{result.llm_confidence:.2f}")
            meta_cols[4].metric("Decision", result.llm_decision)
            meta_cols[5].metric("Year", str(paper.year or "-"))

            st.write(f"**Venue:** {paper.conference or '-'}")
            st.write(f"**Area:** {paper.area or '-'}")

            if paper.keywords:
                st.write("**Keywords:** " + ", ".join(paper.keywords))
            if result.matched_concepts:
                st.write("**Matched concepts:** " + ", ".join(result.matched_concepts))
            if result.reason:
                st.write("**Why matched:** " + result.reason)

            summary = paper.abstract or paper.note_text
            if summary:
                st.caption(summary)

            link_cols = st.columns(3)
            if paper.url:
                link_cols[0].link_button("Paper", paper.url, use_container_width=True)
            if paper.code_url:
                link_cols[1].link_button("Code", paper.code_url, use_container_width=True)
            if paper.local_path:
                link_cols[2].code(paper.local_path)


def available_years(conferences: list[str]) -> list[int]:
    years = set()
    for conference in conferences:
        for token in conference.replace("-", " ").split():
            if token.isdigit() and len(token) == 4:
                years.add(int(token))
    return sorted(years, reverse=True)


def _response_to_dict(response: SearchResponse) -> dict:
    return {
        "query": response.query,
        "total_papers": response.total_papers,
        "candidates": response.candidates,
        "results": [asdict(result) for result in response.results],
    }


def _response_to_csv(response: SearchResponse) -> str:
    output = io.StringIO()
    writer = csv.DictWriter(
        output,
        fieldnames=[
            "score",
            "keyword_score",
            "embedding_score",
            "reranker_score",
            "llm_confidence",
            "title",
            "conference",
            "year",
            "area",
            "keywords",
            "paper_url",
            "code_url",
            "reason",
        ],
    )
    writer.writeheader()
    for result in response.results:
        paper = result.paper
        writer.writerow(
            {
                "score": f"{result.score:.4f}",
                "keyword_score": f"{result.keyword_score:.4f}",
                "embedding_score": f"{result.embedding_score:.4f}",
                "reranker_score": f"{result.reranker_score:.4f}",
                "llm_confidence": f"{result.llm_confidence:.4f}",
                "title": paper.title,
                "conference": paper.conference or "",
                "year": paper.year or "",
                "area": paper.area or "",
                "keywords": "; ".join(paper.keywords),
                "paper_url": paper.url or "",
                "code_url": paper.code_url or "",
                "reason": result.reason,
            }
        )
    return output.getvalue()


if __name__ == "__main__":
    main()
