"""Streamlit interface for the Ollama-driven PaperSearcher."""

from __future__ import annotations

from dataclasses import asdict
import csv
import io
import json
from pathlib import Path
import re

import streamlit as st

from papersearcher.defaults import (
    DEFAULT_EMBED_MODEL,
    DEFAULT_LLM_MODEL,
    DEFAULT_RERANKER_MODEL,
)
from papersearcher import PaperSearcher, SearchRequest, SearchResponse, SourceConfig
from papersearcher.data_sources import MarkdownPaperSource


DEFAULT_QUERY = (
    "我想找和自動駕駛語意分割相關的論文"
)


st.set_page_config(
    page_title="論文搜尋器",
    page_icon="PS",
    layout="wide",
    initial_sidebar_state="expanded",
)


def main() -> None:
    st.title("論文搜尋器")

    settings = render_sidebar()

    settings_key = (
        settings["llm_model_name"],
        settings["embed_model_name"],
        settings["reranker_model_name"],
        settings["use_embeddings"],
        settings["embedding_mode"],
        settings["include_note_text"],
        settings["use_jsonl_cache"],
        settings["rebuild_cache"],
        settings["num_workers"],
        settings["docs_dir"],
        settings["max_files"],
    )

    if settings["load_requested"]:
        papers, stats = get_loaded_corpus(
            docs_dir=settings["docs_dir"],
            include_note_text=settings["include_note_text"],
            max_files=settings["max_files"],
            use_jsonl_cache=settings["use_jsonl_cache"],
            rebuild_cache=settings["rebuild_cache"],
            num_workers=settings["num_workers"],
        )
        searcher = get_configured_searcher(
            llm_model_name=settings["llm_model_name"],
            embed_model_name=settings["embed_model_name"],
            reranker_model_name=settings["reranker_model_name"],
            use_embeddings=settings["use_embeddings"],
            embedding_mode=settings["embedding_mode"],
        )
        searcher.load_records(papers, stats)
        st.session_state.searcher = searcher
        st.session_state.searcher_settings_key = settings_key

    searcher = st.session_state.get("searcher")
    if searcher is None:
        st.info("請先在左側載入論文資料庫，然後開始搜尋。")
        st.stop()

    if st.session_state.get("searcher_settings_key") != settings_key:
        st.warning("資料庫或模型設定已變更，請點擊「載入資料庫」套用新設定。")

    stats = searcher.stats

    render_corpus_summary(stats)
    request = render_search_form(stats, settings)

    if request:
        with st.status("正在搜尋論文", expanded=True) as status:
            progress_bar = st.progress(0.0)
            progress_text = st.empty()
            progress_metrics = st.empty()

            def update_progress(event: dict[str, object]) -> None:
                percent = float(event.get("percent", 0.0))
                progress_bar.progress(min(1.0, max(0.0, percent)))
                progress_text.write(str(event.get("message", "")))
                current = int(event.get("current", 0) or 0)
                total = int(event.get("total", 0) or 0)
                kept = int(event.get("kept", 0) or 0)
                stage = _progress_stage_label(str(event.get("stage", "")))
                with progress_metrics.container():
                    cols = st.columns(4)
                    cols[0].metric("目前階段", stage)
                    cols[1].metric("已處理", f"{current:,}")
                    cols[2].metric("總數", f"{total:,}")
                    cols[3].metric("目前保留", f"{kept:,}")

            response = searcher.search(request, progress_callback=update_progress)
            status.update(label="搜尋完成", state="complete")
        render_results(response)


def render_sidebar() -> dict:
    with st.sidebar:
        st.header("資料庫")
        docs_dir = st.text_input("論文資料夾", value="plugins/docs")
        max_files_enabled = st.checkbox("限制載入數量", value=False)
        include_note_text = st.checkbox(
            "載入完整筆記內文",
            value=False,
            help="只有在 field-aware embedding 需要使用 note_text 時才需要開啟。",
        )
        use_jsonl_cache = st.checkbox("使用 JSONL 快取", value=True)
        rebuild_cache = st.checkbox("重建 JSONL 快取", value=False)
        num_workers = st.slider("Markdown 解析執行緒數", 1, 32, 8)
        max_files = None
        if max_files_enabled:
            max_files = st.number_input(
                "最多載入 Markdown 檔案數",
                min_value=100,
                max_value=30000,
                value=2000,
                step=100,
            )

        st.divider()
        st.header("Ollama")
        llm_model_name = st.text_input("LLM 模型", value=DEFAULT_LLM_MODEL)
        embed_model_name = st.text_input("Embedding 模型", value=DEFAULT_EMBED_MODEL)
        reranker_model_name = st.text_input(
            "Reranker 模型",
            value=DEFAULT_RERANKER_MODEL,
            help="預留給未來 cross-encoder reranker 使用。目前 reranker 使用 normalized embedding + keyword score。",
        )
        use_embeddings = st.checkbox("使用 embedding 分數", value=False)
        embedding_mode = st.selectbox(
            "Embedding 模式",
            options=["compact", "field-aware"],
            index=0,
            help="compact 會將 title、keywords、area、abstract 串接後 embed 一次；field-aware 會分欄位 embed 後加權融合。",
        )
        use_llm = st.checkbox("使用 Ollama 語意篩選", value=True)

        st.divider()
        st.header("搜尋設定")
        candidate_k = st.slider("初始候選數", 20, 500, 120, step=20)
        rerank_k = st.slider("Reranker 保留 Top-K", 10, 300, 80, step=10)
        llm_filter_k = st.slider("Ollama 驗證 Top-K", 5, 100, 20, step=5)
        top_k = st.slider("顯示結果數", 5, 100, 20, step=5)
        threshold = st.slider("分數門檻", 0.0, 1.0, 0.2, step=0.05)
        require_abstract = st.checkbox("必須有摘要或 TL;DR", value=False)
        load_requested = st.button("載入資料庫", type="primary", use_container_width=True)

    return {
        "docs_dir": docs_dir,
        "include_note_text": include_note_text,
        "use_jsonl_cache": use_jsonl_cache,
        "rebuild_cache": rebuild_cache,
        "num_workers": num_workers,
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


@st.cache_data(show_spinner="正在載入論文資料庫...")
def get_loaded_corpus(
    docs_dir: str,
    include_note_text: bool,
    max_files: int | None,
    use_jsonl_cache: bool,
    rebuild_cache: bool,
    num_workers: int,
):
    source = MarkdownPaperSource(
        SourceConfig(
            docs_dir=docs_dir,
            include_note_text=include_note_text,
            max_files=max_files,
            use_jsonl_cache=use_jsonl_cache,
            rebuild_cache=rebuild_cache,
            num_workers=num_workers,
        )
    )
    return source.load()


@st.cache_resource(show_spinner="正在初始化搜尋後端...")
def get_configured_searcher(
    llm_model_name: str,
    embed_model_name: str,
    reranker_model_name: str,
    use_embeddings: bool,
    embedding_mode: str,
) -> PaperSearcher:
    return PaperSearcher(
        llm_model_name=llm_model_name,
        embed_model_name=embed_model_name,
        reranker_model_name=reranker_model_name,
        use_embeddings=use_embeddings,
        embedding_mode=embedding_mode,
    )


def render_corpus_summary(stats) -> None:
    cols = st.columns(4)
    cols[0].metric("論文數", f"{stats.total_papers:,}")
    cols[1].metric("會議數", f"{len(stats.conferences):,}")
    cols[2].metric("領域數", f"{len(stats.areas):,}")
    cols[3].metric("來源", Path(stats.source).as_posix())


def render_search_form(stats, settings: dict) -> SearchRequest | None:
    with st.form("paper_search_form", clear_on_submit=False):
        query = st.text_area(
            "描述你的需求",
            value=DEFAULT_QUERY,
            height=120,
            help="可以直接使用自然語言，也支援 +term、-term、[A, B] 這類條件語法。",
        )

        filter_cols = st.columns(3)
        with filter_cols[0]:
            conferences = st.multiselect(
                "會議",
                options=stats.conferences,
                default=[],
                placeholder="全部會議",
                format_func=format_category_label,
            )
        with filter_cols[1]:
            years = st.multiselect(
                "年份",
                options=available_years(stats.conferences),
                default=[],
                placeholder="全部年份",
            )
        with filter_cols[2]:
            areas = st.multiselect(
                "領域",
                options=stats.areas,
                default=[],
                placeholder="全部領域",
                format_func=format_category_label,
            )

        with st.expander("查詢語法"):
            st.markdown(
                """
`+rag` 表示論文語意上必須包含 RAG。

`-robotics` 表示排除 robotics 相關論文。

`[RAG, retrieval augmented generation]` 表示群組內任一概念命中即可。
                """.strip()
            )

        submitted = st.form_submit_button("搜尋", type="primary", use_container_width=True)

    if not submitted:
        return None

    if not query.strip():
        st.warning("請先輸入搜尋需求。")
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
    st.subheader(f"搜尋結果：{len(response.results)}")
    st.caption(
        f"已搜尋 {response.total_papers:,} 篇論文，"
        f"並重排 {response.candidates:,} 篇候選。"
    )

    if not response.results:
        st.info("目前查詢與分數門檻下沒有符合的論文。")
        return

    export_cols = st.columns([1, 1, 4])
    export_cols[0].download_button(
        "下載 JSON",
        data=json.dumps(_response_to_dict(response), ensure_ascii=False, indent=2),
        file_name="papersearcher_results.json",
        mime="application/json",
        use_container_width=True,
    )
    export_cols[1].download_button(
        "下載 CSV",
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
            meta_cols[0].metric("關鍵字", f"{result.keyword_score:.2f}")
            meta_cols[1].metric("Embedding", f"{result.embedding_score:.2f}")
            meta_cols[2].metric("Reranker", f"{result.reranker_score:.2f}")
            meta_cols[3].metric("LLM", f"{result.llm_confidence:.2f}")
            meta_cols[4].metric("判斷", result.llm_decision)
            meta_cols[5].metric("年份", str(paper.year or "-"))

            st.write(f"**會議：** {paper.conference or '-'}")
            st.write(f"**領域：** {paper.area or '-'}")

            if paper.keywords:
                st.write("**關鍵字：** " + ", ".join(paper.keywords))
            if result.matched_concepts:
                st.write("**命中概念：** " + ", ".join(result.matched_concepts))
            if result.reason:
                st.write("**符合原因：** " + result.reason)

            summary = paper.abstract or paper.note_text
            if summary:
                st.caption(summary)

            link_cols = st.columns(3)
            if paper.url:
                link_cols[0].link_button("論文", paper.url, use_container_width=True)
            if paper.code_url:
                link_cols[1].link_button("程式碼", paper.code_url, use_container_width=True)
            if paper.local_path:
                link_cols[2].code(paper.local_path)


def _progress_stage_label(stage: str) -> str:
    labels = {
        "start": "初始化",
        "retrieval": "召回",
        "scoring": "計分",
        "rerank": "重排",
        "llm_unavailable": "LLM 不可用",
        "llm_validation": "LLM 驗證",
        "final_filter": "門檻篩選",
        "complete": "完成",
    }
    return labels.get(stage, stage or "-")


def available_years(conferences: list[str]) -> list[int]:
    years = set()
    for conference in conferences:
        for match in re.findall(r"20\d{2}", conference):
            years.add(int(match))
    return sorted(years, reverse=True)


def format_category_label(value: str) -> str:
    label = value.replace("_", " ").replace("-", " ").strip()
    label = re.sub(r"([A-Za-z]+)\s*(20\d{2})$", r"\1 \2", label)
    special_labels = {
        "aaai": "AAAI",
        "acl": "ACL",
        "ai": "AI",
        "cvpr": "CVPR",
        "eccv": "ECCV",
        "iccv": "ICCV",
        "iclr": "ICLR",
        "icml": "ICML",
        "llm": "LLM",
        "neurips": "NeurIPS",
        "rag": "RAG",
        "vlm": "VLM",
    }
    return " ".join(
        special_labels.get(part.lower(), part.capitalize())
        for part in label.split()
    )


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
