"""Streamlit interface for the Ollama-driven PaperSearcher."""

from __future__ import annotations

from dataclasses import asdict
import csv
import html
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
from papersearcher import PaperSearcher, SearchRequest, SearchResponse, SearchResult, SourceConfig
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
        st.session_state.pop("last_response", None)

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
            progress_history = st.empty()
            progress_events: dict[str, dict[str, object]] = {}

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
                raw_stage = str(event.get("stage", ""))
                if raw_stage:
                    progress_events[raw_stage] = dict(event)
                    render_progress_history(progress_events, raw_stage, progress_history)

            response = searcher.search(request, progress_callback=update_progress)
            st.session_state.last_response = response
            status.update(label="搜尋完成", state="complete")

    response = st.session_state.get("last_response")
    if response is not None:
        render_results(response, settings["threshold"])


def render_sidebar() -> dict:
    with st.sidebar:
        st.header("資料庫")
        docs_dir = st.text_input(
            "論文資料夾",
            value="plugins/docs",
            help="Markdown 論文資料的根目錄；會以路徑前兩層作為會議與領域分類。",
        )
        max_files_enabled = st.checkbox(
            "限制載入數量",
            value=False,
            help="只載入前 N 個 Markdown 檔，適合快速測試索引與查詢流程。",
        )
        include_note_text = st.checkbox(
            "載入完整筆記內文",
            value=False,
            help="將完整 Markdown 內容放入索引；資料量會變大，通常只有需要全文語意時才開啟。",
        )
        use_jsonl_cache = st.checkbox(
            "使用 JSONL 快取",
            value=True,
            help="優先讀取已解析好的 JSONL，避免每次重新掃描 Markdown。",
        )
        rebuild_cache = st.checkbox(
            "重建 JSONL 快取",
            value=False,
            help="忽略現有快取並重新解析 Markdown；資料夾內容更新後可開啟一次。",
        )
        num_workers = st.slider(
            "Markdown 解析執行緒數",
            1,
            32,
            8,
            help="平行解析 Markdown 的執行緒數；磁碟或 CPU 忙碌時可調低。",
        )
        max_files = None
        if max_files_enabled:
            max_files = st.number_input(
                "最多載入 Markdown 檔案數",
                min_value=100,
                max_value=30000,
                value=2000,
                step=100,
                help="限制本次載入的檔案上限，不會刪除或修改原始資料。",
            )

        st.divider()
        st.header("Ollama")
        llm_model_name = st.text_input(
            "LLM 模型",
            value=DEFAULT_LLM_MODEL,
            help="用於解析需求與語意驗證的 Ollama chat/generate 模型。",
        )
        embed_model_name = st.text_input(
            "Embedding 模型",
            value=DEFAULT_EMBED_MODEL,
            help="用於 query 與論文向量化的 Ollama embedding 模型。",
        )
        reranker_model_name = st.text_input(
            "Reranker 模型",
            value=DEFAULT_RERANKER_MODEL,
            help="用於 Reranker 階段的 Ollama 模型，會對候選論文逐篇輸出 0 到 1 的相關性分數。",
        )
        use_embeddings = st.checkbox(
            "使用 embedding 分數",
            value=False,
            help="將向量相似度納入排序；首次啟用會建立或載入 embedding 索引，速度較慢。",
        )
        embedding_mode = st.selectbox(
            "Embedding 模式",
            options=["compact", "field-aware"],
            index=0,
            help="compact 會將 title、keywords、area、abstract 串接後 embed 一次；field-aware 會分欄位 embed 後加權融合。",
        )
        use_llm = st.checkbox(
            "使用 Ollama 語意篩選",
            value=True,
            help="讓 LLM 對 Top-K 候選做最終相關性判斷；關閉後只使用關鍵字、embedding 與 reranker 分數。",
        )

        st.divider()
        st.header("搜尋設定")
        use_query_expansion = st.checkbox(
            "Use LLM search aspects",
            value=True,
            help="Generate a few focused retrieval aspects. The original query is always kept with the highest weight.",
        )
        query_expansion_k = st.slider(
            "Search aspects",
            0,
            6,
            4,
            step=1,
            help="Maximum number of LLM-generated aspects used during first-pass retrieval.",
        )
        candidate_k = st.slider(
            "初始候選數",
            20,
            500,
            120,
            step=20,
            help="Stage 1 從全資料庫召回的候選數；越大越不容易漏掉，但後續處理越慢。",
        )
        rerank_k = st.slider(
            "Reranker 保留 Top-K",
            10,
            300,
            80,
            step=10,
            help="Stage 2 重排後保留給下一階段的候選數；通常小於初始候選數。",
        )
        llm_filter_k = st.slider(
            "Ollama 驗證 Top-K",
            5,
            100,
            20,
            step=5,
            help="Stage 3 交給 LLM 驗證的候選數；越大越準但 Ollama 呼叫越久。",
        )
        top_k = st.slider(
            "顯示結果數",
            5,
            100,
            20,
            step=5,
            help="搜尋時最多保留的最終結果數；改變此值需要重新按搜尋才會生效。",
        )
        threshold = st.slider(
            "分數門檻",
            0.0,
            1.0,
            0.2,
            step=0.05,
            help="只篩選目前畫面與下載內容，不會重新搜尋，也不會清除既有結果。",
        )
        require_abstract = st.checkbox(
            "必須有摘要或 TL;DR",
            value=False,
            help="排除沒有摘要、TL;DR 或筆記摘要的論文；適合只想看資訊較完整的結果。",
        )
        load_requested = st.button(
            "載入資料庫",
            type="primary",
            use_container_width=True,
            help="依照目前資料庫與模型設定載入索引；資料來源或模型改變後需要重新載入。",
        )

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
        "use_query_expansion": use_query_expansion,
        "query_expansion_k": query_expansion_k,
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
                help="依照資料夾路徑中的會議層級過濾；留空表示不限制會議。",
            )
        with filter_cols[1]:
            years = st.multiselect(
                "年份",
                options=available_years(stats.conferences),
                default=[],
                placeholder="全部年份",
                help="從會議資料夾名稱中偵測年份後過濾；留空表示不限制年份。",
            )
        with filter_cols[2]:
            areas = st.multiselect(
                "領域",
                options=stats.areas,
                default=[],
                placeholder="全部領域",
                format_func=format_category_label,
                help="依照資料夾路徑中的領域層級過濾；留空表示不限制領域。",
            )

        with st.expander("查詢語法"):
            st.markdown(
                """
`+rag` 表示論文語意上必須包含 RAG。

`-robotics` 表示排除 robotics 相關論文。

`[RAG, retrieval augmented generation]` 表示群組內任一概念命中即可。
                """.strip()
            )

        submitted = st.form_submit_button(
            "搜尋",
            type="primary",
            use_container_width=True,
            help="使用目前查詢文字、分類條件與搜尋設定執行一次搜尋。",
        )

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
        threshold=0.0,
        require_abstract=settings["require_abstract"],
        use_llm=settings["use_llm"],
        use_query_expansion=settings["use_query_expansion"],
        query_expansion_k=settings["query_expansion_k"],
    )


def render_results(response: SearchResponse, threshold: float) -> None:
    visible_results = [result for result in response.results if result.score >= threshold]
    rejected_results = getattr(response, "rejected_results", [])
    render_search_aspects(response)

    st.subheader(f"搜尋結果：{len(visible_results)} / {len(response.results)}")
    st.caption(
        f"已搜尋 {response.total_papers:,} 篇論文，"
        f"並重排 {response.candidates:,} 篇候選；"
        f"目前分數門檻為 {threshold:.2f}。"
    )

    if not response.results:
        st.info("目前查詢沒有符合的論文。")
    elif not visible_results:
        st.info("目前查詢與分數門檻下沒有符合的論文。")
    else:
        export_cols = st.columns([1, 1, 4])
        export_cols[0].download_button(
            "下載 JSON",
            data=json.dumps(
                _response_to_dict(response, visible_results),
                ensure_ascii=False,
                indent=2,
            ),
            file_name="papersearcher_results.json",
            mime="application/json",
            use_container_width=True,
            help="下載目前分數門檻下可見的結果。",
        )
        export_cols[1].download_button(
            "下載 CSV",
            data=_response_to_csv(response, visible_results),
            file_name="papersearcher_results.csv",
            mime="text/csv",
            use_container_width=True,
            help="下載目前分數門檻下可見的結果。",
        )

        for idx, result in enumerate(visible_results, start=1):
            render_result_expander(
                result,
                idx,
                expanded=idx <= 3,
                reason_label="符合原因",
            )

    render_rejected_results(response, rejected_results)


def render_search_aspects(response: SearchResponse) -> None:
    aspects = getattr(response, "search_aspects", [])
    if not aspects:
        return
    with st.expander("LLM search aspects", expanded=False):
        for aspect in aspects:
            keywords = ", ".join(aspect.keywords)
            suffix = f" | {keywords}" if keywords else ""
            st.caption(f"{aspect.name} ({aspect.weight:.2f})")
            st.code(f"{aspect.query}{suffix}", language="text")


def render_rejected_results(
    response: SearchResponse,
    rejected_results: list[SearchResult],
) -> None:
    if not rejected_results:
        return

    st.divider()
    with st.expander(f"Ollama 篩掉的論文：{len(rejected_results)}", expanded=False):
        st.caption("這些論文通過前面召回與重排，但被 Ollama 判定為不符合需求。")
        export_cols = st.columns([1, 1, 4])
        export_cols[0].download_button(
            "下載篩掉 JSON",
            data=json.dumps(
                _response_to_dict(response, rejected_results),
                ensure_ascii=False,
                indent=2,
            ),
            file_name="papersearcher_rejected_results.json",
            mime="application/json",
            use_container_width=True,
            help="下載被 Ollama 判定為不符合的候選論文。",
        )
        export_cols[1].download_button(
            "下載篩掉 CSV",
            data=_response_to_csv(response, rejected_results),
            file_name="papersearcher_rejected_results.csv",
            mime="text/csv",
            use_container_width=True,
            help="下載被 Ollama 判定為不符合的候選論文。",
        )

        for idx, result in enumerate(rejected_results, start=1):
            render_result_expander(
                result,
                idx,
                expanded=False,
                reason_label="篩掉原因",
            )


def render_result_expander(
    result: SearchResult,
    idx: int,
    expanded: bool,
    reason_label: str,
) -> None:
    paper = result.paper
    heading = f"{idx}. [{result.score:.2f}] {paper.title}"
    with st.expander(heading, expanded=expanded):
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
        st.write(f"**{reason_label}：** {result.reason or 'Ollama 未提供原因。'}")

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


def render_progress_history(
    events: dict[str, dict[str, object]],
    current_stage: str,
    placeholder,
) -> None:
    rows = []
    for stage, event in events.items():
        label = _progress_stage_label(stage)
        current = int(event.get("current", 0) or 0)
        total = int(event.get("total", 0) or 0)
        kept = int(event.get("kept", 0) or 0)
        message = html.escape(_progress_message(stage, event))
        color = "inherit" if stage == current_stage else "#8a8a8a"
        weight = "600" if stage == current_stage else "400"
        rows.append(
            "<div style='"
            f"color:{color};font-weight:{weight};padding:2px 0;"
            "'>"
            f"{html.escape(label)}：{message} "
            f"<span style='opacity:.85'>(已處理 {current:,} / {total:,}，保留 {kept:,})</span>"
            "</div>"
        )
    placeholder.markdown("\n".join(rows), unsafe_allow_html=True)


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


def _progress_message(stage: str, event: dict[str, object]) -> str:
    message = str(event.get("message", "") or "").strip()
    if message and not _looks_mojibake(message):
        return message
    defaults = {
        "start": "開始解析查詢",
        "retrieval": "第一階段召回完成",
        "scoring": "正在計算候選分數",
        "rerank": "Reranker 正在重排候選論文",
        "llm_unavailable": "Ollama 不可用，改用 retrieval-only",
        "llm_validation": "正在進行 LLM 驗證",
        "final_filter": "正在套用分數門檻",
        "complete": "搜尋完成",
    }
    return defaults.get(stage, message)


def _looks_mojibake(text: str) -> bool:
    markers = ("�", "", "", "", "摰", "蝚", "甇", "嚗", "銝")
    return any(marker in text for marker in markers)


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


def _response_to_dict(response: SearchResponse, results: list[SearchResult]) -> dict:
    return {
        "query": response.query,
        "search_aspects": [asdict(aspect) for aspect in getattr(response, "search_aspects", [])],
        "total_papers": response.total_papers,
        "candidates": response.candidates,
        "results": [asdict(result) for result in results],
    }


def _response_to_csv(response: SearchResponse, results: list[SearchResult]) -> str:
    output = io.StringIO()
    writer = csv.DictWriter(
        output,
        fieldnames=[
            "score",
            "keyword_score",
            "embedding_score",
            "reranker_score",
            "llm_confidence",
            "llm_decision",
            "title",
            "conference",
            "year",
            "area",
            "keywords",
            "matched_concepts",
            "paper_url",
            "code_url",
            "reason",
        ],
    )
    writer.writeheader()
    for result in results:
        paper = result.paper
        writer.writerow(
            {
                "score": f"{result.score:.4f}",
                "keyword_score": f"{result.keyword_score:.4f}",
                "embedding_score": f"{result.embedding_score:.4f}",
                "reranker_score": f"{result.reranker_score:.4f}",
                "llm_confidence": f"{result.llm_confidence:.4f}",
                "llm_decision": result.llm_decision,
                "title": paper.title,
                "conference": paper.conference or "",
                "year": paper.year or "",
                "area": paper.area or "",
                "keywords": "; ".join(paper.keywords),
                "matched_concepts": "; ".join(result.matched_concepts),
                "paper_url": paper.url or "",
                "code_url": paper.code_url or "",
                "reason": result.reason,
            }
        )
    return output.getvalue()


if __name__ == "__main__":
    main()
