import streamlit as st
import time
from paper_searcher import LocalPaperSearcher
from prepare_paper_list import get_paper_list


st.set_page_config(page_title="LLM Paper Searcher", page_icon="🔍", layout="wide")

if 'results' not in st.session_state:
    st.session_state.results = []
if 'title_list' not in st.session_state:
    st.session_state.title_list = []
if 'load_msg' not in st.session_state:
    st.session_state.load_msg = "Select conference and year first"

@st.cache_resource
def get_searcher(llm_name, embed_name):
    """
    Instantiates the backend class and caches it.
    The model is reloaded only if the model names change.
    """
    try:
        return LocalPaperSearcher(llm_name, embed_name)
    except Exception as e:
        return None

with st.sidebar:
    st.header("Paper Source")
    conf_choice = st.selectbox("Conference", ["CVPR", "ICCV", "WACV"])
    year_choice = st.selectbox("Year", ["2025", "2024", "2023", "2022", "2021"])

    if st.button("Load Paper List", type="primary", use_container_width=True):
        with st.spinner(f"fetch {conf_choice} {year_choice} paper..."):
            titles, msg = get_paper_list(conf_choice, year_choice)
            st.session_state.title_list = titles
            st.session_state.load_msg = msg

    st.divider()

    st.header("Model Settings")
    llm_model_name = st.text_input("LLM Model", value="gemma3:4b")
    embed_model_name = st.text_input("Embedding Model", value="qwen3-embedding:0.6b")
    st.divider()
    score_threshold = st.slider("Relevance Threshold", 0.0, 1.0, 0.5)

st.title("LLM Paper Searcher")

searcher = get_searcher(llm_model_name, embed_model_name)
if not searcher:
    st.error(f"Failed to initialize models. Is Ollama running?")
    st.stop()

col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("Data Preview")

    if "✅" in st.session_state.load_msg or "⚡" in st.session_state.load_msg:
        st.success(st.session_state.load_msg)
    elif "❌" in st.session_state.load_msg or "⚠️" in st.session_state.load_msg:
        st.error(st.session_state.load_msg)
    else:
        st.info(st.session_state.load_msg)

    if st.session_state.title_list:
        preview_titles = st.session_state.title_list[:100]
        preview_text = "\n".join(preview_titles)
        if len(st.session_state.title_list) > 100:
            preview_text += f"\n\n... (Total {len(st.session_state.title_list)} papers) ..."
        
        st.text_area("Title Preview (Read-only)", value=preview_text, height=250, disabled=True)

with col2:
    st.subheader("Filter Logic")
    query_input = st.text_input("Enter Logic Keywords", value="[Transformer, LLM] +RAG -Image -Reinforcement")
    
    with st.expander("Syntax Guide"):
        st.markdown("""
        - `[A, B]`: Contains A **OR** B
        - `+Word`: **MUST** contain Word
        - `-Word`: **MUST NOT** contain Word
        """)
    
    start_btn = st.button("Start Analysis", type="primary", use_container_width=True)

if start_btn and st.session_state.title_list:
    st.session_state.results = []
    results_container = st.container()
    
    with st.status("Running two-stage filter...", expanded=True) as status:
        st.write("**Level 1: Title Screening (LLM)**")
        level1_candidates = []
        progress_bar = st.progress(0)
        
        total_papers = len(st.session_state.title_list)
        
        for i, title in enumerate(st.session_state.title_list):
            is_match = searcher.check_relevance(title, query_input, False, title)
            
            if is_match:
                st.write(f"✅ Keep: {title}")
                level1_candidates.append(title)
            
            progress_bar.progress((i + 1) / total_papers)
        
        if not level1_candidates:
            status.update(label="No papers passed the title filter.", state="error")
            st.stop()

        st.write("---")
        st.write(f"**Level 2: Abstract Retrieval & Analysis ({len(level1_candidates)} Candidates)**")
        
        final_results = []
        
        for title in level1_candidates:
            st.write(f"Querying: {title}...")
            
            paper = searcher.fetch_paper(title)
            
            if paper:
                if searcher.check_relevance(paper["summary"], query_input, True, title):
                    score = searcher.get_embedding_score(paper["summary"], query_input)
                    
                    final_results.append({
                        "title": paper["title"],
                        "url": paper["url"],
                        "abstract": paper["summary"],
                        "score": score
                    })
                    st.write(f"**Match!** (Relevance: {score:.2f})")
                else:
                    st.write(f"Abstract mismatch, filtered.")
            else:
                st.warning(f"arXiv, CVF data not found.")
            
            time.sleep(0.5)

        st.session_state.results = final_results
        status.update(label="Analysis Complete!", state="complete", expanded=False)

if st.session_state.results:
    st.divider()

    filtered_results = [r for r in st.session_state.results if r['score'] >= score_threshold]
    filtered_results.sort(key=lambda x: x['score'], reverse=True)

    st.subheader(f"Final Results ({len(filtered_results)} Papers)")

    for res in filtered_results:
        with st.expander(f"[{res['score']:.2f}] {res['title']}"):
            st.markdown(f"[Open on arXiv]({res['url']})")
            st.caption(res['abstract'])
            
elif start_btn and not st.session_state.title_list:
    st.warning("Please Load Paper List first!")
elif start_btn:
    st.info("No papers matched your criteria.")