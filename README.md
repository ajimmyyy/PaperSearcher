# PaperSearcher

Ollama-driven local paper searcher.

Pipeline:

```text
Query understanding -> Retriever -> Reranker -> optional Ollama validation/explanation -> Ranker
```

Query understanding keeps the original user query and may ask the LLM to
generate a small set of search aspects, issues, and keywords. Retriever uses
both the original query and those aspect queries for the first-pass candidate
recall, then merges and de-duplicates results before reranking.

The reranker stage is the preferred Stage 3 path. Ollama should only validate
or explain the reranker top results when precision or readable reasoning is
needed.

Ranking combines only normalized or calibrated features. Raw embedding cosine
scores and raw LLM self-reported confidence should not be directly weighted
together.

## Quick Start

Run the Streamlit app:

```powershell
.venv\Scripts\python.exe -m streamlit run app\streamlit_app.py
```

```python
from papersearcher import PaperSearcher, SearchRequest, SourceConfig

searcher = PaperSearcher(
    llm_model_name="gemma4:e4b",
    embed_model_name="qwen3-embedding:0.6b",
    reranker_model_name="qwen3-reranker-0.6b-q8_0",
    embedding_mode="compact",
)

searcher.load_corpus(SourceConfig(docs_dir="plugins/docs"))

response = searcher.search(
    SearchRequest(
        query="VLM reasoning with tool use",
        conferences=["CVPR"],
        years=[2026],
        candidate_k=200,
        rerank_k=80,
        llm_filter_k=20,
        top_k=10,
        use_query_expansion=True,
    )
)

for result in response.results:
    print(result.score, result.paper.title, result.reason)
```

For a fast local smoke test without Ollama calls:

```python
searcher = PaperSearcher(use_embeddings=False)
searcher.load_corpus(SourceConfig(docs_dir="plugins/docs", max_files=500))
response = searcher.search(
    SearchRequest(query="video understanding", use_llm=False, threshold=0)
)
```

Embedding modes:

- `compact`: embed one short string per paper: title, keywords, area, and abstract/TL;DR.
- `field-aware`: embed title, keywords, abstract/TL;DR, and optional note text separately, then blend weighted similarities.

Corpus loading is optimized with a JSONL cache and multi-threaded Markdown parsing:

```python
SourceConfig(
    docs_dir="plugins/docs",
    use_jsonl_cache=True,
    rebuild_cache=False,
    num_workers=8,
)
```

The generated cache lives under `data/cache/` and is ignored by git.

During search, the Streamlit app shows stage progress and the retained count
after retrieval, reranking, validation, and threshold filtering.

## Docs

- [Architecture](docs/architecture.md)
