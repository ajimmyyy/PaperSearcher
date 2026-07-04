# PaperSearcher

Ollama-driven local paper searcher.

## Quick Start

Run the Streamlit app:

```powershell
.venv\Scripts\python.exe -m streamlit run app\streamlit_app.py
```

```python
from papersearcher import PaperSearcher, SearchRequest, SourceConfig

searcher = PaperSearcher(
    llm_model_name="gemma3:4b",
    embed_model_name="nomic-embed-text",
)

searcher.load_corpus(SourceConfig(docs_dir="plugins/docs"))

response = searcher.search(
    SearchRequest(
        query="VLM reasoning with tool use",
        conferences=["CVPR"],
        years=[2026],
        top_k=10,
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

## Docs

- [Architecture](docs/architecture.md)
