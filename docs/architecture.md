# Ollama Paper Searcher Architecture

## 目標

建立一個由 Ollama 驅動的本地論文搜尋器。使用者用自然語言描述研究需求，系統將需求轉換成可執行的搜尋條件，從本地或外部論文資料來源中找出候選論文，再由 Ollama 進行語意篩選、排序與理由生成。

系統主體分為兩個部分：

- `app`: 使用者介面與互動流程。
- `papersearcher`: 論文資料讀取、索引、檢索、Ollama 推理與排序核心。

## 使用場景

### 1. 研究者尋找特定方向論文

使用者輸入：

```text
我想找使用 RAG 或 retrieval-augmented generation 改善 long-context LLM reasoning 的論文，
希望是 ACL、ICLR、NeurIPS 近兩年的工作，不要純 benchmark。
```

系統行為：

1. App 收集需求、年份、會議、數量上限、是否需要 abstract。
2. PaperSearcher 將需求解析成 structured intent。
3. Retriever 用原始 query 與 LLM 產生的少數搜尋面向共同找出候選論文。
4. Ollama reranker 判斷每篇論文是否符合需求。
5. App 顯示排序結果、符合理由、排除理由與 paper link。

### 2. 使用者用硬條件縮小搜尋

使用者輸入：

```text
+multimodal +reasoning -robotics -medical
```

系統行為：

1. Query parser 保留 `+` must-have 與 `-` must-not 條件。
2. Hard filter 先排除不可能符合的論文。
3. Ollama 只處理通過初篩的候選，降低延遲。
4. 結果依 embedding score 與 LLM relevance score 混合排序。

### 3. 使用者不知道精確關鍵字

使用者輸入：

```text
我想找讓 VLM 更會看圖表、文件、UI 的方法，尤其是會用工具或多步推理的。
```

系統行為：

1. Intent extractor 產生少數搜尋面向：chart reasoning、document VQA、GUI agent、tool use、multi-step reasoning。
2. Retriever 同時用原始 query 與這些面向查詢產生候選。
3. Ollama 對候選進行保守判斷。
4. 結果標示命中的概念群，而不是只顯示 keyword match。

### 4. 快速瀏覽會議中的相關論文

使用者選擇 `CVPR2026`，輸入：

```text
找和 token pruning、efficient VLM inference、visual token sparsification 有關的論文。
```

系統行為：

1. Data source 限制在指定會議資料夾。
2. 使用 title、keywords、area、abstract/note 摘要進行召回。
3. Ollama 對 top-K 候選做精篩。
4. App 提供 conference、area、score、reason、link 與原始摘要。

## 高階架構

```text
User
  |
  v
App
  |-- query input
  |-- filters: conference/year/area/top_k/model/threshold
  |-- result display
  |
  v
PaperSearcher
  |-- QueryParser
  |-- DataSource
  |-- IndexStore
  |-- Retriever
  |-- Reranker
  |-- OllamaFilter
  |-- Ranker
  |-- ResultFormatter
  |
  v
Local paper corpus / plugins/docs / cached indexes
```

## 模組責任

### App

App 負責使用者體驗，不直接處理搜尋邏輯。

主要職責：

- 提供搜尋輸入框與進階篩選。
- 選擇 Ollama LLM model 與 embedding model。
- 顯示資料載入狀態與候選數。
- 顯示搜尋進度，例如 retrieval、LLM filtering、reranking。
- 顯示結果列表、符合理由、分數、metadata、連結。
- 支援重新搜尋、調整 threshold、匯出結果。

建議技術：

- MVP 使用 Streamlit。
- 若後續需要多人使用，可改為 FastAPI + React/Vue。

### PaperSearcher

PaperSearcher 是核心服務層。App 只呼叫它，不知道內部使用哪些資料來源或模型。

建議公開介面：

```python
class PaperSearcher:
    def load_corpus(self, source_config: SourceConfig) -> CorpusStats:
        ...

    def search(self, request: SearchRequest) -> SearchResponse:
        ...

    def explain(self, paper_id: str, query: str) -> PaperExplanation:
        ...
```

核心子模組：

- `QueryParser`: 將自然語言與 `+/-/[A,B]` 語法轉成 structured intent，並保留原始 query 作為最高權重召回訊號。
- `DataSource`: 讀取論文資料，例如 `plugins/docs` Markdown、外部 paper list、arXiv metadata。
- `IndexStore`: 管理 metadata index、embedding cache、全文/摘要欄位。
- `Retriever`: 用原始 query、少數 LLM 搜尋面向、keyword、metadata、embedding 做第一階段召回，合併並去重候選。
- `Reranker`: 對 Retriever 召回的候選做第二階段重排，可使用 embedding cosine 或真正的 cross-encoder reranker。
- `OllamaFilter`: 使用本地 LLM 對 reranker top-N 做最終語意驗證與理由生成。
- `Ranker`: 結合 retriever score、reranker score、LLM confidence、metadata boost 排序。
- `ResultFormatter`: 產生 App 可直接渲染的結果。

## 資料模型

### PaperRecord

```python
@dataclass
class PaperRecord:
    id: str
    title: str
    abstract: str | None
    note_text: str | None
    conference: str | None
    year: int | None
    area: str | None
    keywords: list[str]
    tags: list[str]
    url: str | None
    local_path: str | None
```

### SearchRequest

```python
@dataclass
class SearchRequest:
    query: str
    conferences: list[str] | None = None
    years: list[int] | None = None
    areas: list[str] | None = None
    top_k: int = 30
    candidate_k: int = 200
    rerank_k: int = 80
    llm_filter_k: int = 20
    threshold: float = 0.5
    require_abstract: bool = False
    explain: bool = True
    use_reranker: bool = True
    use_llm: bool = True
    use_query_expansion: bool = False
    query_expansion_k: int = 4
```

### SearchResult

```python
@dataclass
class SearchResult:
    paper: PaperRecord
    score: float
    embedding_score: float
    keyword_score: float
    reranker_score: float
    llm_confidence: float
    llm_decision: str
    reason: str
    matched_concepts: list[str]
```

## 搜尋流程

### Stage 0: Corpus loading

1. 掃描 `plugins/docs` 或外部來源。
2. 解析 Markdown frontmatter。
3. 萃取 title、conference、area、keywords、tags、abstract/TL;DR。
4. 建立 `PaperRecord`。
5. 將 embedding 寫入 cache，避免每次重新計算。

### Stage 1: Query understanding

Ollama 將使用者描述轉成 structured intent。這一階段不取代原始 query，而是補出少數可控的搜尋面向，讓模糊需求能有較高 recall：

```json
{
  "topic": "RAG for long-context LLM reasoning",
  "must_have": ["retrieval augmented generation", "reasoning"],
  "must_not": ["benchmark-only"],
  "concept_groups": [
    ["RAG", "retrieval augmented generation", "retrieval enhanced generation"],
    ["long-context", "long document", "extended context"]
  ],
  "search_aspects": [
    {
      "name": "retrieval-augmented reasoning",
      "query": "retrieval augmented generation reasoning long-context LLM",
      "keywords": ["RAG", "reasoning", "long-context"],
      "weight": 0.9
    },
    {
      "name": "long-document question answering",
      "query": "long document QA retrieval enhanced generation",
      "keywords": ["long document", "QA", "retrieval enhanced generation"],
      "weight": 0.7
    }
  ],
  "preferred_venues": ["ACL", "ICLR", "NeurIPS"],
  "preferred_years": [2025, 2026]
}
```

MVP 可先用 rule-based parser 加上現有 prompt，後續再要求 Ollama 輸出 JSON。搜尋面向建議限制在 3-6 個，避免擴展太散；原始 query 永遠保留，且權重高於 LLM 產生的面向。

### Stage 2: Candidate retrieval

使用便宜方法先召回候選。召回輸入由原始 query 與少數搜尋面向組成：

- metadata filter: conference、year、area。
- keyword match: title、keywords、tags。
- embedding similarity: original query / aspect query vs title + keywords + abstract/note。
- optional BM25/full-text: 對 note text 或 abstract 建索引。

每個 retrieval query 都可產生一批候選，之後依 paper id 合併去重，保留最佳召回分數或加權融合分數，再輸出 top `candidate_k` 篇候選交給 reranker。這一層應盡量便宜、可 cache，目標是高 recall，而不是最終精準排序。

### Stage 3: Reranking

Reranker 負責把 Stage 2 的候選重新排序，讓最相關的論文排到前面。它比逐篇 LLM filtering 更適合處理較大的候選集合。

建議支援兩種 reranker：

- **Embedding reranker**: 使用 query embedding 與 paper embedding cosine similarity。實作簡單、速度快、容易 cache，是 MVP 預設方案。
- **Cross-encoder reranker**: 使用真正的 reranker model 對 `(query, paper text)` 輸出 relevance score。精度通常較好，但推理成本較高，可作為進階模式。

Reranker 輸出 top `rerank_k`，再交給後續排名或 LLM 驗證。

### Stage 4: Optional Ollama semantic validation

Ollama 不應處理所有候選；它只處理 reranker top-N，用於「保守判斷」與「產生可讀理由」。對每篇 top paper 建構短 prompt，只放必要資訊：

```text
User need:
{query}

Paper:
Title: {title}
Venue: {conference} {year}
Area: {area}
Keywords: {keywords}
Abstract or TL;DR: {summary}

Return JSON:
{
  "decision": "YES" | "NO",
  "confidence": 0.0-1.0,
  "reason": "short reason",
  "matched_concepts": []
}
```

原則：

- 對 must-not 條件採保守判斷。
- 資訊不足時降低 confidence。
- 只讓 Ollama 看 reranker top-N，避免全 corpus 或大量候選逐篇推理太慢。
- 快速搜尋模式可以關閉 Ollama，只使用 Retriever + Reranker。
- 精準搜尋模式使用 Retriever + Reranker + OllamaFilter。

### Stage 5: Ranking

不同訊號不能直接相加。Embedding cosine similarity 通常落在約 `0.3-0.9` 的窄區間；LLM confidence 則是模型自報的 `0.0-1.0`，不一定校準。若直接加權，某個訊號可能因尺度或分布差異主導排序。

所有 ranking features 必須先轉成同一尺度的 calibrated score：

- `keyword_score_norm`: 對候選集合做 min-max、log scaling 或 percentile normalization。
- `embedding_score_norm`: 對同一次 query 的候選 embedding cosine 做 min-max 或 z-score + sigmoid。不要直接使用 raw cosine。
- `reranker_score_norm`: 若是 cross-encoder logits，需 sigmoid 或 per-query normalization；若是 embedding reranker，同樣使用 normalized cosine。
- `llm_confidence_calibrated`: LLM 自報 confidence 只能視為弱訊號。建議用離散 mapping、歷史校準，或只作 gating。
- `recency_or_venue_boost_norm`: 固定在小範圍，例如 `0.0-1.0`，且權重保持低。

建議排序分數使用 normalized features：

```text
final_score =
  0.35 * reranker_score_norm +
  0.30 * llm_confidence_calibrated +
  0.20 * embedding_score_norm +
  0.10 * keyword_score_norm +
  0.05 * recency_or_venue_boost_norm
```

MVP 可先用：

```text
final_score = 0.7 * reranker_score_norm + 0.3 * keyword_score_norm
```

若啟用 Ollama validation：

```text
final_score =
  0.55 * reranker_score_norm +
  0.25 * llm_confidence_calibrated +
  0.20 * keyword_score_norm
```

LLM confidence 的建議處理：

- 第一版可採離散校準：`YES + high confidence -> 1.0`、`YES + medium -> 0.7`、`YES + low -> 0.4`、`NO -> 0.0`。
- 若模型只輸出 `YES/NO`，可把 LLM 當 gating，不放入 final score。
- 若使用者累積人工回饋，可用驗證集把 LLM confidence 做 isotonic regression 或 temperature scaling。
- UI 應分開顯示 raw score 與 normalized/calibrated score，避免使用者誤解。

### Stage 6: Result presentation

每筆結果顯示：

- Title
- Conference / year / area
- Score
- Why matched
- Matched concepts
- Abstract or TL;DR
- Local note link 或 external URL

## Ollama 角色分工

建議至少使用兩類模型：

- LLM model: 負責 intent extraction、少數搜尋面向產生、semantic filtering、reason generation。
- Embedding model: 負責向量召回與相似度排序。
- Reranker model: 負責對 Retriever 候選重排。MVP 可先用 embedding cosine；進階版可接 bge-reranker、jina-reranker、qwen reranker 等 cross-encoder 類模型。

範例設定：

```text
LLM model: gemma4:e4b
Embedding model: qwen3-embedding:0.6b
Reranker model: qwen3-reranker-0.6b-q8_0
```

Ollama 只應處理「需要語意判斷」的階段；大量掃描、解析、cache、向量比對應由 Python 完成。

## App 頁面設計

### Sidebar

- Data source: local `plugins/docs`、paper list、custom folder。
- Conference selector。
- Year selector。
- Area selector。
- LLM model。
- Embedding model。
- Candidate K。
- Result threshold。
- Require abstract。

### Main panel

- Natural language search box。
- Advanced logic syntax guide。
- Search progress。
- Result list。
- Result detail expander。
- Export button: Markdown/CSV/JSON。

### Result card

```text
[0.83] Paper Title
CVPR 2026 / VLM Reasoning

Why matched:
This paper studies multi-step visual reasoning with tool-assisted VLMs,
which matches the user's request for tool use and reasoning.

Matched concepts:
VLM reasoning, tool use, multi-step reasoning

Links:
Local note / Paper / Code
```

## 與現有 old/ 雛形的對應

目前 `old/paper_searcher.py` 已有：

- `ChatOllama`
- `OllamaEmbeddings`
- semantic YES/NO filter
- embedding cosine score
- `+term` / `-term` 初步 hard filter

目前 `old/app.py` 已有：

- Streamlit UI
- model settings
- conference/year selector
- two-stage title -> abstract filtering
- score threshold

需要修正或重構的點：

- `old/app.py` import `LocalPaperSearcher`，但 `old/paper_searcher.py` 定義的是 `PaperSearcher`。
- result filtering 使用 `r['has_abstract']`，但 final result 目前沒有寫入 `has_abstract`。
- `prepare_paper_list.py` 在目前根目錄未看到，資料來源需要重新定義或補齊。
- strict filter 目前只支援簡單 `+word` / `-word`，尚未完整支援 `[A, B]` concept group。
- LLM filter 目前只回傳 YES/NO，建議改為 JSON，方便排序與解釋。

## 建議目錄結構

```text
papersearcher/
  __init__.py
  models.py
  query_parser.py
  data_sources/
    __init__.py
    markdown_source.py
    paper_list_source.py
  index_store.py
  retriever.py
  reranker.py
  ollama_filter.py
  ranker.py
  service.py

app/
  streamlit_app.py

data/
  cache/
    papers.jsonl
    embeddings.sqlite

docs/
  architecture.md
```

## MVP 實作順序

1. 定義 `PaperRecord`、`SearchRequest`、`SearchResult`。
2. 實作 `MarkdownSource`，從 `plugins/docs` 解析論文筆記。
3. 實作 embedding cache，避免重複呼叫 Ollama。
4. 實作 `Retriever`，先用 metadata + 原始 query/aspect query 的 embedding top-K，並合併去重候選。
5. 實作 `Reranker`，先支援 embedding rerank，後續可接 cross-encoder reranker。
6. 實作 `OllamaFilter`，只對 reranker top-N 回傳 JSON decision/confidence/reason。
7. 實作 `PaperSearcher.search()` 統一流程。
8. 將 Streamlit app 改成只呼叫 `PaperSearcher.search()`。
9. 加入匯出、結果保存、搜尋歷史。

## 風險與對策

### Ollama 推理速度慢

對策：

- 僅對 top-K candidate 做 LLM filtering。
- 在 LLM 前加入 reranker，讓 LLM 只看 top-N。
- 使用 title + keywords + TL;DR，而不是全文。
- 對相同 query/paper pair 做 decision cache。

### Markdown corpus 很大

對策：

- 啟動時只載入 metadata。
- note body 延遲讀取。
- embedding cache 持久化。
- 建立增量索引，依 file mtime/content hash 更新。

### LLM 輸出不穩定

對策：

- 使用 temperature 0。
- 要求 JSON schema。
- JSON parse 失敗時 retry 一次。
- 最終 fallback 到 `NO` 或低 confidence。
- 不直接把 raw LLM confidence 與 raw embedding cosine 加權；先做 normalization/calibration，或將 LLM 僅作 gating。

### 使用者描述模糊

對策：

- 先做 intent extraction 與少數搜尋面向產生。
- 顯示「系統理解的條件」讓使用者確認。
- 支援 concept group 與 must/must-not 條件。

## 非目標

MVP 階段不處理：

- 線上即時爬取所有論文。
- PDF 全文解析。
- 多使用者權限。
- 分散式向量資料庫。
- 自動下載模型。

這些可以在本地搜尋流程穩定後再加。
