import re
import arxiv
import numpy as np
import requests
import difflib
import logging
import time
import json
import os
from typing import List, Dict, Optional

from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document

import arxiv
import numpy as np
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

class LocalPaperSearcher:
    def __init__(self, llm_model_name: str, embed_model_name: str, cache_file: str = "cache/paper_cache.json"):
        logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
        self.logger = logging.getLogger(__name__)
        
        self.logger.info(f"Initializing Backend... LLM: {llm_model_name}, Embed: {embed_model_name}")

        self.llm = ChatOllama(model=llm_model_name, temperature=0)
        self.embeddings = OllamaEmbeddings(model=embed_model_name)

        self.cache_file = cache_file
        self.cache = self._load_cache()
        self.logger.info(f"Loaded {len(self.cache)} items from cache.")
        
        system_prompt = """
        You are a strict research paper filter assistant.
        Your job is to evaluate if a text matches the user's search query logic.

        Logic Rules:
        - Words inside brackets `[A, B]` represent a group of loosely related or similar concepts.
        Matching ANY ONE of them, or a clear semantic equivalent, is sufficient.

        - A leading `+` means MUST match.
        - `+X` means the text MUST include concept X (explicitly or implicitly).
        - `+[A, B]` means the text MUST include at least ONE concept from the group
            (or a clear semantic equivalent).

        - A leading `-` means MUST NOT match.
        - `-X` means the text MUST NOT include concept X.
        - `-[A, B]` means the text MUST NOT include ANY concept from the group
            (or their semantic equivalents).

        - Plain words mean general topical relevance (soft constraint).

        Judgment Rules:
        - Use semantic understanding, not exact keyword matching.
        - Treat `[A, B]` as fuzzy semantic clusters, not literal strings.
        - Be conservative: if the match is weak, implicit, or ambiguous, return "NO".

        Output only "YES" if it matches, or "NO" if it fails. Do not explain.
        """
        
        prompt = ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            ("user", "Query Logic: {query}\n\nTarget Text: {text}")
        ])
        
        self.filter_chain = prompt | self.llm | StrOutputParser()

    def _load_cache(self) -> dict:
        if os.path.exists(self.cache_file):
            try:
                with open(self.cache_file, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except Exception as e:
                self.logger.error(f"Failed to load cache: {e}")
        return {}

    def _save_cache(self):
        try:
            with open(self.cache_file, 'w', encoding='utf-8') as f:
                json.dump(self.cache, f, ensure_ascii=False, indent=4)
        except Exception as e:
            self.logger.error(f"Failed to save cache: {e}")

    def _apply_strict_filter(self, text: str, query: str) -> bool:
        text_lower = text.lower()
        
        must_not = re.findall(r' -(\w+)', query)
        must_have = re.findall(r' \+(\w+)', query)

        for term in must_not:
            if term.lower() in text_lower:
                return False
            
        for term in must_have:
            if term.lower() not in text_lower:
                return False
                
        return True

    def _calculate_similarity(self, title1: str, title2: str) -> float:
        if not title1 or not title2:
            return 0.0
        
        t1_norm = re.sub(r'[^a-z0-9]', '', title1.lower())
        t2_norm = re.sub(r'[^a-z0-9]', '', title2.lower())
        
        return difflib.SequenceMatcher(None, t1_norm, t2_norm).ratio()

    def check_relevance(self, text: str, query: str, hard_filter: bool, paper_title: str = "Unknown Paper") -> bool:
        if not text: return False

        if hard_filter:
            passed_hard = self._apply_strict_filter(text, query)
            if not passed_hard:
                return False
        
        try:
            result = self.filter_chain.invoke({"query": query, "text": text})
            return "YES" in result.strip().upper()

        except Exception as e:
            self.logger.error(f"[Error] '{paper_title}' checking relevance error: {e}")
            return False

    def get_embedding_score(self, text: str, query: str) -> float:
        try:
            vec_text = self.embeddings.embed_query(text)
            vec_query = self.embeddings.embed_query(query)
            
            dot = np.dot(vec_query, vec_text)
            norm_a = np.linalg.norm(vec_query)
            norm_b = np.linalg.norm(vec_text)
            return dot / (norm_a * norm_b)
        except Exception as e:
            print(f"Error in Embedding: {e}")
            return 0.0

    def get_arxiv_data(self, title: str):
        client = arxiv.Client(page_size=1, delay_seconds=3.0, num_retries=3)
        search = arxiv.Search(
            query=f'all:{title}',
            max_results=3,
            sort_by=arxiv.SortCriterion.Relevance
        )

        try:
            results = list(client.results(search))
        except Exception as e:
            self.logger.error(f"arXiv API error: {e}")
            return None
        
        if not results:
            return None
        
        result = max(results, key=lambda r: self._calculate_similarity(r.title, title))

        return result

    def get_cvf_data(self, title: str) -> Optional[Dict]:  
        return None
    
    def fetch_paper(self, title: str) -> Optional[Dict]:
        cache_key = title.strip().lower()

        if cache_key in self.cache:
            self.logger.info(f"[Cache] '{title}' found in cache.")
            return self.cache[cache_key]

        self.logger.info(f"[Cache] Fetching '{title}' from APIs...")

        result_dict = None

        arxiv_result = self.get_arxiv_data(title)
        
        if arxiv_result:
            result_dict = {
                "source": "arxiv",
                "title": arxiv_result.title,
                "summary": arxiv_result.summary,
                "url": arxiv_result.entry_id
            }
            
        if result_dict:
            self.cache[cache_key] = result_dict
            self._save_cache()
            
        return result_dict