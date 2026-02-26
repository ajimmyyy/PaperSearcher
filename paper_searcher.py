import re
import arxiv
import numpy as np
from typing import List, Dict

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
    def __init__(self, llm_model_name: str, embed_model_name: str):
        print(f"Initializing Backend... LLM: {llm_model_name}, Embed: {embed_model_name}")

        self.llm = ChatOllama(model=llm_model_name, temperature=0)
        self.embeddings = OllamaEmbeddings(model=embed_model_name)
        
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

    def _apply_strict_filter(self, text: str, query: str) -> bool:
        text_lower = text.lower()
        
        must_not = re.findall(r'-(\w+)', query)
        must_have = re.findall(r'\+(\w+)', query)

        for term in must_not:
            if term.lower() in text_lower:
                return False
            
        for term in must_have:
            if term.lower() not in text_lower:
                return False
                
        return True

    def check_relevance(self, text: str, query: str, hard_filter: bool) -> bool:
        if not text: return False

        if hard_filter and not self._apply_strict_filter(text, query):
            return False
        
        try:
            result = self.filter_chain.invoke({"query": query, "text": text})
            return "YES" in result.strip().upper()
        except Exception as e:
            print(f"Error in LLM check: {e}")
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
        try:
            search = arxiv.Search(query=f'ti:"{title}"', max_results=1)
            results = list(arxiv.Client().results(search))
            if results:
                return results[0]
            return None
        except Exception as e:
            print(f"Error fetching arXiv: {e}")
            return None