"""BM25 lexical retrieval pipeline."""

from __future__ import annotations

import logging
import re
import time
from typing import Protocol

from rank_bm25 import BM25Okapi

from ingestion.load_beir import get_document_text

logger = logging.getLogger(__name__)


class RetrievalResult(Protocol):
    doc_id: str
    text: str
    score: float


def _tokenize(text: str) -> list[str]:
    """Simple whitespace and punctuation tokenizer for BM25."""
    return re.findall(r"\b\w+\b", text.lower())


class BM25Retriever:
    """BM25-based sparse retrieval over a document corpus."""

    def __init__(self, corpus: dict[str, dict[str, str]]) -> None:
        self.doc_ids = sorted(corpus.keys())
        self.doc_texts = [get_document_text(corpus[doc_id]) for doc_id in self.doc_ids]
        tokenized_corpus = [_tokenize(text) for text in self.doc_texts]
        self.bm25 = BM25Okapi(tokenized_corpus)
        logger.info("BM25 index built for %d documents", len(self.doc_ids))

    def retrieve(self, query: str, top_k: int) -> tuple[list[str], list[str], float]:
        """
        Retrieve top-k documents for a query.

        Returns:
            Tuple of (doc_ids, doc_texts, retrieval_latency_seconds).
        """
        start = time.perf_counter()
        tokenized_query = _tokenize(query)
        scores = self.bm25.get_scores(tokenized_query)

        ranked_indices = sorted(
            range(len(scores)),
            key=lambda idx: scores[idx],
            reverse=True,
        )[:top_k]

        doc_ids = [self.doc_ids[idx] for idx in ranked_indices]
        doc_texts = [self.doc_texts[idx] for idx in ranked_indices]
        latency = time.perf_counter() - start
        return doc_ids, doc_texts, latency

    def retrieve_with_scores(
        self, query: str, top_k: int
    ) -> tuple[list[tuple[str, str, float]], float]:
        """Retrieve top-k documents with BM25 scores."""
        start = time.perf_counter()
        tokenized_query = _tokenize(query)
        scores = self.bm25.get_scores(tokenized_query)

        ranked_indices = sorted(
            range(len(scores)),
            key=lambda idx: scores[idx],
            reverse=True,
        )[:top_k]

        results = [
            (self.doc_ids[idx], self.doc_texts[idx], float(scores[idx]))
            for idx in ranked_indices
        ]
        latency = time.perf_counter() - start
        return results, latency
