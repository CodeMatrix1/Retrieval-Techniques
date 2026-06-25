"""Dense retrieval pipeline using sentence embeddings and FAISS."""

from __future__ import annotations

import logging
import time

from ingestion.embeddings import EmbeddingIndex

logger = logging.getLogger(__name__)


class DenseRetriever:
    """Dense vector retrieval using FAISS similarity search."""

    def __init__(self, embedding_index: EmbeddingIndex) -> None:
        self.embedding_index = embedding_index

    def retrieve(self, query: str, top_k: int) -> tuple[list[str], list[str], float]:
        """
        Retrieve top-k documents for a query.

        Returns:
            Tuple of (doc_ids, doc_texts, retrieval_latency_seconds).
        """
        start = time.perf_counter()
        results = self.embedding_index.search(query, top_k)
        latency = time.perf_counter() - start

        doc_ids = [doc_id for doc_id, _, _ in results]
        doc_texts = [text for _, text, _ in results]
        return doc_ids, doc_texts, latency

    def retrieve_with_scores(
        self, query: str, top_k: int
    ) -> tuple[list[tuple[str, str, float]], float]:
        """Retrieve top-k documents with similarity scores."""
        start = time.perf_counter()
        results = self.embedding_index.search(query, top_k)
        latency = time.perf_counter() - start
        return results, latency
