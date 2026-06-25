"""Hybrid retrieval with cross-encoder reranking."""

from __future__ import annotations

import logging
import time

from sentence_transformers import CrossEncoder

from retrieval.hybrid import HybridRetriever

logger = logging.getLogger(__name__)


class RerankerRetriever:
    """Hybrid retrieval followed by cross-encoder reranking."""

    def __init__(
        self,
        hybrid_retriever: HybridRetriever,
        reranker_model: str,
        rerank_top_n: int,
    ) -> None:
        self.hybrid_retriever = hybrid_retriever
        self.rerank_top_n = rerank_top_n
        self.reranker = CrossEncoder(reranker_model)
        logger.info(
            "Reranker retriever initialized (model=%s, rerank_top_n=%d)",
            reranker_model,
            rerank_top_n,
        )

    def retrieve(self, query: str, top_k: int) -> tuple[list[str], list[str], float]:
        """
        Retrieve top-k documents using hybrid search and cross-encoder reranking.

        Process:
            1. Hybrid retrieval returns top rerank_top_n candidates.
            2. Cross-encoder reranks candidates.
            3. Return top-k reranked documents.

        Returns:
            Tuple of (doc_ids, doc_texts, retrieval_latency_seconds).
        """
        start = time.perf_counter()

        candidate_ids, candidate_texts, _ = self.hybrid_retriever.retrieve_candidates(
            query, self.rerank_top_n
        )

        if not candidate_ids:
            return [], [], time.perf_counter() - start

        pairs = [[query, text] for text in candidate_texts]
        scores = self.reranker.predict(pairs)

        ranked_indices = sorted(
            range(len(scores)),
            key=lambda idx: scores[idx],
            reverse=True,
        )[:top_k]

        doc_ids = [candidate_ids[idx] for idx in ranked_indices]
        doc_texts = [candidate_texts[idx] for idx in ranked_indices]
        latency = time.perf_counter() - start
        return doc_ids, doc_texts, latency
