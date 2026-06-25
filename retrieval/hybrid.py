"""Hybrid retrieval pipeline combining BM25 and dense search with RRF."""

from __future__ import annotations

import logging
import time
from collections import defaultdict

from retrieval.bm25 import BM25Retriever
from retrieval.dense import DenseRetriever

logger = logging.getLogger(__name__)


def reciprocal_rank_fusion(
    ranked_lists: list[list[str]],
    rrf_k: int,
    top_k: int,
) -> list[str]:
    """
    Fuse multiple ranked document lists using Reciprocal Rank Fusion.

    Standard RRF score: sum(1 / (k + rank)) across all lists.
    """
    scores: dict[str, float] = defaultdict(float)

    for ranked_doc_ids in ranked_lists:
        for rank, doc_id in enumerate(ranked_doc_ids, start=1):
            scores[doc_id] += 1.0 / (rrf_k + rank)

    fused = sorted(scores.keys(), key=lambda doc_id: scores[doc_id], reverse=True)
    return fused[:top_k]


class HybridRetriever:
    """Hybrid retrieval using BM25 and dense search fused with RRF."""

    def __init__(
        self,
        bm25_retriever: BM25Retriever,
        dense_retriever: DenseRetriever,
        rrf_k: int,
    ) -> None:
        self.bm25_retriever = bm25_retriever
        self.dense_retriever = dense_retriever
        self.rrf_k = rrf_k
        logger.info("Hybrid retriever initialized (rrf_k=%d)", rrf_k)

    def retrieve(self, query: str, top_k: int) -> tuple[list[str], list[str], float]:
        """
        Retrieve top-k documents using RRF fusion of BM25 and dense results.

        Returns:
            Tuple of (doc_ids, doc_texts, retrieval_latency_seconds).
        """
        start = time.perf_counter()

        bm25_ids, _, _ = self.bm25_retriever.retrieve(query, top_k)
        dense_ids, _, _ = self.dense_retriever.retrieve(query, top_k)

        fused_ids = reciprocal_rank_fusion(
            ranked_lists=[bm25_ids, dense_ids],
            rrf_k=self.rrf_k,
            top_k=top_k,
        )

        doc_id_to_text = {
            doc_id: text
            for doc_id, text in zip(
                self.bm25_retriever.doc_ids,
                self.bm25_retriever.doc_texts,
            )
        }

        doc_texts = [doc_id_to_text[doc_id] for doc_id in fused_ids]
        latency = time.perf_counter() - start
        return fused_ids, doc_texts, latency

    def retrieve_candidates(
        self, query: str, top_k: int
    ) -> tuple[list[str], list[str], float]:
        """Retrieve fused candidate documents (alias for retrieve)."""
        return self.retrieve(query, top_k)
