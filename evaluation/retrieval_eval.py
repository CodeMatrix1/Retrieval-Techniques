"""Qrels-based retrieval evaluation without LLM calls."""

from __future__ import annotations

import logging

import pandas as pd

logger = logging.getLogger(__name__)


def compute_retrieval_metrics(
    results_df: pd.DataFrame,
    ground_truth_doc_ids: list[set[str]],
    top_k: int,
) -> dict[str, float]:
    """
    Compute context precision and recall from retrieved vs. relevant doc IDs.

    Context Precision: fraction of retrieved documents that are relevant.
    Context Recall: fraction of relevant documents that were retrieved.
    """
    if len(results_df) != len(ground_truth_doc_ids):
        raise ValueError(
            f"Mismatch between results ({len(results_df)}) "
            f"and ground truths ({len(ground_truth_doc_ids)})"
        )

    precisions: list[float] = []
    recalls: list[float] = []

    for pos, (_, row) in enumerate(results_df.iterrows()):
        relevant_ids = ground_truth_doc_ids[pos]
        retrieved_ids = list(row["retrieved_doc_ids"])[:top_k]

        if not relevant_ids:
            continue

        hits = len(set(retrieved_ids) & relevant_ids)
        precisions.append(hits / len(retrieved_ids) if retrieved_ids else 0.0)
        recalls.append(hits / len(relevant_ids))

    if not precisions:
        logger.warning("No queries with relevant documents; returning zero scores")
        return {
            "context_precision": 0.0,
            "context_recall": 0.0,
            "faithfulness": 0.0,
            "answer_relevancy": 0.0,
        }

    scores = {
        "context_precision": sum(precisions) / len(precisions),
        "context_recall": sum(recalls) / len(recalls),
        "faithfulness": 0.0,
        "answer_relevancy": 0.0,
    }
    logger.info("Retrieval-only scores: %s", scores)
    return scores
