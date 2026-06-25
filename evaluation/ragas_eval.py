"""RAGAS evaluation for retrieval-augmented generation pipelines."""

from __future__ import annotations

import logging
from typing import Any

import pandas as pd
from datasets import Dataset
from ragas import evaluate
from ragas.dataset_schema import EvaluationResult
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import (
    answer_relevancy,
    context_precision,
    context_recall,
    faithfulness,
)
from ragas.utils import safe_nanmean

from evaluation.retrieval_eval import compute_retrieval_metrics
from generation.rate_limited_llm import RateLimitedChatGoogleGenerativeAI
from utils import get_google_api_key

logger = logging.getLogger(__name__)

RAGAS_METRICS = [
    context_precision,
    context_recall,
    faithfulness,
    answer_relevancy,
]

METRIC_COLUMNS = [
    "context_precision",
    "context_recall",
    "faithfulness",
    "answer_relevancy",
]


def is_retrieval_only(config: dict[str, Any]) -> bool:
    """Return True when running retrieval-only evaluation."""
    return config.get("evaluation", {}).get("mode") == "retrieval_only"


def _build_ragas_llm(config: dict[str, Any]) -> LangchainLLMWrapper:
    """Configure RAGAS to use Gemini for LLM-based metrics."""
    api_key = get_google_api_key()
    generation_cfg = config.get("generation", {})
    llm = RateLimitedChatGoogleGenerativeAI(
        model=config["gemini_model"],
        google_api_key=api_key,
        temperature=generation_cfg.get("temperature", 0.0),
    )
    return LangchainLLMWrapper(llm)


def _build_ragas_embeddings(config: dict[str, Any]) -> LangchainEmbeddingsWrapper:
    """Configure RAGAS embeddings using the project's embedding model."""
    from langchain_community.embeddings import HuggingFaceEmbeddings

    model_name = config["embedding_model"]
    hf_embeddings = HuggingFaceEmbeddings(model_name=model_name)
    return LangchainEmbeddingsWrapper(hf_embeddings)


def _build_ground_truth_text(contexts: list[str]) -> str:
    """Join reference contexts into a single ground-truth string."""
    return "\n".join(contexts)


def _extract_ragas_scores(
    evaluation_result: EvaluationResult,
    metric_names: list[str],
) -> dict[str, float]:
    """Extract averaged metric scores from a RAGAS EvaluationResult."""
    scores: dict[str, float] = {}
    for metric_name in metric_names:
        try:
            values = evaluation_result[metric_name]
            score = safe_nanmean(values)
            scores[metric_name] = 0.0 if score is None else float(score)
        except (KeyError, TypeError, ValueError):
            logger.warning(
                "Metric '%s' not returned by RAGAS; defaulting to 0.0", metric_name
            )
            scores[metric_name] = 0.0
    return scores


def run_ragas_evaluation(
    results_df: pd.DataFrame,
    ground_truths: list[list[str]],
    config: dict[str, Any],
    ground_truth_doc_ids: list[set[str]] | None = None,
) -> dict[str, float]:
    """
    Evaluate pipeline results using RAGAS metrics.

    Args:
        results_df: DataFrame with columns query, retrieved_docs, generated_answer.
        ground_truths: List of reference context lists per query.
        config: Project configuration for LLM and embedding setup.

    Returns:
        Dictionary of averaged RAGAS metric scores.
    """
    if len(results_df) != len(ground_truths):
        raise ValueError(
            f"Mismatch between results ({len(results_df)}) "
            f"and ground truths ({len(ground_truths)})"
        )

    retrieval_only = is_retrieval_only(config)
    if retrieval_only:
        if ground_truth_doc_ids is None:
            raise ValueError(
                "ground_truth_doc_ids is required for retrieval-only evaluation"
            )
        return compute_retrieval_metrics(
            results_df=results_df,
            ground_truth_doc_ids=ground_truth_doc_ids,
            top_k=config["top_k"],
        )

    eval_data = {
        "question": results_df["query"].tolist(),
        "answer": results_df["generated_answer"].tolist(),
        "contexts": results_df["retrieved_docs"].apply(
            lambda docs: docs if isinstance(docs, list) else [str(docs)]
        ).tolist(),
        "ground_truth": [
            _build_ground_truth_text(contexts) for contexts in ground_truths
        ],
    }

    dataset = Dataset.from_dict(eval_data)
    logger.info("Running RAGAS evaluation on %d samples", len(dataset))

    try:
        evaluation_result = evaluate(
            dataset=dataset,
            metrics=RAGAS_METRICS,
            llm=_build_ragas_llm(config),
            embeddings=_build_ragas_embeddings(config),
        )
    except Exception as exc:
        logger.error("RAGAS evaluation failed: %s", exc)
        raise

    scores = _extract_ragas_scores(evaluation_result, METRIC_COLUMNS)
    logger.info("RAGAS scores: %s", scores)
    return scores


def aggregate_pipeline_metrics(
    ragas_scores: dict[str, float],
    latency_summary: dict[str, float],
) -> dict[str, Any]:
    """Combine RAGAS and latency metrics into a leaderboard row."""
    return {
        "Context Precision": ragas_scores.get("context_precision", 0.0),
        "Context Recall": ragas_scores.get("context_recall", 0.0),
        "Faithfulness": ragas_scores.get("faithfulness", 0.0),
        "Answer Relevancy": ragas_scores.get("answer_relevancy", 0.0),
        "Retrieval Latency": latency_summary.get("retrieval_latency", 0.0),
        "End-to-End Latency": latency_summary.get("total_latency", 0.0),
    }
