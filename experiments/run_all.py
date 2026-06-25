"""Unified experiment runner for RAG retrieval benchmark."""

from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Protocol

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.latency_eval import LatencyTracker
from evaluation.ragas_eval import (
    aggregate_pipeline_metrics,
    is_retrieval_only,
    run_ragas_evaluation,
)
from generation.gemini_generator import GeminiGenerator
from ingestion.embeddings import EmbeddingIndex
from ingestion.load_beir import (
    BeirDataset,
    get_ground_truth_contexts,
    get_relevant_doc_ids,
    load_beir_dataset,
    select_queries,
)
from retrieval.bm25 import BM25Retriever
from retrieval.dense import DenseRetriever
from retrieval.hybrid import HybridRetriever
from retrieval.reranker import RerankerRetriever
from gemini_rate_limit import init_gemini_rate_limiter
from utils import load_config, load_env, resolve_path, setup_logging
from visualization.leaderboard import plot_leaderboard

logger = logging.getLogger(__name__)


class Retriever(Protocol):
    """Protocol for retrieval pipeline implementations."""

    def retrieve(self, query: str, top_k: int) -> tuple[list[str], list[str], float]:
        ...


PIPELINE_CONFIG = [
    ("BM25", "bm25_results.csv"),
    ("Dense", "dense_results.csv"),
    ("Hybrid", "hybrid_results.csv"),
    ("Hybrid + Reranker", "reranker_results.csv"),
]


def _serialize_docs(docs: list[str]) -> str:
    """Serialize retrieved documents for CSV storage."""
    return json.dumps(docs, ensure_ascii=False)


def _deserialize_docs(value: str | list[str]) -> list[str]:
    """Deserialize retrieved documents from CSV storage."""
    if isinstance(value, list):
        return value
    return json.loads(value)


def build_retrievers(
    config: dict[str, Any],
    dataset: BeirDataset,
) -> dict[str, Retriever]:
    """Initialize all retrieval pipelines."""
    embedding_index = EmbeddingIndex.build(
        corpus=dataset.corpus,
        model_name=config["embedding_model"],
        cache_dir=str(Path(config["dataset"]["path"]) / "embeddings_cache"),
    )

    bm25 = BM25Retriever(dataset.corpus)
    dense = DenseRetriever(embedding_index)
    hybrid = HybridRetriever(
        bm25_retriever=bm25,
        dense_retriever=dense,
        rrf_k=config["rrf_k"],
    )
    reranker = RerankerRetriever(
        hybrid_retriever=hybrid,
        reranker_model=config["reranker_model"],
        rerank_top_n=config["rerank_top_n"],
    )

    return {
        "BM25": bm25,
        "Dense": dense,
        "Hybrid": hybrid,
        "Hybrid + Reranker": reranker,
    }


def run_pipeline(
    method_name: str,
    retriever: Retriever,
    queries: dict[str, str],
    ground_truths: dict[str, list[str]],
    generator: GeminiGenerator | None,
    top_k: int,
    retrieval_only: bool,
) -> tuple[pd.DataFrame, LatencyTracker]:
    """Run a single retrieval pipeline across all queries."""
    latency_tracker = LatencyTracker()
    rows: list[dict[str, Any]] = []

    logger.info("Running pipeline: %s", method_name)

    for query_id, query_text in queries.items():
        pipeline_start = time.perf_counter()

        doc_ids, doc_texts, retrieval_latency = retriever.retrieve(query_text, top_k)

        if retrieval_only:
            answer = ""
            total_latency = retrieval_latency
        else:
            if generator is None:
                raise RuntimeError("Gemini generator is required for full evaluation mode.")
            answer, _ = generator.generate(query_text, doc_texts)
            total_latency = time.perf_counter() - pipeline_start

        latency_tracker.record(retrieval_latency, total_latency)

        rows.append(
            {
                "query_id": query_id,
                "query": query_text,
                "retrieved_docs": doc_texts,
                "retrieved_doc_ids": doc_ids,
                "generated_answer": answer,
                "retrieval_latency": retrieval_latency,
                "total_latency": total_latency,
                "ground_truth_contexts": ground_truths.get(query_id, []),
            }
        )

        logger.debug(
            "%s | query=%s | retrieval=%.3fs | total=%.3fs",
            method_name,
            query_id,
            retrieval_latency,
            total_latency,
        )

    results_df = pd.DataFrame(rows)
    logger.info(
        "%s complete — avg retrieval=%.3fs, avg total=%.3fs",
        method_name,
        latency_tracker.avg_retrieval_latency,
        latency_tracker.avg_total_latency,
    )
    return results_df, latency_tracker


def save_pipeline_results(results_df: pd.DataFrame, output_path: Path) -> None:
    """Save per-pipeline results to CSV."""
    export_df = results_df[
        ["query", "retrieved_docs", "generated_answer", "retrieval_latency", "total_latency"]
    ].copy()
    export_df["retrieved_docs"] = export_df["retrieved_docs"].apply(_serialize_docs)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    export_df.to_csv(output_path, index=False)
    logger.info("Saved results to %s", output_path)


def run_all_experiments(config_path: Path | None = None) -> None:
    """Execute the full benchmark across all retrieval pipelines."""
    load_env()
    config = load_config(config_path)
    setup_logging(config.get("logging", {}).get("level", "INFO"))

    retrieval_only = is_retrieval_only(config)
    if retrieval_only:
        logger.info(
            "Retrieval-only evaluation enabled: skipping Gemini API calls; "
            "Faithfulness and Answer Relevancy will be set to 0"
        )
    else:
        init_gemini_rate_limiter(config)

    results_dir = resolve_path(config["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)

    dataset = load_beir_dataset(config)
    queries = select_queries(dataset.queries, config["num_queries"])

    ground_truths = {
        query_id: get_ground_truth_contexts(query_id, dataset.qrels, dataset.corpus)
        for query_id in queries
    }
    ground_truth_doc_ids = {
        query_id: get_relevant_doc_ids(query_id, dataset.qrels)
        for query_id in queries
    }

    retrievers = build_retrievers(config, dataset)
    generator = None if retrieval_only else GeminiGenerator(config)

    top_k = config["top_k"]
    leaderboard_rows: list[dict[str, Any]] = []

    for method_name, results_filename in PIPELINE_CONFIG:
        retriever = retrievers[method_name]
        results_df, latency_tracker = run_pipeline(
            method_name=method_name,
            retriever=retriever,
            queries=queries,
            ground_truths=ground_truths,
            generator=generator,
            top_k=top_k,
            retrieval_only=retrieval_only,
        )

        save_pipeline_results(results_df, results_dir / results_filename)

        gt_contexts = [row["ground_truth_contexts"] for _, row in results_df.iterrows()]
        gt_doc_ids = [
            ground_truth_doc_ids[row["query_id"]]
            for _, row in results_df.iterrows()
        ]
        ragas_scores = run_ragas_evaluation(
            results_df,
            gt_contexts,
            config,
            ground_truth_doc_ids=gt_doc_ids,
        )

        metrics = aggregate_pipeline_metrics(ragas_scores, latency_tracker.summary())
        metrics["Method"] = method_name
        leaderboard_rows.append(metrics)

    leaderboard_df = pd.DataFrame(leaderboard_rows)
    column_order = [
        "Method",
        "Context Precision",
        "Context Recall",
        "Faithfulness",
        "Answer Relevancy",
        "Retrieval Latency",
        "End-to-End Latency",
    ]
    leaderboard_df = leaderboard_df[column_order]
    sort_column = "Context Recall" if retrieval_only else "Faithfulness"
    leaderboard_df = leaderboard_df.sort_values(sort_column, ascending=False)

    leaderboard_path = results_dir / "leaderboard.csv"
    leaderboard_df.to_csv(leaderboard_path, index=False)
    logger.info("Saved leaderboard to %s", leaderboard_path)

    plot_leaderboard(leaderboard_path, results_dir / "leaderboard.png")
    logger.info("Benchmark complete")


def main() -> None:
    """CLI entry point."""
    try:
        run_all_experiments()
    except Exception as exc:
        logger.exception("Benchmark failed: %s", exc)
        sys.exit(1)


if __name__ == "__main__":
    main()
