"""Load and prepare the BEIR FiQA-2018 dataset."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from beir import util
from beir.datasets.data_loader import GenericDataLoader

from utils import resolve_path

logger = logging.getLogger(__name__)

BEIR_DATASET_URLS: dict[str, str] = {
    "fiqa": "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/fiqa.zip",
    "nfcorpus": "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/nfcorpus.zip",
    "scifact": "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip",
}


@dataclass(frozen=True)
class BeirDataset:
    """Container for BEIR corpus, queries, and relevance judgments."""

    corpus: dict[str, dict[str, str]]
    queries: dict[str, str]
    qrels: dict[str, dict[str, int]]
    data_path: Path


def _dataset_is_ready(data_path: Path) -> bool:
    """Check whether extracted BEIR dataset files are present."""
    return data_path.exists() and any(data_path.glob("*.jsonl"))


def download_beir_dataset(dataset_name: str, data_path: Path) -> Path:
    """Download and unzip a BEIR dataset if it is not already present."""
    if dataset_name not in BEIR_DATASET_URLS:
        raise ValueError(
            f"Unsupported BEIR dataset '{dataset_name}'. "
            f"Supported datasets: {list(BEIR_DATASET_URLS)}"
        )

    if _dataset_is_ready(data_path):
        logger.info("Dataset already present at %s", data_path)
        return data_path

    parent_dir = data_path.parent
    parent_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Downloading BEIR dataset '%s' into %s", dataset_name, parent_dir)
    url = BEIR_DATASET_URLS[dataset_name]
    extracted_path = Path(util.download_and_unzip(url, str(parent_dir)))

    if not _dataset_is_ready(extracted_path):
        raise RuntimeError(
            f"BEIR download completed but dataset files were not found at {extracted_path}"
        )

    logger.info("Download complete: %s", extracted_path)
    return extracted_path


def load_beir_dataset(config: dict[str, Any]) -> BeirDataset:
    """Download (if needed) and load the configured BEIR dataset split."""
    dataset_cfg = config["dataset"]
    data_path = resolve_path(dataset_cfg["path"])
    dataset_name = dataset_cfg["beir_dataset"]
    split = dataset_cfg.get("split", "test")

    resolved_path = download_beir_dataset(dataset_name, data_path)

    logger.info("Loading BEIR dataset from %s (split=%s)", resolved_path, split)
    corpus, queries, qrels = GenericDataLoader(data_folder=str(resolved_path)).load(
        split=split
    )

    logger.info(
        "Loaded corpus=%d queries=%d qrels=%d",
        len(corpus),
        len(queries),
        len(qrels),
    )
    return BeirDataset(
        corpus=corpus,
        queries=queries,
        qrels=qrels,
        data_path=resolved_path,
    )


def get_document_text(doc: dict[str, str]) -> str:
    """Extract searchable text from a BEIR document."""
    title = doc.get("title", "").strip()
    text = doc.get("text", "").strip()
    if title and text:
        return f"{title}. {text}"
    return title or text


def get_relevant_doc_ids(
    query_id: str,
    qrels: dict[str, dict[str, int]],
) -> set[str]:
    """Return relevant document IDs for a query based on qrels."""
    return {
        doc_id
        for doc_id, score in qrels.get(query_id, {}).items()
        if score > 0
    }


def get_ground_truth_contexts(
    query_id: str,
    qrels: dict[str, dict[str, int]],
    corpus: dict[str, dict[str, str]],
) -> list[str]:
    """Return relevant document texts for a query based on qrels."""
    relevant_doc_ids = qrels.get(query_id, {})
    contexts: list[str] = []
    for doc_id, score in relevant_doc_ids.items():
        if score > 0 and doc_id in corpus:
            contexts.append(get_document_text(corpus[doc_id]))
    return contexts


def select_queries(
    queries: dict[str, str],
    num_queries: int,
) -> dict[str, str]:
    """Select a deterministic subset of queries for evaluation."""
    if num_queries <= 0 or num_queries >= len(queries):
        return dict(queries)

    sorted_ids = sorted(queries.keys())
    selected_ids = sorted_ids[:num_queries]
    logger.info("Selected %d of %d queries for evaluation", len(selected_ids), len(queries))
    return {query_id: queries[query_id] for query_id in selected_ids}
