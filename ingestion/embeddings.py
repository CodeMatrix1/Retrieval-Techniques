"""Embedding utilities and FAISS index management."""

from __future__ import annotations

import logging
import pickle
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from ingestion.load_beir import get_document_text
from utils import resolve_path

logger = logging.getLogger(__name__)


class EmbeddingIndex:
    """Dense vector index backed by FAISS for document retrieval."""

    def __init__(
        self,
        model_name: str,
        doc_ids: list[str],
        doc_texts: list[str],
        index_dir: Path,
    ) -> None:
        self.model_name = model_name
        self.doc_ids = doc_ids
        self.doc_texts = doc_texts
        self.index_dir = index_dir
        self.model = SentenceTransformer(model_name)
        self.index: faiss.IndexFlatIP | None = None
        self._embeddings: np.ndarray | None = None

    @classmethod
    def build(
        cls,
        corpus: dict[str, dict[str, str]],
        model_name: str,
        cache_dir: str,
    ) -> "EmbeddingIndex":
        """Build or load a FAISS index for the given corpus."""
        index_dir = resolve_path(cache_dir)
        index_dir.mkdir(parents=True, exist_ok=True)

        doc_ids = sorted(corpus.keys())
        doc_texts = [get_document_text(corpus[doc_id]) for doc_id in doc_ids]

        instance = cls(
            model_name=model_name,
            doc_ids=doc_ids,
            doc_texts=doc_texts,
            index_dir=index_dir,
        )

        cache_path = index_dir / "faiss_index.bin"
        metadata_path = index_dir / "index_metadata.pkl"

        if cache_path.exists() and metadata_path.exists():
            logger.info("Loading cached FAISS index from %s", index_dir)
            instance._load_cache(cache_path, metadata_path)
        else:
            logger.info("Building FAISS index for %d documents", len(doc_ids))
            instance._build_index()
            instance._save_cache(cache_path, metadata_path)

        return instance

    def _build_index(self) -> None:
        """Encode documents and create a FAISS inner-product index."""
        embeddings = self.model.encode(
            self.doc_texts,
            batch_size=64,
            show_progress_bar=True,
            normalize_embeddings=True,
        )
        embeddings = np.asarray(embeddings, dtype=np.float32)

        dimension = embeddings.shape[1]
        index = faiss.IndexFlatIP(dimension)
        index.add(embeddings)

        self._embeddings = embeddings
        self.index = index
        logger.info("FAISS index built with %d vectors (dim=%d)", index.ntotal, dimension)

    def _save_cache(self, cache_path: Path, metadata_path: Path) -> None:
        """Persist FAISS index and metadata to disk."""
        if self.index is None:
            raise RuntimeError("Cannot save cache: index has not been built")

        faiss.write_index(self.index, str(cache_path))
        with metadata_path.open("wb") as handle:
            pickle.dump(
                {
                    "model_name": self.model_name,
                    "doc_ids": self.doc_ids,
                    "doc_texts": self.doc_texts,
                },
                handle,
            )
        logger.info("Saved FAISS index cache to %s", self.index_dir)

    def _load_cache(self, cache_path: Path, metadata_path: Path) -> None:
        """Load FAISS index and metadata from disk."""
        with metadata_path.open("rb") as handle:
            metadata: dict[str, Any] = pickle.load(handle)

        if metadata["model_name"] != self.model_name:
            logger.warning("Cached model mismatch; rebuilding index")
            self._build_index()
            return

        self.doc_ids = metadata["doc_ids"]
        self.doc_texts = metadata["doc_texts"]
        self.index = faiss.read_index(str(cache_path))
        logger.info("Loaded FAISS index with %d vectors", self.index.ntotal)

    def search(self, query: str, top_k: int) -> list[tuple[str, str, float]]:
        """Search for the top-k most similar documents to a query."""
        if self.index is None:
            raise RuntimeError("FAISS index is not initialized")

        query_embedding = self.model.encode(
            [query],
            normalize_embeddings=True,
        )
        query_vector = np.asarray(query_embedding, dtype=np.float32)

        scores, indices = self.index.search(query_vector, top_k)
        results: list[tuple[str, str, float]] = []
        for rank, idx in enumerate(indices[0]):
            if idx < 0:
                continue
            doc_id = self.doc_ids[idx]
            results.append((doc_id, self.doc_texts[idx], float(scores[0][rank])))
        return results

    def encode_query(self, query: str) -> np.ndarray:
        """Encode a single query into a normalized embedding vector."""
        embedding = self.model.encode([query], normalize_embeddings=True)
        return np.asarray(embedding, dtype=np.float32)
