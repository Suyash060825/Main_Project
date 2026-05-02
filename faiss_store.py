"""
FAISS Vector Store Module

Manages the FAISS index plus the associated metadata and chunk text stores.
Since FAISS only stores float32 vectors (no metadata), we maintain two
parallel data structures:

    faiss_index  ──── vector[i]  ←→  chunk_ids[i] ──── metadata_store[chunk_id]
                                                    └── chunk_text_store[chunk_id]

Index type: HNSW (Hierarchical Navigable Small World)
  - Best speed/recall tradeoff for this scale (<1M documents)
  - ~10ms query time on CPU even for 500K vectors
  - Memory: ~400MB for 100K 768-dim vectors

All stores are persisted to disk as binary files and reloaded on startup,
so the index survives restarts without re-embedding.
"""

from __future__ import annotations

import pickle
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import faiss
import numpy as np

from utils.config import CONFIG
from utils.logger import get_logger
from utils.models import DocumentChunk, DocumentMetadata

logger = get_logger(__name__)


# ─── Search Result ────────────────────────────────────────────────────────────

class SearchResult:
    """
    A single retrieved result from the vector store.
    Contains the raw similarity score before version-aware re-ranking.
    """

    def __init__(
        self,
        chunk_id: str,
        chunk_text: str,
        metadata: DocumentMetadata,
        similarity_score: float,
        faiss_rank: int,          # 0-indexed position in FAISS results
    ):
        self.chunk_id = chunk_id
        self.chunk_text = chunk_text
        self.metadata = metadata
        self.similarity_score = similarity_score
        self.faiss_rank = faiss_rank

        # Will be populated by the ranking module
        self.final_score: float = similarity_score
        self.recency_score: float = 0.0
        self.status_score: float = 0.0

    def __repr__(self) -> str:
        return (
            f"SearchResult("
            f"doc='{self.metadata.doc_name}', "
            f"v{self.metadata.version}, "
            f"status={self.metadata.status.value}, "
            f"sim={self.similarity_score:.4f}, "
            f"final={self.final_score:.4f})"
        )


# ─── FAISS Vector Store ───────────────────────────────────────────────────────

class FAISSVectorStore:
    """
    Production-grade FAISS vector store with HNSW indexing.

    Lifecycle:
        store = FAISSVectorStore()
        store.add_chunks(chunks, vectors, chunk_ids)   # after embedding
        store.save()                                    # persist to disk
        results = store.search(query_vec, k=20)        # at query time

    On restart:
        store = FAISSVectorStore()  # auto-loads from disk if files exist
    """

    def __init__(self):
        self.cfg = CONFIG.vector_store
        self._dim = CONFIG.embedding.embedding_dim
        self._index: Optional[faiss.Index] = None
        self._chunk_ids: List[str] = []            # FAISS row i → chunk_id
        self._metadata_store: Dict[str, dict] = {} # chunk_id → metadata dict
        self._text_store: Dict[str, str] = {}      # chunk_id → raw text
        self._total_vectors = 0

        # Try loading existing index
        if Path(self.cfg.index_path).exists():
            self._load()
        else:
            self._build_empty_index()

        logger.info(
            f"FAISSVectorStore ready | "
            f"type={self.cfg.index_type} | "
            f"dim={self._dim} | "
            f"vectors={self._total_vectors}"
        )

    # ─── Index Construction ───────────────────────────────────────────────────

    def _build_empty_index(self):
        """Build a fresh HNSW or IVF index depending on config."""
        index_type = self.cfg.index_type.lower()

        if index_type == "hnsw":
            # HNSW: best ANN index for this scale
            # M controls graph connectivity — higher = better recall, more memory
            index = faiss.IndexHNSWFlat(self._dim, self.cfg.hnsw_m)
            index.hnsw.efConstruction = self.cfg.hnsw_ef_construction
            # Wrap with IDMap so we can use sequential integer IDs
            self._index = faiss.IndexIDMap(index)

        elif index_type == "ivf":
            # IVF: good for very large corpora (>500K vectors)
            quantizer = faiss.IndexFlatIP(self._dim)
            index = faiss.IndexIVFFlat(
                quantizer, self._dim, self.cfg.ivf_nlist, faiss.METRIC_INNER_PRODUCT
            )
            self._index = faiss.IndexIDMap(index)

        else:
            # Flat: exact search — perfect accuracy, slower at scale
            self._index = faiss.IndexIDMap(faiss.IndexFlatIP(self._dim))

        logger.debug(f"Built empty {index_type.upper()} index | dim={self._dim}")

    # ─── Add Vectors ──────────────────────────────────────────────────────────

    def add_chunks(
        self,
        chunks: List[DocumentChunk],
        vectors: np.ndarray,
        chunk_ids: List[str],
    ) -> int:
        """
        Add embedded chunks to the FAISS index and metadata stores.

        Args:
            chunks:    List of DocumentChunk objects
            vectors:   np.ndarray of shape (N, dim), float32, L2-normalized
            chunk_ids: List of chunk_id strings, parallel to chunks

        Returns:
            Number of vectors successfully added
        """
        if len(chunks) != len(vectors) or len(chunks) != len(chunk_ids):
            raise ValueError(
                f"Mismatch: chunks={len(chunks)}, "
                f"vectors={len(vectors)}, chunk_ids={len(chunk_ids)}"
            )

        if len(chunks) == 0:
            return 0

        # Build sequential integer IDs for FAISS (required by IndexIDMap)
        start_id = self._total_vectors
        int_ids = np.arange(start_id, start_id + len(chunks), dtype=np.int64)

        # Train IVF index if needed (must train before first add)
        if self.cfg.index_type == "ivf":
            inner_index = faiss.downcast_index(self._index.index)
            if not inner_index.is_trained:
                logger.info("Training IVF index...")
                inner_index.train(vectors)

        # Add vectors to FAISS
        self._index.add_with_ids(vectors, int_ids)

        # Populate parallel stores
        for i, (chunk, chunk_id) in enumerate(zip(chunks, chunk_ids)):
            faiss_id = start_id + i
            self._chunk_ids.append(chunk_id)
            self._text_store[chunk_id] = chunk.text
            self._metadata_store[chunk_id] = chunk.metadata.to_dict()

        self._total_vectors += len(chunks)

        logger.info(
            f"Added to index | "
            f"new={len(chunks)} | "
            f"total={self._total_vectors}"
        )
        return len(chunks)

    # ─── Search ───────────────────────────────────────────────────────────────

    def search(
        self,
        query_vector: np.ndarray,
        k: int = 20,
        ef_search: Optional[int] = None,
    ) -> List[SearchResult]:
        """
        Retrieve top-k nearest neighbors for a query vector.

        Args:
            query_vector: shape (1, dim) or (dim,), float32, L2-normalized
            k:            Number of candidates to retrieve
            ef_search:    HNSW search depth override (higher = more accurate)

        Returns:
            List of SearchResult ordered by similarity (highest first)
        """
        if self._total_vectors == 0:
            logger.warning("Search on empty index.")
            return []

        # Ensure correct shape
        if query_vector.ndim == 1:
            query_vector = query_vector.reshape(1, -1)
        query_vector = query_vector.astype(np.float32)

        # Cap k to available vectors
        k = min(k, self._total_vectors)

        # Set HNSW efSearch for query-time accuracy control
        if self.cfg.index_type == "hnsw" and ef_search:
            inner = faiss.downcast_index(self._index.index)
            inner.hnsw.efSearch = ef_search
        elif self.cfg.index_type == "hnsw":
            inner = faiss.downcast_index(self._index.index)
            inner.hnsw.efSearch = self.cfg.search_ef

        start = time.perf_counter()
        scores, ids = self._index.search(query_vector, k)
        elapsed_ms = (time.perf_counter() - start) * 1000

        results = []
        for rank, (score, faiss_id) in enumerate(zip(scores[0], ids[0])):
            if faiss_id == -1:
                continue  # FAISS returns -1 for unfilled slots

            # faiss_id is sequential integer → maps to chunk_id via list index
            if faiss_id >= len(self._chunk_ids):
                continue

            chunk_id = self._chunk_ids[int(faiss_id)]
            text = self._text_store.get(chunk_id, "")
            meta_dict = self._metadata_store.get(chunk_id, {})

            if not meta_dict:
                continue

            metadata = DocumentMetadata.from_dict(meta_dict)

            # Inner product on normalized vectors = cosine similarity
            # Clamp to [0, 1] for clean downstream scoring
            similarity = float(np.clip(score, 0.0, 1.0))

            results.append(SearchResult(
                chunk_id=chunk_id,
                chunk_text=text,
                metadata=metadata,
                similarity_score=similarity,
                faiss_rank=rank,
            ))

        logger.debug(
            f"Search complete | "
            f"k={k} | "
            f"results={len(results)} | "
            f"{elapsed_ms:.1f}ms"
        )
        return results

    # ─── Persistence ──────────────────────────────────────────────────────────

    def save(self):
        """Persist index and all stores to disk."""
        index_path = Path(self.cfg.index_path)
        meta_path = Path(self.cfg.metadata_path)
        chunk_path = Path(self.cfg.chunk_store_path)

        index_path.parent.mkdir(parents=True, exist_ok=True)

        # Save FAISS binary index
        faiss.write_index(self._index, str(index_path))

        # Save Python stores
        store_data = {
            "chunk_ids":      self._chunk_ids,
            "metadata_store": self._metadata_store,
            "text_store":     self._text_store,
            "total_vectors":  self._total_vectors,
        }
        with open(meta_path, "wb") as f:
            pickle.dump(store_data, f, protocol=pickle.HIGHEST_PROTOCOL)

        logger.info(
            f"Vector store saved | "
            f"vectors={self._total_vectors} | "
            f"path={index_path}"
        )

    def _load(self):
        """Load existing index and stores from disk."""
        index_path = Path(self.cfg.index_path)
        meta_path = Path(self.cfg.metadata_path)

        try:
            self._index = faiss.read_index(str(index_path))

            with open(meta_path, "rb") as f:
                store_data = pickle.load(f)

            self._chunk_ids     = store_data["chunk_ids"]
            self._metadata_store = store_data["metadata_store"]
            self._text_store     = store_data["text_store"]
            self._total_vectors  = store_data["total_vectors"]

            logger.info(
                f"Vector store loaded | "
                f"vectors={self._total_vectors} | "
                f"path={index_path}"
            )

        except Exception as e:
            logger.error(f"Failed to load vector store: {e}. Building fresh.")
            self._build_empty_index()
            self._chunk_ids = []
            self._metadata_store = {}
            self._text_store = {}
            self._total_vectors = 0

    def reset(self):
        """Clear entire index (for testing / re-ingestion)."""
        self._build_empty_index()
        self._chunk_ids = []
        self._metadata_store = {}
        self._text_store = {}
        self._total_vectors = 0
        logger.warning("Vector store reset — all vectors cleared.")

    # ─── Inspection Utilities ─────────────────────────────────────────────────

    @property
    def total_vectors(self) -> int:
        return self._total_vectors

    def get_chunk_by_id(self, chunk_id: str) -> Optional[Tuple[str, DocumentMetadata]]:
        """Retrieve (text, metadata) for a specific chunk_id."""
        text = self._text_store.get(chunk_id)
        meta_dict = self._metadata_store.get(chunk_id)
        if text and meta_dict:
            return text, DocumentMetadata.from_dict(meta_dict)
        return None

    def get_all_document_names(self) -> List[str]:
        """Return unique document names indexed in the store."""
        names = set()
        for meta in self._metadata_store.values():
            names.add(meta.get("doc_name", "unknown"))
        return sorted(names)

    def get_stats(self) -> Dict:
        """Return index statistics."""
        status_counts: Dict[str, int] = {}
        domain_counts: Dict[str, int] = {}

        for meta in self._metadata_store.values():
            status = meta.get("status", "unknown")
            domain = meta.get("domain", "unknown")
            status_counts[status] = status_counts.get(status, 0) + 1
            domain_counts[domain] = domain_counts.get(domain, 0) + 1

        return {
            "total_vectors":  self._total_vectors,
            "index_type":     self.cfg.index_type,
            "embedding_dim":  self._dim,
            "status_counts":  status_counts,
            "domain_counts":  domain_counts,
            "documents":      self.get_all_document_names(),
        }
