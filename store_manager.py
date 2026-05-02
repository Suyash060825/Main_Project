"""
Vector Store Manager

High-level interface that wraps FAISSVectorStore with document-centric
operations: add entire documents, delete by doc_id, update document versions,
and expose rich query capabilities.

This is the single interface the retrieval engine calls — it never
touches FAISSVectorStore directly.

Key responsibilities:
  - Document-level add/delete/update (FAISS itself is chunk-level)
  - Index statistics and health reporting
  - Batch rebuild from scratch (for re-indexing)
  - Document deduplication on re-ingestion

Architecture note on deletion:
  FAISS HNSW does not support deletion natively. We implement soft
  deletion via a tombstone set — deleted chunk_ids are excluded from
  search results. A full rebuild clears tombstones.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Optional, Set

import numpy as np

from utils.config import CONFIG
from utils.logger import get_logger
from utils.models import DocumentChunk, DocumentMetadata, DocumentStatus
from vector_store.faiss_store import FAISSVectorStore, SearchResult

logger = get_logger(__name__)


class VectorStoreManager:
    """
    Document-aware vector store with soft deletion and health monitoring.

    Usage:
        manager = VectorStoreManager()
        manager.index_chunks(chunks, vectors, chunk_ids)
        results = manager.search(query_vec, k=20)
        manager.save()
    """

    def __init__(self):
        self._store = FAISSVectorStore()
        self._tombstones: Set[str] = set()   # chunk_ids soft-deleted
        self._doc_chunk_map: Dict[str, List[str]] = {}  # doc_id → [chunk_ids]
        self._load_tombstones()

        logger.info(
            f"VectorStoreManager ready | "
            f"vectors={self._store.total_vectors} | "
            f"tombstones={len(self._tombstones)}"
        )

    # ─── Tombstone Persistence ────────────────────────────────────────────────

    def _tombstone_path(self) -> Path:
        return Path(CONFIG.vector_store.metadata_path).parent / "tombstones.txt"

    def _load_tombstones(self):
        path = self._tombstone_path()
        if path.exists():
            self._tombstones = set(path.read_text().splitlines())
            if self._tombstones:
                logger.debug(f"Tombstones loaded: {len(self._tombstones)}")

    def _save_tombstones(self):
        path = self._tombstone_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(self._tombstones))

    # ─── Index Operations ─────────────────────────────────────────────────────

    def index_chunks(
        self,
        chunks: List[DocumentChunk],
        vectors: np.ndarray,
        chunk_ids: List[str],
    ) -> int:
        """
        Add encoded chunks to the index.

        Automatically builds doc_id → chunk_id mapping for
        document-level delete/update operations.

        Returns:
            Number of chunks indexed
        """
        if not chunks:
            return 0

        # Build doc → chunks map
        for chunk in chunks:
            doc_id = chunk.metadata.doc_id
            if doc_id not in self._doc_chunk_map:
                self._doc_chunk_map[doc_id] = []
            self._doc_chunk_map[doc_id].append(chunk.chunk_id)

        added = self._store.add_chunks(chunks, vectors, chunk_ids)

        logger.info(
            f"Indexed | chunks={added} | "
            f"total_indexed={self._store.total_vectors} | "
            f"docs_tracked={len(self._doc_chunk_map)}"
        )
        return added

    def soft_delete_document(self, doc_id: str) -> int:
        """
        Soft-delete all chunks belonging to a document.

        Since HNSW doesn't support real deletion, marks chunk_ids as
        tombstoned — they'll be excluded from all search results.

        Returns:
            Number of chunks tombstoned
        """
        chunk_ids = self._doc_chunk_map.get(doc_id, [])
        if not chunk_ids:
            logger.warning(f"soft_delete: no chunks found for doc_id={doc_id}")
            return 0

        self._tombstones.update(chunk_ids)
        self._save_tombstones()

        logger.info(
            f"Soft-deleted document | "
            f"doc_id={doc_id[:8]}... | "
            f"chunks_tombstoned={len(chunk_ids)}"
        )
        return len(chunk_ids)

    def soft_delete_by_status(self, status: DocumentStatus) -> int:
        """
        Tombstone all chunks whose document has the given status.
        Used to suppress deprecated documents from search results.
        """
        tombstoned = 0
        for chunk_id, meta_dict in self._store._metadata_store.items():
            if meta_dict.get("status") == status.value:
                self._tombstones.add(chunk_id)
                tombstoned += 1

        self._save_tombstones()
        logger.info(
            f"Tombstoned by status | "
            f"status={status.value} | "
            f"count={tombstoned}"
        )
        return tombstoned

    def restore_document(self, doc_id: str) -> int:
        """Remove tombstones for a document (un-delete)."""
        chunk_ids = self._doc_chunk_map.get(doc_id, [])
        restored = 0
        for cid in chunk_ids:
            if cid in self._tombstones:
                self._tombstones.discard(cid)
                restored += 1

        if restored:
            self._save_tombstones()
            logger.info(f"Restored {restored} chunks for doc_id={doc_id[:8]}...")

        return restored

    # ─── Search ───────────────────────────────────────────────────────────────

    def search(
        self,
        query_vector: np.ndarray,
        k: int = 20,
        filter_status: Optional[List[DocumentStatus]] = None,
        filter_domain: Optional[str] = None,
    ) -> List[SearchResult]:
        """
        Retrieve top-k results with tombstone filtering and optional
        metadata pre-filters.

        Args:
            query_vector:   Encoded query, shape (1, dim)
            k:              Candidates to retrieve from FAISS
            filter_status:  Only include chunks with these statuses
                            (default: all statuses, ranking handles scoring)
            filter_domain:  Only include chunks from this domain

        Returns:
            Filtered list of SearchResult, ordered by similarity
        """
        # Over-fetch to account for tombstone filtering
        fetch_k = min(
            k * 3 + len(self._tombstones),
            self._store.total_vectors,
        )
        if fetch_k == 0:
            return []

        raw_results = self._store.search(query_vector, k=fetch_k)

        filtered = []
        for result in raw_results:
            # Filter 1: tombstone exclusion
            if result.chunk_id in self._tombstones:
                continue

            # Filter 2: optional domain filter
            if filter_domain and result.metadata.domain != filter_domain:
                continue

            # Filter 3: optional status filter
            if filter_status:
                statuses = [s.value if isinstance(s, DocumentStatus) else s
                            for s in filter_status]
                if result.metadata.status.value not in statuses:
                    continue

            filtered.append(result)

            if len(filtered) >= k:
                break

        logger.debug(
            f"Search | raw={len(raw_results)} | "
            f"after_filter={len(filtered)} | "
            f"tombstones_hit={len(raw_results) - len(filtered) - (len(raw_results) - len(filtered))}"
        )
        return filtered

    # ─── Persistence ──────────────────────────────────────────────────────────

    def save(self):
        """Persist FAISS index, metadata, and tombstones to disk."""
        self._store.save()
        self._save_tombstones()
        logger.info("VectorStoreManager: all data persisted to disk.")

    def rebuild_from_chunks(
        self,
        chunks: List[DocumentChunk],
        vectors: np.ndarray,
        chunk_ids: List[str],
    ):
        """
        Full rebuild — clears existing index and re-indexes everything.
        Use after bulk document updates or schema migrations.
        """
        logger.warning("Rebuilding vector store from scratch...")
        self._store.reset()
        self._tombstones.clear()
        self._doc_chunk_map.clear()
        self.index_chunks(chunks, vectors, chunk_ids)
        self.save()
        logger.info("Vector store rebuild complete.")

    # ─── Health & Statistics ──────────────────────────────────────────────────

    def get_health_report(self) -> Dict:
        """
        Comprehensive health report for monitoring / debugging.

        Returns metrics on index size, tombstone rate, domain distribution,
        status distribution, and storage sizes.
        """
        stats = self._store.get_stats()
        total = stats["total_vectors"]
        tombstone_count = len(self._tombstones)
        live_count = total - tombstone_count

        # Storage size estimation
        index_path = Path(CONFIG.vector_store.index_path)
        meta_path  = Path(CONFIG.vector_store.metadata_path)
        index_size_mb = index_path.stat().st_size / 1e6 if index_path.exists() else 0
        meta_size_mb  = meta_path.stat().st_size  / 1e6 if meta_path.exists() else 0

        return {
            "index": {
                "total_vectors":    total,
                "live_vectors":     live_count,
                "tombstoned":       tombstone_count,
                "tombstone_rate":   tombstone_count / total if total > 0 else 0,
                "index_type":       stats["index_type"],
                "embedding_dim":    stats["embedding_dim"],
            },
            "documents": {
                "unique_docs_tracked": len(self._doc_chunk_map),
                "all_doc_names":       stats["documents"],
            },
            "distribution": {
                "by_status": stats["status_counts"],
                "by_domain": stats["domain_counts"],
            },
            "storage": {
                "index_size_mb": round(index_size_mb, 2),
                "metadata_size_mb": round(meta_size_mb, 2),
                "total_mb": round(index_size_mb + meta_size_mb, 2),
            },
        }

    def get_document_chunks(self, doc_id: str) -> List[str]:
        """Return all chunk_ids for a given document."""
        return self._doc_chunk_map.get(doc_id, [])

    @property
    def total_live_vectors(self) -> int:
        return self._store.total_vectors - len(self._tombstones)
