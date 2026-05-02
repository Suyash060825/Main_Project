"""
Index Pipeline

Top-level orchestrator for Phase 2:
  ingested chunks → EmbeddingEngine → BatchEmbeddingProcessor → VectorStoreManager

This is the single entry point called after ingestion:

    from embeddings.index_pipeline import IndexPipeline
    pipeline = IndexPipeline()
    report = pipeline.index(chunks)

It handles:
  - GPU embedding generation with full fault tolerance
  - FAISS HNSW indexing with metadata linkage
  - Incremental updates (add new chunks without full rebuild)
  - Full rebuild mode (for schema migrations / model changes)
  - Detailed indexing reports for every run
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from embeddings.batch_processor import BatchEmbeddingProcessor, BatchProcessingResult
from embeddings.embedding_engine import EmbeddingEngine
from utils.config import CONFIG
from utils.logger import get_logger
from utils.models import DocumentChunk, DocumentStatus
from vector_store.store_manager import VectorStoreManager

logger = get_logger(__name__)


# ─── Index Report ─────────────────────────────────────────────────────────────

@dataclass
class IndexingReport:
    """Full report from a single indexing run."""

    # Input
    total_chunks_received: int = 0

    # Embedding stats
    chunks_encoded: int = 0
    chunks_from_cache: int = 0
    chunks_failed_encoding: int = 0
    encoding_time_seconds: float = 0.0
    encoding_throughput_per_sec: float = 0.0

    # Indexing stats
    chunks_indexed: int = 0
    chunks_deprecated_tombstoned: int = 0
    total_vectors_in_store: int = 0

    # Timing
    total_time_seconds: float = 0.0

    # Errors
    errors: List[str] = field(default_factory=list)

    @property
    def success(self) -> bool:
        return self.chunks_indexed > 0 and len(self.errors) == 0

    def print_summary(self):
        """Print formatted report to stdout."""
        sep = "─" * 56
        print(f"\n{sep}")
        print(f"  INDEXING REPORT")
        print(sep)
        print(f"  Chunks received       : {self.total_chunks_received}")
        print(f"  Encoded (new)         : {self.chunks_encoded}")
        print(f"  From cache            : {self.chunks_from_cache}")
        print(f"  Failed encoding       : {self.chunks_failed_encoding}")
        print(f"  Indexed to FAISS      : {self.chunks_indexed}")
        print(f"  Deprecated tombstoned : {self.chunks_deprecated_tombstoned}")
        print(f"  Total vectors in store: {self.total_vectors_in_store}")
        print(f"  Encoding throughput   : {self.encoding_throughput_per_sec:.1f} chunks/s")
        print(f"  Total time            : {self.total_time_seconds:.2f}s")
        if self.errors:
            print(f"  Errors ({len(self.errors)}):")
            for e in self.errors:
                print(f"    ⚠ {e}")
        status = "✅ SUCCESS" if self.success else "❌ PARTIAL / FAILED"
        print(f"\n  {status}")
        print(f"{sep}\n")


# ─── Index Pipeline ───────────────────────────────────────────────────────────

class IndexPipeline:
    """
    Orchestrates embedding → indexing for document chunks.

    Design:
        The pipeline is stateless per call — it receives chunks,
        produces vectors, writes to the persistent store, and returns
        a report. Re-running with the same chunks is safe (cache hit).

    Usage:
        # First run — encodes everything, builds index
        pipeline = IndexPipeline()
        report = pipeline.index(chunks)

        # Second run (same chunks) — all cache hits, instant
        report = pipeline.index(chunks)

        # After re-ingesting new version — incremental add
        report = pipeline.index(new_chunks)

        # Full rebuild (e.g. swapping embedding model)
        report = pipeline.index(all_chunks, rebuild=True)
    """

    def __init__(
        self,
        engine: Optional[EmbeddingEngine] = None,
        store: Optional[VectorStoreManager] = None,
        use_checkpoints: bool = True,
    ):
        self._engine = engine or EmbeddingEngine(use_cache=True)
        self._store  = store  or VectorStoreManager()
        self._processor = BatchEmbeddingProcessor(
            engine=self._engine,
            use_checkpoints=use_checkpoints,
        )

        logger.info("IndexPipeline initialized.")

    # ─── Main Entry Point ─────────────────────────────────────────────────────

    def index(
        self,
        chunks: List[DocumentChunk],
        rebuild: bool = False,
        auto_tombstone_deprecated: bool = True,
    ) -> IndexingReport:
        """
        Embed and index a list of document chunks.

        Args:
            chunks:
                List[DocumentChunk] from the ingestion pipeline.
                Each chunk must have content_hash and metadata set.

            rebuild:
                If True, clears the existing FAISS index and re-indexes
                all provided chunks from scratch. Use when changing the
                embedding model or doing a schema migration.

            auto_tombstone_deprecated:
                If True, chunks whose status is DEPRECATED are tombstoned
                in the vector store after indexing (so they're excluded from
                search by default, but still used for recency scoring in
                the ranking module).

        Returns:
            IndexingReport with full stats.
        """
        run_start = time.perf_counter()
        report = IndexingReport(total_chunks_received=len(chunks))

        if not chunks:
            logger.warning("IndexPipeline.index() called with empty chunk list.")
            return report

        logger.info(
            f"IndexPipeline starting | "
            f"chunks={len(chunks)} | "
            f"rebuild={rebuild}"
        )

        # ── Step 1: Validate all chunks have required fields ──────────────────
        invalid = self._validate_chunks(chunks)
        if invalid:
            for err in invalid:
                report.errors.append(err)
            logger.warning(f"Chunk validation errors: {len(invalid)}")

        valid_chunks = [c for c in chunks if c.chunk_id and c.text.strip()]

        # ── Step 2: Embed chunks ──────────────────────────────────────────────
        try:
            batch_result: BatchProcessingResult = self._processor.process(
                valid_chunks,
                resume=not rebuild,
                fresh_start=rebuild,
            )
        except Exception as e:
            msg = f"Embedding phase failed: {e}"
            logger.error(msg)
            report.errors.append(msg)
            return report

        report.chunks_encoded = batch_result.encoded_chunks
        report.chunks_from_cache = batch_result.skipped_chunks
        report.chunks_failed_encoding = batch_result.failed_chunks
        report.encoding_time_seconds = batch_result.total_time_seconds
        report.encoding_throughput_per_sec = batch_result.throughput_chunks_per_sec

        if batch_result.vectors.shape[0] == 0:
            report.errors.append("No vectors produced from embedding step.")
            return report

        # ── Step 3: Build chunk lookup for metadata injection ─────────────────
        # batch_result.chunk_ids is a subset of valid_chunks (some may have failed)
        chunk_id_to_chunk: Dict[str, DocumentChunk] = {
            c.chunk_id: c for c in valid_chunks
        }
        indexed_chunks = [
            chunk_id_to_chunk[cid]
            for cid in batch_result.chunk_ids
            if cid in chunk_id_to_chunk
        ]

        # ── Step 4: Write to vector store ─────────────────────────────────────
        try:
            if rebuild:
                self._store.rebuild_from_chunks(
                    indexed_chunks,
                    batch_result.vectors,
                    batch_result.chunk_ids,
                )
            else:
                added = self._store.index_chunks(
                    indexed_chunks,
                    batch_result.vectors,
                    batch_result.chunk_ids,
                )
                report.chunks_indexed = added
        except Exception as e:
            msg = f"Indexing to vector store failed: {e}"
            logger.error(msg)
            report.errors.append(msg)
            return report

        if rebuild:
            report.chunks_indexed = len(indexed_chunks)

        # ── Step 5: Tombstone deprecated chunks ───────────────────────────────
        if auto_tombstone_deprecated:
            tombstoned = self._store.soft_delete_by_status(DocumentStatus.DEPRECATED)
            report.chunks_deprecated_tombstoned = tombstoned
            if tombstoned:
                logger.info(
                    f"Auto-tombstoned {tombstoned} deprecated chunks "
                    f"(excluded from search, preserved for ranking context)"
                )

        # ── Step 6: Persist to disk ───────────────────────────────────────────
        try:
            self._store.save()
        except Exception as e:
            msg = f"Persist failed: {e}"
            logger.error(msg)
            report.errors.append(msg)

        # ── Finalize report ───────────────────────────────────────────────────
        report.total_vectors_in_store = self._store.total_live_vectors
        report.total_time_seconds = time.perf_counter() - run_start

        logger.info(
            f"IndexPipeline complete | "
            f"indexed={report.chunks_indexed} | "
            f"tombstoned={report.chunks_deprecated_tombstoned} | "
            f"total_live={report.total_vectors_in_store} | "
            f"time={report.total_time_seconds:.2f}s"
        )

        return report

    # ─── Validation ───────────────────────────────────────────────────────────

    def _validate_chunks(self, chunks: List[DocumentChunk]) -> List[str]:
        """Validate chunk integrity before embedding. Returns list of error strings."""
        errors = []
        seen_ids = set()

        for i, chunk in enumerate(chunks):
            prefix = f"chunk[{i}]"

            if not chunk.chunk_id:
                errors.append(f"{prefix}: missing chunk_id")

            if not chunk.text or not chunk.text.strip():
                errors.append(f"{prefix} (id={chunk.chunk_id[:8]}): empty text")

            if chunk.chunk_id in seen_ids:
                errors.append(
                    f"{prefix} (id={chunk.chunk_id[:8]}): duplicate chunk_id"
                )
            seen_ids.add(chunk.chunk_id)

            if not chunk.metadata:
                errors.append(f"{prefix}: missing metadata")
                continue

            if not chunk.metadata.doc_id:
                errors.append(f"{prefix}: metadata missing doc_id")

            if chunk.metadata.version_numeric <= 0:
                errors.append(
                    f"{prefix}: invalid version_numeric={chunk.metadata.version_numeric}"
                )

        return errors

    # ─── Convenience Methods ──────────────────────────────────────────────────

    def encode_query(self, query: str) -> np.ndarray:
        """
        Encode a user query string for retrieval.
        Proxy to the underlying EmbeddingEngine.
        """
        return self._engine.encode_query(query)

    def warmup(self):
        """Pre-load the embedding model."""
        self._engine.warmup()

    def get_store_health(self) -> Dict:
        """Return health report from the vector store."""
        return self._store.get_health_report()

    @property
    def store(self) -> VectorStoreManager:
        """Direct access to the VectorStoreManager (for retrieval engine)."""
        return self._store

    @property
    def engine(self) -> EmbeddingEngine:
        """Direct access to the EmbeddingEngine (for retrieval engine)."""
        return self._engine
