"""
Embedding Batch Processor

Handles large-scale, fault-tolerant embedding generation for document chunks.

Why this module exists:
  Encoding thousands of chunks against a GPU model is not trivial:
    - A single crash mid-batch loses all work
    - Memory pressure can OOM if batches are too large
    - Progress visibility is essential for long jobs
    - Some chunks may fail encoding without crashing the whole run

  This processor adds:
    - Checkpoint-based resume (restart from last completed batch)
    - Dynamic batch sizing to prevent GPU OOM
    - Per-chunk error isolation (one bad chunk doesn't kill the batch)
    - Rich progress tracking with ETA estimation
    - Encoding statistics for benchmarking

Typical usage:
    processor = BatchEmbeddingProcessor(engine)
    result = processor.process(chunks)
    # result.vectors  → np.ndarray (N, 768)
    # result.chunk_ids → List[str]
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from embeddings.embedding_engine import EmbeddingEngine
from utils.config import CONFIG
from utils.logger import get_logger
from utils.models import DocumentChunk

logger = get_logger(__name__)

# ─── Batch Processing Result ──────────────────────────────────────────────────

@dataclass
class BatchProcessingResult:
    """
    Full output of a batch embedding run.
    Contains vectors, IDs, and comprehensive statistics.
    """
    vectors: np.ndarray                  # shape (N, 768), float32
    chunk_ids: List[str]                 # parallel to vectors
    total_chunks: int = 0
    encoded_chunks: int = 0
    skipped_chunks: int = 0              # from cache
    failed_chunks: int = 0
    total_time_seconds: float = 0.0
    batches_processed: int = 0
    avg_batch_time_ms: float = 0.0
    throughput_chunks_per_sec: float = 0.0

    @property
    def success_rate(self) -> float:
        if self.total_chunks == 0:
            return 0.0
        return (self.encoded_chunks + self.skipped_chunks) / self.total_chunks

    def summary(self) -> str:
        return (
            f"BatchProcessingResult | "
            f"total={self.total_chunks} | "
            f"encoded={self.encoded_chunks} | "
            f"cached={self.skipped_chunks} | "
            f"failed={self.failed_chunks} | "
            f"throughput={self.throughput_chunks_per_sec:.1f}/s | "
            f"time={self.total_time_seconds:.1f}s"
        )


# ─── Checkpoint Manager ───────────────────────────────────────────────────────

class CheckpointManager:
    """
    Persists batch processing progress to disk.

    If the process is interrupted mid-run, the next run will:
      1. Load the checkpoint
      2. Identify already-processed chunk IDs
      3. Skip those chunks
      4. Resume from the first unprocessed batch

    Checkpoint format (JSON):
        {
          "run_id": "...",
          "processed_chunk_ids": [...],
          "batches_completed": 5,
          "last_updated": "2024-..."
        }
    """

    def __init__(self, checkpoint_path: Optional[Path] = None):
        self._path = checkpoint_path or (
            Path(CONFIG.embedding.cache_dir or ".") / "batch_checkpoint.json"
        )
        self._data: Dict = {
            "processed_chunk_ids": [],
            "batches_completed": 0,
        }
        self._processed_set: set = set()
        self._load()

    def _load(self):
        if self._path.exists():
            try:
                with open(self._path, "r") as f:
                    self._data = json.load(f)
                self._processed_set = set(self._data.get("processed_chunk_ids", []))
                logger.info(
                    f"Checkpoint loaded | "
                    f"previously_processed={len(self._processed_set)} chunks"
                )
            except Exception as e:
                logger.warning(f"Checkpoint load failed: {e}")

    def _save(self):
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._data["processed_chunk_ids"] = list(self._processed_set)
        with open(self._path, "w") as f:
            json.dump(self._data, f, indent=2)

    def is_processed(self, chunk_id: str) -> bool:
        return chunk_id in self._processed_set

    def mark_batch_done(self, chunk_ids: List[str]):
        for cid in chunk_ids:
            self._processed_set.add(cid)
        self._data["batches_completed"] = self._data.get("batches_completed", 0) + 1
        self._save()

    def clear(self):
        """Reset checkpoint — call before a fresh full run."""
        self._processed_set = set()
        self._data = {"processed_chunk_ids": [], "batches_completed": 0}
        if self._path.exists():
            self._path.unlink()
        logger.info("Checkpoint cleared.")

    @property
    def processed_count(self) -> int:
        return len(self._processed_set)


# ─── Dynamic Batch Sizer ──────────────────────────────────────────────────────

class DynamicBatchSizer:
    """
    Adaptively adjusts batch size during encoding based on OOM signals.

    Starts at the configured batch_size (64 for 10GB VRAM).
    If a batch causes an OOM error, halves the batch size and retries.
    If N consecutive batches succeed, gradually increases size again.

    This prevents crashes while maximizing GPU utilization.
    """

    MIN_BATCH = 4
    GROWTH_INTERVAL = 10   # batches before trying to grow

    def __init__(self, initial_size: int = 64):
        self._current = initial_size
        self._consecutive_successes = 0

    def get(self) -> int:
        return self._current

    def on_success(self):
        self._consecutive_successes += 1
        if self._consecutive_successes >= self.GROWTH_INTERVAL:
            new_size = min(self._current + 8, CONFIG.embedding.batch_size)
            if new_size != self._current:
                logger.debug(f"Batch size increased: {self._current} → {new_size}")
                self._current = new_size
            self._consecutive_successes = 0

    def on_oom(self):
        old = self._current
        self._current = max(self._current // 2, self.MIN_BATCH)
        self._consecutive_successes = 0
        logger.warning(f"OOM detected — batch size reduced: {old} → {self._current}")


# ─── Progress Tracker ─────────────────────────────────────────────────────────

class ProgressTracker:
    """
    Tracks embedding throughput and provides ETA estimation.
    Logs progress at configurable intervals.
    """

    def __init__(self, total: int, log_every_n: int = 200):
        self._total = total
        self._done = 0
        self._start_time = time.perf_counter()
        self._log_every = log_every_n
        self._last_log_count = 0

    def update(self, count: int):
        self._done += count
        if self._done - self._last_log_count >= self._log_every:
            self._log_progress()
            self._last_log_count = self._done

    def _log_progress(self):
        elapsed = time.perf_counter() - self._start_time
        pct = self._done / self._total * 100 if self._total else 0
        rate = self._done / elapsed if elapsed > 0 else 0
        remaining = (self._total - self._done) / rate if rate > 0 else 0

        logger.info(
            f"Embedding progress | "
            f"{self._done}/{self._total} ({pct:.1f}%) | "
            f"{rate:.1f} chunks/s | "
            f"ETA: {remaining:.0f}s"
        )

    def finish(self) -> float:
        elapsed = time.perf_counter() - self._start_time
        rate = self._done / elapsed if elapsed > 0 else 0
        logger.info(
            f"Embedding complete | "
            f"{self._done}/{self._total} | "
            f"{rate:.1f} chunks/s | "
            f"total={elapsed:.2f}s"
        )
        return elapsed


# ─── Main Batch Processor ─────────────────────────────────────────────────────

class BatchEmbeddingProcessor:
    """
    Fault-tolerant batch processor for large-scale chunk embedding.

    Integrates:
        EmbeddingEngine        — actual GPU encoding
        CheckpointManager      — resume on crash
        DynamicBatchSizer      — adaptive GPU memory management
        ProgressTracker        — real-time throughput monitoring

    Usage:
        engine = EmbeddingEngine()
        processor = BatchEmbeddingProcessor(engine)
        result = processor.process(chunks, resume=True)
    """

    def __init__(
        self,
        engine: EmbeddingEngine,
        use_checkpoints: bool = True,
    ):
        self._engine = engine
        self._use_checkpoints = use_checkpoints
        self._checkpoint = CheckpointManager() if use_checkpoints else None
        self._batch_sizer = DynamicBatchSizer(CONFIG.embedding.batch_size)

    def process(
        self,
        chunks: List[DocumentChunk],
        resume: bool = True,
        fresh_start: bool = False,
    ) -> BatchProcessingResult:
        """
        Encode all chunks to vectors with fault tolerance.

        Args:
            chunks:      List of DocumentChunk to encode
            resume:      Resume from checkpoint if available
            fresh_start: Clear checkpoint and re-encode everything

        Returns:
            BatchProcessingResult with vectors array and statistics
        """
        if not chunks:
            return BatchProcessingResult(
                vectors=np.empty((0, self._engine.embedding_dim), dtype=np.float32),
                chunk_ids=[],
            )

        # Fresh start — clear previous checkpoint
        if fresh_start and self._checkpoint:
            self._checkpoint.clear()

        total = len(chunks)
        logger.info(
            f"BatchEmbeddingProcessor starting | "
            f"total_chunks={total} | "
            f"resume={resume} | "
            f"checkpointing={self._use_checkpoints}"
        )

        # ── Filter already-processed chunks (if resuming) ────────────────────
        if resume and self._checkpoint and self._checkpoint.processed_count > 0:
            pending_chunks = [
                c for c in chunks
                if not self._checkpoint.is_processed(c.chunk_id)
            ]
            already_done = total - len(pending_chunks)
            logger.info(
                f"Resuming from checkpoint | "
                f"already_processed={already_done} | "
                f"remaining={len(pending_chunks)}"
            )
        else:
            pending_chunks = chunks

        # ── Encoding loop ─────────────────────────────────────────────────────
        all_vectors: List[np.ndarray] = []
        all_chunk_ids: List[str] = []
        failed_chunk_ids: List[str] = []

        tracker = ProgressTracker(len(pending_chunks))
        batches_processed = 0
        batch_times: List[float] = []

        i = 0
        while i < len(pending_chunks):
            batch_size = self._batch_sizer.get()
            batch = pending_chunks[i: i + batch_size]
            batch_start = time.perf_counter()

            try:
                vectors, ids = self._engine.encode_chunks(batch)

                all_vectors.append(vectors)
                all_chunk_ids.extend(ids)

                if self._checkpoint:
                    self._checkpoint.mark_batch_done(ids)

                batch_elapsed_ms = (time.perf_counter() - batch_start) * 1000
                batch_times.append(batch_elapsed_ms)
                self._batch_sizer.on_success()
                tracker.update(len(batch))
                batches_processed += 1
                i += batch_size

            except RuntimeError as e:
                if "out of memory" in str(e).lower() or "cuda" in str(e).lower():
                    # OOM — reduce batch size and retry same batch
                    self._batch_sizer.on_oom()
                    if self._batch_sizer.get() == self._batch_sizer.MIN_BATCH:
                        # Can't shrink further — skip these chunks
                        logger.error(
                            f"Batch failed even at min size | "
                            f"skipping {len(batch)} chunks"
                        )
                        failed_chunk_ids.extend(c.chunk_id for c in batch)
                        i += batch_size
                    # else: retry with smaller batch (i not incremented)
                else:
                    # Non-OOM error — log and skip batch
                    logger.error(f"Batch encoding error: {e} | skipping batch")
                    failed_chunk_ids.extend(c.chunk_id for c in batch)
                    i += batch_size

            except Exception as e:
                logger.error(f"Unexpected batch error: {e} | skipping batch")
                failed_chunk_ids.extend(c.chunk_id for c in batch)
                i += batch_size

        total_time = tracker.finish()

        # ── Assemble result matrix ────────────────────────────────────────────
        if all_vectors:
            final_vectors = np.vstack(all_vectors)
        else:
            final_vectors = np.empty(
                (0, self._engine.embedding_dim), dtype=np.float32
            )

        avg_batch_ms = sum(batch_times) / len(batch_times) if batch_times else 0
        throughput = len(all_chunk_ids) / total_time if total_time > 0 else 0

        result = BatchProcessingResult(
            vectors=final_vectors,
            chunk_ids=all_chunk_ids,
            total_chunks=total,
            encoded_chunks=len(all_chunk_ids),
            skipped_chunks=total - len(pending_chunks),
            failed_chunks=len(failed_chunk_ids),
            total_time_seconds=total_time,
            batches_processed=batches_processed,
            avg_batch_time_ms=avg_batch_ms,
            throughput_chunks_per_sec=throughput,
        )

        logger.info(result.summary())

        if failed_chunk_ids:
            logger.warning(
                f"{len(failed_chunk_ids)} chunks failed encoding | "
                f"IDs: {failed_chunk_ids[:5]}{'...' if len(failed_chunk_ids) > 5 else ''}"
            )

        return result
