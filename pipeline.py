"""
Document Ingestion Pipeline

The entry point for loading enterprise documents into the system.
Orchestrates: extraction → cleaning → chunking → metadata tagging → output.

Key features:
  - Batch processing with configurable parallelism
  - Deduplication via content hashing
  - Auto-deprecation via DocumentStateRegistry
  - Detailed per-document ingestion reports
  - Supports single file, directory, and list-of-files ingestion
"""

from __future__ import annotations

import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from ingestion.chunker import get_chunker
from ingestion.extractor import extract_document
from ingestion.metadata_parser import DocumentStateRegistry, build_metadata
from utils.config import CONFIG
from utils.logger import get_logger
from utils.models import DocumentChunk, DocumentStatus, IngestionResult

logger = get_logger(__name__)


class IngestionPipeline:
    """
    End-to-end document ingestion pipeline.

    Usage:
        pipeline = IngestionPipeline()

        # Ingest a single file
        result, chunks = pipeline.ingest_file(Path("documents/HR_Policy_v3.pdf"))

        # Ingest entire directory
        results, all_chunks = pipeline.ingest_directory(Path("documents/"))

    After ingestion, chunks are ready to be passed to the EmbeddingEngine.
    """

    def __init__(
        self,
        registry: Optional[DocumentStateRegistry] = None,
        chunking_strategy: str = "sentence",
    ):
        self.cfg = CONFIG.ingestion
        self.chunker = get_chunker(chunking_strategy)
        self.registry = registry or DocumentStateRegistry()
        self._seen_hashes: set = set()   # For deduplication within a session

        logger.info(
            f"IngestionPipeline initialized | "
            f"strategy={chunking_strategy} | "
            f"chunk_size={self.cfg.chunk_size} | "
            f"overlap={self.cfg.chunk_overlap}"
        )

    # ─── Single File Ingestion ────────────────────────────────────────────────

    def ingest_file(
        self,
        file_path: Path,
        metadata_overrides: Optional[Dict] = None,
    ) -> Tuple[IngestionResult, List[DocumentChunk]]:
        """
        Process a single document file end-to-end.

        Args:
            file_path:          Path to document (PDF/DOCX/TXT/MD)
            metadata_overrides: Optional dict to override auto-detected metadata
                                 Keys: doc_name, version, status, domain, author,
                                       department, publication_date

        Returns:
            (IngestionResult, List[DocumentChunk])
        """
        start_time = time.perf_counter()
        doc_id = str(uuid.uuid4())
        file_path = Path(file_path)

        logger.info(f"Ingesting | file={file_path.name}")

        # ── Step 1: Extract Text ──────────────────────────────────────────────
        try:
            extraction = extract_document(file_path)
        except Exception as e:
            logger.error(f"Extraction failed | file={file_path.name} | error={e}")
            return IngestionResult(
                source_file=str(file_path),
                doc_id=doc_id,
                doc_name=file_path.stem,
                success=False,
                error_message=f"Extraction error: {e}",
            ), []

        if extraction.is_empty:
            logger.warning(f"Empty document | file={file_path.name}")
            return IngestionResult(
                source_file=str(file_path),
                doc_id=doc_id,
                doc_name=file_path.stem,
                success=False,
                error_message="Document extracted to empty text.",
            ), []

        # ── Step 2: Build Metadata ────────────────────────────────────────────
        try:
            metadata = build_metadata(
                file_path=file_path,
                doc_text=extraction.text,
                doc_id=doc_id,
                overrides=metadata_overrides,
            )
        except Exception as e:
            logger.error(f"Metadata build failed | file={file_path.name} | error={e}")
            return IngestionResult(
                source_file=str(file_path),
                doc_id=doc_id,
                doc_name=file_path.stem,
                success=False,
                error_message=f"Metadata error: {e}",
            ), []

        # ── Step 3: Register with State Registry (auto-deprecation) ──────────
        determined_status = self.registry.register_document(metadata)
        metadata.status = determined_status
        logger.info(
            f"Registered | doc='{metadata.doc_name}' | "
            f"v{metadata.version} | status={determined_status.value}"
        )

        # ── Step 4: Chunk Document ────────────────────────────────────────────
        try:
            raw_chunks = self.chunker.chunk(extraction.text)
        except Exception as e:
            logger.error(f"Chunking failed | file={file_path.name} | error={e}")
            return IngestionResult(
                source_file=str(file_path),
                doc_id=doc_id,
                doc_name=metadata.doc_name,
                success=False,
                error_message=f"Chunking error: {e}",
            ), []

        if not raw_chunks:
            logger.warning(f"No chunks produced | file={file_path.name}")
            return IngestionResult(
                source_file=str(file_path),
                doc_id=doc_id,
                doc_name=metadata.doc_name,
                success=False,
                error_message="Chunking produced no output.",
            ), []

        # ── Step 5: Build DocumentChunk objects with metadata ─────────────────
        document_chunks = []
        duplicates_skipped = 0

        for idx, raw_chunk in enumerate(raw_chunks):
            # Deduplication — skip exact duplicate text
            if raw_chunk.text in self._seen_hashes:
                duplicates_skipped += 1
                continue
            self._seen_hashes.add(raw_chunk.text)

            # Clone metadata per chunk (mutable, safe)
            import copy
            chunk_metadata = copy.deepcopy(metadata)

            # Attach structural info detected by chunker
            if raw_chunk.detected_section:
                chunk_metadata.section = raw_chunk.detected_section

            chunk = DocumentChunk.create(
                text=raw_chunk.text,
                metadata=chunk_metadata,
                chunk_index=idx,
                total_chunks=len(raw_chunks),
            )
            document_chunks.append(chunk)

        elapsed_ms = (time.perf_counter() - start_time) * 1000

        logger.info(
            f"Ingested | doc='{metadata.doc_name}' | "
            f"v{metadata.version} | chunks={len(document_chunks)} | "
            f"skipped={duplicates_skipped} | {elapsed_ms:.1f}ms"
        )

        result = IngestionResult(
            source_file=str(file_path),
            doc_id=doc_id,
            doc_name=metadata.doc_name,
            success=True,
            chunks_created=len(document_chunks),
            total_characters=len(extraction.text),
            processing_time_ms=elapsed_ms,
        )

        return result, document_chunks

    # ─── Directory Ingestion ──────────────────────────────────────────────────

    def ingest_directory(
        self,
        directory: Path,
        recursive: bool = False,
        metadata_overrides_map: Optional[Dict[str, Dict]] = None,
    ) -> Tuple[List[IngestionResult], List[DocumentChunk]]:
        """
        Ingest all supported documents from a directory.

        Args:
            directory:              Path to document directory
            recursive:              Whether to search subdirectories
            metadata_overrides_map: Optional {filename: overrides_dict} mapping

        Returns:
            (list of IngestionResults, flat list of all DocumentChunks)
        """
        directory = Path(directory)
        if not directory.is_dir():
            raise NotADirectoryError(f"Not a directory: {directory}")

        # Gather files
        if recursive:
            files = [
                f for ext in self.cfg.supported_extensions
                for f in directory.rglob(f"*{ext}")
            ]
        else:
            files = [
                f for ext in self.cfg.supported_extensions
                for f in directory.glob(f"*{ext}")
            ]

        files = sorted(set(files))  # Remove duplicates, sort for determinism

        if not files:
            logger.warning(f"No supported documents found in: {directory}")
            return [], []

        logger.info(f"Directory ingestion | path={directory} | files={len(files)}")

        all_results = []
        all_chunks = []

        # Process files — use thread pool for I/O-bound extraction
        with ThreadPoolExecutor(max_workers=self.cfg.max_workers) as executor:
            future_to_file = {
                executor.submit(
                    self.ingest_file,
                    f,
                    (metadata_overrides_map or {}).get(f.name),
                ): f
                for f in files
            }

            for future in as_completed(future_to_file):
                file = future_to_file[future]
                try:
                    result, chunks = future.result()
                    all_results.append(result)
                    all_chunks.extend(chunks)
                except Exception as e:
                    logger.error(f"Unexpected error | file={file.name} | error={e}")
                    all_results.append(IngestionResult(
                        source_file=str(file),
                        doc_id=str(uuid.uuid4()),
                        doc_name=file.stem,
                        success=False,
                        error_message=str(e),
                    ))

        # Summary
        successful = sum(1 for r in all_results if r.success)
        total_chunks = sum(r.chunks_created for r in all_results)

        logger.info(
            f"Directory ingestion complete | "
            f"success={successful}/{len(files)} | "
            f"total_chunks={total_chunks}"
        )

        return all_results, all_chunks

    # ─── Batch from File List ─────────────────────────────────────────────────

    def ingest_files(
        self,
        file_paths: List[Path],
        metadata_overrides_map: Optional[Dict[str, Dict]] = None,
    ) -> Tuple[List[IngestionResult], List[DocumentChunk]]:
        """
        Ingest a specific list of files (mixed directories allowed).

        Useful when you want to ingest selectively rather than a full directory.
        """
        all_results = []
        all_chunks = []

        for file_path in file_paths:
            overrides = (metadata_overrides_map or {}).get(Path(file_path).name)
            result, chunks = self.ingest_file(Path(file_path), overrides)
            all_results.append(result)
            all_chunks.extend(chunks)

        return all_results, all_chunks

    # ─── Ingestion Report ─────────────────────────────────────────────────────

    def generate_report(self, results: List[IngestionResult]) -> Dict:
        """Generate a structured ingestion summary report."""
        successful = [r for r in results if r.success]
        failed = [r for r in results if not r.success]

        report = {
            "summary": {
                "total_files":      len(results),
                "successful":       len(successful),
                "failed":           len(failed),
                "total_chunks":     sum(r.chunks_created for r in successful),
                "total_characters": sum(r.total_characters for r in successful),
                "avg_time_ms":      (
                    sum(r.processing_time_ms for r in successful) / len(successful)
                    if successful else 0
                ),
            },
            "documents": [
                {
                    "file":   r.source_file,
                    "name":   r.doc_name,
                    "status": "success" if r.success else "failed",
                    "chunks": r.chunks_created,
                    "error":  r.error_message,
                }
                for r in results
            ],
            "registry_summary": self.registry.get_registry_summary(),
        }

        return report
