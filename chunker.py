"""
Semantic Chunking Module

Splits extracted document text into overlapping chunks optimized for:
  - Embedding model token limits (512 tokens for all-mpnet-base-v2)
  - Semantic coherence (splits on sentence/paragraph boundaries)
  - Context preservation (overlap ensures no boundary information loss)

Two strategies are available:
  - SentenceAwareChunker: Splits on sentence boundaries (default, recommended)
  - RecursiveChunker: Recursive character splitting (fallback)
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Optional

from utils.config import CONFIG
from utils.logger import get_logger

logger = get_logger(__name__)


# ─── Chunk Data ───────────────────────────────────────────────────────────────

@dataclass
class RawChunk:
    """
    A raw text chunk before metadata is attached.
    Metadata attachment happens in the pipeline, not here.
    """
    text: str
    char_start: int          # Character offset in original document
    char_end: int
    chunk_index: int
    detected_section: Optional[str] = None  # Section heading if detected


# ─── Abstract Base ────────────────────────────────────────────────────────────

class BaseChunker(ABC):
    """Interface all chunkers must implement."""

    def __init__(self, chunk_size: int, chunk_overlap: int, min_chunk_length: int):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.min_chunk_length = min_chunk_length

    @abstractmethod
    def chunk(self, text: str) -> List[RawChunk]:
        """Split text into chunks. Returns list of RawChunk objects."""
        ...


# ─── Sentence-Aware Chunker (Primary) ────────────────────────────────────────

class SentenceAwareChunker(BaseChunker):
    """
    Splits text at sentence boundaries to preserve semantic coherence.

    Algorithm:
      1. Split text into sentences using regex patterns
      2. Greedily accumulate sentences until chunk_size is reached
      3. When limit hit, save chunk and start new one with overlap window
      4. Respect paragraph boundaries as natural hard splits

    This is superior to naive character splitting because retrieved chunks
    will not cut off mid-sentence — critical for LLM context quality.
    """

    # Sentence ending patterns — handles abbreviations like "Mr.", "Dr.", "e.g."
    SENTENCE_ENDINGS = re.compile(
        r'(?<!\w\.\w.)(?<![A-Z][a-z]\.)(?<=\.|\?|!)\s+(?=[A-Z])'
    )

    # Section heading pattern — "## Heading" or "### Heading" from DOCX extractor
    HEADING_PATTERN = re.compile(r'^#{1,3}\s+.+$', re.MULTILINE)

    def chunk(self, text: str) -> List[RawChunk]:
        """
        Main entry point — splits text into sentence-aware chunks.
        """
        if not text or not text.strip():
            return []

        # Split into paragraphs first (preserves structural context)
        paragraphs = self._split_paragraphs(text)
        chunks = []
        current_sentences = []
        current_length = 0
        char_cursor = 0
        chunk_idx = 0
        current_section = None

        for para in paragraphs:
            para = para.strip()
            if not para:
                continue

            # Split paragraph into lines; extract leading heading if present
            lines = para.split('\n')
            first_line = lines[0].strip()

            if self.HEADING_PATTERN.match(first_line):
                # Update current section name
                current_section = re.sub(r'^#{1,3}\s+', '', first_line).strip()
                # Continue processing remaining lines as content
                para = '\n'.join(lines[1:]).strip()
                if not para:
                    continue

            sentences = self._split_sentences(para)

            for sentence in sentences:
                sentence = sentence.strip()
                if not sentence:
                    continue

                sentence_len = len(sentence)

                # If adding this sentence would exceed chunk_size, flush current chunk
                if current_length + sentence_len > self.chunk_size and current_sentences:
                    chunk_text = " ".join(current_sentences)

                    if len(chunk_text) >= self.min_chunk_length:
                        chunks.append(RawChunk(
                            text=chunk_text,
                            char_start=char_cursor,
                            char_end=char_cursor + len(chunk_text),
                            chunk_index=chunk_idx,
                            detected_section=current_section,
                        ))
                        chunk_idx += 1
                        char_cursor += len(chunk_text)

                    # Build overlap: keep last N chars worth of sentences
                    current_sentences, current_length = self._build_overlap(current_sentences)

                current_sentences.append(sentence)
                current_length += sentence_len + 1  # +1 for space

        # Flush remaining
        if current_sentences:
            chunk_text = " ".join(current_sentences)
            if len(chunk_text) >= self.min_chunk_length:
                chunks.append(RawChunk(
                    text=chunk_text,
                    char_start=char_cursor,
                    char_end=char_cursor + len(chunk_text),
                    chunk_index=chunk_idx,
                    detected_section=current_section,
                ))

        logger.debug(f"Chunked | total_chunks={len(chunks)} | strategy=sentence-aware")
        return chunks

    def _split_paragraphs(self, text: str) -> List[str]:
        """Split on double newlines (paragraph boundary)."""
        return re.split(r'\n\s*\n', text)

    def _split_sentences(self, paragraph: str) -> List[str]:
        """Split paragraph into individual sentences."""
        # Replace common abbreviations to avoid false splits
        protected = paragraph
        protected = re.sub(r'\b(Mr|Mrs|Ms|Dr|Prof|Sr|Jr|vs|etc|e\.g|i\.e|Fig|Eq)\.',
                           lambda m: m.group().replace('.', '<DOT>'),
                           protected)

        parts = self.SENTENCE_ENDINGS.split(protected)

        # Restore abbreviation dots
        sentences = [p.replace('<DOT>', '.') for p in parts]
        return [s.strip() for s in sentences if s.strip()]

    def _build_overlap(self, sentences: List[str]) -> tuple:
        """
        Build overlap window from end of current chunk.
        Returns (overlap_sentences, overlap_length).
        """
        overlap_sentences = []
        overlap_length = 0

        for sentence in reversed(sentences):
            if overlap_length + len(sentence) > self.chunk_overlap:
                break
            overlap_sentences.insert(0, sentence)
            overlap_length += len(sentence) + 1

        return overlap_sentences, overlap_length


# ─── Recursive Chunker (Fallback) ─────────────────────────────────────────────

class RecursiveChunker(BaseChunker):
    """
    Fallback chunker — splits recursively on separators.

    Used when sentence splitting produces chunks that are too small
    (e.g., legal documents with very short sentences, tables, code).
    """

    SEPARATORS = ["\n\n", "\n", ". ", " ", ""]

    def chunk(self, text: str) -> List[RawChunk]:
        raw_chunks = self._split_recursive(text, self.SEPARATORS)
        results = []
        char_cursor = 0

        for idx, chunk_text in enumerate(raw_chunks):
            chunk_text = chunk_text.strip()
            if len(chunk_text) < self.min_chunk_length:
                continue

            results.append(RawChunk(
                text=chunk_text,
                char_start=char_cursor,
                char_end=char_cursor + len(chunk_text),
                chunk_index=idx,
            ))
            char_cursor += len(chunk_text)

        logger.debug(f"Chunked | total_chunks={len(results)} | strategy=recursive")
        return results

    def _split_recursive(self, text: str, separators: List[str]) -> List[str]:
        """Recursively split using the first separator that works."""
        if not separators:
            return [text]

        separator = separators[0]
        splits = text.split(separator) if separator else list(text)
        good_splits = []
        current = []
        current_len = 0

        for split in splits:
            if not split:
                continue
            split_len = len(split)

            if current_len + split_len > self.chunk_size:
                if current:
                    merged = separator.join(current)
                    good_splits.append(merged)

                    # Overlap
                    overlap = []
                    overlap_len = 0
                    for s in reversed(current):
                        if overlap_len + len(s) > self.chunk_overlap:
                            break
                        overlap.insert(0, s)
                        overlap_len += len(s)
                    current = overlap
                    current_len = overlap_len

            current.append(split)
            current_len += split_len

        if current:
            good_splits.append(separator.join(current))

        # Recursively handle splits that are still too long
        final = []
        for s in good_splits:
            if len(s) > self.chunk_size and len(separators) > 1:
                final.extend(self._split_recursive(s, separators[1:]))
            else:
                final.append(s)

        return final


# ─── Chunker Factory ──────────────────────────────────────────────────────────

def get_chunker(strategy: str = "sentence") -> BaseChunker:
    """
    Factory function to get the appropriate chunker.

    Args:
        strategy: "sentence" (default) or "recursive"

    Returns:
        Configured chunker instance
    """
    cfg = CONFIG.ingestion

    if strategy == "sentence":
        return SentenceAwareChunker(
            chunk_size=cfg.chunk_size,
            chunk_overlap=cfg.chunk_overlap,
            min_chunk_length=cfg.min_chunk_length,
        )
    elif strategy == "recursive":
        return RecursiveChunker(
            chunk_size=cfg.chunk_size,
            chunk_overlap=cfg.chunk_overlap,
            min_chunk_length=cfg.min_chunk_length,
        )
    else:
        raise ValueError(f"Unknown chunking strategy: '{strategy}'. Use 'sentence' or 'recursive'.")
