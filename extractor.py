"""
Document Text Extraction Module

Handles extraction from:
  - PDF  (via pypdf — preserves structure, handles multi-column)
  - DOCX (via python-docx — preserves paragraph/heading hierarchy)
  - TXT  (direct read with encoding detection)
  - MD   (markdown stripped to plain text)

Each extractor returns (raw_text, extraction_metadata) so the pipeline
always knows where text came from and any issues encountered.
"""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path
from typing import Dict, Optional, Tuple

from utils.logger import get_logger

logger = get_logger(__name__)


# ─── Extraction Result ────────────────────────────────────────────────────────

class ExtractionResult:
    """Holds the output of a single file extraction."""

    def __init__(
        self,
        text: str,
        page_count: int = 0,
        word_count: int = 0,
        extraction_method: str = "unknown",
        warnings: Optional[list] = None,
    ):
        self.text = text
        self.page_count = page_count
        self.word_count = word_count
        self.extraction_method = extraction_method
        self.warnings = warnings or []

    @property
    def is_empty(self) -> bool:
        return len(self.text.strip()) == 0

    def __repr__(self) -> str:
        return (
            f"ExtractionResult(method={self.extraction_method}, "
            f"pages={self.page_count}, words={self.word_count}, "
            f"warnings={len(self.warnings)})"
        )


# ─── Text Cleaning ────────────────────────────────────────────────────────────

def clean_extracted_text(text: str) -> str:
    """
    Normalize and clean raw extracted text before chunking.

    Operations:
      1. Unicode normalization (NFC)
      2. Remove null bytes and control characters
      3. Collapse repeated whitespace / blank lines
      4. Normalize dashes and quotes to ASCII equivalents
      5. Strip leading/trailing whitespace
    """
    if not text:
        return ""

    # 1. Unicode normalization
    text = unicodedata.normalize("NFC", text)

    # 2. Remove null bytes and most control characters (keep \n \t)
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", text)

    # 3. Normalize Unicode dashes → ASCII hyphen
    text = re.sub(r"[\u2010-\u2015\u2212]", "-", text)

    # 4. Normalize smart quotes → ASCII
    text = text.replace("\u2018", "'").replace("\u2019", "'")
    text = text.replace("\u201c", '"').replace("\u201d", '"')

    # 5. Collapse multiple spaces (but preserve single newlines)
    text = re.sub(r"[ \t]+", " ", text)

    # 6. Collapse more than 2 consecutive newlines → double newline
    text = re.sub(r"\n{3,}", "\n\n", text)

    # 7. Remove lines that are only numbers/dashes (common page headers/footers)
    lines = text.split("\n")
    cleaned_lines = []
    for line in lines:
        stripped = line.strip()
        # Skip lines that are purely numeric (page numbers)
        if re.fullmatch(r"\d{1,4}", stripped):
            continue
        # Skip lines that are purely dashes/underscores (decorative separators)
        if re.fullmatch(r"[-_=]{3,}", stripped):
            continue
        cleaned_lines.append(line)
    text = "\n".join(cleaned_lines)

    return text.strip()


# ─── PDF Extractor ────────────────────────────────────────────────────────────

def extract_pdf(file_path: Path) -> ExtractionResult:
    """
    Extract text from a PDF document.

    Strategy:
      - Iterates pages sequentially
      - Adds PAGE_BREAK markers to preserve structural context
      - Falls back gracefully on corrupt pages
    """
    try:
        from pypdf import PdfReader
    except ImportError:
        raise ImportError("pypdf not installed. Run: pip install pypdf")

    warnings = []
    pages_text = []

    try:
        reader = PdfReader(str(file_path))
        total_pages = len(reader.pages)

        for page_num, page in enumerate(reader.pages, start=1):
            try:
                page_text = page.extract_text() or ""

                if not page_text.strip():
                    warnings.append(f"Page {page_num}: no text extracted (possibly scanned image)")
                    continue

                # Insert page marker — useful for citation (section/page)
                pages_text.append(f"[PAGE {page_num}]\n{page_text}")

            except Exception as e:
                warnings.append(f"Page {page_num}: extraction error — {e}")
                continue

        full_text = "\n\n".join(pages_text)
        full_text = clean_extracted_text(full_text)

        word_count = len(full_text.split())
        logger.debug(
            f"PDF extracted | file={file_path.name} | "
            f"pages={total_pages} | words={word_count} | warnings={len(warnings)}"
        )

        return ExtractionResult(
            text=full_text,
            page_count=total_pages,
            word_count=word_count,
            extraction_method="pypdf",
            warnings=warnings,
        )

    except Exception as e:
        logger.error(f"PDF extraction failed for {file_path.name}: {e}")
        raise


# ─── DOCX Extractor ───────────────────────────────────────────────────────────

def extract_docx(file_path: Path) -> ExtractionResult:
    """
    Extract text from a DOCX file, preserving heading hierarchy.

    Headings are prefixed with markdown-style markers (## / ###) so
    the chunker can use them as natural split boundaries.
    """
    try:
        from docx import Document
    except ImportError:
        raise ImportError("python-docx not installed. Run: pip install python-docx")

    warnings = []
    lines = []

    try:
        doc = Document(str(file_path))

        for para in doc.paragraphs:
            text = para.text.strip()
            if not text:
                continue

            # Preserve heading structure for section detection
            style_name = para.style.name.lower() if para.style else ""
            if "heading 1" in style_name:
                lines.append(f"\n## {text}\n")
            elif "heading 2" in style_name or "heading 3" in style_name:
                lines.append(f"\n### {text}\n")
            else:
                lines.append(text)

        # Extract text from tables
        for table in doc.tables:
            for row in table.rows:
                row_texts = [cell.text.strip() for cell in row.cells if cell.text.strip()]
                if row_texts:
                    lines.append(" | ".join(row_texts))

        full_text = "\n".join(lines)
        full_text = clean_extracted_text(full_text)

        word_count = len(full_text.split())
        logger.debug(
            f"DOCX extracted | file={file_path.name} | words={word_count}"
        )

        return ExtractionResult(
            text=full_text,
            page_count=0,               # DOCX doesn't have fixed pages
            word_count=word_count,
            extraction_method="python-docx",
            warnings=warnings,
        )

    except Exception as e:
        logger.error(f"DOCX extraction failed for {file_path.name}: {e}")
        raise


# ─── TXT / Markdown Extractor ─────────────────────────────────────────────────

def extract_text_file(file_path: Path) -> ExtractionResult:
    """Extract plain text or markdown files with encoding detection."""
    encodings_to_try = ["utf-8", "utf-8-sig", "latin-1", "cp1252"]
    warnings = []
    text = None

    for encoding in encodings_to_try:
        try:
            text = file_path.read_text(encoding=encoding)
            break
        except UnicodeDecodeError:
            continue

    if text is None:
        raise ValueError(f"Could not decode {file_path.name} with any known encoding.")

    # Strip markdown syntax if .md
    if file_path.suffix.lower() == ".md":
        text = _strip_markdown(text)
        warnings.append("Markdown stripped to plain text.")

    text = clean_extracted_text(text)
    word_count = len(text.split())

    return ExtractionResult(
        text=text,
        page_count=0,
        word_count=word_count,
        extraction_method="plaintext",
        warnings=warnings,
    )


def _strip_markdown(text: str) -> str:
    """Remove markdown formatting markers, keep readable text."""
    # Remove code blocks
    text = re.sub(r"```[\s\S]*?```", "", text)
    text = re.sub(r"`[^`]+`", "", text)
    # Remove headers markers but keep text
    text = re.sub(r"^#{1,6}\s+", "", text, flags=re.MULTILINE)
    # Remove bold/italic
    text = re.sub(r"\*{1,2}(.+?)\*{1,2}", r"\1", text)
    text = re.sub(r"_{1,2}(.+?)_{1,2}", r"\1", text)
    # Remove links, keep label
    text = re.sub(r"\[(.+?)\]\(.+?\)", r"\1", text)
    # Remove horizontal rules
    text = re.sub(r"^[-*_]{3,}$", "", text, flags=re.MULTILINE)
    return text


# ─── Dispatcher ───────────────────────────────────────────────────────────────

def extract_document(file_path: Path) -> ExtractionResult:
    """
    Route extraction to the correct extractor based on file extension.

    Args:
        file_path: Path to the document file

    Returns:
        ExtractionResult with text and metadata

    Raises:
        ValueError: If file type is unsupported
        FileNotFoundError: If file does not exist
    """
    if not file_path.exists():
        raise FileNotFoundError(f"Document not found: {file_path}")

    if not file_path.is_file():
        raise ValueError(f"Path is not a file: {file_path}")

    ext = file_path.suffix.lower()

    logger.info(f"Extracting | file={file_path.name} | type={ext}")

    if ext == ".pdf":
        return extract_pdf(file_path)
    elif ext == ".docx":
        return extract_docx(file_path)
    elif ext in (".txt", ".md"):
        return extract_text_file(file_path)
    else:
        raise ValueError(
            f"Unsupported file type '{ext}'. "
            f"Supported: .pdf, .docx, .txt, .md"
        )
