"""
Core data models for the Enterprise Knowledge Intelligence System.

DocumentChunk is the atomic unit that flows through every pipeline stage:
ingestion → embedding → vector store → retrieval → ranking → generation.
"""

from __future__ import annotations

import hashlib
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional


# ─── Enumerations ─────────────────────────────────────────────────────────────

class DocumentStatus(str, Enum):
    """Lifecycle state of a document version."""
    ACTIVE      = "active"       # Current, valid, should be prioritized
    DEPRECATED  = "deprecated"   # Superseded by newer version
    ARCHIVED    = "archived"     # Kept for historical reference only
    DRAFT       = "draft"        # Not yet officially published


class DocumentDomain(str, Enum):
    """Enterprise document category."""
    HR          = "hr"
    LEGAL       = "legal"
    COMPLIANCE  = "compliance"
    FINANCE     = "finance"
    OPERATIONS  = "operations"
    IT          = "it"
    GENERAL     = "general"


# ─── Document Metadata ────────────────────────────────────────────────────────

@dataclass
class DocumentMetadata:
    """
    Versioning and lifecycle metadata attached to every document chunk.
    This drives the version-aware ranking mechanism.
    """

    # Identity
    doc_id: str                          # Unique document identifier
    doc_name: str                        # Human-readable document name
    source_file: str                     # Original file path / name

    # Versioning — CRITICAL for ranking
    version: str = "1.0"                 # Semantic version string e.g. "3.2"
    version_numeric: float = 1.0         # Parsed float for comparison e.g. 3.2
    status: DocumentStatus = DocumentStatus.ACTIVE

    # Temporal metadata
    publication_date: Optional[datetime] = None
    last_modified: Optional[datetime] = None
    ingestion_timestamp: datetime = field(default_factory=datetime.utcnow)

    # Structural metadata
    domain: str = DocumentDomain.GENERAL.value
    section: Optional[str] = None       # e.g. "4.1 Reimbursement Eligibility"
    page_number: Optional[int] = None
    total_pages: Optional[int] = None

    # Content classification
    tags: List[str] = field(default_factory=list)
    language: str = "en"

    # Provenance
    author: Optional[str] = None
    department: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Serialize metadata to a flat dictionary (for FAISS payload storage)."""
        return {
            "doc_id":               self.doc_id,
            "doc_name":             self.doc_name,
            "source_file":          self.source_file,
            "version":              self.version,
            "version_numeric":      self.version_numeric,
            "status":               self.status.value if isinstance(self.status, DocumentStatus) else self.status,
            "publication_date":     self.publication_date.isoformat() if self.publication_date else None,
            "last_modified":        self.last_modified.isoformat() if self.last_modified else None,
            "ingestion_timestamp":  self.ingestion_timestamp.isoformat(),
            "domain":               self.domain,
            "section":              self.section,
            "page_number":          self.page_number,
            "total_pages":          self.total_pages,
            "tags":                 self.tags,
            "language":             self.language,
            "author":               self.author,
            "department":           self.department,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> DocumentMetadata:
        """Deserialize from flat dictionary."""
        pub_date = data.get("publication_date")
        last_mod = data.get("last_modified")
        ing_ts   = data.get("ingestion_timestamp")

        return cls(
            doc_id              = data["doc_id"],
            doc_name            = data["doc_name"],
            source_file         = data["source_file"],
            version             = data.get("version", "1.0"),
            version_numeric     = float(data.get("version_numeric", 1.0)),
            status              = DocumentStatus(data.get("status", "active")),
            publication_date    = datetime.fromisoformat(pub_date) if pub_date else None,
            last_modified       = datetime.fromisoformat(last_mod) if last_mod else None,
            ingestion_timestamp = datetime.fromisoformat(ing_ts) if ing_ts else datetime.utcnow(),
            domain              = data.get("domain", "general"),
            section             = data.get("section"),
            page_number         = data.get("page_number"),
            total_pages         = data.get("total_pages"),
            tags                = data.get("tags", []),
            language            = data.get("language", "en"),
            author              = data.get("author"),
            department          = data.get("department"),
        )


# ─── Document Chunk ───────────────────────────────────────────────────────────

@dataclass
class DocumentChunk:
    """
    Atomic unit of the knowledge pipeline.

    One chunk = one retrievable piece of text + its full metadata.
    Every chunk gets its own embedding vector in FAISS.
    """

    chunk_id: str                        # Globally unique chunk identifier
    text: str                            # The actual text content
    metadata: DocumentMetadata

    # Chunk positional info
    chunk_index: int = 0                 # Position within the source document
    total_chunks: int = 1                # Total chunks from this document

    # Content fingerprint — for deduplication
    content_hash: str = field(init=False)

    def __post_init__(self):
        self.content_hash = hashlib.sha256(
            self.text.encode("utf-8")
        ).hexdigest()

    @classmethod
    def create(
        cls,
        text: str,
        metadata: DocumentMetadata,
        chunk_index: int = 0,
        total_chunks: int = 1,
    ) -> DocumentChunk:
        """Factory method — auto-generates chunk_id."""
        chunk_id = str(uuid.uuid4())
        return cls(
            chunk_id=chunk_id,
            text=text,
            metadata=metadata,
            chunk_index=chunk_index,
            total_chunks=total_chunks,
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "chunk_id":     self.chunk_id,
            "text":         self.text,
            "chunk_index":  self.chunk_index,
            "total_chunks": self.total_chunks,
            "content_hash": self.content_hash,
            "metadata":     self.metadata.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> DocumentChunk:
        metadata = DocumentMetadata.from_dict(data["metadata"])
        obj = cls(
            chunk_id    = data["chunk_id"],
            text        = data["text"],
            metadata    = metadata,
            chunk_index = data.get("chunk_index", 0),
            total_chunks= data.get("total_chunks", 1),
        )
        return obj

    def __repr__(self) -> str:
        return (
            f"DocumentChunk("
            f"id={self.chunk_id[:8]}..., "
            f"doc='{self.metadata.doc_name}', "
            f"v{self.metadata.version}, "
            f"status={self.metadata.status.value}, "
            f"chars={len(self.text)})"
        )


# ─── Ingestion Result ─────────────────────────────────────────────────────────

@dataclass
class IngestionResult:
    """Summary returned after processing one document file."""

    source_file: str
    doc_id: str
    doc_name: str
    success: bool
    chunks_created: int = 0
    total_characters: int = 0
    error_message: Optional[str] = None
    processing_time_ms: float = 0.0

    def __repr__(self) -> str:
        status = "OK" if self.success else f"FAILED: {self.error_message}"
        return (
            f"IngestionResult({self.doc_name} v — "
            f"{self.chunks_created} chunks — {status})"
        )
