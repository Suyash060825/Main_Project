"""
Metadata Parsing and Lifecycle Management Module

Extracts version, status, publication date, and domain metadata from:
  1. Filename patterns   (e.g. "HR_Policy_v3.2_2024.pdf")
  2. Document content    (e.g. first-page headers, "Effective Date: ...")
  3. Explicit user input (highest priority — overrides everything)

Also manages the document state registry which tracks which version
of each document is currently ACTIVE vs DEPRECATED. This is the
foundation of the version-aware ranking mechanism.
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from utils.config import CONFIG
from utils.logger import get_logger
from utils.models import DocumentDomain, DocumentMetadata, DocumentStatus

logger = get_logger(__name__)


# ─── Version Extraction ───────────────────────────────────────────────────────

# Patterns in order of specificity — first match wins
VERSION_PATTERNS = [
    re.compile(r'[_\-\s]v(\d+)[\._](\d+)', re.IGNORECASE),   # v3.2 or v3_2
    re.compile(r'[_\-\s]v(\d+)', re.IGNORECASE),              # v3
    re.compile(r'version[_\-\s](\d+)[\._](\d+)', re.IGNORECASE),
    re.compile(r'version[_\-\s](\d+)', re.IGNORECASE),
    re.compile(r'rev[_\-\s](\d+)[\._](\d+)', re.IGNORECASE),  # rev2.1
    re.compile(r'[\(\[](\d+)[\._](\d+)[\)\]]'),               # (3.2) or [3.2]
]

# Date patterns in filenames
DATE_PATTERNS = [
    (re.compile(r'(\d{4})[_\-](\d{2})[_\-](\d{2})'), "%Y-%m-%d"),  # 2024-05-10
    (re.compile(r'(\d{2})[_\-](\d{2})[_\-](\d{4})'), "%d-%m-%Y"),  # 10-05-2024
    (re.compile(r'(\d{4})'), "%Y"),                                   # 2024 alone
]

# Document status keywords in filenames
DEPRECATED_KEYWORDS = ["deprecated", "old", "archive", "obsolete", "superseded", "draft"]
ACTIVE_KEYWORDS = ["current", "latest", "final", "active", "approved"]


def parse_version_from_filename(filename: str) -> Tuple[str, float]:
    """
    Extract version string and numeric version from filename.

    Returns:
        Tuple of (version_string, version_numeric)
        e.g. ("3.2", 3.2) or ("1.0", 1.0) as default
    """
    stem = Path(filename).stem

    for pattern in VERSION_PATTERNS:
        match = pattern.search(stem)
        if match:
            groups = match.groups()
            if len(groups) == 2:
                version_str = f"{groups[0]}.{groups[1]}"
                try:
                    version_num = float(version_str)
                    return version_str, version_num
                except ValueError:
                    pass
            elif len(groups) == 1:
                version_str = f"{groups[0]}.0"
                try:
                    version_num = float(version_str)
                    return version_str, version_num
                except ValueError:
                    pass

    return "1.0", 1.0  # Default


def parse_date_from_filename(filename: str) -> Optional[datetime]:
    """Extract publication date from filename patterns."""
    stem = Path(filename).stem

    for pattern, fmt in DATE_PATTERNS:
        match = pattern.search(stem)
        if match:
            try:
                date_str = "-".join(match.groups())
                return datetime.strptime(date_str, fmt.replace("%Y", "%Y").replace("%m", "%m").replace("%d", "%d"))
            except ValueError:
                continue

    return None


def infer_status_from_filename(filename: str) -> DocumentStatus:
    """Infer document status from filename keywords."""
    lower = filename.lower()

    for kw in DEPRECATED_KEYWORDS:
        if kw in lower:
            return DocumentStatus.DEPRECATED

    for kw in ACTIVE_KEYWORDS:
        if kw in lower:
            return DocumentStatus.ACTIVE

    return DocumentStatus.ACTIVE  # Default assumption


def infer_domain_from_filename(filename: str) -> str:
    """Map filename to a document domain based on keywords."""
    lower = filename.lower()

    domain_keywords = {
        DocumentDomain.HR.value:          ["hr", "human_resource", "leave", "policy", "employee", "attendance"],
        DocumentDomain.LEGAL.value:       ["legal", "contract", "nda", "agreement", "litigation"],
        DocumentDomain.COMPLIANCE.value:  ["compliance", "audit", "regulatory", "gdpr", "sox", "hipaa"],
        DocumentDomain.FINANCE.value:     ["finance", "budget", "expense", "reimbursement", "payroll"],
        DocumentDomain.OPERATIONS.value:  ["operations", "ops", "process", "sop", "manual"],
        DocumentDomain.IT.value:          ["it", "tech", "security", "network", "software"],
    }

    for domain, keywords in domain_keywords.items():
        for kw in keywords:
            if kw in lower:
                return domain

    return DocumentDomain.GENERAL.value


def extract_metadata_from_content(text: str) -> Dict:
    """
    Scan document content (first 2000 chars) for metadata signals.

    Looks for patterns like:
      - "Effective Date: January 2024"
      - "Version: 3.2"
      - "Author: HR Department"
      - "Department: Finance"
    """
    header_text = text[:2000]
    metadata = {}

    # Effective / Publication date
    date_patterns_content = [
        re.compile(r'(?:effective|published|publication|issue)[d\s]*date[:\s]+([A-Za-z0-9,\s]+)', re.IGNORECASE),
        re.compile(r'(?:date)[:\s]+(\d{1,2}[\s/-]\w+[\s/-]\d{2,4})', re.IGNORECASE),
    ]
    for p in date_patterns_content:
        m = p.search(header_text)
        if m:
            metadata["publication_date_raw"] = m.group(1).strip()
            break

    # Version in content
    content_version_pattern = re.compile(
        r'(?:version|ver|rev(?:ision)?)[:\s]+(\d+\.?\d*)', re.IGNORECASE
    )
    m = content_version_pattern.search(header_text)
    if m:
        metadata["version_from_content"] = m.group(1)

    # Author
    author_pattern = re.compile(
        r'(?:author|prepared by|written by)[:\s]+([A-Za-z\s,\.]+)', re.IGNORECASE
    )
    m = author_pattern.search(header_text)
    if m:
        metadata["author"] = m.group(1).strip()[:100]

    # Department
    dept_pattern = re.compile(
        r'(?:department|dept|division)[:\s]+([A-Za-z\s,\.]+)', re.IGNORECASE
    )
    m = dept_pattern.search(header_text)
    if m:
        metadata["department"] = m.group(1).strip()[:100]

    return metadata


# ─── Metadata Builder ─────────────────────────────────────────────────────────

def build_metadata(
    file_path: Path,
    doc_text: str,
    doc_id: str,
    overrides: Optional[Dict] = None,
) -> DocumentMetadata:
    """
    Construct full DocumentMetadata for a file.

    Priority order:
      1. explicit overrides (user-supplied)
      2. filename patterns
      3. content scanning
      4. defaults

    Args:
        file_path:  Path to the document file
        doc_text:   Extracted text (first 2000 chars scanned)
        doc_id:     Pre-generated document UUID
        overrides:  Dict of field overrides from caller

    Returns:
        Complete DocumentMetadata instance
    """
    overrides = overrides or {}
    filename = file_path.name
    doc_name = overrides.get("doc_name", Path(filename).stem.replace("_", " ").replace("-", " ").title())

    # ── Version ──────────────────────────────────────────────────────────────
    if "version" in overrides:
        version_str = str(overrides["version"])
        try:
            version_num = float(version_str)
        except ValueError:
            version_num = 1.0
    else:
        version_str, version_num = parse_version_from_filename(filename)

        # Content can override filename version (content is more authoritative)
        content_meta = extract_metadata_from_content(doc_text)
        if "version_from_content" in content_meta:
            try:
                content_version = float(content_meta["version_from_content"])
                if content_version != version_num:
                    logger.debug(
                        f"Version override from content: {version_num} → {content_version} "
                        f"for '{filename}'"
                    )
                    version_num = content_version
                    version_str = content_meta["version_from_content"]
            except ValueError:
                pass

    # ── Status ────────────────────────────────────────────────────────────────
    status = DocumentStatus(overrides.get("status", infer_status_from_filename(filename).value))

    # ── Dates ─────────────────────────────────────────────────────────────────
    publication_date = overrides.get("publication_date") or parse_date_from_filename(filename)

    # ── Domain ────────────────────────────────────────────────────────────────
    domain = overrides.get("domain", infer_domain_from_filename(filename))

    # ── Content metadata ──────────────────────────────────────────────────────
    if "content_meta" not in locals():
        content_meta = extract_metadata_from_content(doc_text)

    author = overrides.get("author", content_meta.get("author"))
    department = overrides.get("department", content_meta.get("department"))

    metadata = DocumentMetadata(
        doc_id=doc_id,
        doc_name=doc_name,
        source_file=str(file_path),
        version=version_str,
        version_numeric=version_num,
        status=status,
        publication_date=publication_date,
        last_modified=datetime.utcfromtimestamp(file_path.stat().st_mtime) if file_path.exists() else None,
        domain=domain,
        author=author,
        department=department,
    )

    logger.debug(
        f"Metadata built | doc='{doc_name}' | v{version_str} | "
        f"status={status.value} | domain={domain}"
    )
    return metadata


# ─── Document State Registry ──────────────────────────────────────────────────

class DocumentStateRegistry:
    """
    Tracks all known document versions and manages lifecycle transitions.

    When a new version of a document is ingested, this registry
    automatically marks older versions as DEPRECATED — implementing
    the core version-awareness of the system.

    Data structure:
        {
            "normalized_doc_name": {
                "versions": {
                    "3.2": {"doc_id": ..., "status": "active", ...},
                    "2.1": {"doc_id": ..., "status": "deprecated", ...},
                },
                "latest_version": 3.2,
                "active_doc_id": "uuid..."
            }
        }
    """

    def __init__(self, registry_path: Optional[Path] = None):
        self._registry_path = registry_path or (
            Path(CONFIG.vector_store.metadata_path).parent / "doc_registry.json"
        )
        self._registry: Dict = {}
        self._load()

    def _load(self):
        """Load persisted registry from disk."""
        if self._registry_path.exists():
            try:
                with open(self._registry_path, "r", encoding="utf-8") as f:
                    self._registry = json.load(f)
                logger.info(f"Registry loaded | documents={len(self._registry)}")
            except (json.JSONDecodeError, IOError) as e:
                logger.warning(f"Registry load failed, starting fresh: {e}")
                self._registry = {}

    def _save(self):
        """Persist registry to disk."""
        self._registry_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self._registry_path, "w", encoding="utf-8") as f:
            json.dump(self._registry, f, indent=2, default=str)

    @staticmethod
    def _normalize_name(doc_name: str) -> str:
        """Normalize document name for consistent matching."""
        # Remove version markers, normalize whitespace
        name = re.sub(r'v\d+[\._]\d+', '', doc_name, flags=re.IGNORECASE)
        name = re.sub(r'v\d+', '', name, flags=re.IGNORECASE)
        name = re.sub(r'\s+', ' ', name)
        return name.strip().lower()

    def register_document(self, metadata: DocumentMetadata) -> DocumentStatus:
        """
        Register a new document version and handle auto-deprecation.

        Logic:
          - If no versions of this document exist → mark as ACTIVE
          - If this version is newer than existing → deprecate older, mark this ACTIVE
          - If this version is older than existing → mark this DEPRECATED
          - If same version exists → update (overwrite)

        Returns:
            The determined DocumentStatus after registration
        """
        norm_name = self._normalize_name(metadata.doc_name)

        if norm_name not in self._registry:
            # First version of this document
            self._registry[norm_name] = {
                "versions": {},
                "latest_version": metadata.version_numeric,
                "active_doc_id": metadata.doc_id,
            }

        doc_entry = self._registry[norm_name]
        existing_latest = doc_entry.get("latest_version", 0.0)

        # Determine status
        if metadata.version_numeric > existing_latest:
            # New version is newer — deprecate all existing versions
            determined_status = DocumentStatus.ACTIVE
            for ver_str, ver_data in doc_entry["versions"].items():
                if ver_data.get("status") == DocumentStatus.ACTIVE.value:
                    ver_data["status"] = DocumentStatus.DEPRECATED.value
                    logger.info(
                        f"Auto-deprecated | doc='{metadata.doc_name}' "
                        f"v{ver_str} → DEPRECATED (superseded by v{metadata.version})"
                    )

            doc_entry["latest_version"] = metadata.version_numeric
            doc_entry["active_doc_id"] = metadata.doc_id

        elif metadata.version_numeric == existing_latest:
            # Same version — keep as active (re-ingestion / update)
            determined_status = DocumentStatus.ACTIVE

        else:
            # Older version being ingested after newer — mark deprecated
            determined_status = DocumentStatus.DEPRECATED
            logger.warning(
                f"Ingesting older version | doc='{metadata.doc_name}' "
                f"v{metadata.version} < existing latest v{existing_latest} → DEPRECATED"
            )

        # Record this version
        doc_entry["versions"][metadata.version] = {
            "doc_id":       metadata.doc_id,
            "status":       determined_status.value,
            "version_num":  metadata.version_numeric,
            "ingested_at":  datetime.utcnow().isoformat(),
        }

        self._save()
        return determined_status

    def get_active_doc_id(self, doc_name: str) -> Optional[str]:
        """Return doc_id of the active version of a document."""
        norm_name = self._normalize_name(doc_name)
        entry = self._registry.get(norm_name)
        return entry.get("active_doc_id") if entry else None

    def get_all_versions(self, doc_name: str) -> List[Dict]:
        """Return all registered versions for a document."""
        norm_name = self._normalize_name(doc_name)
        entry = self._registry.get(norm_name, {})
        return list(entry.get("versions", {}).values())

    def get_registry_summary(self) -> Dict:
        """Return high-level stats about the registry."""
        total_docs = len(self._registry)
        total_versions = sum(
            len(e.get("versions", {})) for e in self._registry.values()
        )
        deprecated_count = sum(
            1
            for e in self._registry.values()
            for v in e.get("versions", {}).values()
            if v.get("status") == "deprecated"
        )
        return {
            "unique_documents": total_docs,
            "total_versions": total_versions,
            "deprecated_versions": deprecated_count,
            "active_versions": total_versions - deprecated_count,
        }
