"""
Central configuration management for Enterprise Knowledge Intelligence System.
All hyperparameters, paths, and model settings are controlled from here.
"""

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

# ─── Base Paths ───────────────────────────────────────────────────────────────

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DOCUMENTS_DIR = DATA_DIR / "documents"
PROCESSED_DIR = DATA_DIR / "processed"
INDEXES_DIR = DATA_DIR / "indexes"
LOGS_DIR = BASE_DIR / "logs"

# Ensure directories exist at import time
for _dir in [DATA_DIR, DOCUMENTS_DIR, PROCESSED_DIR, INDEXES_DIR, LOGS_DIR]:
    _dir.mkdir(parents=True, exist_ok=True)


# ─── Ingestion Configuration ──────────────────────────────────────────────────

@dataclass
class IngestionConfig:
    """Document ingestion and chunking parameters."""

    # Chunking
    chunk_size: int = 512                # tokens per chunk
    chunk_overlap: int = 64              # overlap between consecutive chunks
    min_chunk_length: int = 80           # discard chunks shorter than this
    max_chunk_length: int = 1024         # hard cap per chunk

    # Supported file types
    supported_extensions: tuple = (".pdf", ".docx", ".txt", ".md")

    # Text cleaning
    remove_extra_whitespace: bool = True
    remove_headers_footers: bool = True
    normalize_unicode: bool = True

    # Metadata defaults
    default_status: str = "active"       # active | deprecated | archived
    default_domain: str = "general"

    # Processing
    batch_size: int = 32                 # documents per batch
    max_workers: int = 4                 # parallel processing threads


# ─── Embedding Configuration ──────────────────────────────────────────────────

@dataclass
class EmbeddingConfig:
    """Embedding model and vector generation settings."""

    # Model — best offline semantic model for this VRAM level
    model_name: str = "sentence-transformers/all-mpnet-base-v2"
    embedding_dim: int = 768
    max_seq_length: int = 512
    batch_size: int = 64
    normalize_embeddings: bool = True    # cosine similarity ready

    # Device
    device: str = "cuda"                 # cuda | cpu | mps
    use_fp16: bool = True                # half-precision on GPU

    # Cache
    cache_dir: Optional[str] = str(BASE_DIR / "model_cache")


# ─── Vector Store Configuration ───────────────────────────────────────────────

@dataclass
class VectorStoreConfig:
    """FAISS index and storage settings."""

    index_path: str = str(INDEXES_DIR / "faiss_index.bin")
    metadata_path: str = str(INDEXES_DIR / "metadata_store.pkl")
    chunk_store_path: str = str(INDEXES_DIR / "chunk_store.pkl")

    # FAISS index type
    # "flat"   — exact search, best accuracy (recommended for <500K docs)
    # "ivf"    — approximate, faster for large corpora
    # "hnsw"   — graph-based ANN, best speed/accuracy tradeoff at scale
    index_type: str = "hnsw"

    # HNSW params
    hnsw_m: int = 32                    # connections per node (higher = better recall, more memory)
    hnsw_ef_construction: int = 200     # build-time search depth

    # IVF params (used if index_type == "ivf")
    ivf_nlist: int = 100

    # Search
    search_ef: int = 128                # runtime search depth for HNSW
    top_k_retrieval: int = 20           # candidates before re-ranking


# ─── Ranking Configuration ────────────────────────────────────────────────────

@dataclass
class RankingConfig:
    """Version-aware hybrid ranking weights."""

    # Core scoring weights (must sum to 1.0)
    alpha: float = 0.60                 # semantic similarity weight
    beta: float = 0.25                  # recency / version weight
    gamma: float = 0.15                 # document status weight

    # Status score map
    status_scores: dict = field(default_factory=lambda: {
        "active":     1.0,
        "archived":   0.4,
        "deprecated": 0.1,
    })

    # Recency decay
    recency_decay_days: int = 365       # full score within this window
    recency_min_score: float = 0.1      # floor score for very old docs

    # Final candidate count after ranking
    top_k_final: int = 5


# ─── LLM Configuration ────────────────────────────────────────────────────────

@dataclass
class LLMConfig:
    """Offline LLM (Mistral via Ollama) settings."""

    # Ollama endpoint — fully local, no internet required
    ollama_base_url: str = "http://localhost:11434"
    model_name: str = "mistral"         # ollama pull mistral

    # Generation params
    temperature: float = 0.1            # low = factual, deterministic
    top_p: float = 0.9
    top_k: int = 40
    max_tokens: int = 1024
    repeat_penalty: float = 1.1

    # Context window
    context_window: int = 8192

    # Timeout
    request_timeout: int = 120          # seconds


# ─── Evaluation Configuration ─────────────────────────────────────────────────

@dataclass
class EvaluationConfig:
    """Retrieval evaluation metrics settings."""

    k_values: list = field(default_factory=lambda: [1, 3, 5, 10])
    relevance_threshold: float = 0.5    # minimum similarity to be relevant
    results_output_path: str = str(BASE_DIR / "evaluation" / "results.json")


# ─── Logging Configuration ────────────────────────────────────────────────────

@dataclass
class LoggingConfig:
    log_level: str = "INFO"
    log_file: str = str(LOGS_DIR / "system.log")
    max_bytes: int = 10 * 1024 * 1024  # 10 MB
    backup_count: int = 5
    console_output: bool = True


# ─── Master Config ────────────────────────────────────────────────────────────

@dataclass
class SystemConfig:
    """Master configuration — single source of truth."""

    ingestion: IngestionConfig = field(default_factory=IngestionConfig)
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    vector_store: VectorStoreConfig = field(default_factory=VectorStoreConfig)
    ranking: RankingConfig = field(default_factory=RankingConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)

    def validate(self) -> None:
        """Validate config integrity."""
        r = self.ranking
        weight_sum = round(r.alpha + r.beta + r.gamma, 6)
        if abs(weight_sum - 1.0) > 1e-4:
            raise ValueError(
                f"Ranking weights must sum to 1.0, got {weight_sum}. "
                f"(alpha={r.alpha}, beta={r.beta}, gamma={r.gamma})"
            )
        if self.ingestion.chunk_overlap >= self.ingestion.chunk_size:
            raise ValueError("chunk_overlap must be less than chunk_size.")


# Singleton — import this everywhere
CONFIG = SystemConfig()
CONFIG.validate()
