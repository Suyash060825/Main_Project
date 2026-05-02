"""
Embedding Engine Module

Converts document text into dense vector representations using
sentence-transformers/all-mpnet-base-v2 — a 768-dim model that
outperforms MiniLM on semantic similarity benchmarks while still
fitting comfortably in 10GB VRAM.

Key features:
  - GPU batching with configurable batch size
  - FP16 half-precision on GPU (halves memory, ~2x speed)
  - Disk-based embedding cache (avoid re-computing on re-runs)
  - L2 normalization for cosine-similarity FAISS indexes
  - Async-ready: encode() is synchronous but designed for thread executor wrapping
"""

from __future__ import annotations

import hashlib
import json
import os
import pickle
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from utils.config import CONFIG
from utils.logger import get_logger
from utils.models import DocumentChunk

logger = get_logger(__name__)


# ─── Embedding Cache ──────────────────────────────────────────────────────────

class EmbeddingCache:
    """
    Persistent disk cache for embeddings keyed by content hash.

    Prevents recomputation when documents are re-ingested.
    Cache is a simple dict[content_hash -> np.ndarray] saved as pickle.
    """

    def __init__(self, cache_path: Optional[Path] = None):
        self._path = cache_path or (
            Path(CONFIG.embedding.cache_dir or ".") / "embedding_cache.pkl"
        )
        self._cache: Dict[str, np.ndarray] = {}
        self._hits = 0
        self._misses = 0
        self._load()

    def _load(self):
        if self._path.exists():
            try:
                with open(self._path, "rb") as f:
                    self._cache = pickle.load(f)
                logger.info(f"Embedding cache loaded | entries={len(self._cache)}")
            except Exception as e:
                logger.warning(f"Cache load failed, starting empty: {e}")
                self._cache = {}

    def _save(self):
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with open(self._path, "wb") as f:
            pickle.dump(self._cache, f)

    def get(self, content_hash: str) -> Optional[np.ndarray]:
        vec = self._cache.get(content_hash)
        if vec is not None:
            self._hits += 1
        else:
            self._misses += 1
        return vec

    def put(self, content_hash: str, vector: np.ndarray):
        self._cache[content_hash] = vector

    def flush(self):
        """Persist current cache state to disk."""
        self._save()
        logger.debug(f"Cache flushed | size={len(self._cache)} | hits={self._hits} | misses={self._misses}")

    @property
    def stats(self) -> Dict:
        total = self._hits + self._misses
        return {
            "size": len(self._cache),
            "hits": self._hits,
            "misses": self._misses,
            "hit_rate": self._hits / total if total > 0 else 0.0,
        }


# ─── Embedding Engine ─────────────────────────────────────────────────────────

class EmbeddingEngine:
    """
    Production embedding engine using sentence-transformers.

    Encodes text → 768-dim L2-normalized float32 vectors.

    The model (all-mpnet-base-v2) is loaded once and kept in memory.
    On 10GB VRAM (your setup), it occupies ~420MB in FP16, leaving
    ample room for the FAISS index and LLM.

    Usage:
        engine = EmbeddingEngine()

        # Encode a single query
        vec = engine.encode_query("medical reimbursement eligibility")

        # Encode a batch of document chunks
        vecs = engine.encode_chunks(chunks)
    """

    def __init__(self, use_cache: bool = True):
        self.cfg = CONFIG.embedding
        self._model = None
        self._model_loaded = False
        self._use_cache = use_cache
        self._cache = EmbeddingCache() if use_cache else None
        self._dim = self.cfg.embedding_dim

        logger.info(
            f"EmbeddingEngine initialized | "
            f"model={self.cfg.model_name} | "
            f"device={self.cfg.device} | "
            f"dim={self._dim} | "
            f"fp16={self.cfg.use_fp16} | "
            f"cache={'enabled' if use_cache else 'disabled'}"
        )

    def _load_model(self):
        """Lazy-load the model on first use."""
        if self._model_loaded:
            return

        logger.info(f"Loading embedding model: {self.cfg.model_name}")
        start = time.perf_counter()

        try:
            from sentence_transformers import SentenceTransformer

            model_kwargs = {}
            if self.cfg.use_fp16 and self.cfg.device == "cuda":
                model_kwargs["model_kwargs"] = {"torch_dtype": "float16"}

            self._model = SentenceTransformer(
                self.cfg.model_name,
                device=self.cfg.device,
                cache_folder=self.cfg.cache_dir,
                **model_kwargs,
            )
            self._model.max_seq_length = self.cfg.max_seq_length
            self._model_loaded = True

            elapsed = time.perf_counter() - start
            logger.info(
                f"Model loaded | "
                f"device={self.cfg.device} | "
                f"max_seq={self.cfg.max_seq_length} | "
                f"{elapsed:.2f}s"
            )

        except Exception as e:
            logger.error(f"Model load failed: {e}")
            raise RuntimeError(
                f"Failed to load embedding model '{self.cfg.model_name}'. "
                f"Ensure sentence-transformers and torch are installed: {e}"
            )

    # ─── Core Encoding ────────────────────────────────────────────────────────

    def _encode_texts(self, texts: List[str]) -> np.ndarray:
        """
        Encode a list of strings into L2-normalized float32 vectors.

        Args:
            texts: List of text strings

        Returns:
            np.ndarray of shape (len(texts), embedding_dim), float32, L2-normalized
        """
        self._load_model()

        # Encode with batch processing
        embeddings = self._model.encode(
            texts,
            batch_size=self.cfg.batch_size,
            normalize_embeddings=self.cfg.normalize_embeddings,
            show_progress_bar=len(texts) > 50,
            convert_to_numpy=True,
        )

        # Ensure float32 (FAISS requirement)
        return embeddings.astype(np.float32)

    def encode_query(self, query: str) -> np.ndarray:
        """
        Encode a single user query string.

        Returns:
            np.ndarray of shape (1, embedding_dim), float32
        """
        if not query or not query.strip():
            raise ValueError("Query cannot be empty.")

        query = query.strip()
        vec = self._encode_texts([query])

        logger.debug(f"Query encoded | '{query[:60]}...' | shape={vec.shape}")
        return vec  # shape: (1, 768)

    def encode_chunks(
        self,
        chunks: List[DocumentChunk],
    ) -> Tuple[np.ndarray, List[str]]:
        """
        Encode a list of DocumentChunks into embedding vectors.

        Uses cache to skip already-computed embeddings.

        Args:
            chunks: List of DocumentChunk objects

        Returns:
            Tuple of:
              - np.ndarray of shape (N, embedding_dim), float32
              - List[str] of chunk_ids in same order as vectors
        """
        if not chunks:
            return np.empty((0, self._dim), dtype=np.float32), []

        start = time.perf_counter()

        # Separate cached vs uncached
        cached_results: Dict[int, np.ndarray] = {}
        uncached_indices: List[int] = []
        uncached_texts: List[str] = []

        if self._cache:
            for i, chunk in enumerate(chunks):
                cached = self._cache.get(chunk.content_hash)
                if cached is not None:
                    cached_results[i] = cached
                else:
                    uncached_indices.append(i)
                    uncached_texts.append(chunk.text)
        else:
            uncached_indices = list(range(len(chunks)))
            uncached_texts = [c.text for c in chunks]

        logger.info(
            f"Encoding chunks | total={len(chunks)} | "
            f"cached={len(cached_results)} | to_encode={len(uncached_texts)}"
        )

        # Encode uncached texts in batches
        if uncached_texts:
            new_vectors = self._encode_texts(uncached_texts)

            # Store in cache and build result map
            for j, idx in enumerate(uncached_indices):
                vec = new_vectors[j]
                cached_results[idx] = vec
                if self._cache:
                    self._cache.put(chunks[idx].content_hash, vec)

        # Assemble final matrix in original chunk order
        vectors = np.stack([cached_results[i] for i in range(len(chunks))], axis=0)
        chunk_ids = [c.chunk_id for c in chunks]

        # Flush cache to disk
        if self._cache and uncached_texts:
            self._cache.flush()

        elapsed = time.perf_counter() - start
        logger.info(
            f"Encoding complete | "
            f"vectors={vectors.shape} | "
            f"{elapsed:.2f}s | "
            f"cache_hit_rate={self._cache.stats['hit_rate']:.1%}"
            if self._cache else
            f"Encoding complete | vectors={vectors.shape} | {elapsed:.2f}s"
        )

        return vectors, chunk_ids

    def encode_texts_raw(self, texts: List[str]) -> np.ndarray:
        """
        Encode arbitrary text strings (not DocumentChunks).
        Used by evaluation and testing utilities.
        """
        return self._encode_texts(texts)

    @property
    def embedding_dim(self) -> int:
        return self._dim

    @property
    def cache_stats(self) -> Optional[Dict]:
        return self._cache.stats if self._cache else None

    def warmup(self):
        """
        Pre-load the model with a dummy sentence.
        Call this at application startup to avoid first-query latency.
        """
        logger.info("Warming up embedding model...")
        _ = self.encode_query("warmup sentence for model initialization")
        logger.info("Embedding model warm-up complete.")
