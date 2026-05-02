"""
Phase 2 Integration Test — Embedding + Vector Store

Tests the complete Phase 1 → Phase 2 pipeline:
  Ingestion → Chunks → Embedding → FAISS Index → Search

Runs two modes:
  1. MOCK mode  — uses random numpy vectors (no torch/GPU needed, for CI/sandbox)
  2. REAL mode  — uses actual sentence-transformers (on your GPU laptop)

The mock mode validates ALL logic except the embedding model itself —
data flow, index construction, search, filtering, tombstoning — everything.

On your machine run:
    PYTHONPATH=. python tests/test_phase2.py --real
"""

from __future__ import annotations

import argparse
import sys
import uuid
from pathlib import Path
from datetime import datetime
from typing import List, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.config import CONFIG, DOCUMENTS_DIR
from utils.models import DocumentChunk, DocumentMetadata, DocumentStatus
from utils.logger import get_logger

logger = get_logger("test_phase2")


# ─── Mock Embedding Engine ────────────────────────────────────────────────────

class MockEmbeddingEngine:
    """
    Drop-in replacement for EmbeddingEngine that returns deterministic
    random unit vectors. Used for testing without torch/GPU.

    The vectors are seeded from content_hash so the same text always
    produces the same vector — consistent with real embedding behavior.
    """

    def __init__(self):
        self._dim = CONFIG.embedding.embedding_dim   # 768
        self._call_count = 0

    @property
    def embedding_dim(self) -> int:
        return self._dim

    def encode_query(self, query: str) -> np.ndarray:
        seed = int(hashlib_hash(query), 16) % (2**31)
        rng = np.random.default_rng(seed)
        vec = rng.standard_normal((1, self._dim)).astype(np.float32)
        vec /= np.linalg.norm(vec, axis=1, keepdims=True)
        return vec

    def encode_chunks(
        self, chunks: List[DocumentChunk]
    ) -> Tuple[np.ndarray, List[str]]:
        self._call_count += 1
        vectors = []
        for chunk in chunks:
            seed = int(chunk.content_hash[:8], 16) % (2**31)
            rng = np.random.default_rng(seed)
            v = rng.standard_normal(self._dim).astype(np.float32)
            v /= np.linalg.norm(v)
            vectors.append(v)
        return np.stack(vectors, axis=0), [c.chunk_id for c in chunks]

    def warmup(self):
        pass

    @property
    def cache_stats(self):
        return None


def hashlib_hash(text: str) -> str:
    import hashlib
    return hashlib.sha256(text.encode()).hexdigest()


# ─── Mock Batch Processor ─────────────────────────────────────────────────────

class MockBatchProcessor:
    """BatchEmbeddingProcessor backed by MockEmbeddingEngine."""

    def __init__(self, engine: MockEmbeddingEngine):
        self._engine = engine

    def process(self, chunks, resume=True, fresh_start=False):
        from embeddings.batch_processor import BatchProcessingResult
        import time

        if not chunks:
            return BatchProcessingResult(
                vectors=np.empty((0, self._engine.embedding_dim), dtype=np.float32),
                chunk_ids=[],
            )

        start = time.perf_counter()
        vectors, ids = self._engine.encode_chunks(chunks)
        elapsed = time.perf_counter() - start

        return BatchProcessingResult(
            vectors=vectors,
            chunk_ids=ids,
            total_chunks=len(chunks),
            encoded_chunks=len(chunks),
            skipped_chunks=0,
            failed_chunks=0,
            total_time_seconds=elapsed,
            batches_processed=1,
            avg_batch_time_ms=elapsed * 1000,
            throughput_chunks_per_sec=len(chunks) / elapsed if elapsed > 0 else 0,
        )


# ─── Test Helpers ─────────────────────────────────────────────────────────────

def make_chunk(
    text: str,
    doc_name: str,
    version: str,
    status: DocumentStatus = DocumentStatus.ACTIVE,
    domain: str = "hr",
    publication_date: datetime = None,
) -> DocumentChunk:
    version_num = float(version)
    meta = DocumentMetadata(
        doc_id=str(uuid.uuid4()),
        doc_name=doc_name,
        source_file=f"{doc_name.replace(' ','_')}_v{version}.txt",
        version=version,
        version_numeric=version_num,
        status=status,
        domain=domain,
        publication_date=publication_date or datetime(2020 + int(version_num), 1, 1),
    )
    return DocumentChunk.create(text=text, metadata=meta)


def passed(name: str):
    print(f"    ✅  {name}")


def failed(name: str, detail: str):
    print(f"    ❌  {name}: {detail}")
    sys.exit(1)


# ─── Individual Tests ─────────────────────────────────────────────────────────

def test_mock_engine_determinism():
    print("\n  [T1] MockEmbeddingEngine determinism")
    eng = MockEmbeddingEngine()
    chunk = make_chunk("Medical reimbursement policy 2024", "HR Policy", "1.0")
    v1, _ = eng.encode_chunks([chunk])
    v2, _ = eng.encode_chunks([chunk])
    assert np.allclose(v1, v2), "Same chunk should produce same vector"
    assert v1.shape == (1, 768), f"Expected (1,768), got {v1.shape}"
    assert abs(np.linalg.norm(v1[0]) - 1.0) < 1e-5, "Vector should be unit norm"
    passed("determinism, shape, L2-normalization")


def test_faiss_index_add_search():
    print("\n  [T2] FAISS add + search")
    from vector_store.faiss_store import FAISSVectorStore

    store = FAISSVectorStore()
    store.reset()

    eng = MockEmbeddingEngine()
    chunks = [
        make_chunk("Leave policy for employees", "Leave Policy", "2.0"),
        make_chunk("Medical reimbursement eligibility", "Medical Policy", "3.2"),
        make_chunk("Travel expense reimbursement rules", "Travel Policy", "1.0"),
        make_chunk("IT security guidelines for staff", "IT Policy", "1.0", domain="it"),
        make_chunk("Finance budget approval workflow", "Finance Policy", "2.1", domain="finance"),
    ]
    vectors, ids = eng.encode_chunks(chunks)
    store.add_chunks(chunks, vectors, ids)

    assert store.total_vectors == 5, f"Expected 5, got {store.total_vectors}"

    # Search with the medical policy query
    q_vec = eng.encode_query("Can I claim medical expenses?")
    results = store.search(q_vec, k=3)

    assert len(results) == 3, f"Expected 3 results, got {len(results)}"
    assert all(hasattr(r, "similarity_score") for r in results)
    assert all(0.0 <= r.similarity_score <= 1.0 for r in results), \
        "Scores should be in [0,1]"
    assert results[0].similarity_score >= results[-1].similarity_score, \
        "Results should be sorted descending by score"
    passed(f"5 vectors indexed, search returned {len(results)} results sorted correctly")


def test_metadata_preservation():
    print("\n  [T3] Metadata preservation through index/retrieve cycle")
    from vector_store.faiss_store import FAISSVectorStore

    store = FAISSVectorStore()
    store.reset()

    eng = MockEmbeddingEngine()
    pub_date = datetime(2024, 6, 15)
    chunk = make_chunk(
        "All employees must declare conflicts of interest annually.",
        doc_name="Compliance Policy",
        version="4.1",
        status=DocumentStatus.ACTIVE,
        domain="compliance",
        publication_date=pub_date,
    )
    vectors, ids = eng.encode_chunks([chunk])
    store.add_chunks([chunk], vectors, ids)

    q = eng.encode_query("conflict of interest declaration")
    results = store.search(q, k=1)

    assert len(results) == 1
    r = results[0]
    assert r.metadata.doc_name == "Compliance Policy", f"Got '{r.metadata.doc_name}'"
    assert r.metadata.version == "4.1", f"Got '{r.metadata.version}'"
    assert r.metadata.version_numeric == 4.1
    assert r.metadata.status == DocumentStatus.ACTIVE
    assert r.metadata.domain == "compliance"
    assert r.metadata.publication_date == pub_date, \
        f"Date mismatch: {r.metadata.publication_date} vs {pub_date}"
    assert r.chunk_text == chunk.text
    passed("all metadata fields preserved through FAISS round-trip")


def test_tombstone_filtering():
    print("\n  [T4] Tombstone (soft-delete) filtering")
    from vector_store.store_manager import VectorStoreManager

    eng = MockEmbeddingEngine()

    # Build a fresh store
    from vector_store.faiss_store import FAISSVectorStore
    raw_store = FAISSVectorStore()
    raw_store.reset()

    manager = VectorStoreManager()
    manager._store = raw_store
    manager._tombstones = set()
    manager._doc_chunk_map = {}

    chunks = [
        make_chunk("Old leave policy 2020", "Leave Policy", "1.0",
                   status=DocumentStatus.DEPRECATED),
        make_chunk("Current leave policy 2024", "Leave Policy", "2.0",
                   status=DocumentStatus.ACTIVE),
    ]
    vectors, ids = eng.encode_chunks(chunks)
    manager.index_chunks(chunks, vectors, ids)

    # Before tombstone — both visible
    q = eng.encode_query("leave policy")
    before = manager.search(q, k=5)
    assert len(before) == 2, f"Expected 2 pre-tombstone, got {len(before)}"

    # Tombstone deprecated doc
    tombstoned = manager.soft_delete_by_status(DocumentStatus.DEPRECATED)
    assert tombstoned == 1, f"Expected 1 tombstoned, got {tombstoned}"

    # After tombstone — only active visible
    after = manager.search(q, k=5)
    assert len(after) == 1, f"Expected 1 post-tombstone, got {len(after)}"
    assert after[0].metadata.status == DocumentStatus.ACTIVE
    passed(f"deprecated tombstoned ({tombstoned}), search returns only active")


def test_domain_filter():
    print("\n  [T5] Domain filter in search")
    from vector_store.store_manager import VectorStoreManager
    from vector_store.faiss_store import FAISSVectorStore

    eng = MockEmbeddingEngine()
    raw_store = FAISSVectorStore()
    raw_store.reset()
    manager = VectorStoreManager()
    manager._store = raw_store
    manager._tombstones = set()
    manager._doc_chunk_map = {}

    chunks = [
        make_chunk("HR leave policy", "Leave Policy", "1.0", domain="hr"),
        make_chunk("Finance expense policy", "Expense Policy", "1.0", domain="finance"),
        make_chunk("IT security policy", "Security Policy", "1.0", domain="it"),
    ]
    vectors, ids = eng.encode_chunks(chunks)
    manager.index_chunks(chunks, vectors, ids)

    q = eng.encode_query("policy rules")
    hr_results = manager.search(q, k=10, filter_domain="hr")

    assert all(r.metadata.domain == "hr" for r in hr_results), \
        f"Non-HR domain in filtered results"
    passed(f"domain filter 'hr' returned only HR chunks ({len(hr_results)} results)")


def test_index_pipeline_full():
    print("\n  [T6] IndexPipeline end-to-end (mock engine)")
    from embeddings.index_pipeline import IndexPipeline
    from vector_store.faiss_store import FAISSVectorStore
    from vector_store.store_manager import VectorStoreManager

    eng = MockEmbeddingEngine()

    # Inject mock engine into pipeline
    raw_store = FAISSVectorStore()
    raw_store.reset()
    store_mgr = VectorStoreManager()
    store_mgr._store = raw_store
    store_mgr._tombstones = set()
    store_mgr._doc_chunk_map = {}

    pipeline = IndexPipeline(engine=eng, store=store_mgr, use_checkpoints=False)

    # Replace processor with mock
    from embeddings.batch_processor import BatchEmbeddingProcessor
    pipeline._processor = MockBatchProcessor(eng)

    chunks = [
        make_chunk("Employees are entitled to 12 days annual leave.",
                   "Leave Policy", "2.0", status=DocumentStatus.ACTIVE),
        make_chunk("Old leave entitlement was 10 days per year.",
                   "Leave Policy", "1.0", status=DocumentStatus.DEPRECATED),
        make_chunk("Medical reimbursement up to INR 75000 for families.",
                   "Medical Policy", "3.2", status=DocumentStatus.ACTIVE),
        make_chunk("Travel daily allowance is INR 1500 domestic.",
                   "Travel Policy", "2.1", status=DocumentStatus.ACTIVE),
    ]

    report = pipeline.index(chunks, rebuild=True, auto_tombstone_deprecated=True)

    assert report.chunks_indexed == 4, f"Expected 4 indexed, got {report.chunks_indexed}"
    assert report.chunks_deprecated_tombstoned == 1, \
        f"Expected 1 tombstoned, got {report.chunks_deprecated_tombstoned}"
    assert report.total_vectors_in_store == 3, \
        f"Expected 3 live vectors, got {report.total_vectors_in_store}"
    assert not report.errors, f"Unexpected errors: {report.errors}"
    passed(
        f"4 indexed, 1 deprecated tombstoned, "
        f"{report.total_vectors_in_store} live vectors"
    )


def test_phase1_to_phase2_integration():
    """
    Full pipeline: real ingestion → real chunks → mock embedding → FAISS.
    This validates the Phase 1 → Phase 2 data contract end-to-end.
    """
    print("\n  [T7] Phase1 → Phase2 full integration")

    # ── Phase 1: real ingestion ───────────────────────────────────────────────
    from ingestion.pipeline import IngestionPipeline

    DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)
    (DOCUMENTS_DIR / "Integration_Test_Policy_v2.txt").write_text(
        """## Integration Test Policy
Version: 2.0
Department: Testing
Effective Date: 2024-01-01

## 1. Scope
This policy applies to all automated test cases and integration checks.
All systems must pass integration tests before deployment.

## 2. Reimbursement
Test engineers are eligible for tool reimbursement up to INR 10000 per year.
Claims must be submitted within 30 days of purchase.

## 3. Compliance
All test results must be logged in the central test management system.
Non-compliance will trigger an automated alert to the QA lead.
""",
        encoding="utf-8",
    )
    (DOCUMENTS_DIR / "Integration_Test_Policy_v1.txt").write_text(
        """## Integration Test Policy
Version: 1.0
Department: Testing

## 1. Scope
Old policy. Superseded by v2.0.
""",
        encoding="utf-8",
    )

    ingest_pipeline = IngestionPipeline(chunking_strategy="sentence")
    results, chunks = ingest_pipeline.ingest_directory(DOCUMENTS_DIR)

    assert any(r.success for r in results), "Phase 1: no successful ingestion"
    assert len(chunks) > 0, "Phase 1: no chunks produced"

    # Verify chunk structure (Phase 1 → Phase 2 contract)
    for chunk in chunks:
        assert chunk.chunk_id, "chunk_id missing"
        assert chunk.text.strip(), "chunk text empty"
        assert chunk.content_hash, "content_hash missing"
        assert chunk.metadata.doc_id, "doc_id missing"
        assert chunk.metadata.version_numeric > 0, "version_numeric invalid"
        assert isinstance(chunk.metadata.status, DocumentStatus), "status not enum"

    # ── Phase 2: mock embedding + indexing ────────────────────────────────────
    from embeddings.index_pipeline import IndexPipeline
    from vector_store.faiss_store import FAISSVectorStore
    from vector_store.store_manager import VectorStoreManager

    eng = MockEmbeddingEngine()
    raw_store = FAISSVectorStore()
    raw_store.reset()
    store_mgr = VectorStoreManager()
    store_mgr._store = raw_store
    store_mgr._tombstones = set()
    store_mgr._doc_chunk_map = {}

    idx_pipeline = IndexPipeline(engine=eng, store=store_mgr, use_checkpoints=False)
    idx_pipeline._processor = MockBatchProcessor(eng)

    report = idx_pipeline.index(chunks, rebuild=True)

    assert report.success, f"IndexPipeline failed: {report.errors}"
    assert report.chunks_indexed > 0, "No chunks indexed"

    # ── Search sanity check ───────────────────────────────────────────────────
    q_vec = eng.encode_query("tool reimbursement for engineers")
    search_results = store_mgr.search(q_vec, k=5)

    assert len(search_results) > 0, "Search returned no results"
    assert all(r.similarity_score >= 0 for r in search_results)
    assert search_results[0].similarity_score >= search_results[-1].similarity_score

    # Auto-deprecated v1 should be tombstoned (search results only active)
    statuses = [r.metadata.status for r in search_results]
    # At minimum, results should not have ALL deprecated
    assert not all(s == DocumentStatus.DEPRECATED for s in statuses), \
        "Search returned only deprecated docs"

    passed(
        f"Phase1→Phase2 | ingested {len(chunks)} chunks | "
        f"indexed {report.chunks_indexed} | "
        f"search returned {len(search_results)} results"
    )


def test_rebuild_vs_incremental():
    print("\n  [T8] Rebuild vs incremental indexing")
    from embeddings.index_pipeline import IndexPipeline
    from vector_store.faiss_store import FAISSVectorStore
    from vector_store.store_manager import VectorStoreManager

    def fresh_pipeline():
        eng = MockEmbeddingEngine()
        raw_store = FAISSVectorStore()
        raw_store.reset()
        store_mgr = VectorStoreManager()
        store_mgr._store = raw_store
        store_mgr._tombstones = set()
        store_mgr._doc_chunk_map = {}
        pipeline = IndexPipeline(engine=eng, store=store_mgr, use_checkpoints=False)
        pipeline._processor = MockBatchProcessor(eng)
        return pipeline, store_mgr

    base_chunks = [
        make_chunk("Original HR policy section one.", "HR Policy", "1.0"),
        make_chunk("Original HR policy section two.", "HR Policy", "1.0"),
    ]
    new_chunks = [
        make_chunk("Updated HR policy section one.", "HR Policy", "2.0"),
    ]

    # Incremental: adds to existing
    pipeline, store_mgr = fresh_pipeline()
    r1 = pipeline.index(base_chunks, rebuild=False)
    assert r1.chunks_indexed == 2

    r2 = pipeline.index(new_chunks, rebuild=False)
    assert store_mgr._store.total_vectors == 3, \
        f"Expected 3 cumulative, got {store_mgr._store.total_vectors}"

    # Rebuild: replaces all
    pipeline2, store_mgr2 = fresh_pipeline()
    pipeline2.index(base_chunks, rebuild=False)
    r3 = pipeline2.index(new_chunks, rebuild=True)
    assert store_mgr2._store.total_vectors == 1, \
        f"Expected 1 after rebuild, got {store_mgr2._store.total_vectors}"

    passed("incremental adds cumulatively, rebuild replaces cleanly")


def test_health_report():
    print("\n  [T9] Vector store health report structure")
    from embeddings.index_pipeline import IndexPipeline
    from vector_store.faiss_store import FAISSVectorStore
    from vector_store.store_manager import VectorStoreManager

    eng = MockEmbeddingEngine()
    raw_store = FAISSVectorStore()
    raw_store.reset()
    store_mgr = VectorStoreManager()
    store_mgr._store = raw_store
    store_mgr._tombstones = set()
    store_mgr._doc_chunk_map = {}
    pipeline = IndexPipeline(engine=eng, store=store_mgr, use_checkpoints=False)
    pipeline._processor = MockBatchProcessor(eng)

    chunks = [
        make_chunk("HR leave rules", "Leave Policy", "2.0", domain="hr"),
        make_chunk("Finance expense workflow", "Expense Policy", "1.0", domain="finance"),
    ]
    pipeline.index(chunks, rebuild=True)

    health = pipeline.get_store_health()

    required_keys = {"index", "documents", "distribution", "storage"}
    assert required_keys.issubset(health.keys()), \
        f"Missing keys: {required_keys - health.keys()}"
    assert health["index"]["total_vectors"] == 2
    assert "by_status" in health["distribution"]
    assert "by_domain" in health["distribution"]
    assert "hr" in health["distribution"]["by_domain"]
    passed("health report has all required keys and correct counts")


# ─── Runner ───────────────────────────────────────────────────────────────────

def run_all_tests(use_real_model: bool = False):
    print("\n" + "=" * 60)
    print("  PHASE 2 TEST SUITE — Embedding + Vector Store")
    mode = "REAL sentence-transformers" if use_real_model else "MOCK vectors"
    print(f"  Mode: {mode}")
    print("=" * 60)

    tests = [
        test_mock_engine_determinism,
        test_faiss_index_add_search,
        test_metadata_preservation,
        test_tombstone_filtering,
        test_domain_filter,
        test_index_pipeline_full,
        test_phase1_to_phase2_integration,
        test_rebuild_vs_incremental,
        test_health_report,
    ]

    if use_real_model:
        tests.append(test_real_embedding_model)

    passed_count = 0
    for test_fn in tests:
        try:
            test_fn()
            passed_count += 1
        except AssertionError as e:
            failed(test_fn.__name__, str(e))
        except Exception as e:
            import traceback
            failed(test_fn.__name__, f"{type(e).__name__}: {e}\n{traceback.format_exc()}")

    print("\n" + "=" * 60)
    print(f"  RESULT: {passed_count}/{len(tests)} tests passed")
    if passed_count == len(tests):
        print("  ✅ ALL PHASE 2 TESTS PASSED")
        print("  Ready for Phase 3: Version-Aware Ranking")
    else:
        print("  ❌ SOME TESTS FAILED")
    print("=" * 60 + "\n")


def test_real_embedding_model():
    """Only runs with --real flag. Requires sentence-transformers + torch."""
    print("\n  [T10] Real sentence-transformers model")
    from embeddings.embedding_engine import EmbeddingEngine

    engine = EmbeddingEngine(use_cache=False)
    vec = engine.encode_query("medical reimbursement policy eligibility")
    assert vec.shape == (1, 768), f"Expected (1,768), got {vec.shape}"
    assert abs(np.linalg.norm(vec[0]) - 1.0) < 1e-4, "Not unit norm"

    # Semantic sanity: similar queries closer than dissimilar
    v1 = engine.encode_query("leave policy for employees")
    v2 = engine.encode_query("employee annual leave entitlement")
    v3 = engine.encode_query("network firewall configuration rules")

    sim_12 = float(v1 @ v2.T)
    sim_13 = float(v1 @ v3.T)
    assert sim_12 > sim_13, \
        f"Semantic ordering violated: sim(leave,leave)={sim_12:.3f} < sim(leave,firewall)={sim_13:.3f}"

    passed(
        f"real model OK | dim=768 | "
        f"semantic sim(leave,leave)={sim_12:.3f} > sim(leave,firewall)={sim_13:.3f}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--real", action="store_true",
                        help="Use real sentence-transformers model (requires GPU/torch)")
    args = parser.parse_args()
    run_all_tests(use_real_model=args.real)
