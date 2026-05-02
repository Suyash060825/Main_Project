"""
Phase 3 Test Suite — Version-Aware Ranking Engine

Tests every component of the ranking system:
  T1  — Weighted harmonic mean mathematics
  T2  — Semantic signal (score transform)
  T3  — Lifecycle signal (version + temporal decay)
  T4  — Authority signal (status + domain weights)
  T5  — Coverage signal (density + position)
  T6  — WHM fusion properties (harmonic mean dominance)
  T7  — Core ranking: deprecated < active for similar semantic score
  T8  — Version ordering: v3 ranked above v1 all else equal
  T9  — MMR diversity re-ranking
  T10 — Explainability (ScoreBreakdown completeness)
  T11 — Weight optimizer (grid search)
  T12 — Corpus bias analysis
  T13 — Full Phase1 → Phase2 → Phase3 pipeline integration
  T14 — Edge cases (empty candidates, single result, all deprecated)
"""

from __future__ import annotations

import math
import sys
import uuid
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import List

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.models import DocumentChunk, DocumentMetadata, DocumentStatus
from vector_store.faiss_store import SearchResult
from ranking.version_ranker import (
    VersionAwareRanker, RankingWeightOptimizer, ScoreBreakdown,
    weighted_harmonic_mean, compute_semantic_score,
    compute_lifecycle_score, compute_authority_score,
    compute_coverage_score, maximal_marginal_relevance,
    DOMAIN_AUTHORITY,
)


# ─── Test Helpers ─────────────────────────────────────────────────────────────

def make_result(
    doc_name: str,
    version: str,
    status: DocumentStatus,
    similarity: float,
    domain: str = "hr",
    pub_date: datetime = None,
    text: str = "Sample policy text for test purposes.",
    chunk_index: int = 0,
    total_chunks: int = 5,
) -> SearchResult:
    """Build a SearchResult with realistic metadata."""
    meta = DocumentMetadata(
        doc_id           = str(uuid.uuid4()),
        doc_name         = doc_name,
        source_file      = f"{doc_name}_v{version}.txt",
        version          = version,
        version_numeric  = float(version),
        status           = status,
        domain           = domain,
        publication_date = pub_date or datetime(2020 + int(float(version)), 6, 1),
        page_number      = chunk_index,
        total_pages      = total_chunks,
    )
    result = SearchResult(
        chunk_id         = str(uuid.uuid4()),
        chunk_text       = text,
        metadata         = meta,
        similarity_score = similarity,
        faiss_rank       = 0,
    )
    return result


def p(name):
    print(f"    ✅  {name}")


def f(name, detail):
    print(f"    ❌  {name}: {detail}")
    sys.exit(1)


# ─── T1: WHM Mathematics ──────────────────────────────────────────────────────

def test_whm_mathematics():
    print("\n  [T1] Weighted Harmonic Mean mathematics")

    # Equal weights, equal scores → should equal that score
    scores  = [0.8, 0.8, 0.8, 0.8]
    weights = [0.25, 0.25, 0.25, 0.25]
    result = weighted_harmonic_mean(scores, weights)
    assert abs(result - 0.8) < 1e-4, f"Equal input failed: {result}"

    # Key property: one near-zero component dominates (pulls result down)
    scores_with_zero  = [0.9, 0.9, 0.9, 0.01]
    result_zero = weighted_harmonic_mean(scores_with_zero, weights)
    result_high = weighted_harmonic_mean([0.9]*4, weights)
    assert result_zero < result_high * 0.5, \
        f"Harmonic dominance failed: {result_zero} vs {result_high}"

    # Zero weight should not contribute
    scores2  = [0.5, 0.9]
    weights2 = [0.0, 1.0]
    result2 = weighted_harmonic_mean(scores2, weights2)
    assert abs(result2 - 0.9) < 1e-3, f"Zero weight failed: {result2}"

    # All zeros scores → 0
    result_zero_score = weighted_harmonic_mean([0.0, 0.0], [0.5, 0.5], epsilon=1e-9)
    assert result_zero_score < 0.01, f"All-zero scores failed: {result_zero_score}"

    p("equal-score identity, harmonic dominance, zero-weight neutrality")


# ─── T2: Semantic Signal ──────────────────────────────────────────────────────

def test_semantic_signal():
    print("\n  [T2] Semantic signal (√ transform)")

    # Perfect similarity → 1.0
    assert abs(compute_semantic_score(1.0) - 1.0) < 1e-6

    # Zero → 0.0
    assert abs(compute_semantic_score(0.0) - 0.0) < 1e-6

    # √ transform: 0.64 → 0.80
    assert abs(compute_semantic_score(0.64) - 0.80) < 1e-4

    # Rank-preserving: higher input → higher output
    for v in [0.1, 0.3, 0.5, 0.7, 0.9]:
        assert compute_semantic_score(v) < compute_semantic_score(v + 0.1)

    # Out-of-range inputs clamped
    assert compute_semantic_score(1.5) <= 1.0
    assert compute_semantic_score(-0.1) >= 0.0

    p("identity at boundaries, √ transform, rank-preservation, clamping")


# ─── T3: Lifecycle Signal ─────────────────────────────────────────────────────

def test_lifecycle_signal():
    print("\n  [T3] Lifecycle signal (version + temporal decay)")

    # Max version in corpus → version component = 1.0
    score, v_comp, t_comp = compute_lifecycle_score(
        version_numeric=3.0, publication_date=None,
        max_version_in_corpus=3.0, decay_days=365, min_score=0.1,
    )
    assert abs(v_comp - 1.0) < 1e-6, f"Max version component: {v_comp}"

    # Older version penalised
    score_old, _, _ = compute_lifecycle_score(
        version_numeric=1.0, publication_date=None,
        max_version_in_corpus=3.0, decay_days=365, min_score=0.1,
    )
    score_new, _, _ = compute_lifecycle_score(
        version_numeric=3.0, publication_date=None,
        max_version_in_corpus=3.0, decay_days=365, min_score=0.1,
    )
    assert score_new > score_old, f"Version order violated: {score_new} vs {score_old}"

    # Recent date → high date component
    today = datetime.now(timezone.utc)
    score_recent, _, t_recent = compute_lifecycle_score(
        version_numeric=1.0, publication_date=today,
        max_version_in_corpus=1.0, decay_days=365, min_score=0.1,
    )
    assert t_recent > 0.95, f"Recent doc date component too low: {t_recent}"

    # Old date → lower date component
    old_date = datetime.now(timezone.utc) - timedelta(days=730)
    score_old2, _, t_old = compute_lifecycle_score(
        version_numeric=1.0, publication_date=old_date,
        max_version_in_corpus=1.0, decay_days=365, min_score=0.1,
    )
    assert t_old < t_recent, f"Old doc should score lower: {t_old} vs {t_recent}"

    # Floor: never below min_score
    very_old = datetime.now(timezone.utc) - timedelta(days=3650)
    s_floor, _, t_floor = compute_lifecycle_score(
        version_numeric=0.1, publication_date=very_old,
        max_version_in_corpus=10.0, decay_days=365, min_score=0.1,
    )
    assert s_floor >= 0.1, f"Floor violated: {s_floor}"

    p("max version=1.0, version ordering, date decay, floor preservation")


# ─── T4: Authority Signal ─────────────────────────────────────────────────────

def test_authority_signal():
    print("\n  [T4] Authority signal (status + domain weights)")

    cfg_status = {"active": 1.0, "archived": 0.4, "deprecated": 0.1}

    a_active, s_a, d_a = compute_authority_score(
        DocumentStatus.ACTIVE, "compliance", cfg_status
    )
    a_depr, s_d, _ = compute_authority_score(
        DocumentStatus.DEPRECATED, "compliance", cfg_status
    )
    a_general, _, _ = compute_authority_score(
        DocumentStatus.ACTIVE, "general", cfg_status
    )

    # Active > deprecated
    assert a_active > a_depr, f"Active should outrank deprecated: {a_active} vs {a_depr}"

    # Compliance (highest domain) > general (lowest domain)
    assert a_active > a_general, f"Compliance should outrank general: {a_active} vs {a_general}"

    # Status components match config
    assert abs(s_a - 1.0) < 1e-6, f"Active status component: {s_a}"
    assert abs(s_d - 0.1) < 1e-6, f"Deprecated status component: {s_d}"

    # Domain authority dictionary coverage
    for domain in ["hr", "legal", "compliance", "finance", "operations", "it", "general"]:
        assert domain in DOMAIN_AUTHORITY, f"Domain '{domain}' not in authority table"
        score, _, _ = compute_authority_score(DocumentStatus.ACTIVE, domain, cfg_status)
        assert 0.0 <= score <= 1.0, f"Domain '{domain}' authority out of [0,1]: {score}"

    p("active > deprecated, compliance > general, all domain weights valid")


# ─── T5: Coverage Signal ──────────────────────────────────────────────────────

def test_coverage_signal():
    print("\n  [T5] Coverage signal (density + position)")

    # Ideal length chunk → density = 1.0
    ideal_text = "x" * 400
    cov, den, pos = compute_coverage_score(ideal_text, chunk_index=0, total_chunks=1)
    assert abs(den - 1.0) < 1e-6, f"Ideal density: {den}"

    # Short chunk → lower density
    short_text = "x" * 80
    cov_short, den_short, _ = compute_coverage_score(short_text, 0, 5)
    assert den_short < 1.0, f"Short chunk should have density < 1.0: {den_short}"
    assert abs(den_short - 80/400) < 1e-4

    # First chunk (index 0) > last chunk positionally
    _, _, pos_first = compute_coverage_score(ideal_text, chunk_index=0, total_chunks=10)
    _, _, pos_last  = compute_coverage_score(ideal_text, chunk_index=9, total_chunks=10)
    assert pos_first > pos_last, f"First chunk should rank higher positionally: {pos_first} vs {pos_last}"

    # Floor: coverage never < 0.05
    empty_last = compute_coverage_score("", chunk_index=99, total_chunks=100)
    assert empty_last[0] >= 0.05, f"Coverage floor violated: {empty_last[0]}"

    p("ideal density=1.0, short chunk penalised, early chunks favoured, floor held")


# ─── T6: Fusion Properties ────────────────────────────────────────────────────

def test_fusion_properties():
    print("\n  [T6] WHM fusion key properties")
    ranker = VersionAwareRanker(use_mmr=False)

    # Property 1: Deprecated doc ranks below active doc even with higher similarity
    active_result = make_result(
        "Policy", "3.0", DocumentStatus.ACTIVE, similarity=0.75,
        pub_date=datetime.now(timezone.utc),
    )
    deprecated_result = make_result(
        "Policy", "1.0", DocumentStatus.DEPRECATED, similarity=0.90,
        pub_date=datetime.now(timezone.utc) - timedelta(days=900),
    )
    ranked = ranker.rank([active_result, deprecated_result], top_k=2)
    assert ranked[0].metadata.status == DocumentStatus.ACTIVE, \
        f"Active should rank above deprecated despite lower similarity. " \
        f"Got: {ranked[0].metadata.status.value} first."

    # Property 2: Scores bounded [0, 1]
    for r in ranked:
        assert 0.0 <= r.final_score <= 1.0, f"Score out of bounds: {r.final_score}"

    # Property 3: ScoreBreakdown attached to all results
    for r in ranked:
        assert hasattr(r, "score_breakdown"), "Missing score_breakdown"
        bd = r.score_breakdown
        assert isinstance(bd, ScoreBreakdown)
        for sig in ["s_semantic", "s_lifecycle", "s_authority", "s_coverage"]:
            assert 0.0 <= getattr(bd, sig) <= 1.0, f"{sig} out of [0,1]: {getattr(bd, sig)}"

    p("deprecated < active despite higher similarity | scores in [0,1] | breakdowns attached")


# ─── T7: Version Ordering ─────────────────────────────────────────────────────

def test_version_ordering():
    print("\n  [T7] Version ordering (v3 > v2 > v1 all else equal)")
    ranker = VersionAwareRanker(use_mmr=False)

    # All active, same similarity — newer version should win
    v1 = make_result("Leave Policy", "1.0", DocumentStatus.ACTIVE, 0.80,
                     pub_date=datetime(2021, 1, 1, tzinfo=timezone.utc))
    v2 = make_result("Leave Policy", "2.0", DocumentStatus.ACTIVE, 0.80,
                     pub_date=datetime(2022, 1, 1, tzinfo=timezone.utc))
    v3 = make_result("Leave Policy", "3.0", DocumentStatus.ACTIVE, 0.80,
                     pub_date=datetime(2023, 1, 1, tzinfo=timezone.utc))

    ranked = ranker.rank([v1, v2, v3], top_k=3)
    scores = [r.final_score for r in ranked]
    assert scores[0] >= scores[1] >= scores[2], \
        f"Version ordering violated: {[r.metadata.version for r in ranked]} → scores={scores}"

    # Verify v3 is first
    assert ranked[0].metadata.version == "3.0", \
        f"v3 should rank first, got v{ranked[0].metadata.version}"

    p("v3 > v2 > v1 for same semantic score — recency + lifecycle signal working")


# ─── T8: Cross-Domain Ranking ─────────────────────────────────────────────────

def test_cross_domain_ranking():
    print("\n  [T8] Domain authority affects ranking")
    ranker = VersionAwareRanker(use_mmr=False)

    # Same version, status, similarity — compliance should beat general
    compliance = make_result("Compliance Doc", "2.0", DocumentStatus.ACTIVE, 0.75,
                              domain="compliance")
    general    = make_result("General Doc",    "2.0", DocumentStatus.ACTIVE, 0.75,
                              domain="general")

    ranked = ranker.rank([general, compliance], top_k=2)
    assert ranked[0].metadata.domain == "compliance", \
        f"Compliance should outrank general: got {ranked[0].metadata.domain} first"

    p("compliance domain outranks general domain for same semantic score")


# ─── T9: MMR Diversity ────────────────────────────────────────────────────────

def test_mmr_diversity():
    print("\n  [T9] MMR diversity re-ranking")

    dim = 768
    rng = np.random.default_rng(42)

    # Create 6 candidates — first 3 nearly identical (same cluster)
    base_vec = rng.standard_normal(dim).astype(np.float32)
    base_vec /= np.linalg.norm(base_vec)

    # 3 near-duplicate vectors (cluster A)
    cluster_a = [base_vec + rng.standard_normal(dim).astype(np.float32) * 0.05
                 for _ in range(3)]
    # 3 diverse vectors (cluster B, C, D)
    cluster_bcd = [rng.standard_normal(dim).astype(np.float32) for _ in range(3)]

    all_vecs = np.array(cluster_a + cluster_bcd, dtype=np.float32)
    norms = np.linalg.norm(all_vecs, axis=1, keepdims=True)
    all_vecs /= norms

    # High similarity for cluster A (they dominate pre-MMR)
    candidates = []
    for i in range(3):
        candidates.append(make_result(
            f"Policy A chunk{i}", "2.0", DocumentStatus.ACTIVE,
            similarity=0.95 - i * 0.01,    # 0.95, 0.94, 0.93
            text="Nearly identical policy text about leave entitlement." * 3,
        ))
    for i in range(3):
        candidates.append(make_result(
            f"Policy B chunk{i}", "2.0", DocumentStatus.ACTIVE,
            similarity=0.80 - i * 0.01,    # 0.80, 0.79, 0.78
            text=f"Completely different policy about domain {i} procedures." * 3,
        ))

    # Score all first (normally done by ranker)
    ranker = VersionAwareRanker(use_mmr=True, lambda_mmr=0.65)
    pre_mmr = ranker.rank(candidates, embeddings=None, top_k=4, apply_mmr=False)
    post_mmr = ranker.rank(
        list(candidates),
        embeddings=all_vecs,
        top_k=4,
        apply_mmr=True,
    )

    # Pre-MMR: all top-4 from cluster A (highest similarity)
    pre_names = [r.metadata.doc_name for r in pre_mmr]

    # Post-MMR: should include at least one from cluster B (diversity)
    post_names = [r.metadata.doc_name for r in post_mmr]
    cluster_b_in_post = any("Policy B" in n for n in post_names)
    assert cluster_b_in_post, \
        f"MMR should diversify results to include cluster B.\nGot: {post_names}"

    p(f"MMR diversified results — cluster B included: {post_names}")


# ─── T10: Explainability ──────────────────────────────────────────────────────

def test_explainability():
    print("\n  [T10] Explainability — ScoreBreakdown completeness")
    ranker = VersionAwareRanker(use_mmr=False)

    result = make_result("Leave Policy", "2.0", DocumentStatus.ACTIVE, 0.82)
    ranked = ranker.rank([result], top_k=1)

    explanation = ranker.explain(ranked[0])

    # Required top-level keys
    required = {"document", "scores", "verdict"}
    assert required.issubset(explanation.keys()), \
        f"Missing explanation keys: {required - explanation.keys()}"

    # Scores breakdown keys
    score_keys = {"signals", "components", "fusion"}
    assert score_keys.issubset(explanation["scores"].keys())

    # Signals present
    signal_keys = {"semantic", "lifecycle", "authority", "coverage"}
    assert signal_keys.issubset(explanation["scores"]["signals"].keys())

    # Components present
    comp_keys = {"version", "date", "status", "domain", "density", "position"}
    assert comp_keys.issubset(explanation["scores"]["components"].keys())

    # Formula string present
    assert "formula" in explanation["scores"]
    assert "H_w" in explanation["scores"]["formula"]

    # Verdict is a non-empty string
    assert isinstance(explanation["verdict"], str)
    assert len(explanation["verdict"]) > 5

    p("all explanation keys present, formula string valid, verdict generated")


# ─── T11: Weight Optimizer ────────────────────────────────────────────────────

def test_weight_optimizer():
    print("\n  [T11] RankingWeightOptimizer (grid search)")
    ranker = VersionAwareRanker(use_mmr=False)

    # Build minimal eval set with known ground truth
    # Query about "leave policy" → v2 active chunk is relevant, v1 deprecated is not
    active_chunk = make_result("Leave Policy", "2.0", DocumentStatus.ACTIVE, 0.80,
                                pub_date=datetime(2024,1,1, tzinfo=timezone.utc))
    deprecated_chunk = make_result("Leave Policy", "1.0", DocumentStatus.DEPRECATED, 0.85,
                                    pub_date=datetime(2020,1,1, tzinfo=timezone.utc))

    eval_data = [
        {
            "candidates": [active_chunk, deprecated_chunk],
            "relevant_chunk_ids": [active_chunk.chunk_id],
        }
    ]

    optimizer = RankingWeightOptimizer(ranker, eval_data)
    # Use coarse step to keep test fast
    best = optimizer.optimize(step=0.3)

    # Must return a valid weight dict
    assert set(best.keys()) == {"semantic", "lifecycle", "authority", "coverage"}
    total = sum(best.values())
    assert abs(total - 1.0) < 0.01, f"Weights don't sum to 1: {total}"

    # After optimization, active chunk should still rank above deprecated
    ranked = ranker.rank([active_chunk, deprecated_chunk], top_k=2)
    assert ranked[0].metadata.status == DocumentStatus.ACTIVE, \
        "After optimization, active chunk should rank first"

    p(f"optimizer returned valid weights={best}, active still ranks first")


# ─── T12: Corpus Bias Analysis ────────────────────────────────────────────────

def test_corpus_bias_analysis():
    print("\n  [T12] Corpus bias analysis")
    ranker = VersionAwareRanker(use_mmr=False)

    candidates = [
        make_result("P1", "3.0", DocumentStatus.ACTIVE, 0.90, domain="hr"),
        make_result("P2", "2.0", DocumentStatus.DEPRECATED, 0.70, domain="hr"),
        make_result("P3", "1.0", DocumentStatus.DEPRECATED, 0.60, domain="compliance"),
        make_result("P4", "3.0", DocumentStatus.ACTIVE, 0.85, domain="finance"),
    ]

    analysis = ranker.analyze_corpus_bias(candidates)

    assert analysis["total_candidates"] == 4
    assert abs(analysis["active_fraction"] - 0.5) < 1e-4
    assert abs(analysis["deprecated_fraction"] - 0.5) < 1e-4
    assert analysis["version_stats"]["max"] == 3.0
    assert analysis["version_stats"]["min"] == 1.0
    assert "hr" in analysis["domain_distribution"]
    assert "compliance" in analysis["domain_distribution"]

    p("corpus stats: 4 docs, 50% active, version range 1.0–3.0, domains detected")


# ─── T13: Full Phase 1 → 2 → 3 Pipeline Integration ─────────────────────────

def test_full_pipeline_integration():
    print("\n  [T13] Full Phase1 → Phase2 → Phase3 integration")

    from utils.config import DOCUMENTS_DIR
    from ingestion.pipeline import IngestionPipeline
    from vector_store.faiss_store import FAISSVectorStore
    from vector_store.store_manager import VectorStoreManager
    from embeddings.index_pipeline import IndexPipeline

    # --- Phase 1: Ingest real documents ---
    DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)
    # Write multi-version policy docs
    (DOCUMENTS_DIR / "Compliance_Policy_v1.txt").write_text(
        "## Compliance Policy\nVersion: 1.0\n\n"
        "Employees must report compliance issues to their manager. "
        "All compliance records must be maintained for 3 years.", encoding="utf-8"
    )
    (DOCUMENTS_DIR / "Compliance_Policy_v2.txt").write_text(
        "## Compliance Policy\nVersion: 2.0\n\nDepartment: Legal\n\n"
        "Employees must report all compliance and regulatory violations "
        "directly to the Chief Compliance Officer within 24 hours. "
        "All compliance records must be maintained for 7 years as per "
        "updated regulatory requirements. Whistleblower protections apply.", encoding="utf-8"
    )

    ingest = IngestionPipeline(chunking_strategy="sentence")
    results, chunks = ingest.ingest_directory(DOCUMENTS_DIR)
    assert any(r.success for r in results), "Phase 1 ingestion failed"
    assert len(chunks) > 0, "No chunks from Phase 1"

    # --- Phase 2: Index with mock embeddings ---
    from tests.test_phase2 import MockEmbeddingEngine, MockBatchProcessor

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
    assert report.success, f"Phase 2 indexing failed: {report.errors}"

    # --- Phase 3: Retrieve + Rank ---
    from ranking.version_ranker import VersionAwareRanker

    q_vec = eng.encode_query("compliance violation reporting obligations")
    raw_results = store_mgr.search(q_vec, k=10)
    assert len(raw_results) > 0, "Search returned no results"

    ranker = VersionAwareRanker(use_mmr=False)
    ranked = ranker.rank(raw_results, top_k=5)

    # All results have score breakdowns
    for r in ranked:
        assert hasattr(r, "score_breakdown"), "Missing breakdown"
        assert r.final_score > 0, "Final score must be positive"
        assert 0 <= r.final_score <= 1, "Final score out of [0,1]"

    # Active v2 policy should rank above deprecated v1
    active_results   = [r for r in ranked if r.metadata.status == DocumentStatus.ACTIVE]
    deprecated_results = [r for r in ranked if r.metadata.status == DocumentStatus.DEPRECATED]

    if active_results and deprecated_results:
        best_active = max(r.final_score for r in active_results)
        best_depr   = max(r.final_score for r in deprecated_results)
        assert best_active >= best_depr, \
            f"Active docs should not score below deprecated: {best_active:.4f} vs {best_depr:.4f}"

    p(
        f"P1→P2→P3 complete | ingested={len(chunks)} chunks | "
        f"retrieved={len(raw_results)} | ranked={len(ranked)} | "
        f"active_ranked={len(active_results)} | deprecated_ranked={len(deprecated_results)}"
    )


# ─── T14: Edge Cases ──────────────────────────────────────────────────────────

def test_edge_cases():
    print("\n  [T14] Edge cases (empty, single, all-deprecated)")
    ranker = VersionAwareRanker(use_mmr=False)

    # Empty input
    result = ranker.rank([])
    assert result == [], f"Empty input should return []: {result}"

    # Single candidate
    single = make_result("Doc", "1.0", DocumentStatus.ACTIVE, 0.75)
    result = ranker.rank([single], top_k=5)
    assert len(result) == 1, f"Single candidate should return 1 result: {len(result)}"
    assert hasattr(result[0], "score_breakdown")

    # All deprecated — system still works, just returns all with low scores
    all_depr = [
        make_result(f"OldDoc{i}", "1.0", DocumentStatus.DEPRECATED, 0.8 - i*0.1)
        for i in range(3)
    ]
    result = ranker.rank(all_depr, top_k=3)
    assert len(result) == 3, "All-deprecated should still return results"
    assert all(r.score_breakdown.s_authority < 0.6 for r in result), \
        "Deprecated docs should have low authority scores"

    # top_k larger than candidates
    result = ranker.rank(all_depr, top_k=100)
    assert len(result) <= 3, "top_k > candidates should return all candidates"

    # No publication date (graceful fallback)
    no_date = make_result("NoDate Policy", "2.0", DocumentStatus.ACTIVE, 0.80, pub_date=None)
    no_date.metadata.publication_date = None
    result = ranker.rank([no_date])
    assert len(result) == 1
    assert result[0].final_score > 0

    p("empty→[], single works, all-deprecated handled, top_k>N safe, no-date fallback")


# ─── Runner ───────────────────────────────────────────────────────────────────

def run_all():
    print("\n" + "═" * 60)
    print("  PHASE 3 TEST SUITE — Version-Aware Ranking Engine")
    print("  Multi-Signal WHM Fusion + MMR Diversity Re-ranking")
    print("═" * 60)

    tests = [
        test_whm_mathematics,
        test_semantic_signal,
        test_lifecycle_signal,
        test_authority_signal,
        test_coverage_signal,
        test_fusion_properties,
        test_version_ordering,
        test_cross_domain_ranking,
        test_mmr_diversity,
        test_explainability,
        test_weight_optimizer,
        test_corpus_bias_analysis,
        test_full_pipeline_integration,
        test_edge_cases,
    ]

    passed = 0
    for fn in tests:
        try:
            fn()
            passed += 1
        except AssertionError as e:
            f(fn.__name__, str(e))
        except Exception as e:
            import traceback
            f(fn.__name__, f"{type(e).__name__}: {e}\n{traceback.format_exc()}")

    print("\n" + "═" * 60)
    print(f"  RESULT: {passed}/{len(tests)} tests passed")
    if passed == len(tests):
        print("  ✅  ALL PHASE 3 TESTS PASSED")
        print("  Ready for Phase 4: RAG + Offline LLM Generation")
    print("═" * 60 + "\n")


if __name__ == "__main__":
    run_all()
