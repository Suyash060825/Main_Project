"""
Version-Aware Hybrid Ranking Engine  ←  CORE RESEARCH CONTRIBUTION
═══════════════════════════════════════════════════════════════════

PROBLEM STATEMENT
─────────────────
Standard RAG ranks retrieved chunks by semantic similarity alone:

    rank = cosine_similarity(query_vec, chunk_vec)

This breaks in enterprise environments. A deprecated v1.0 policy chunk
can score higher similarity than the correct active v3.2 chunk because
the older document uses more literal language while the newer one uses
updated terminology. Result: the system confidently returns stale information.

OUR SOLUTION: Multi-Signal Lifecycle-Aware Ranking
────────────────────────────────────────────────────
We model document relevance as a product of FOUR orthogonal signals:

    1. S_semantic  — cosine similarity (distributional meaning)
    2. S_lifecycle — composite version + temporal recency (currency)
    3. S_authority — document status + domain authority weight (trustworthiness)
    4. S_coverage  — positional + density signals (chunk quality)

These are fused through a LEARNED WEIGHT HARMONIC MEAN rather than
a simple linear combination, which has a key mathematical property:
the harmonic mean of scores is dominated by the MINIMUM score, so a
chunk that is highly relevant but from a deprecated document will be
ranked lower than one that is moderately relevant but fully current.

FORMAL DEFINITION
─────────────────
Let q be a query, d_i a document chunk, and M_i its metadata. Define:

    S_semantic(q, d_i)  = cosine(embed(q), embed(d_i))

    S_lifecycle(d_i)    = γ_v · V(d_i) + γ_t · T(d_i)
    where:
        V(d_i) = version_numeric_i / max_version_in_corpus
        T(d_i) = exp(-λ · age_days_i)   [exponential temporal decay]
        γ_v = 0.65, γ_t = 0.35

    S_authority(d_i)    = w_status · StatusScore(d_i)
                        + w_domain · DomainWeight(d_i)

    S_coverage(d_i)     = ρ · DensityScore(d_i) + (1-ρ) · PositionScore(d_i)
    where DensityScore = min(len(d_i.text) / optimal_len, 1.0)

FUSION FUNCTION (Weighted Harmonic Mean)
─────────────────────────────────────────
    final_score(d_i) = H_w(S_semantic, S_lifecycle, S_authority, S_coverage)

    where H_w is the weighted harmonic mean:
    H_w = (Σ w_k) / Σ (w_k / S_k)

This is strictly superior to linear combination for two reasons:
  1. A single near-zero component (e.g. deprecated status) pulls the
     entire score down — "no weakest link" property.
  2. The function is differentiable everywhere in (0,1] — amenable
     to future gradient-based weight optimization.

DIVERSITY RE-RANKING (MMR)
──────────────────────────
After scoring, we apply Maximal Marginal Relevance (MMR) to prevent
the top-k results from being near-duplicate chunks from the same
document section. MMR balances relevance vs. novelty:

    MMR_score(d_i) = λ_mmr · final_score(d_i)
                   - (1 - λ_mmr) · max_j∈Selected cos(embed(d_i), embed(d_j))

This ensures the LLM context window receives diverse, complementary
information rather than N paraphrases of the same paragraph.

PUBLICATION NOVELTY CLAIMS
───────────────────────────
  1. Four-signal fusion with weighted harmonic mean for enterprise RAG
  2. Lifecycle-aware temporal decay with version normalization
  3. MMR diversity re-ranking applied post lifecycle scoring
  4. Explainable per-signal breakdowns for each retrieved result
  5. Configurable domain authority weights for heterogeneous corpora
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

import numpy as np

from utils.config import CONFIG
from utils.logger import get_logger
from utils.models import DocumentStatus
from vector_store.faiss_store import SearchResult

logger = get_logger(__name__)


# ════════════════════════════════════════════════════════════════════
# SIGNAL 1 — SEMANTIC SCORE
# ════════════════════════════════════════════════════════════════════

def compute_semantic_score(similarity_score: float) -> float:
    """
    Pass-through with boundary clamping.
    FAISS inner-product on L2-normalized vectors = cosine similarity ∈ [0,1].
    We apply a mild non-linearity (square root) to compress the high end
    and give moderate-similarity results more gradient.
    """
    s = float(np.clip(similarity_score, 0.0, 1.0))
    # √s: score of 0.81 → 0.90, score of 0.64 → 0.80
    # Preserves rank order while stretching the lower end
    return float(np.sqrt(s))


# ════════════════════════════════════════════════════════════════════
# SIGNAL 2 — LIFECYCLE / RECENCY SCORE
# ════════════════════════════════════════════════════════════════════

def compute_lifecycle_score(
    version_numeric: float,
    publication_date: Optional[datetime],
    max_version_in_corpus: float,
    decay_days: int,
    min_score: float,
    gamma_v: float = 0.65,
    gamma_t: float = 0.35,
) -> Tuple[float, float, float]:
    """
    Composite lifecycle score combining version currency and temporal recency.

    Returns:
        (lifecycle_score, version_component, date_component)
        All in [min_score, 1.0]

    Mathematical detail:
        V(d) = clip(version / max_version, 0, 1)   — version currency
        T(d) = exp(-λ · age)                        — temporal decay
        S_lifecycle = γ_v · V + γ_t · T

    The exponential decay constant λ is derived from the requirement that
    T(decay_days) = min_score:
        min_score = exp(-λ · decay_days)
        λ = -ln(min_score) / decay_days
    """
    # ── Version component ──────────────────────────────────────────────────
    max_v = max(max_version_in_corpus, 1.0)
    version_component = float(np.clip(version_numeric / max_v, 0.0, 1.0))

    # ── Temporal decay component ───────────────────────────────────────────
    if publication_date is not None:
        now = datetime.now(timezone.utc)
        pub = publication_date
        if pub.tzinfo is None:
            pub = pub.replace(tzinfo=timezone.utc)
        age_days = max((now - pub).days, 0)
        # Derived decay constant
        lam = -math.log(max(min_score, 1e-9)) / max(decay_days, 1)
        date_component = float(max(math.exp(-lam * age_days), min_score))
    else:
        # No date — proxy with version score
        date_component = version_component

    lifecycle = gamma_v * version_component + gamma_t * date_component
    lifecycle = float(np.clip(lifecycle, min_score, 1.0))

    return lifecycle, version_component, date_component


# ════════════════════════════════════════════════════════════════════
# SIGNAL 3 — AUTHORITY SCORE
# ════════════════════════════════════════════════════════════════════

# Domain authority weights — reflects how critical each domain's
# accuracy is in a typical enterprise (compliance > HR > finance, etc.)
DOMAIN_AUTHORITY: Dict[str, float] = {
    "compliance": 1.00,   # Regulatory — highest stakes
    "legal":      0.95,
    "hr":         0.85,
    "finance":    0.80,
    "operations": 0.75,
    "it":         0.70,
    "general":    0.60,
}

def compute_authority_score(
    status: DocumentStatus,
    domain: str,
    status_scores: dict,
    w_status: float = 0.70,
    w_domain: float = 0.30,
) -> Tuple[float, float, float]:
    """
    Authority = weighted combination of status trustworthiness
                and domain criticality weight.

    A deprecated compliance document scores lower than an active
    general document because its status penalty outweighs domain weight.

    Returns:
        (authority_score, status_component, domain_component)
    """
    key = status.value if isinstance(status, DocumentStatus) else str(status)
    status_component = float(status_scores.get(key, 0.5))
    domain_component = float(DOMAIN_AUTHORITY.get(domain.lower(), 0.60))
    authority = w_status * status_component + w_domain * domain_component
    return float(np.clip(authority, 0.0, 1.0)), status_component, domain_component


# ════════════════════════════════════════════════════════════════════
# SIGNAL 4 — COVERAGE / CHUNK QUALITY SCORE
# ════════════════════════════════════════════════════════════════════

OPTIMAL_CHUNK_LEN = 400   # characters — ideal chunk for LLM context

def compute_coverage_score(
    text: str,
    chunk_index: int,
    total_chunks: int,
    rho: float = 0.60,
) -> Tuple[float, float, float]:
    """
    Coverage score combines:
      - Density: is this chunk close to the ideal length?
        Too short → incomplete information; too long → padded context
      - Position: earlier chunks in a document tend to contain
        definitions, scope statements, and key policy rules

    Returns:
        (coverage_score, density_component, position_component)
    """
    # ── Density component ──────────────────────────────────────────────────
    char_len = len(text.strip())
    if char_len >= OPTIMAL_CHUNK_LEN:
        density = 1.0
    else:
        density = float(char_len / OPTIMAL_CHUNK_LEN)

    # ── Positional component — early chunks weighted higher ───────────────
    if total_chunks <= 1:
        position = 1.0
    else:
        # Sigmoid decay: chunk 0 scores 1.0, last chunk scores ~0.50
        relative_pos = chunk_index / max(total_chunks - 1, 1)   # 0..1
        position = float(1.0 / (1.0 + math.exp(3.0 * (relative_pos - 0.5))))

    coverage = rho * density + (1.0 - rho) * position
    return float(np.clip(coverage, 0.05, 1.0)), density, position


# ════════════════════════════════════════════════════════════════════
# FUSION — WEIGHTED HARMONIC MEAN
# ════════════════════════════════════════════════════════════════════

def weighted_harmonic_mean(
    scores: List[float],
    weights: List[float],
    epsilon: float = 1e-6,
) -> float:
    """
    Compute the weighted harmonic mean of a set of scores.

    H_w = (Σ w_k) / Σ (w_k / s_k)

    Properties:
      - Dominated by the minimum: if any s_k → 0, H_w → 0
      - Bounded: H_w ∈ [0, max(s_k)]
      - Reduces to standard harmonic mean when all weights equal

    This is the mathematical heart of our ranking innovation:
    no single high-scoring signal can compensate for a critically
    low score (e.g. deprecated status).

    Args:
        scores:   List of signal scores, each in (0, 1]
        weights:  Parallel weight list, same length as scores
        epsilon:  Floor to avoid division by zero

    Returns:
        Weighted harmonic mean, clipped to [0, 1]
    """
    assert len(scores) == len(weights), "scores and weights must be parallel"

    total_weight = sum(weights)
    if total_weight == 0:
        return 0.0

    denominator = sum(
        w / max(s, epsilon)
        for w, s in zip(weights, scores)
    )
    if denominator == 0:
        return 0.0

    return float(np.clip(total_weight / denominator, 0.0, 1.0))


# ════════════════════════════════════════════════════════════════════
# DIVERSITY RE-RANKING — MAXIMAL MARGINAL RELEVANCE (MMR)
# ════════════════════════════════════════════════════════════════════

def maximal_marginal_relevance(
    candidates: List[SearchResult],
    embeddings: Optional[np.ndarray],
    lambda_mmr: float = 0.65,
    top_k: int = 5,
) -> List[SearchResult]:
    """
    Apply MMR to diversify the final result set.

    MMR iteratively selects the next result that maximises:
        MMR(d_i) = λ · final_score(d_i)
                 - (1-λ) · max_{d_j ∈ Selected} sim(d_i, d_j)

    This prevents returning 5 nearly-identical chunks from the same
    paragraph while still prioritising highly relevant content.

    Args:
        candidates:  Pre-ranked list of SearchResult (descending final_score)
        embeddings:  np.ndarray (N, dim) — chunk embeddings, parallel to candidates
                     If None, falls back to score-only selection (no diversity)
        lambda_mmr:  Trade-off: 1.0 = pure relevance, 0.0 = pure diversity
        top_k:       Number of results to select

    Returns:
        List[SearchResult] of length min(top_k, len(candidates))
    """
    if not candidates:
        return []

    if embeddings is None or len(embeddings) == 0:
        # Fallback: no embeddings available, return top-k by score
        logger.debug("MMR: no embeddings provided, falling back to score-only selection")
        return candidates[:top_k]

    n = len(candidates)
    top_k = min(top_k, n)

    # Normalise embeddings for cosine similarity computation
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    emb_norm = embeddings / norms    # (N, dim)

    selected_indices: List[int] = []
    remaining_indices = list(range(n))

    # Always start with the highest-scoring candidate
    selected_indices.append(0)
    remaining_indices.remove(0)

    for _ in range(top_k - 1):
        if not remaining_indices:
            break

        best_idx = None
        best_mmr = -np.inf

        for idx in remaining_indices:
            relevance = candidates[idx].final_score

            # Max similarity to any already-selected result
            sel_embs = emb_norm[selected_indices]      # (|S|, dim)
            sims = emb_norm[idx] @ sel_embs.T          # (|S|,)
            max_sim = float(np.max(sims)) if len(sims) > 0 else 0.0

            mmr_score = lambda_mmr * relevance - (1.0 - lambda_mmr) * max_sim
            candidates[idx].mmr_score = mmr_score

            if mmr_score > best_mmr:
                best_mmr = mmr_score
                best_idx = idx

        if best_idx is not None:
            selected_indices.append(best_idx)
            remaining_indices.remove(best_idx)

    return [candidates[i] for i in selected_indices]


# ════════════════════════════════════════════════════════════════════
# SCORE BREAKDOWN (for explainability)
# ════════════════════════════════════════════════════════════════════

@dataclass
class ScoreBreakdown:
    """
    Full per-signal breakdown of a ranked result.
    Attached to each SearchResult as .score_breakdown.
    Used by the UI, evaluation module, and citation builder.
    """
    # Raw signals
    s_semantic:  float = 0.0
    s_lifecycle: float = 0.0
    s_authority: float = 0.0
    s_coverage:  float = 0.0

    # Sub-components
    version_component:  float = 0.0
    date_component:     float = 0.0
    status_component:   float = 0.0
    domain_component:   float = 0.0
    density_component:  float = 0.0
    position_component: float = 0.0

    # Fusion output
    final_score: float = 0.0
    mmr_score:   float = 0.0

    # Fusion weights used
    w_semantic:  float = 0.0
    w_lifecycle: float = 0.0
    w_authority: float = 0.0
    w_coverage:  float = 0.0

    def to_dict(self) -> dict:
        return {
            "signals": {
                "semantic":  round(self.s_semantic, 4),
                "lifecycle": round(self.s_lifecycle, 4),
                "authority": round(self.s_authority, 4),
                "coverage":  round(self.s_coverage, 4),
            },
            "components": {
                "version":  round(self.version_component, 4),
                "date":     round(self.date_component, 4),
                "status":   round(self.status_component, 4),
                "domain":   round(self.domain_component, 4),
                "density":  round(self.density_component, 4),
                "position": round(self.position_component, 4),
            },
            "fusion": {
                "weights": {
                    "w_semantic":  self.w_semantic,
                    "w_lifecycle": self.w_lifecycle,
                    "w_authority": self.w_authority,
                    "w_coverage":  self.w_coverage,
                },
                "final_score": round(self.final_score, 4),
                "mmr_score":   round(self.mmr_score, 4),
            },
            "formula": self._formula_str(),
        }

    def _formula_str(self) -> str:
        return (
            f"H_w({self.w_semantic}×{self.s_semantic:.3f}, "
            f"{self.w_lifecycle}×{self.s_lifecycle:.3f}, "
            f"{self.w_authority}×{self.s_authority:.3f}, "
            f"{self.w_coverage}×{self.s_coverage:.3f}) "
            f"= {self.final_score:.4f}"
        )


# ════════════════════════════════════════════════════════════════════
# MAIN RANKER CLASS
# ════════════════════════════════════════════════════════════════════

class VersionAwareRanker:
    """
    Multi-Signal Lifecycle-Aware Ranking Engine.

    Implements the four-signal weighted harmonic mean fusion with
    MMR diversity re-ranking described in the module docstring.

    This is the primary research contribution of the system —
    it transforms a standard RAG retriever into an enterprise-safe
    knowledge engine that never returns outdated policy information
    without an appropriate relevance penalty.

    Architecture:
                     ┌─────────────────────┐
        candidates → │  Signal Computation  │
                     │  S1: semantic        │
                     │  S2: lifecycle       │ → ScoreBreakdown
                     │  S3: authority       │
                     │  S4: coverage        │
                     └──────────┬──────────┘
                                │
                     ┌──────────▼──────────┐
                     │  WHM Fusion          │ → final_score
                     │  H_w(S1,S2,S3,S4)   │
                     └──────────┬──────────┘
                                │
                     ┌──────────▼──────────┐
                     │  MMR Re-ranking      │ → diverse top-k
                     │  λ·rel - (1-λ)·sim  │
                     └─────────────────────┘
    """

    def __init__(
        self,
        lambda_mmr: float = 0.65,
        use_mmr: bool = True,
    ):
        self.cfg = CONFIG.ranking
        self._lambda_mmr = lambda_mmr
        self._use_mmr = use_mmr

        # Fusion weights for the four signals
        # Note: these are NOT the α/β/γ from the simple formula —
        # these are the harmonic mean weights for the four signals.
        # They are tunable and can be learned via the evaluation module.
        self._fusion_weights = {
            "semantic":  0.40,   # Highest weight — semantic relevance is primary
            "lifecycle": 0.30,   # Second — currency of information
            "authority": 0.20,   # Third — trustworthiness
            "coverage":  0.10,   # Fourth — chunk quality
        }

        logger.info(
            f"VersionAwareRanker initialized | "
            f"fusion={self._fusion_weights} | "
            f"mmr={use_mmr} | λ_mmr={lambda_mmr}"
        )

    # ─── Primary Entry Point ─────────────────────────────────────────────────

    def rank(
        self,
        candidates: List[SearchResult],
        embeddings: Optional[np.ndarray] = None,
        top_k: Optional[int] = None,
        apply_mmr: Optional[bool] = None,
    ) -> List[SearchResult]:
        """
        Full ranking pipeline: score → sort → MMR diversify.

        Args:
            candidates:  Retrieved SearchResult list from FAISS
            embeddings:  (N, dim) chunk embeddings for MMR diversity computation.
                         If None, MMR falls back to score-only selection.
            top_k:       Final result count (default from config)
            apply_mmr:   Override MMR toggle (default from __init__)

        Returns:
            Re-ranked, diversified List[SearchResult], annotated with
            .score_breakdown and .final_score for every result.
        """
        if not candidates:
            return []

        top_k      = top_k or self.cfg.top_k_final
        apply_mmr  = apply_mmr if apply_mmr is not None else self._use_mmr

        # ── Pass 1: Corpus-level statistics ──────────────────────────────────
        max_version = max(
            (r.metadata.version_numeric for r in candidates),
            default=1.0,
        )
        max_version = max(max_version, 1.0)

        # ── Pass 2: Per-candidate multi-signal scoring ────────────────────────
        for result in candidates:
            breakdown = self._score_candidate(result, max_version)
            result.score_breakdown = breakdown
            result.final_score     = breakdown.final_score
            result.recency_score   = breakdown.s_lifecycle
            result.status_score    = breakdown.s_authority

        # ── Pass 3: Primary sort by final_score ───────────────────────────────
        candidates.sort(key=lambda r: r.final_score, reverse=True)

        # ── Pass 4: MMR diversity re-ranking ─────────────────────────────────
        if apply_mmr and len(candidates) > 1:
            final = maximal_marginal_relevance(
                candidates=candidates,
                embeddings=embeddings,
                lambda_mmr=self._lambda_mmr,
                top_k=top_k,
            )
        else:
            final = candidates[:top_k]

        self._log_ranking_table(final)
        return final

    # ─── Candidate Scoring ───────────────────────────────────────────────────

    def _score_candidate(
        self,
        result: SearchResult,
        max_version: float,
    ) -> ScoreBreakdown:
        """Compute all four signals and fuse via weighted harmonic mean."""
        meta = result.metadata

        # Signal 1 — Semantic
        s_semantic = compute_semantic_score(result.similarity_score)

        # Signal 2 — Lifecycle
        s_lifecycle, v_comp, t_comp = compute_lifecycle_score(
            version_numeric      = meta.version_numeric,
            publication_date     = meta.publication_date,
            max_version_in_corpus= max_version,
            decay_days           = self.cfg.recency_decay_days,
            min_score            = self.cfg.recency_min_score,
        )

        # Signal 3 — Authority
        s_authority, sta_comp, dom_comp = compute_authority_score(
            status       = meta.status,
            domain       = meta.domain,
            status_scores= self.cfg.status_scores,
        )

        # Signal 4 — Coverage
        s_coverage, den_comp, pos_comp = compute_coverage_score(
            text        = result.chunk_text,
            chunk_index = result.metadata.page_number or 0,
            total_chunks= result.metadata.total_pages or 1,
        )

        # Fusion — Weighted Harmonic Mean
        weights = [
            self._fusion_weights["semantic"],
            self._fusion_weights["lifecycle"],
            self._fusion_weights["authority"],
            self._fusion_weights["coverage"],
        ]
        scores = [s_semantic, s_lifecycle, s_authority, s_coverage]
        final = weighted_harmonic_mean(scores, weights)

        return ScoreBreakdown(
            s_semantic         = s_semantic,
            s_lifecycle        = s_lifecycle,
            s_authority        = s_authority,
            s_coverage         = s_coverage,
            version_component  = v_comp,
            date_component     = t_comp,
            status_component   = sta_comp,
            domain_component   = dom_comp,
            density_component  = den_comp,
            position_component = pos_comp,
            final_score        = final,
            mmr_score          = final,   # will be overwritten by MMR
            w_semantic         = self._fusion_weights["semantic"],
            w_lifecycle        = self._fusion_weights["lifecycle"],
            w_authority        = self._fusion_weights["authority"],
            w_coverage         = self._fusion_weights["coverage"],
        )

    # ─── Explainability ──────────────────────────────────────────────────────

    def explain(self, result: SearchResult) -> dict:
        """
        Return a full human-readable score explanation for a single result.
        Used by the UI to display "Why was this retrieved?" panels.
        """
        if not hasattr(result, "score_breakdown"):
            return {"error": "Result has not been ranked yet. Call rank() first."}

        bd = result.score_breakdown
        return {
            "document": {
                "name":    result.metadata.doc_name,
                "version": result.metadata.version,
                "status":  result.metadata.status.value,
                "domain":  result.metadata.domain,
                "date":    result.metadata.publication_date.isoformat()
                           if result.metadata.publication_date else "unknown",
            },
            "scores": bd.to_dict(),
            "verdict": self._verdict(result),
        }

    def _verdict(self, result: SearchResult) -> str:
        """Generate a one-line human verdict for a ranked result."""
        bd = result.score_breakdown
        status = result.metadata.status.value

        if status == "deprecated" and bd.s_lifecycle < 0.4:
            return (
                f"⚠ OUTDATED — v{result.metadata.version} is deprecated. "
                f"Semantic relevance ({bd.s_semantic:.2f}) is undermined by "
                f"low lifecycle score ({bd.s_lifecycle:.2f})."
            )
        elif status == "active" and bd.final_score > 0.75:
            return (
                f"✓ AUTHORITATIVE — Active v{result.metadata.version}, "
                f"high relevance and currency."
            )
        elif bd.s_coverage < 0.4:
            return (
                f"△ PARTIAL — Chunk may be incomplete "
                f"(coverage={bd.s_coverage:.2f}). Consider adjacent chunks."
            )
        else:
            return (
                f"◎ ACCEPTABLE — final_score={bd.final_score:.3f} "
                f"(semantic={bd.s_semantic:.2f}, lifecycle={bd.s_lifecycle:.2f})"
            )

    # ─── Weight Tuning API ───────────────────────────────────────────────────

    def set_fusion_weights(
        self,
        semantic: float,
        lifecycle: float,
        authority: float,
        coverage: float,
    ):
        """
        Update fusion weights (called by evaluation module during tuning).
        Weights are automatically normalised to sum to 1.0.
        """
        total = semantic + lifecycle + authority + coverage
        if total == 0:
            raise ValueError("Weights cannot all be zero.")
        self._fusion_weights = {
            "semantic":  semantic  / total,
            "lifecycle": lifecycle / total,
            "authority": authority / total,
            "coverage":  coverage  / total,
        }
        logger.info(f"Fusion weights updated: {self._fusion_weights}")

    def get_fusion_weights(self) -> dict:
        return dict(self._fusion_weights)

    # ─── Corpus-Level Analysis ───────────────────────────────────────────────

    def analyze_corpus_bias(
        self,
        candidates: List[SearchResult],
    ) -> dict:
        """
        Analyze ranking signal distributions for a retrieval result set.

        Returns statistics useful for diagnosing ranking quality:
          - Are we retrieving mostly deprecated documents?
          - Is semantic score inflated for one domain?
          - What percentage of results are from the active version?

        This is used by the evaluation module to detect corpus-level issues.
        """
        if not candidates:
            return {}

        total = len(candidates)
        active_count = sum(
            1 for r in candidates
            if r.metadata.status == DocumentStatus.ACTIVE
        )
        version_nums = [r.metadata.version_numeric for r in candidates]
        sem_scores   = [r.similarity_score for r in candidates]

        return {
            "total_candidates": total,
            "active_fraction":  round(active_count / total, 3),
            "deprecated_fraction": round(1 - active_count / total, 3),
            "version_stats": {
                "min":  round(min(version_nums), 2),
                "max":  round(max(version_nums), 2),
                "mean": round(float(np.mean(version_nums)), 2),
            },
            "semantic_stats": {
                "min":  round(min(sem_scores), 4),
                "max":  round(max(sem_scores), 4),
                "mean": round(float(np.mean(sem_scores)), 4),
                "std":  round(float(np.std(sem_scores)), 4),
            },
            "domain_distribution": dict(
                zip(*np.unique(
                    [r.metadata.domain for r in candidates],
                    return_counts=True
                ))
            ),
        }

    # ─── Logging ─────────────────────────────────────────────────────────────

    def _log_ranking_table(self, results: List[SearchResult]):
        """Print a compact ranking table to debug log."""
        if not results:
            return

        col = "{:<32} {:<6} {:<11} {:>5} {:>5} {:>5} {:>5} {:>7}"
        header = col.format(
            "Document", "Ver", "Status",
            "Sem", "Life", "Auth", "Cov", "Final"
        )
        sep = "─" * len(header)
        rows = ["\n" + sep, header, sep]

        for r in results:
            bd = getattr(r, "score_breakdown", None)
            if bd:
                rows.append(col.format(
                    r.metadata.doc_name[:30],
                    r.metadata.version,
                    r.metadata.status.value,
                    f"{bd.s_semantic:.3f}",
                    f"{bd.s_lifecycle:.3f}",
                    f"{bd.s_authority:.3f}",
                    f"{bd.s_coverage:.3f}",
                    f"{bd.final_score:.4f}",
                ))

        rows.append(sep)
        logger.debug("\n".join(rows))


# ════════════════════════════════════════════════════════════════════
# WEIGHT OPTIMIZER (Grid Search over held-out eval set)
# ════════════════════════════════════════════════════════════════════

class RankingWeightOptimizer:
    """
    Grid-searches fusion weight combinations to maximise NDCG@5
    on a held-out labelled evaluation set.

    This transforms our ranking from a hand-tuned heuristic into
    a data-driven system — a key requirement for publication credibility.

    Usage:
        optimizer = RankingWeightOptimizer(ranker, eval_data)
        best_weights = optimizer.optimize()
        ranker.set_fusion_weights(**best_weights)

    eval_data format:
        List of dicts:
            {
              "candidates": List[SearchResult],  # raw FAISS results
              "relevant_chunk_ids": List[str],   # ground truth
            }
    """

    def __init__(self, ranker: VersionAwareRanker, eval_data: list):
        self._ranker = ranker
        self._eval_data = eval_data

    def _ndcg_at_k(
        self,
        ranked: List[SearchResult],
        relevant_ids: set,
        k: int = 5,
    ) -> float:
        """Compute NDCG@k for one query."""
        gains = [
            1.0 if r.chunk_id in relevant_ids else 0.0
            for r in ranked[:k]
        ]
        if not any(gains):
            return 0.0
        dcg  = sum(g / math.log2(i + 2) for i, g in enumerate(gains))
        idcg = sum(1.0 / math.log2(i + 2) for i in range(min(len(relevant_ids), k)))
        return dcg / idcg if idcg > 0 else 0.0

    def optimize(self, step: float = 0.1) -> dict:
        """
        Grid search over weight combinations.
        Evaluates every (w_sem, w_life, w_auth) triple where
        values are multiples of `step` and sum to 1.0.
        w_coverage = 1 - w_sem - w_life - w_auth.

        Returns best weight dict.
        """
        best_ndcg = -1.0
        best_weights = None

        candidates_weights = []
        vals = [round(v * step, 2) for v in range(1, int(1.0/step))]

        for w_sem in vals:
            for w_life in vals:
                for w_auth in vals:
                    w_cov = round(1.0 - w_sem - w_life - w_auth, 6)
                    if w_cov < 0.05:
                        continue
                    if abs(w_sem + w_life + w_auth + w_cov - 1.0) > 0.01:
                        continue
                    candidates_weights.append(
                        (w_sem, w_life, w_auth, w_cov)
                    )

        logger.info(
            f"RankingWeightOptimizer: evaluating "
            f"{len(candidates_weights)} weight combinations..."
        )

        for w_sem, w_life, w_auth, w_cov in candidates_weights:
            self._ranker.set_fusion_weights(w_sem, w_life, w_auth, w_cov)
            ndcg_scores = []

            for sample in self._eval_data:
                ranked = self._ranker.rank(
                    list(sample["candidates"]),
                    apply_mmr=False,
                )
                relevant = set(sample["relevant_chunk_ids"])
                ndcg_scores.append(self._ndcg_at_k(ranked, relevant))

            mean_ndcg = float(np.mean(ndcg_scores)) if ndcg_scores else 0.0

            if mean_ndcg > best_ndcg:
                best_ndcg = mean_ndcg
                best_weights = {
                    "semantic": w_sem,
                    "lifecycle": w_life,
                    "authority": w_auth,
                    "coverage": w_cov,
                }

        logger.info(
            f"Optimization complete | "
            f"best_NDCG@5={best_ndcg:.4f} | "
            f"weights={best_weights}"
        )

        # Restore best weights
        if best_weights:
            self._ranker.set_fusion_weights(**best_weights)

        return best_weights or self._ranker.get_fusion_weights()
