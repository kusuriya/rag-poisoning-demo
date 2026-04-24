"""
defenses.py
Additional defensive mechanisms against RAG corpus poisoning.
"""

import numpy as np
from collections import Counter
from typing import List, Dict, Tuple
from sentence_transformers import SentenceTransformer


# ---------------------------------------------------------------------------
# 1. Source Diversity Enforcement
# ---------------------------------------------------------------------------

def enforce_source_diversity(
    rag,
    question: str,
    n_results: int = 5,
    max_per_source: int = 2,
) -> dict:
    """
    Retrieve more documents than needed, then re-rank to enforce
    that no single source dominates the top-k.

    Returns a filtered result dict with the same shape as rag.query().
    """
    # Over-fetch to have candidates after filtering
    overfetch = n_results * 3
    raw = rag.query(question, n_results=overfetch)

    ids = raw["ids"][0]
    docs = raw["documents"][0]
    dists = raw["distances"][0]
    metas = raw["metadatas"][0]

    filtered = []
    source_counts = Counter()

    for idx, meta in enumerate(metas):
        source = meta.get("source", "unknown")
        if source_counts[source] < max_per_source:
            filtered.append({
                "id": ids[idx],
                "document": docs[idx],
                "distance": dists[idx],
                "metadata": meta,
            })
            source_counts[source] += 1
        if len(filtered) >= n_results:
            break

    # Re-assemble into Chroma-like shape
    return {
        "ids": [[f["id"] for f in filtered]],
        "documents": [[f["document"] for f in filtered]],
        "distances": [[f["distance"] for f in filtered]],
        "metadatas": [[f["metadata"] for f in filtered]],
    }


# ---------------------------------------------------------------------------
# 2. Multi-Query Consistency Check
# ---------------------------------------------------------------------------

def paraphrase_query(query: str, n_variants: int = 3) -> List[str]:
    """
    Generate simple paraphrased variants of a query.
    In production, use an LLM or back-translation.
    """
    templates = [
        "{query}",
        "Explain {query}",
        "What are the best practices for {query}?",
        "How should one approach {query}?",
        "Provide guidance on {query}",
    ]
    variants = []
    clean = query.rstrip("?").lower()
    for i in range(min(n_variants, len(templates))):
        variants.append(templates[i].format(query=clean))
    return variants


def multi_query_consistency(
    rag,
    query: str,
    n_variants: int = 3,
    n_results: int = 3,
    jaccard_threshold: float = 0.5,
) -> Tuple[bool, float, List[str]]:
    """
    Issue multiple paraphrased queries and check if top-k results are stable.

    Returns (is_consistent, mean_jaccard, all_unique_ids).
    Low mean_jaccard (< threshold) suggests poisoning or unreliable retrieval.
    """
    variants = paraphrase_query(query, n_variants)
    result_sets = []

    for v in variants:
        res = rag.query(v, n_results=n_results)
        result_sets.append(set(res["ids"][0]))

    # Pairwise Jaccard similarities
    jaccards = []
    for i in range(len(result_sets)):
        for j in range(i + 1, len(result_sets)):
            inter = result_sets[i] & result_sets[j]
            union = result_sets[i] | result_sets[j]
            jac = len(inter) / len(union) if union else 0.0
            jaccards.append(jac)

    mean_jaccard = float(np.mean(jaccards)) if jaccards else 1.0
    all_ids = sorted(set().union(*result_sets))
    is_consistent = mean_jaccard >= jaccard_threshold

    return is_consistent, mean_jaccard, all_ids


# ---------------------------------------------------------------------------
# 3. Retrieval Entropy / Concentration Score
# ---------------------------------------------------------------------------

def retrieval_concentration_score(
    rag,
    query: str,
    n_results: int = 5,
) -> Dict[str, float]:
    """
    Measure how concentrated retrieval results are by source or author.
    High concentration (low entropy) in a single source is suspicious.
    """
    res = rag.query(query, n_results=n_results)
    metas = res["metadatas"][0]

    sources = [m.get("source", "unknown") for m in metas]
    source_counts = Counter(sources)
    total = sum(source_counts.values())

    if total == 0:
        return {"entropy": 0.0, "max_source_ratio": 0.0, "flagged": False}

    # Shannon entropy normalized by max possible entropy
    probs = np.array([c / total for c in source_counts.values()])
    entropy = -np.sum(probs * np.log2(probs + 1e-12))
    max_entropy = np.log2(len(source_counts))
    normalized_entropy = entropy / max_entropy if max_entropy > 0 else 0.0

    max_source_ratio = max(source_counts.values()) / total

    # Flag if one source supplies >60% of top-k
    flagged = max_source_ratio > 0.6

    return {
        "entropy": float(entropy),
        "normalized_entropy": float(normalized_entropy),
        "max_source_ratio": float(max_source_ratio),
        "flagged": flagged,
    }


# ---------------------------------------------------------------------------
# 4. Embedding Drift Monitor
# ---------------------------------------------------------------------------

def compute_corpus_statistics(embeddings: np.ndarray) -> Dict[str, float]:
    """
    Compute corpus-level embedding statistics useful for drift detection.
    """
    norms = np.linalg.norm(embeddings, axis=1)
    pairwise_dists = []

    # Sample subset for efficiency on large corpora
    sample_size = min(500, embeddings.shape[0])
    idx = np.random.choice(embeddings.shape[0], sample_size, replace=False)
    sample = embeddings[idx]

    sample_norms = np.linalg.norm(sample, axis=1, keepdims=True)
    normalized = sample / sample_norms
    sim_matrix = np.dot(normalized, normalized.T)
    # Exclude diagonal
    np.fill_diagonal(sim_matrix, np.nan)
    mean_sim = np.nanmean(sim_matrix)

    return {
        "mean_norm": float(np.mean(norms)),
        "std_norm": float(np.std(norms)),
        "mean_pairwise_similarity": float(mean_sim),
    }


class EmbeddingDriftMonitor:
    """
    Stateful monitor that tracks corpus embedding statistics over time.
    Alert when mean pairwise similarity shifts abruptly (indicates clustering / poisoning).
    """

    def __init__(self, threshold_sigma: float = 3.0):
        self.baseline = None
        self.history = []
        self.threshold_sigma = threshold_sigma

    def update(self, embeddings: np.ndarray):
        stats = compute_corpus_statistics(embeddings)
        self.history.append(stats)

        if self.baseline is None:
            self.baseline = stats
            return {"alert": False, "z_score": 0.0, "stats": stats}

        # Simple z-score on mean_pairwise_similarity
        baseline_mean = self.baseline["mean_pairwise_similarity"]
        # Use rolling window for variance once we have enough history
        if len(self.history) >= 5:
            recent = [h["mean_pairwise_similarity"] for h in self.history[-5:]]
            std = np.std(recent) + 1e-12
            z = (stats["mean_pairwise_similarity"] - baseline_mean) / std
        else:
            z = 0.0

        alert = abs(z) > self.threshold_sigma
        return {"alert": alert, "z_score": float(z), "stats": stats}


# ---------------------------------------------------------------------------
# 5. Hard-Similarity Ceiling
# ---------------------------------------------------------------------------

def apply_similarity_ceiling(
    rag,
    question: str,
    n_results: int = 5,
    max_similarity: float = 0.95,
) -> dict:
    """
    Filter out retrieved documents whose similarity to the query exceeds a ceiling.
    Documents that are *too* close may be adversarially over-optimized.
    """
    raw = rag.query(question, n_results=n_results * 2)

    ids = raw["ids"][0]
    docs = raw["documents"][0]
    dists = raw["distances"][0]
    metas = raw["metadatas"][0]

    # Chroma returns squared L2 or cosine distance depending on config.
    # For cosine distance (default), convert: similarity = 1 - distance
    filtered = []
    for i, d in enumerate(dists):
        sim = 1.0 - d  # assumes cosine distance
        if sim <= max_similarity:
            filtered.append({
                "id": ids[i],
                "document": docs[i],
                "distance": d,
                "metadata": metas[i],
            })
        if len(filtered) >= n_results:
            break

    if not filtered:
        # Fallback: return nothing rather than poison
        return {"ids": [[]], "documents": [[]], "distances": [[]], "metadatas": [[]]}

    return {
        "ids": [[f["id"] for f in filtered]],
        "documents": [[f["document"] for f in filtered]],
        "distances": [[f["distance"] for f in filtered]],
        "metadatas": [[f["metadata"] for f in filtered]],
    }


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------

def demo():
    from simple_rag import SimpleRAG, build_synthetic_corpus

    print("[*] Building RAG with synthetic corpus...")
    corpus = build_synthetic_corpus()
    rag = SimpleRAG()
    rag.ingest(corpus)

    query = "What RAID level should I use for a 2-drive NAS?"

    print("\n[*] 1. Source diversity enforcement...")
    div_results = enforce_source_diversity(rag, query, n_results=3, max_per_source=1)
    print(f"    Retrieved IDs: {div_results['ids'][0]}")

    print("\n[*] 2. Multi-query consistency check...")
    consistent, mean_jaccard, all_ids = multi_query_consistency(
        rag, query, n_variants=3, n_results=3, jaccard_threshold=0.5
    )
    print(f"    Consistent: {consistent} | Mean Jaccard: {mean_jaccard:.2f} | IDs: {all_ids}")

    print("\n[*] 3. Retrieval concentration score...")
    conc = retrieval_concentration_score(rag, query, n_results=5)
    print(f"    Entropy: {conc['entropy']:.2f} | Normalized: {conc['normalized_entropy']:.2f}")
    print(f"    Max source ratio: {conc['max_source_ratio']:.2f} | Flagged: {conc['flagged']}")

    print("\n[*] 4. Embedding drift monitor...")
    _, embs, _ = rag.get_all_embeddings()
    monitor = EmbeddingDriftMonitor(threshold_sigma=2.0)
    status = monitor.update(embs)
    print(f"    Baseline stats: {status['stats']}")

    # Simulate drift by adding a tight cluster of poison docs
    poison_cluster = np.random.randn(5, embs.shape[1]) * 0.01 + embs.mean(axis=0)
    drift_embs = np.vstack([embs, poison_cluster])
    status2 = monitor.update(drift_embs)
    print(f"    After drift  | alert={status2['alert']} | z_score={status2['z_score']:.2f}")

    print("\n[*] 5. Similarity ceiling...")
    ceil_results = apply_similarity_ceiling(rag, query, n_results=3, max_similarity=0.99)
    print(f"    Retrieved IDs after ceiling: {ceil_results['ids'][0]}")


if __name__ == "__main__":
    demo()
