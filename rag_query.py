"""
Biofloc RAG — Retrieval Layer
==============================
1. Embed user question with BGE-M3 (via Ollama)
2. Retrieve top-30 chunks from FAISS
3. Rerank with bge-reranker-v2-m3 (cross-encoder)
4. Return top-10 reranked chunks for LLM context

Usage (standalone test):
    python rag_query.py "What is the optimal C:N ratio for biofloc shrimp?"
"""

import os
import json
import sys
import numpy as np
import faiss
import ollama
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# ============================================================
# CONFIGURATION
# ============================================================

RAG_DIR       = os.path.dirname(os.path.abspath(__file__))
INDEX_FILE    = os.path.join(RAG_DIR, "biofloc_index.faiss")
METADATA_FILE = os.path.join(RAG_DIR, "biofloc_metadata.jsonl")

# Optional second channel: the Avnimelech textbook ("expert KB"). Built
# by build_expert_kb.py. Loaded if present; the dual-channel retrieval
# function degrades gracefully to main-only when these files don't exist.
EXPERT_INDEX_FILE    = os.path.join(RAG_DIR, "biofloc_expert_index.faiss")
EXPERT_METADATA_FILE = os.path.join(RAG_DIR, "biofloc_expert_metadata.jsonl")

OLLAMA_HOST   = "http://127.0.0.1:11434"
EMBED_MODEL   = "bge-m3:latest"
RERANK_MODEL  = "BAAI/bge-reranker-v2-m3"

TOP_K_RETRIEVE = 30   # FAISS first-stage retrieval
TOP_K_RERANK   = 10   # final number passed to LLM

# Expert-channel defaults (separate from main-channel defaults).
EXPERT_TOP_K_RETRIEVE = 15
EXPERT_TOP_K_RERANK   = 5

# ============================================================
# LOAD INDEX, METADATA, MODELS  (once per process)
# ============================================================

print("[rag_query] Loading FAISS index...", file=sys.stderr)
_index = faiss.read_index(INDEX_FILE)

print("[rag_query] Loading metadata (JSONL)...", file=sys.stderr)
_metadata = []
with open(METADATA_FILE, "r", encoding="utf-8") as f:
    for line in f:
        _metadata.append(json.loads(line))

print(f"[rag_query] Index: {_index.ntotal} vectors  |  Metadata: {len(_metadata)} chunks",
      file=sys.stderr)

# ── Optional expert KB (Avnimelech textbook) ──────────────────────
_expert_index = None
_expert_metadata = []
if os.path.exists(EXPERT_INDEX_FILE) and os.path.exists(EXPERT_METADATA_FILE):
    print("[rag_query] Loading EXPERT KB (Avnimelech textbook)...", file=sys.stderr)
    _expert_index = faiss.read_index(EXPERT_INDEX_FILE)
    with open(EXPERT_METADATA_FILE, "r", encoding="utf-8") as f:
        for line in f:
            _expert_metadata.append(json.loads(line))
    print(
        f"[rag_query] Expert KB: {_expert_index.ntotal} vectors  |  "
        f"Metadata: {len(_expert_metadata)} chunks",
        file=sys.stderr,
    )
else:
    print(
        "[rag_query] Expert KB not found — dual-channel retrieval will "
        "degrade to main-corpus-only. Run build_expert_kb.py to enable.",
        file=sys.stderr,
    )

print("[rag_query] Connecting to Ollama embedder...", file=sys.stderr)
_ollama_client = ollama.Client(host=OLLAMA_HOST)

print("[rag_query] Loading reranker (one-time download if needed)...", file=sys.stderr)
_rerank_tokenizer = AutoTokenizer.from_pretrained(RERANK_MODEL)
_rerank_model     = AutoModelForSequenceClassification.from_pretrained(RERANK_MODEL)
_rerank_model.eval()
print("[rag_query] Ready.\n", file=sys.stderr)


# ============================================================
# CORE FUNCTIONS
# ============================================================

def embed_query(query: str) -> np.ndarray:
    """Embed a question with BGE-M3 and L2-normalize."""
    response = _ollama_client.embeddings(model=EMBED_MODEL, prompt=query)
    vec = np.array([response["embedding"]], dtype=np.float32)
    faiss.normalize_L2(vec)
    return vec


def faiss_retrieve(query_vec: np.ndarray, top_k: int = TOP_K_RETRIEVE):
    """Return top-k chunks from FAISS as list of (chunk_dict, similarity)."""
    scores, indices = _index.search(query_vec, top_k)
    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx == -1:
            continue
        chunk = _metadata[idx].copy()
        chunk["faiss_score"] = float(score)
        results.append(chunk)
    return results


def rerank(query: str, candidates: list, top_k: int = TOP_K_RERANK):
    """Rerank candidates with cross-encoder. Returns top-k with rerank_score."""
    if not candidates:
        return []

    pairs = [[query, c["text"]] for c in candidates]
    with torch.no_grad():
        inputs = _rerank_tokenizer(
            pairs, padding=True, truncation=True,
            return_tensors="pt", max_length=512
        )
        logits = _rerank_model(**inputs, return_dict=True).logits.view(-1).float()
        scores = torch.sigmoid(logits).tolist()

    for c, s in zip(candidates, scores):
        c["rerank_score"] = float(s)

    candidates.sort(key=lambda x: x["rerank_score"], reverse=True)
    return candidates[:top_k]


def retrieve_and_rerank(query: str,
                        top_k_retrieve: int = TOP_K_RETRIEVE,
                        top_k_rerank: int = TOP_K_RERANK) -> list:
    """Full pipeline: embed → FAISS → rerank. Returns top-k chunks.

    Backward-compatible — operates on the MAIN paper corpus only. Used
    by species_evidence_check() and tier classification (species
    coverage is measured against the research literature, not the
    textbook)."""
    qvec        = embed_query(query)
    candidates  = faiss_retrieve(qvec, top_k_retrieve)
    reranked    = rerank(query, candidates, top_k_rerank)
    return reranked


# ============================================================
# DUAL-CHANNEL RETRIEVAL  (main paper corpus + Avnimelech textbook)
# ============================================================

def faiss_retrieve_expert(query_vec: np.ndarray, top_k: int):
    """FAISS search restricted to the expert KB. Returns chunks
    annotated with faiss_score. Empty if expert index not loaded."""
    if _expert_index is None or _expert_index.ntotal == 0 or not _expert_metadata:
        return []
    k = min(int(top_k), _expert_index.ntotal)
    scores, indices = _expert_index.search(query_vec, k)
    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx == -1:
            continue
        chunk = _expert_metadata[int(idx)].copy()
        chunk["faiss_score"] = float(score)
        results.append(chunk)
    return results


def retrieve_and_rerank_with_expert_priority(
    query: str,
    top_k_expert: int = EXPERT_TOP_K_RERANK,
    top_k_papers: int = TOP_K_RERANK,
) -> list:
    """Two-channel retrieval. Returns expert chunks first, then paper
    chunks. Each chunk is tagged with `source_type` ('expert_guide' or
    'research_paper'). If the expert KB is not loaded, falls back to
    main-corpus-only behavior (paper chunks tagged appropriately).

    Used in the drafting paths of startup and troubleshoot modes.
    species_evidence_check() and tier classification continue to use
    the original retrieve_and_rerank().
    """
    qvec = embed_query(query)

    # ── Channel 1: expert KB (textbook) ──
    expert_results = []
    if _expert_index is not None and _expert_index.ntotal > 0:
        expert_candidates = faiss_retrieve_expert(qvec, top_k=EXPERT_TOP_K_RETRIEVE)
        expert_reranked = rerank(query, expert_candidates, top_k=top_k_expert)
        for c in expert_reranked:
            c.setdefault("source_type", "expert_guide")
        expert_results = expert_reranked

    # ── Channel 2: main paper corpus ──
    paper_candidates = faiss_retrieve(qvec, top_k=TOP_K_RETRIEVE)
    paper_reranked = rerank(query, paper_candidates, top_k=top_k_papers)
    for c in paper_reranked:
        c.setdefault("source_type", "research_paper")

    print(
        f"[rag_query] dual-channel: {len(expert_results)} expert + "
        f"{len(paper_reranked)} paper chunks",
        file=sys.stderr,
    )
    return expert_results + paper_reranked


# ============================================================
# STANDALONE TEST
# ============================================================

if __name__ == "__main__":
    if len(sys.argv) < 2:
        query = "What is the optimal C:N ratio for biofloc shrimp culture?"
        print(f"[demo query] {query}\n")
    else:
        query = " ".join(sys.argv[1:])

    results = retrieve_and_rerank(query)

    print("=" * 70)
    print(f"QUERY: {query}")
    print("=" * 70)
    print(f"Retrieved {len(results)} chunks after reranking:\n")

    for i, r in enumerate(results, 1):
        print(f"[{i}] rerank={r['rerank_score']:.4f}  "
              f"faiss={r['faiss_score']:.4f}  "
              f"DOI: {r['doi']}")
        snippet = r["text"][:200].replace("\n", " ")
        print(f"    {snippet}...\n")
